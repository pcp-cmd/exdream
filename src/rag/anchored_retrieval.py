"""Opt-in host bridge. The host chooses the relation; only delivered originals can name a bridge."""
from contextlib import closing
import json

from .anchor_request import MAX_ANCHORS, MAX_QUOTE, plan_supplement
from .indexing import check_meta, readonly


def _confirmed_rows(directed, state, request):
    """Resolve proposed coordinates against server-owned delivered ranges. Never accept client-supplied windows."""
    if not isinstance(request,dict) or request.get("mode") != "anchored":
        return
    anchors=request.get("anchors")
    if not isinstance(anchors,list) or len(anchors)>MAX_ANCHORS:
        return
    scope=json.loads(state.scope_json)
    seen=set()
    cache={}
    for a in anchors:
        if not isinstance(a,dict):
            continue
        path,version,lo,hi=(a.get(k) for k in ("path","version","start","end"))
        if (not isinstance(path,str) or not isinstance(version,str) or type(lo) is not int or type(hi) is not int
                or not 1<=lo<=hi or hi-lo+1>MAX_QUOTE):
            continue
        key=(path,version,lo,hi)
        if key in seen:
            continue
        seen.add(key)
        store=state.returned
        if path not in store.versions:
            continue
        expected=store.versions[path]
        if not any(start<=lo and hi<=end for start,end in store.spans.get(path,())):
            continue
        # read_source caps one access at 5,000 lines; split long authorized ranges, never bridge gaps.
        for start in range(lo,hi+1,5000):
            end=min(hi,start+4999)
            row=directed.owner.read_source(path, start=start,end=end,expected_version=expected,
                                           scope=scope,publication_as_of=state.as_of,
                                           publication_revision=state.publication,_excerpt_pass=cache)
            if (row["path"],row["version"],row["start"],row["end"])!=(path,expected,start,end):
                raise ValueError("source or coordinates changed; start a new search")
            yield row


def _recheck_idle(directed, state):
    # No ranking, embedding or new evidence on an idle plan. Do not issue a live cursor from stale state.
    state.coverage.revalidate(directed.owner.sources)
    with closing(readonly(directed.owner.database)) as db:
        meta=check_meta(directed.owner,db)
        if not meta or int(meta["generation"])!=state.generation:
            raise ValueError("index generation changed; start a new search")
    directed.owner._publication_view(state.as_of,state.publication)
    if state.corpus_pin!=directed._corpus_pin():
        raise ValueError("corpus or source permissions changed; start a new search")


def supplement(directed, request, token, limit=1):
    if type(limit) is not int or not 1<=limit<=3:
        raise ValueError("a supplement may return one to three new windows")
    state=directed._take(token)
    if state.returned is None:
        raise ValueError("anchored retrieval was not enabled when this reading began; start a new search")
    plan=plan_supplement(request, _confirmed_rows(directed,state,request))
    if plan["status"]=="ready":
        # The same consumed cursor, same original scope, and exactly the same hybrid search path as explicit supplement.
        result=directed._resume(plan["query"],state,limit)
        result.update(plan=plan,search_executed=True)
        return result
    _recheck_idle(directed,state)
    return dict(library=directed.owner.library,generation=state.generation,plan=plan,search_executed=False,
                results=[],new_windows=0,supplement_status="not_searched",continuation=directed._issue(state))
