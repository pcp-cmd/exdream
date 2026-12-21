"""Session-bound evidence decisions. No LLM or extra answerer here. The host judges semantics."""
from dataclasses import dataclass, field
from hashlib import sha256
from secrets import token_urlsafe
import json
import sqlite3

from .anchored_retrieval import _recheck_idle
from .evidence_decision import MAX_ATOMS, MAX_CITATIONS, decide_evidence, validate_goal
from .anchor_request import MAX_ANCHORS, MAX_QUOTE
from .sources import describe
from .scope import compile_scope


@dataclass
class Task:
    # Frozen JSON, not the mutable goal sent by an in-process reader.
    goal_json: str
    frontier: int = 0
    profile: tuple | None = None
    first_mode: str | None = None
    # Nonempty searches advance the frontier. Prior empty searches then stop being blockers.
    empties: dict = field(default_factory=dict)


def _profile(directed):
    owner=directed.owner
    # Do not contact an embedder just to check a STOP. Only read existing local configuration.
    signature=json.dumps(owner.config.get("embedding",{}),sort_keys=True,separators=(",",":"),default=str)
    return (sha256(signature.encode()).hexdigest(),getattr(owner._embedder,"fingerprint",None))


def start(directed, goal, scope, limit, as_of, publication):
    validate_goal(goal)
    # The public label need not be unique. Bind reports to an unguessable per-reading ID.
    # Canonical round/edition explicitly requested by the task can ONLY narrow, never replace,
    # the original authorization. Both the very first search and later ranking use this intersection.
    requested_meta=compile_scope(goal.get("required_metadata",{}))
    if not isinstance(scope,dict) or scope.get("library")!=directed.owner.library:
        raise ValueError("an explicit original scope including the configured library is required")
    bounds=compile_scope(scope,requested_meta)
    bound=dict(goal,id=token_urlsafe(18),required_metadata=requested_meta)
    obj=Task(json.dumps(bound,sort_keys=True,ensure_ascii=False,separators=(",",":")))
    first=directed.open(bound["question"],bounds,limit,as_of,publication,task=obj)
    obj.profile=_profile(directed);obj.first_mode=first["mode"]
    first.update(goal_id=bound["id"],goal_label=goal["id"],frontier=0)
    return first


def _refs(report):
    if not isinstance(report,dict):
        return
    atoms=report.get("atoms")
    if isinstance(atoms,list) and len(atoms)<=MAX_ATOMS:
        for atom in atoms:
            if isinstance(atom,dict) and isinstance(atom.get("citations"),list) and len(atom["citations"])<=MAX_CITATIONS:
                yield from atom["citations"]
    gap=report.get("gap")
    req=gap.get("request") if isinstance(gap,dict) else None
    if isinstance(req,dict) and isinstance(req.get("anchors"),list) and len(req["anchors"])<=MAX_ANCHORS:
        yield from req["anchors"]


class CheckedDelivery:
    """Reiterable, money-free verification of ONLY windows previously issued to this reading.
    A consumer may scan multiple times for different fact slots. Returned metadata is derived
    from the verified original version and never from user/report metadata. No new evidence is delivered.
    """
    def __init__(self,directed,state,report):
        self.directed,self.state,self.report=directed,state,report
        self.cache=None
    def __iter__(self):
        if self.cache is None:
            self.cache=tuple(self._rows())
        return iter(self.cache)
    def _rows(self):
        d,s=self.directed,self.state
        scope=json.loads(s.scope_json); known=s.returned
        cache={}; seen=set()
        for ref in _refs(self.report):
            if not isinstance(ref,dict):
                continue
            path,lo,hi=(ref.get(k) for k in ("path","start","end"))
            quote=ref.get("quote")
            if (not isinstance(quote,str) or len(quote)>MAX_QUOTE or not isinstance(path,str) or path not in known.versions
                    or type(lo) is not int or type(hi) is not int or hi-lo>len(quote)
                    or not 1<=lo<=hi or not any(a<=lo and hi<=b for a,b in known.spans.get(path,()))):
                continue
            expected=known.versions[path]
            if (path,lo,hi) in seen:
                continue
            seen.add((path,lo,hi))
            for start in range(lo,hi+1,5000):
                end=min(start+4999,hi)
                row=d.owner.read_source(path,start=start,end=end,expected_version=expected,
                    scope=scope,publication_as_of=s.as_of,publication_revision=s.publication,_excerpt_pass=cache)
                if (row["path"],row["version"],row["start"],row["end"])!=(path,expected,start,end):
                    raise ValueError("source or coordinates changed; start a new search")
                # read_source's internal cache already contains the exact, scope-checked version above.
                desc=describe(path,cache[path][2])
                conflicts={x["field"] for x in desc.get("metadata_conflicts",())}
                for key in ("edition","round"):
                    row[key]=None if key in conflicts else desc.get(key,"")
                yield row


def _failure(search_attempted=False,reason="session_stale_or_unverifiable"):
    detail={"decision":"REVIEW","reason":reason,"atom_id":None,"query":None,
            "action":"reopen_from_current_authorized_originals"}
    return dict(decision="REVIEW",decision_receipt=detail,search_executed=search_attempted,search_completed=False,new_windows=0,results=[],
                supplement_status="search_aborted" if search_attempted else "not_searched",continuation=None,reopen_required=True)


def advance(directed,report,token,limit):
    if type(limit) is not int or not 1<=limit<=3:
        raise ValueError("a supplement may return one to three new windows")
    try:
        state=directed._take(token,guarded=True)
    except ValueError as e:
        if "permissions changed" in str(e):
            return _failure()
        raise  # An unknown/stolen/exhausted or mismatched token does not establish a session.
    except OSError:
        return _failure()
    task=state.task;goal=json.loads(task.goal_json); attempted=False
    try:
        # Review previously sent original revisions and fully bound authorization BEFORE any decision/search.
        _recheck_idle(directed,state)
        if _profile(directed)!=task.profile:
            return _failure(reason="retrieval_configuration_changed")
        plan=decide_evidence(goal,report,CheckedDelivery(directed,state,report),
                             frontier=task.frontier,attempts=tuple(task.empties.values()))
        action=plan["decision"]
        if action=="SEARCH":
            attempted=True
            result=directed._resume(plan["query"],state,limit,issue=False)
            if result["mode"]!=task.first_mode or _profile(directed)!=task.profile:
                return _failure(True,reason="retrieval_mode_or_configuration_changed")
            if result["new_windows"]:
                task.frontier+=1
                task.empties.clear()
            else:
                entry=dict(atom_id=plan["atom_id"],query=plan["query"],frontier=task.frontier,new_windows=0)
                task.empties[plan["atom_id"],plan["query"]]=entry
            # Record the actual result before releasing a new cursor to another caller.
            result.update(search_executed=True)
        else:
            # During proof lookup, originals or authorization can change. Recheck before returning STOP.
            _recheck_idle(directed,state)
            result=dict(library=directed.owner.library,generation=state.generation,search_executed=False,
                        new_windows=0,results=[],supplement_status="not_searched")
    except (ValueError, PermissionError, OSError, sqlite3.Error):
        # Never turn missing/currentness/visibility failures into evidence or reissue their cursor.
        return _failure(attempted)
    result.update(decision=action,search_completed=attempted,decision_receipt=plan,goal_id=goal["id"],frontier=task.frontier,
                  continuation=directed._issue(state),reopen_required=False)
    return result
