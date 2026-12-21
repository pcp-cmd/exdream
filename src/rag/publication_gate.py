
from hashlib import sha256
import re
import time
from datetime import datetime, timezone
from zoneinfo import ZoneInfo
from .publication_view import day_arg
from .policy_time import bound_comparison, comparison_context, is_policy_continuation, select_publication_day
from .scope import compile_scope, matches
from .request_fields import chinese_answer

HASH=re.compile(r"[a-f0-9]{64}")
KEYS=("publication_as_of","publication_revision","publication_coverage","publication_role","ambiguous_policy_families")
META=("edition","round","language","kind","product_version","lifecycle")

def witness(row, text_key="text"):
    return {"path":row["path"], "version":row["version"], "start":row["start"], "end":row["end"],
            "text_sha256":sha256(row[text_key].encode()).hexdigest()}

def stop(request, reason, detail=None):
    zh=chinese_answer(request["question"])
    message=(
        ("请明确政策查询日期（YYYY-MM-DD）。", "Specify a policy date (YYYY-MM-DD).") if reason=="clarify" else
        ("无法核实这次查询的政策发布状态，因此没有给出适用规则。", "I could not verify the policy publication state for this request.")
    )[not zh]
    message=detail or message
    return dict(status="needs_clarification" if reason=="clarify" else "insufficient", answer=message, citations=[],trace=[],
                generation=dict(status="publication_"+reason,calls=[],claims=[],context=[]),
                requested_mode=request.get("mode","auto"),missing=[message],answer_policy="publication-gate")

class Unverified(Exception):
    pass

def query_view(config, request, confirmed_day=None):
    from .publication_view import view
    q = request["question"]
    region = config["publication_registry"].get("timezone", "UTC")
    today = datetime.now(timezone.utc if region=="UTC" else ZoneInfo(region)).date().isoformat()
    day, clarification = select_publication_day(q, request.get("publication_as_of"),
        confirmed_day=confirmed_day, comparison_days=bound_comparison(q), today=today)
    return (None, clarification) if clarification else (view(config,config["library"],day), None)


def verify_redelivery(path, config, request, reply):
    """Recheck the original evidence at delivery time without regenerating a stored answer."""
    from .transport import Client, ToolError
    try:
        old = reply["publication"]
        pin, clarification = query_view(config, request, old["publication_as_of"])
        if clarification:
            return stop(request,"clarify",clarification)
        if pin.overlaps or dict(library=pin.library, **pin.receipt()) != old:
            raise Unverified
        citations = reply["citations"]
        if not citations or any(c.get("publication")!=old for c in citations):
            raise Unverified
        with Client(path,"knowledge",time.monotonic()+config["timeout"]) as client:
            live = client.call("publication_status",dict(publication_as_of=pin.as_of,
                publication_revision=pin.revision, scope=compile_scope(request.get("scope")),
                evidence=[witness(c) for c in citations]))
        if live != old:
            raise Unverified
        return reply
    except (Unverified,ValueError,OSError,KeyError,TypeError,ToolError,TimeoutError):
        return stop(request,"unverified")


def pinned_policy(base, config, request, deadline):
    direct=bool(request.get("source"))
    q=request["question"]
    try:
        expected, clarification = query_view(config,request,config.get("_confirmed_followup_day"))
        if clarification:
            return stop(request,"clarify",clarification)
    except (TypeError,ValueError,KeyError,OSError):
        return stop(request,"unverified")
    original_budget=config.get("tool_limit",6)
    if original_budget<2 or expected.overlaps:
        return stop(request,"unverified")
    scope=compile_scope(request.get("scope"))
    read_cost=2 if config.get("local_planner") and not direct else 1
    card = None
    if config.get("maintainer_faq") and original_budget >= 3 and not is_policy_continuation(q) and not bound_comparison(q):
        from .maintainer_faq import select, read_answer
        card = select(config, request, expected)
    if request.get("_revalidate_maintainer_faq") and not card:
        return stop(request,"unverified")
    if card:
        read_cost = 1
    flow=read_answer(card,request) if card else base(dict(config,tool_limit=original_budget-1,_review_publication_day=expected.as_of),
              request,deadline,read_cost=read_cost,publication_scope=expected)
    pin = expected.receipt()
    context = {k: pin[k] for k in ("publication_as_of", "publication_revision")}
    received = False
    hits, opens = {}, {}
    def check(reply):
        nonlocal received
        if (reply.get("_tool_error") or reply.get("library") != expected.library or reply.get("stale_skipped")
                or type(reply.get("ambiguous_policy_families")) is not int
                or any(reply.get(key) != value for key, value in pin.items())):
            raise Unverified
        received = True

    def identity(row):
        path,version=row.get("path"),row.get("version")
        if (not isinstance(path,str) or not isinstance(version,str) or not HASH.fullmatch(version)
                or row.get("library")!=expected.library or not matches(scope,row,publication=expected)):
            raise Unverified
        return path,version

    def extent(row):
        lo,hi=row.get("start"),row.get("end")
        if type(lo) is not int or type(hi) is not int or not 1<=lo<=hi:
            raise Unverified
        return lo,hi

    def seal(witnesses):
        check((yield dict(tool="publication_status",arguments=dict(**context,scope=scope,evidence=witnesses))))

    value=None
    dispatched=0
    try:
        while True:
            try:
                step=flow.send(value)
            except StopIteration as done:
                result=done.value
                break
            tool=step["tool"]
            cost=read_cost if tool=="read_source" else 1
            if time.monotonic()>=deadline or dispatched+cost>original_budget-1 or tool not in ("search","read_source"):
                raise Unverified
            args=dict(step["arguments"],**context)
            prior=None
            if tool=="read_source":
                wanted=(args.get("path"),args.get("expected_version"))
                prior=hits.get(wanted)
                if prior is None:
                    approved=[v for p,v in expected.eligible if p==wanted[0]]
                    if hits or not (direct or not received) or len(approved)!=1 or wanted[1] not in (None,approved[0]):
                        raise Unverified
                    args["expected_version"]=approved[0]
                    wanted=(wanted[0],approved[0])
            dispatched+=1
            value=yield dict(tool=tool,arguments=args)
            check(value)
            if tool=="search":
                for row in value["results"]:
                    key=identity(row)
                    digest=tuple(row.get(k) for k in META)
                    extent(row)
                    if key in hits and hits[key]!=digest:
                        raise Unverified
                    hits[key]=digest
            else:
                key=identity(value)
                if key!=wanted or prior is not None and tuple(value.get(k) for k in META)!=prior:
                    raise Unverified
                raw=value.get("text")
                if not isinstance(raw,str) or sha256(raw.encode()).hexdigest()!=value.get("publication_excerpt_sha256"):
                    raise Unverified
                lo,hi=extent(value)
                if args.get("context")=="section" and (
                    not lo<=args["start"]<=args["end"]<=hi
                    or value.get("section_evidence",{}).get("status")!="original"
                ):
                    raise Unverified
                opens.setdefault(key,[]).append((lo,hi,value["text"].split("\n")))
                if read_cost == 2:
                    if dispatched>=original_budget-1 or time.monotonic()>=deadline:
                        raise Unverified
                    dispatched+=1
                    yield from seal([witness(value)])
        if not received or (hits and not opens) or time.monotonic()>=deadline:
            raise Unverified
        witnesses={}
        for cite in result["citations"]:
            key=identity(cite)
            lo,hi=extent(cite)
            if not any(a<=lo<=hi<=b and "\n".join(lines[lo-a:hi-a+1])==cite.get("text") for a,b,lines in opens.get(key,())):
                raise Unverified
            witnesses[(*key,lo,hi)]=witness(cite)
        if result["status"] in ("evidence","partial") and not witnesses:
            raise Unverified
        if dispatched>=original_budget:
            raise Unverified
        yield from seal(list(witnesses.values()))
        result["publication"]=dict(library=expected.library,**pin)
        stamp=pin["publication_as_of"]
        label=f"政策查询日期：{stamp}。" if chinese_answer(q) else f"Policy as of {stamp}."
        result["answer"]=label+"\n\n"+result["answer"]
        result["trace"].append(dict(tool="publication_status",publication=result["publication"]))
        for cite in result["citations"]:
            cite["publication"]=dict(result["publication"])
        return result
    except (Unverified,ValueError,TypeError,KeyError,OSError):
        return stop(request,"unverified")
    finally:
        flow.close()
