"""Locate complete indexed sections inside a verified, explicitly named original."""
from .source_records import contains
import math
import re
from collections import Counter
from pathlib import PurePosixPath

from .sources import editions, requested_kinds, rounds, terms


REVISION_COMPARE = re.compile(
    r"新旧|前后(?:两|各)?版|(?:跨|不同|两个|各个|多个|历次)(?:轮次?|版本|稿件)|"
    r"(?:与|和|跟|比).{0,8}(?:上[一轮版]|前[一轮版]|旧[稿版]|原稿)|"
    r"(?:上[一轮版]|前[一轮版]|旧[稿版]|原稿).{0,8}(?:相比|对照|对比|比较|与|和)|"
    r"(?:对比|比较|对照).{0,6}(?:版本|稿件)|"
    r"\b(?:across|between|compare|comparing)\s+(?:the\s+)?(?:versions|rounds|revisions)\b|"
    r"\b(?:previous|earlier|original|old)\s+(?:version|round|draft|revision)\b", re.I)
CODE = re.compile(r"(?<![A-Za-z0-9])(?:[A-Za-z]{1,10}\d{1,6}[A-Za-z]?|\d{2,5}[A-Z]{1,3})(?![A-Za-z0-9])")
UNIT = re.compile(r"\d+(?:MB|GB|TB|KB|HZ|MM|CM|KM|MS|KG|AM|PM)$", re.I)
QUALIFIERS = re.compile(r"前提|必要|充分|假设|仅当|失败|反例|若|unless|assum|necessar|sufficien|counterexample", re.I)
REVISIONS = re.compile(r"更正|修订|撤回|修正|旧版|改为|correction|retract|revis|supersed", re.I)
SYMBOL = re.compile(r"\\[A-Za-z]+|[A-Za-z]+_[{\w]+|[A-Za-z]+\^\{?[-\w]+|\$([^$\n]{1,80})\$|`([^`\n]{1,80})`")


def _symbols(text):
    return {re.sub(r"\s+", "", m.group(1) or m.group(2) or m.group()).casefold()
            for m in SYMBOL.finditer(text)}


def attach_locations(question, citations, trace):
    """Bind first-search ranks to complete, re-read passages only on the single-original route."""
    # A model-directed follow-up or query rewrite can introduce fresh evidence.
    # Leave the complete verified window available to that pass.
    searches = [step for step in trace if step.get("tool") == "search"]
    if len(searches) != 1:
        return
    results = searches[0].get("results", [])
    head = results[:5]
    if len(head) < 3 or len({(h.get("start"),h.get("end")) for h in head}) < 3:
        return
    path, version = head[0].get("path"), head[0].get("version")
    if not path or not isinstance(version,str) or not re.fullmatch(r"[a-fA-F0-9]{64}",version):
        return
    if any((h.get("path"),h.get("version")) != (path,version) for h in head):
        return
    if any(c["path"] == path and c["version"] != version for c in citations):
        return
    targets = rounds(question)
    if (len(targets) > 1 or len(set(editions(question))) > 1
            or len(requested_kinds(question)) > 1 or REVISION_COMPARE.search(question)):
        return
    if targets:
        if any(h.get("round") != targets[0] for h in head):
            return
    else:
        identifiers = {c.casefold() for c in CODE.findall(question) if not editions(c) and not UNIT.fullmatch(c)}
        names = {c.casefold() for c in CODE.findall(PurePosixPath(path).stem)}
        if len(identifiers) != 1 or not identifiers <= names:
            return
    for cite in citations:
        if cite.get("section_evidence"):
            continue
        if (cite["path"],cite["version"]) == (path,version):
            cite["first_search_hits"] = [
                {"rank":rank,"start":h["start"],"end":h["end"]}
                for rank,h in enumerate(results,1)
                if contains(cite,h)]


def _same_region(a,b):
    overlap = max(0,min(a["end"],b["end"])-max(a["start"],b["start"])+1)
    return overlap >= .65*min(a["end"]-a["start"]+1,b["end"]-b["start"]+1)


def focus_window(question,citations,budget):
    options = []
    seen = set()
    for number,source in enumerate(citations,1):
        lines = source["text"].splitlines()
        for hit in source.get("first_search_hits",[]):
            lo,hi = hit["start"],hit["end"]
            if (lo,hi) in seen or hi-source["start"] >= len(lines):
                continue
            snippet = "\n".join(lines[lo-source["start"]:hi-source["start"]+1])
            body = " ".join(s for s in snippet.splitlines() if s.strip() and not s.lstrip().startswith("#"))
            if len(body.strip()) < 10:
                continue
            seen.add((lo,hi))
            options.append({**hit,"id":f"S{number}L{lo}","source":number,"text":snippet,
                            "heading":source.get("heading","") or "","path":source["path"]})
    options.sort(key=lambda item:item["rank"])
    budget = min(budget,6200)
    if len(options) < 3 or options[0]["rank"] != 1 or len(options[0]["text"]) > budget:
        return []
    words = set(terms(question))
    symbols = _symbols(question)
    features = {o["id"]:set(terms(o["text"])) for o in options}
    frequency = Counter(t for ts in features.values() for t in ts & words)
    weights = {t:math.log1p(len(options)/(1+frequency[t])) for t in words}
    total = sum(weights.values()) or 1
    covered = set()
    def share(values):
        return sum(weights[t] for t in values & words)/total
    def score(item):
        features_here = features[item["id"]]
        header = set(terms(item["heading"]+" "+PurePosixPath(item["path"]).stem))
        role = .3 * (bool(QUALIFIERS.search(question)) and bool(QUALIFIERS.search(item["text"])))
        role += .3 * (bool(REVISIONS.search(question)) and bool(REVISIONS.search(item["text"])))
        return (2*share(features_here)+share(header)+len(symbols & _symbols(item["text"]))/max(1,len(symbols))
                +role+share(features_here-covered)+1/math.sqrt(item["rank"]))
    picked = []
    while options and len(picked) < 3:
        chosen = options[0] if not picked else max(options,key=score)
        picked.append(chosen)
        covered.update(features[chosen["id"]])
        budget -= len(chosen["text"])
        options = [o for o in options if not _same_region(o,chosen) and len(o["text"]) <= budget]
    return picked if len(picked) >= 3 else []


def expansion_reason(question,trace,used,missing,full):
    if trace["status"] in {"invalid","abstained","no_evidence","context_overflow"}:
        return "no_valid_answer"
    if trace["status"] != "generated":
        return ""
    if missing or trace.get("next_query"):
        return "missing_evidence"
    selected = "\n".join(s["text"] for s in used)
    all_text = "\n".join(s["text"] for s in full)
    if (_symbols(question) & _symbols(all_text)) - _symbols(selected):
        return "missing_symbol"
    facets = [set(terms(x)) for x in re.split(r"[，,;；？?]|以及|同时|分别|\band\b",question,flags=re.I)]
    facets = [f for f in facets if len(f) >= 3]
    if len(facets) > 1:
        used_terms = set(terms(selected))
        full_terms = [set(terms(s["text"])) for s in full]
        for facet in facets:
            if len(facet & used_terms)/len(facet) < .15 and any(len(facet & f)/len(facet) >= .6 for f in full_terms):
                return "missing_subquestion"
    return ""
