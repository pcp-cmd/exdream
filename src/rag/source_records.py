"""Shared outcome for deterministic replies backed by original records."""
from hashlib import sha256


def original_versions(text, *, crlf=False, bom=False):
    """Reconstruct the file digests allowed by this reader's line and encoding contract."""
    endings = ("\n", "\r\n") if crlf else ("\n",)
    prefixes = ("", "\ufeff") if bom else ("",)
    return {sha256((prefix + text.replace("\n", ending) + suffix).encode()).hexdigest()
            for ending in endings for suffix in ("", ending) for prefix in prefixes}


def original_footnotes(citations):
    for i, cite in enumerate(citations, 1):
        yield f"[{i}] {cite['label']} · {cite['path']} L{cite['start']}–L{cite['end']} {cite['version'][:12]}"


def source_records(lines, citations, trace, mode, policy, missing, *, complete=False, **details):
    return {"status":("evidence" if complete else "partial") if citations else "insufficient",
            "answer":"\n\n".join(lines),"citations":citations,"trace":trace,"missing":missing,
            "requested_mode":mode,"answer_policy":policy,
            "generation":dict(details,status="source_records",calls=[],context=[],claims=[],
                              citation_assurance="extract_only" if citations else "none")}


def read_arguments(locator, start=None, end=None, **options):
    """Bind a read to an existing locator's path and exact source revision."""
    return dict(path=locator["path"], start=locator["start"] if start is None else start,
                end=locator["end"] if end is None else end, expected_version=locator["version"], **options)


def matching_read(receipts, source, start, end):
    """A single successful, untruncated read of this version, range and library."""
    if len(receipts) != 1:
        return None
    step = receipts[0]
    return step if (not step.get("error") and step.get("truncated") is False
                    and same_original(step,source) and step.get("library")==source["library"]
                    and _bounds(step)==(start,end) and step["arguments"].get("expected_version")==source["version"]) else None


def section_covers(source, start, end):
    window = source.get("section_evidence") or {}
    return (window.get("status") == "original" and not window.get("required_ranges")
            and window.get("opened") == window.get("section") == {"start": start, "end": end})


def complete_field_source(source):
    """Single unqualified field assignments require the complete, current, verified original."""
    end = source.get("end")
    return (source.get("start") == 1 and end == source.get("total_lines") and section_covers(source, 1, end)
            and source.get("lifecycle") in (None, "current", "unspecified")
            and not any(source.get(key) for key in ("truncated", "metadata_conflicts", "passage_review", "links", "table_context")))


LOCATOR = ("path","version","start","end")


def anchor_key(row):
    return tuple(row.get(k) for k in LOCATOR)


def same_original(a,b):
    return (all(isinstance(a.get(k),str) and a[k] for k in ("path","version"))
            and a.get("path")==b.get("path") and a.get("version")==b.get("version")
            and ("library" not in a or "library" not in b or a["library"]==b["library"]))


def _bounds(row):
    lo,hi = row.get("start"),row.get("end")
    return (lo,hi) if type(lo) is int and type(hi) is int and 1<=lo<=hi else (0,-1)


def contains(outer,inner):
    a,b = _bounds(outer); c,d = _bounds(inner)
    return same_original(outer,inner) and a<=c<=d<=b


def overlaps(a,b):
    lo,hi = _bounds(a); start,end = _bounds(b)
    return same_original(a,b) and max(lo,start)<=min(hi,end)


def pinned_reads(trace):
    return [s for s in trace if s.get("tool")=="read_source" and not s.get("error")
            and s.get("version") and s.get("arguments",{}).get("expected_version")==s["version"]]


def original_text(source,lo,hi):
    start,end = _bounds(source)
    if not (type(lo) is int and type(hi) is int and start<=lo<=hi<=end):
        return None
    text = source.get("text")
    lines = text.splitlines() if isinstance(text,str) else []
    return "\n".join(lines[lo-start:hi-start+1]) if hi-start<len(lines) else None


def source_at(sources,ordinal):
    if type(ordinal) is not int or not 1<=ordinal<=len(sources):
        raise ValueError("evidence source ordinal outside its cited originals")
    return sources[ordinal-1]


def span_source(sources,span):
    source = source_at(sources,span.get("source"))
    if any(k in span and span[k]!=source.get(k) for k in ("path","version","library")):
        raise ValueError("evidence locator differs from its cited original")
    return source


def evidence_context(source,span):
    return {"id":span["id"],"path":source["path"],"version":source["version"],"start":span["start"],
            "end":span["end"],"text_sha256":sha256(span["text"].encode()).hexdigest()}
