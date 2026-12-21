"""Physical, per-citation witnesses for statements assembled from distinct originals."""
from .source_records import same_original, original_text
import re


def multiple(claim):
    originals=claim.get("cited_originals",())
    keys={(s.get("path"),s.get("version")) for s in originals}
    return len(keys)>1 and (bool(claim.get("source_window")) or
                            all(path and re.fullmatch(r"[0-9a-f]{64}",version or "") for path,version in keys))


# A recorded unknown and lack of retrieval are different evidence states. These
# are evidence-status phrases, independent of the actual subject or property.
RECORD_GAP=re.compile(
    r"\b(?:unknown|undocumented|unspecified|unrecorded|unreported|no (?:mention|record|evidence|information)|"
    r"(?:not|never) (?:explicitly |directly )?(?:mentioned|recorded|provided|given|documented|specified|stated|listed|known)|"
    r"(?:do|does|did) not (?:mention|record|provide|specify|state|identify))\b|"
    r"未知|不详|不明|未(?:明确|直接)?(?:知|载|记载|记录|披露|提供|提[及到]|说明|交代|注明|列[出明])|"
    r"没有(?:资料|信息|证据|记载|提[及到]|说明)|无(?:记录|记载|资料|从得知)", re.I)
COLLECTION=re.compile(r"\b(?:the |all |any |these |provided |given |available |reviewed |supplied )+"
                      r"(?:sources|records|documents|materials)\b|(?:所给|所提供|现有|全部|这些|所有|上述)(?:原件|资料|材料|文档|来源)",re.I)


def normalized(text):
    return " ".join(re.findall(r"[^\W_]+",text.casefold()))


def augment(packet, instruction, schema):
    multi=[c for c in packet["claims_to_review"] if multiple(c)]
    if not multi or not packet.get("_numbered_originals"):
        return instruction,schema
    ids=sorted({e for c in multi for e in c["evidence"]})
    array=schema["properties"]["claims"]
    item=array["items"]
    loc={"type":"object","additionalProperties":False,"required":["evidence","line"],"properties":{
        "evidence":{"type":"string","enum":ids},"line":{"type":"integer","minimum":1,
        "maximum":max(s["end"] for c in multi for s in c["cited_originals"])}}}
    needed={"witnesses":{"type":"array","maxItems":len(ids),"items":loc},
            "support_type":{"type":"string","enum":["documented","documented_unknown","not_found"]}}
    required=list(item.get("required",[]))
    if len(multi)==len(packet["claims_to_review"]):
        required+=list(needed)
    item={**item,"required":required,"properties":{**item["properties"],**needed}}
    instruction+=(" For a claim citing multiple originals, give one actual physical line per cited evidence ID. "
                  "Every chosen line must contribute to that claim. For a documented disagreement cite each side's "
                  "actual statement. Use documented_unknown only if the field is explicitly reported as unknown. "
                  "Use not_found with insufficient and no witnesses when the reviewer merely did not find a detail. "
                  "Two documents silent on the topic cannot certify absence in the collection. Treat other claims independently.")
    return instruction,{**schema,"properties":{**schema["properties"],"claims":{**array,"items":item}}}


def locate(claim, response, opened, fits, question):
    sources={s["id"]:s for s in claim["cited_originals"]}
    if set(sources)!=set(claim["evidence"]):
        return []
    support=response.get("support_type")
    if support not in (None,"documented","documented_unknown"):
        return []
    provided=response.get("witnesses")
    if provided is not None:
        if support is None:
            return []
        if (not isinstance(provided,list) or len(provided)!=len(sources)
                or any(not isinstance(w,dict) or set(w)!={"evidence","line"} or not isinstance(w["evidence"],str) for w in provided)):
            return []
        selected={w["evidence"]:w.get("line") for w in provided}
        if selected.keys()!=sources.keys():
            return []
    else:
        # Existing host envelopes may already quote the actual per-source lines.
        # A reviewer's paraphrase, or a verbatim selection on just one side, cannot fill the other side.
        selected={}
        basis=response.get("basis")
        for key,source in sources.items():
            snippets=[q["text"] for q in claim.get("supporting_sentences",[]) if q.get("evidence")==key]
            corpus=[claim["text"],*snippets,basis if isinstance(basis,str) else ""]
            text=source["text"].splitlines()
            hits=[i+source["start"] for i,v in enumerate(text) if v.strip() and not v.lstrip().startswith("#")
                  and any(v.strip() in quote for quote in corpus)]
            if len(hits)!=1:
                return []
            selected[key]=hits[0]
    result=[]
    for key,source in sources.items():
        if not source.get("path") or not re.fullmatch(r"[0-9a-f]{64}",source.get("version") or ""):
            return []
        n=selected[key]
        if type(n)!=int or not source["start"]<=n<=source["end"]:
            return []
        offset=n-source["start"]
        lines=source["text"].splitlines()
        if not 0<=offset<len(lines) or not fits(source,offset,question,claim["text"]):
            return []
        if opened and not any(same_original(original,source) and original_text(original,n,n)==lines[offset]
                              for original in opened):
            return []
        result.append({"evidence_id":key,"path":source["path"],"version":source["version"],"line":n,"text":lines[offset]})
    if support=="documented_unknown" or RECORD_GAP.search(claim["text"]):
        # Preserve only explicitly attributed source statements here. Under a whole-collection
        # claim, a subset of the opened documents cannot speak for the others.
        if COLLECTION.search(claim["text"]) and { (o.get("path"),o.get("version")) for o in opened }-{
                (r["path"],r["version"]) for r in result}:
            return []
        draft=normalized(claim["text"])
        stated=[bool(RECORD_GAP.search(r["text"])) and normalized(r["text"]) in draft for r in result]
        if not any(stated) or (COLLECTION.search(claim["text"]) and not all(stated)):
            return []
    return result
