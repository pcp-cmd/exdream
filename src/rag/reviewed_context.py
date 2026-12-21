"""Visible original context for a missing answer or a material scope restriction."""
from .source_records import anchor_key, contains, original_text, pinned_reads
import re


CAUSE = re.compile(r"因果|原因|归因|所致|导致|造成|引起|贡献|\b(?:attribut\w*|caus\w*|why|effect|due to)\b", re.I)
COMPLIANCE = re.compile(r"合规|符合|合格|达标|通过|\b(?:compli\w*|conform\w*|certif\w*|met|meet|satisf\w*)\b", re.I)
SCOPE = re.compile(r"不在.{0,14}范围|未(?:检验|检测|覆盖|纳入|参加)|不适用|仅(?:限|对|在)|"
                   r"\b(?:outside|out of scope|excluded|not (?:tested|examined|covered|assessed)|limited to)\b", re.I)


def reviewed_originals(sources, generation, trace, *, verified):
    receipt = generation.get("verification_request_id")
    reviewed = {eid for call in generation.get("calls", []) if receipt and call.get("request_id") == receipt
                for eid in call.get("evidence_ids", [])}
    if not verified and not receipt and generation.get("citation_review_error"):
        reviewed = set(generation.get("review_input_evidence_ids", []))
    if verified:
        reviewed &= set(generation.get("used_evidence_ids", []))
    windows = [w for w in generation.get("context", []) if w["id"] in reviewed]
    reads = [s for s in trace if s.get("tool") == "read_source"]
    denied = {s.get("arguments", {}).get("path") for s in reads if s.get("error")}
    opened = pinned_reads(reads)
    result = []
    for source in sources:
        if source["path"] in denied:
            continue
        for w in windows:
            if not contains(source,w) or not any(contains(read,w) for read in opened):
                continue
            text = original_text(source,w["start"],w["end"])
            if not text or len(text)>2200 or any(anchor_key(v)==anchor_key(w) for v in result):
                continue
            result.append({**source, "start": w["start"], "end": w["end"], "text": text, "evidence_id": w["id"]})
    return result[:3]


def scope_quotes(citations, originals, leads, zh, partial=False):
    found = []
    prior = " ".join(leads)
    for i, c in enumerate(citations, 1):
        for s in originals:
            if not contains(c,s):
                continue
            if partial and len(s["text"]) <= 800:
                found.append(("同一原件的上下文" if zh else "Context from the same record") + f" [{i}]\n" + s["text"])
                continue
            sentences = re.split(r"(?<=[。！？])|(?<=[.!?])\s+|\n", s["text"])
            limits = [v.strip() for v in sentences if SCOPE.search(v) and v.strip() not in prior]
            if limits:
                found.append(("适用范围原文" if zh else "Scope in the original") + f" [{i}]\n" + "\n".join(limits))
    return found


def evidence_gap(question, zh, review_error=None):
    if review_error:
        return ("引用核验未完成。下面是本次提交核对的原件，所问结论仍待核实。" if zh else
                "Citation verification did not complete. The records submitted for review appear below. The conclusion remains unverified.")
    gaps = []
    if CAUSE.search(question):
        gaps.append("本次未能从引文核实所问的因果作用或贡献量。需要能区分各项因素的比较或直接归因证据。" if zh else
                    "This review could not establish the requested causal effect or its size. That conclusion requires a comparison isolating the factor or a direct causal finding.")
    if COMPLIANCE.search(question):
        gaps.append("本次未能从引文确认所问对象已经符合要求。要确认这一点，需要针对该对象和规则的检查结果。" if zh else
                    "This review could not establish that the subject meets the requirement. That conclusion requires a finding covering the subject and rule.")
    return " ".join(gaps) or ("本次未能从引文核实所问结论。" if zh else "This review could not verify the requested conclusion from the cited records.")
