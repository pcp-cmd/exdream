"""Closed grammar for the applicability of instructions to a whole-item lot."""
import re


# A count must be attached to the requested lot, not inferred from other numbers in the question.
COUNT = r"(?:0|[1-9][0-9]{0,8})"
ENGLISH_COUNT = re.compile(rf"(?:for (?:a|the) lot of (?P<n>{COUNT}) items?)",re.I)
CHINESE_COUNT = re.compile(rf"(?:每批|一批|这批|本批|批量为)\s*(?P<n>{COUNT})\s*件")
BOUND = re.compile(rf"whole-item lots of (at most|at least|fewer than|more than) ({COUNT})",re.I)
ZH_BOUND = re.compile(rf"(?:整件批次|整件批量)(?:为)?\s*(至多|不超过|至少|少于|多于)\s*({COUNT})\s*件")


def request_count(question):
    parts=[part.strip().rstrip(".") for part in re.split(r"[?？!！;；,，。]",question) if part.strip()]
    counts=[]
    residual=[]
    mentions=0
    for part in parts:
        mentions+=len(re.findall(r"\blots?\b|每批|一批|这批|本批|批量",part,re.I))
        # Stand-alone scope clause, or a trailing complement of the requested operation.
        match=ENGLISH_COUNT.fullmatch(part) or CHINESE_COUNT.fullmatch(part)
        if not match:
            tail=ENGLISH_COUNT.search(part)
            if tail and tail.end()==len(part) and re.search(
                    r"\b(?:afterwards?|after export|check|verify|inspect|export \w+)\s+$",part[:tail.start()],re.I):
                match=tail
        if match:
            counts.append(int(match["n"]))
            part=part[:match.start("n")]+part[match.end("n"):]
        residual.append(part)
    # A second free quantity may be an alternative (including in a separate clause).
    # Decimal product versions and alphanumeric product codes are not whole-item counts.
    another_number=re.search(r"(?<![\w.])[0-9]+(?![\w.])"," ".join(residual))
    return counts[0] if len(counts)==mentions==1 and not another_number else None


def lot_bounds(manual):
    """Return (recognized a lot condition, complete interval) for opened source text."""
    lower,upper=0,None
    recognized=False
    complete=not manual.missing
    for point in manual.conditions:
        raw=point["text"].strip()
        text=re.sub(r"^#{1,6}\s+","",raw).strip()
        match=BOUND.fullmatch(text) or ZH_BOUND.fullmatch(text)
        if match:
            recognized=True
            operator,n=match[1].lower(),int(match[2])
            if operator in ("at least","至少","more than","多于"):
                lower=max(lower,n+int(operator in ("more than","多于")))
            else:
                last=n-int(operator in ("fewer than","少于"))
                upper=last if upper is None else min(last,upper)
        elif not (raw.startswith("#") and re.fullmatch(
                rf"(?:{re.escape(manual.action['format'])}\s+(?:release\s+)?export|export steps|导出步骤)",text,re.I)):
            complete=False
            recognized |= bool(re.match(r"whole-item lots\b|整件批次|整件批量",text,re.I))
    return recognized,(lower,upper) if recognized and complete and (upper is None or lower<=upper) else None


def compared_instructions(peers,question):
    """Return applicable options or an attributed uncertainty. Never rank instructions."""
    def signature(manual):
        return (manual.action["first"].casefold(),manual.action["next"].casefold(),manual.column)
    rules=[lot_bounds(m) for m in peers]
    different_routes=len({signature(m)[:2] for m in peers})>1
    if not any(known for known,_ in rules) and not different_routes:
        if len(peers)==1 and any(reason=="unread" for _,_,reason in peers[0].missing):
            return "applicability_unresolved",peers
        return None
    if any(interval is None for _,interval in rules):
        return "applicability_unresolved",peers
    count=request_count(question)
    if count is None:
        return "quantity_required",peers
    matches=[]
    for manual,(_,interval) in zip(peers,rules):
        lower,upper=interval
        if lower<=count and (upper is None or count<=upper):
            matches.append(manual)
    if not matches:
        return "no_applicable_lot",peers
    fields={}
    for m in matches:
        position,(kind,value)=m.column
        if kind!="literal":
            return "applicability_unresolved",matches
        fields.setdefault(position,set()).add(value)
    if any(len(names)>1 for names in fields.values()):
        return "overlapping_instructions",matches
    if len({signature(m) for m in matches})>1:
        return "different_instructions",matches
    return "applicable_instruction",matches
