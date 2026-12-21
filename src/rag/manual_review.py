"""Compare explicit post-export checks in fully read, equally applicable current manuals."""
from .source_records import source_at
from collections import defaultdict
from dataclasses import dataclass
from .passage_plan import round_robin
import re
import unicodedata

from .lot_scope import compared_instructions
from .citation_review import assurance, claim_line, eligible_claims


def normalized(text):
    return " ".join(unicodedata.normalize("NFKC",text).split()).casefold()


ASK_CHECK=re.compile(r"\b(?:check|verify|confirm|validate|inspect)\b|核对|检查|确认|验证",re.I)
ASK_EXPORT=re.compile(r"\bexport(?:ing)?\b|导出",re.I)
FORMAT=r"[A-Za-z][A-Za-z0-9_-]{0,19}"
STEP_EN=re.compile(rf"To export (?P<format>{FORMAT}),\s*(?:use|select|open) (?P<first>[\w -]{{1,50}}?)"
                   r",?\s+then (?:select |click |choose )?(?P<next>[\w -]{1,50})",re.I)
STEP_ZH=re.compile(rf"导出\s*(?P<format>{FORMAT})\s*时[，,]\s*先(?:选择|打开|点击)\s*(?P<first>[\w -]{{1,50}}?)"
                   r"[，,]\s*再(?:选择|点击)\s*(?P<next>[\w -]{1,50})")
CHECK_EN=r"(?:after (?:the )?export,\s*)?(?:check|verify|confirm|ensure|make sure)(?: that)?\s+"
POSITION=r"(?:first|1st|second|2nd|third|3rd|last|final) column|column (?:one|two|three|[123])"
FIELD=r'(?:"[^"\r\n]{1,48}"|[\x60][^\x60\r\n]{1,48}[\x60]|[\w-]{1,48}(?: [A-Z][\w-]{0,24}){0,3})'
COLUMN_EN=re.compile(rf"(?i:{CHECK_EN}(?:the )?(?P<pos>{POSITION}) (?:is (?:named|called|labelled|labeled)|is(?: the)?"
                     rf"|must be named|must be(?: the)?|reads))\s+(?P<field>{FIELD})")
HEADER_EN=re.compile(rf"(?i:{CHECK_EN})(?P<field>{FIELD})(?i: is (?:the )?(?P<pos>{POSITION}) (?:header|name))")
CHECK_ZH=r"(?:导出后)?(?:检查|确认|核对|确保)\s*"
COLUMN_ZH=re.compile(rf"{CHECK_ZH}(?P<pos>最后一列|末列|第[一二三123]列)(?:的列名|的表头)?(?:应为|名为|为|是)\s*(?P<field>{FIELD})")
# A syntactically targeted check can still fail to specify its literal column name.
OPAQUE_EN=re.compile(rf"{CHECK_EN}(?:the )?(?P<pos>{POSITION}) (?:is|must be) .+",re.I)
OPAQUE_ZH=re.compile(rf"{CHECK_ZH}(?P<pos>最后一列|末列|第[一二三123]列).+")
QUALIFIER=re.compile(r"\b(?:if|unless|when|only|except|for)\b|如果|仅当|仅限|除非|模式下",re.I)
ADDITIONAL=re.compile(r"^(?:also\s+|另(?:请)?|还(?:要|需))",re.I)
ROW_COUNT=re.compile(r"(?:verify|check|confirm) (?:the )?row count|(?:检查|核对|确认)行数",re.I)
POSITIONS={"first column":"1","1st column":"1","column one":"1","第一列":"1","second column":"2",
           "2nd column":"2","column two":"2","第二列":"2","third column":"3","3rd column":"3",
           "column three":"3","第三列":"3","final column":"last","last column":"last","末列":"last","最后一列":"last"}


@dataclass
class Manual:
    group: tuple
    column: tuple
    action: dict
    shared: dict
    check: dict
    original: dict
    conditions: list
    missing: list


def line_anchor(source,n,line):
    return dict(path=source["path"],version=source["version"],start=n,end=n,start_column=1,
                end_column=len(line),text=line)


APPLIES = re.compile(r"(?:for .+? only|only (?:for|when|in) .+|(?:applies|applicable) (?:only )?to .+|仅(?:适用|限).+)",re.I)


PREFIX = re.compile(r"(?P<scope>(?:(?:only )?(?:for|when|if|during|unless)\b|(?:仅)?在|如果|仅当)[^,，]{1,100})[,，]\s*(?P<check>.+)",re.I)
SUFFIX = re.compile(r"(?P<check>.+?)\s+(?P<scope>(?:only )?(?:for|when|if|during|unless)\b.{1,96})",re.I)


def visible(opened,lo,hi,missing):
    cursor=lo
    for n in sorted(n for n in opened if lo<=n<=hi):
        if n>cursor:
            missing.append((cursor,n-1,"unread"))
        yield n,opened[n]
        cursor=n+1
    if cursor<=hi:
        missing.append((cursor,hi,"unread"))


def parse_manual(source,section,opened,question,zh):
    title=normalized(section["title"])
    conditions=[]
    missing=[(lo,hi,"unclassified_subsection") for lo,hi in section.get("unresolved_scope",())]
    scope_size=0
    for lo,hi in section["scope_ranges"]:
        for n,line in visible(opened,lo,hi,missing):
            if not line.strip():
                continue
            scope_size+=len(line)
            if len(conditions)<12 and scope_size<=2000:
                conditions.append(line_anchor(source,n,line))
            else:
                missing.append((n,n,"scope_display_limit"))
    statements=[]
    for n,line in visible(opened,section["heading_line"]+1,section["end"],missing):
        for m in re.finditer(r"[^.!?。！？]+[.!?。！？]?",line):
            quote=m[0].strip()
            if not quote:
                continue
            point=dict(path=source["path"],version=source["version"],start=n,end=n,
                       start_column=m.start()+len(m[0])-len(m[0].lstrip())+1,
                       end_column=m.start()+len(m[0].rstrip()),text=quote)
            if APPLIES.fullmatch(quote.rstrip(".。")):
                conditions.append(point)
            else:
                statements.append(point)
    operations=[]
    for point in statements:
        action=point["text"].rstrip(".。")
        step=STEP_EN.fullmatch(action) or STEP_ZH.fullmatch(action)
        if step:
            operations.append((point,step))
    if len(operations)!=1:
        return None
    shared,step=operations[0]
    fmt=normalized(step["format"])
    if not re.search(r"(?<![a-z0-9_])"+re.escape(fmt)+r"(?![a-z0-9_])",normalized(question)):
        return None
    # A generic format heading alone does not identify a product.
    identity=re.sub(r"\b(?:export|guide|manual|"+re.escape(fmt)+r")\b|导出|手册"," ",title)
    if not any(token in normalized(question) for token in re.findall(r"[\w-]{2,}",identity)):
        return None
    checks=defaultdict(list)
    opaque_checks=[]
    for anchor in statements:
        if anchor is shared:
            continue
        sentence=anchor["text"].rstrip(".。")
        extra=ADDITIONAL.match(sentence)
        if extra:
            sentence=sentence[extra.end():]
        conditional=PREFIX.fullmatch(sentence) or SUFFIX.fullmatch(sentence)
        if conditional and ASK_CHECK.search(conditional["check"]):
            scope_text=conditional["scope"]
            col=anchor["start_column"]+anchor["text"].index(scope_text)
            conditions.append(dict(anchor,text=scope_text,start_column=col,end_column=col+len(scope_text)-1))
            sentence=conditional["check"]
        match=COLUMN_EN.fullmatch(sentence) or HEADER_EN.fullmatch(sentence) or COLUMN_ZH.fullmatch(sentence)
        if match:
            field=("literal",normalized(match["field"].strip('"\x60')))
            if re.match(r"(?i)(?:not|no|never|either|any)\b",match["field"]):
                opaque_checks.append(anchor)
                missing.append((anchor["start"],anchor["end"],"uninterpreted"))
                continue
        elif extra and ROW_COUNT.fullmatch(sentence):
            continue
        else:
            match=OPAQUE_EN.fullmatch(sentence) or OPAQUE_ZH.fullmatch(sentence)
            if not match or QUALIFIER.search(sentence):
                # A visible instruction and an opaque qualification can still warrant abstention.
                missing.append((anchor["start"],anchor["end"],"uninterpreted"))
                if not extra and re.search(r"\bcolumn\b|列(?:名|为|是|的)?",sentence,re.I):
                    opaque_checks.append(anchor)
                elif QUALIFIER.search(sentence):
                    conditions.append(anchor)
                continue
            field=("unparsed",normalized(sentence))
        if extra:
            continue
        pos=normalized(match["pos"])
        number=re.search(r"[123]",pos)
        position=POSITIONS.get(pos,number[0] if number else pos)
        checks[(position,field)].append(anchor)
    if opaque_checks:
        value,quotes=("unknown",("unparsed","")),opaque_checks
    elif not checks and any(reason=="unread" for _,_,reason in missing):
        value,quotes=("unknown",("unparsed","")),[shared]
    elif len(checks)==1:
        value,quotes=next(iter(checks.items()))
    else:
        return None
    quote=next((a for a in quotes if bool(re.search(r"[\u3400-\u9fff]",a["text"]))==zh),quotes[0])
    group=(source["library"],source["product_version"],section["metadata_sha256"],title,fmt)
    return Manual(group,value,step.groupdict(),shared,quote,source,conditions,sorted(set(missing)))


def covers(anchor,point):
    return (anchor.get("path")==point["path"] and anchor.get("version")==point["version"]
            and anchor["start"]<=point["start"]<=anchor["end"])


def findings(originals,question,zh):
    reads=defaultdict(list)
    for source in originals:
        reads[(source["path"],source["version"])].append(source)
    groups=defaultdict(list)
    for windows in reads.values():
        opened={}
        sections={}
        for source in windows:
            opened.update(enumerate(source["text"].splitlines(),source["start"]))
            if "instruction_sections" in source:
                context=source["instruction_sections"]
                items=context["sections"]
            else:
                context=source["comparison_context"]
                items=[dict(title=context["title"],heading_line=context["title_line"],end=source["end"],scope_ranges=[])]
            for item in items:
                sections[item["heading_line"]]=dict(item,metadata_sha256=context["metadata_sha256"])
        for section in sections.values():
            manual=parse_manual(windows[0],section,opened,question,zh)
            if manual:
                groups[manual.group].append(manual)
    results=[]
    for records in groups.values():
        # Only a hash-and-line-verified correction by an uncontested peer establishes precedence.
        changes=[edge for m in records for window in reads[(m.original["path"],m.original["version"])]
                 for edge in window.get("passage_review",{}).get("records",())
                 if edge["kind"] in ("corrects","withdraws")]
        uncontested=[m for m in records if not any(covers(edge["target"],m.check) for edge in changes)]
        active=[m for m in records if not any(covers(edge["target"],m.check) and
                any(covers(edge["source"],other.check) for other in uncontested) for edge in changes)]
        if not active:
            continue
        decision=compared_instructions(active,question)
        if decision:
            kind,applicable=decision
            points=[dict(m.check,scope_evidence=m.conditions,operation_evidence=m.shared,
                         unverified_ranges=[dict(start=a,end=b,reason=why) for a,b,why in m.missing])
                    for m in applicable]
            results.append(dict(kind=kind,status="attributed" if kind=="applicable_instruction" else "needs_review",
                                conditional=True,alternatives=points,shared=[],
                                compared_sources=[dict(path=m.original["path"],version=m.original["version"]) for m in active]))
            continue
        if not (ASK_EXPORT.search(question) and ASK_CHECK.search(question)):
            continue
        if len({m.original["path"] for m in active})<2:
            continue
        profiles=defaultdict(list)
        for manual in active:
            profile=tuple(normalized(row["text"]) for row in manual.conditions)
            profiles[profile].append(manual)
        def report(kind,peers):
            alternatives=[dict(m.check,scope_evidence=m.conditions,unverified_ranges=[dict(start=lo,end=hi,reason=why) for lo,hi,why in m.missing]) for m in peers]
            results.append(dict(kind=kind,status="attributed" if kind in ("different_applicability","qualified_agreement") else "needs_review",operation=peers[0].action,
                                shared=[m.shared for m in peers],alternatives=alternatives))
        if any(m.missing for m in active):
            report("incomplete_section",active)
            continue
        aligned=set()
        for profile,peers in profiles.items():
            if len({m.original["path"] for m in peers})<2:
                continue
            if len({m.column for m in peers})<2:
                if profile:
                    report("qualified_agreement",peers)
                aligned.add(profile)
                continue
            fields=defaultdict(set)
            for manual in peers:
                position,field=manual.column
                fields[position].add(field)
            if any(len({v for tag,v in values if tag=="literal"})>1 for values in fields.values()):
                kind="incompatible_values"
            elif any(tag=="unparsed" for values in fields.values() for tag,_ in values):
                kind="unresolved_comparison"
            else:
                kind="different_primary_checks"
            report(kind,peers)
            aligned.add(profile)
        unmatched=[m for profile,peers in profiles.items() if profile not in aligned for m in peers]
        if unmatched and len(profiles)>1:
            report("different_applicability",unmatched if len({m.original["path"] for m in unmatched})>1 else active)
    return results


def missing_section_reads(originals,question,zh,trace):
    """Round-robin exact missing ranges from originals already selected for comparison."""
    attempted={(a.get("path"),a.get("expected_version"),a.get("start"),a.get("end"))
               for step in trace if step["tool"]=="read_source" for a in [step["arguments"]]}
    pending=defaultdict(set)
    for report in findings(originals,question,zh):
        for point in report["alternatives"]:
            for span in point["unverified_ranges"]:
                if span["reason"]=="unread":
                    pending[(point["path"],point["version"])].add((span["start"],span["end"]))
    def chunks(path,version,spans):
        for lo,hi in sorted(spans):
            for start in range(lo,hi+1,5000):
                end=min(start+4999,hi)
                if (path,version,start,end) not in attempted:
                    yield dict(path=path,expected_version=version,start=start,end=end)
    yield from round_robin(chunks(path, version, spans) for (path, version), spans in pending.items())


def conditional_paragraph(report,zh,reference):
    labels={
        "applicable_instruction":("本批件数符合以下已核实的操作条件。","The stated lot size meets the following instruction's scope."),
        "overlapping_instructions":("本批件数同时满足以下条件，但现行手册的指令有分歧。请核实适用的指令。",
            "The stated lot size satisfies overlapping conditions. The current manuals conflict on the name of the same column. Confirm which instruction applies."),
        "different_instructions":("本批同时适用的原文给出不同操作。请核实是否可以任选或需要合并。",
            "The applicable originals give different instructions. Verify whether they are alternatives or must be combined."),
        "quantity_required":("请确认每批的确切件数，再选择以下指令。","Confirm the exact lot size before choosing an instruction."),
        "no_applicable_lot":("没有已核实的条件涵盖本批件数。请核实此批适用的手册。",
            "None of the verified conditions covers the stated lot size. Confirm the applicable manual."),
        "applicability_unresolved":("尚未核实全部适用前提。请结合以下原文核实适用的指令。",
            "The available conditions do not determine which instruction applies. Verify the scope against these originals.")}
    msg=labels[report["kind"]][0 if zh else 1]
    lines=[msg]
    for a in report["alternatives"]:
        parts=[]
        for point in [*a["scope_evidence"],a["operation_evidence"],a]:
            label=f'[{reference(point)}] {point["path"]} L{point["start"]} “{point["text"]}”'
            if label not in parts:
                parts.append(label)
        lines.append(" ".join(parts))
    return msg,"\n".join(lines)


def review_answer(reply,originals,question,zh):
    reports=findings(originals,question,zh)
    if not reports:
        return
    citations=reply["citations"]
    gen=reply["generation"]
    checks=[a for r in reports for a in r["alternatives"]]
    steps=[a for r in reports for a in r["shared"]]
    involved={(a["path"],a["version"]) for a in checks}
    ids={c["evidence_id"]:i for i,c in enumerate(citations,1) if c.get("evidence_id")}
    coverage=gen.get("plan_coverage",[])
    affected={p["id"] for p in coverage if ASK_CHECK.search(p["question"])}
    has_conditions=any(r.get("conditional") for r in reports)
    involved.update((m["path"],m["version"]) for r in reports for m in r.get("compared_sources",()))
    scope_unsettled=has_conditions or any(r["kind"] in ("incomplete_section","different_applicability") for r in reports)
    if scope_unsettled:
        affected.update(p["id"] for p in coverage if ASK_EXPORT.search(p["question"]))
    applicability=[a for check in checks for a in check["scope_evidence"]]
    guarded_anchors=checks+steps if scope_unsettled or applicability else checks
    claims=gen.get("claims",[])
    keep=[]
    for c in claims:
        cited=[source_at(citations,ids[k]) for k in c["evidence"] if k in ids]
        relevant=affected.intersection(c.get("subquestions",())) or any(covers(s,a) for s in cited for a in guarded_anchors)
        if has_conditions and any((a["path"],a["version"]) in involved for a in cited):
            relevant=True
        if not relevant:
            keep.append(c)
    original_citations=list(citations)
    if has_conditions:
        selected={(a["path"],a["version"]) for a in checks}
        excluded=involved-selected
        citations[:]=[c for c in citations if (c["path"],c["version"]) not in excluded]
        ids={c["evidence_id"]:i for i,c in enumerate(citations,1) if c.get("evidence_id")}
    body=[claim_line(c,ids,zh) for c in keep]
    if not claims:
        # Preserve unrelated, verbatim offline leads with their original citation numbers.
        for paragraph in reply["answer"].split("\n\n"):
            text,sep,ref=paragraph.rpartition(" [")
            if sep and ref.endswith("]") and ref[:-1].isdigit():
                index=int(ref[:-1])
                if 1<=index<=len(original_citations):
                    source=source_at(original_citations,index)
                    if (source["path"],source["version"]) not in involved and text in source["text"]:
                        body.append(f"{text} [{citations.index(source)+1}]")

    def reference(a):
        for n,c in enumerate(citations,1):
            if covers(c,a):
                lines=c["text"].splitlines()
                offset=a["start"]-c["start"]
                if offset<len(lines) and lines[offset][a["start_column"]-1:a["end_column"]]==a["text"]:
                    return n
        source=next(src for src in originals if covers(src,a))
        line=source["text"].splitlines()[a["start"]-source["start"]]
        cite={k:source[k] for k in ("library","path","version","heading","edition","product_version","lifecycle") if k in source}
        citations.append(dict(cite,start=a["start"],end=a["end"],text=line,label="原文记录" if zh else "Original"))
        return len(citations)

    reasons=[]
    for report in reports:
        if report.get("conditional"):
            msg,paragraph=conditional_paragraph(report,zh,reference)
            body.append(paragraph)
            if report["kind"]!="applicable_instruction":
                reasons.append(msg)
            continue
        shared=report["shared"]
        refs=" ".join(f"[{n}]" for n in dict.fromkeys(reference(a) for a in shared))
        action=report["operation"]
        sequence=f'{action["first"]} → {action["next"]}'
        scoped=any(a["scope_evidence"] for a in report["alternatives"])
        if scoped or report["kind"]=="incomplete_section":
            body.append((f'已读操作句均写有 {action["format"]} 导出顺序 {sequence}。适用范围见下列原文。' if zh else
                         f'The opened {action["format"]} instructions both describe {sequence}. See the scope of each original below.')+" "+refs)
        else:
            body.append((f'导出 {action["format"]} 的共同操作顺序为 {sequence}。' if zh else
                         f'The manuals give the same {action["format"]} export sequence, {sequence}.')+" "+refs)
        if report["kind"]=="incomplete_section":
            message=("操作节或适用前提未能完整核实，以下是实际读到的指令。" if zh else
                     "The operation section or its applicability could not be fully verified. The opened instructions say:")
            reason="请核实操作节及适用前提后再决定检查项。" if zh else "Verify the complete instruction and its scope before selecting a check."
        elif report["kind"]=="qualified_agreement":
            message="手册在以下适用条件下给出相同的核对项。" if zh else "The manuals specify the same check under the following scope."
            reason="请保留原文列明的适用条件。" if zh else "Apply the check within the stated scope."
        elif report["kind"]=="different_applicability":
            message="手册所列的适用范围不同，分别按原文列出。" if zh else "The manuals state different scopes. Each instruction is attributed below."
            reason="请核实当前使用条件。" if zh else "Verify which scope applies."
        elif report["kind"]=="incompatible_values":
            message=("现行原文有冲突，同一列的名称不同。" if zh else
                     "The current manuals conflict on the name of the same column.")
            reason="请核实应使用的列名。" if zh else "Confirm which column name applies."
        elif report["kind"]=="unresolved_comparison":
            message=("现有原文未能明确对应到同一列名，两份核对要求是否一致仍需核实。" if zh else
                     "The column names cannot be compared directly. The available text does not settle whether the checks agree.")
            reason="请核实各条指令所指的列名。" if zh else "Verify the column name meant by each instruction."
        else:
            message=("现行原文对导出后要核对的列有分歧。" if zh else
                     "The current manuals give different instructions for the post-export column check.")
            reason=("请核实哪些列需要检查，以及是否有多项检查同时适用。" if zh else
                    "Confirm which columns to check and whether multiple checks apply.")
        reasons.append(reason)
        alternatives=[]
        for a in report["alternatives"]:
            n=reference(a)
            text=f'[{n}] {a["path"]} L{a["start"]} ({a["version"][:12]}) “{a["text"]}”'
            for cond in a["scope_evidence"]:
                text+=f' [{reference(cond)}] L{cond["start"]} “{cond["text"]}”'
            alternatives.append(text)
        body.append(message+"\n"+"\n".join(alternatives))

    gap=" ".join(dict.fromkeys(reasons))
    qualified=("different_applicability","qualified_agreement")
    distinct=[r for r in reports if r["kind"] in qualified or
              (r.get("conditional") and r["kind"]!="overlapping_instructions")]
    conflicts=[r for r in reports if r not in distinct]
    attributed_only=bool(distinct) and not conflicts and not claims and not reply["missing"]
    resolved=has_conditions and all(r["kind"]=="applicable_instruction" for r in reports)
    if has_conditions:
        attributed_only=resolved and not reply["missing"]
    if distinct:
        reply["source_applicability"]=distinct
    if conflicts:
        reply["source_disagreements"]=conflicts
    if not attributed_only:
        reply["missing"]=list(dict.fromkeys([*reply["missing"],*reasons]))
    body.extend(x for x in reply["missing"] if not any(x in paragraph for paragraph in body))
    reply.update(status="evidence" if attributed_only else "partial",answer="\n\n".join(body),
                 answer_policy="reviewed-originals")
    gen["status_before_source_review"]=gen["status"]
    gen["status"]="attributed_originals" if attributed_only else "review_incomplete"
    gen["claims"]=keep
    if "citation_assurance" in gen:
        gen["citation_assurance"] = assurance(gen, citations, excerpts=True)
    gen["used_evidence_ids"]=list(dict.fromkeys(k for c in keep for k in c["evidence"]))
    if claims:
        contributed=list(dict.fromkeys(c["generation_request_id"] for c in keep))
        gen["contributing_request_ids"]=contributed
        if not contributed:
            gen["model"]=None
        gen["usage"]={k:sum(c["usage"].get(k,0) for c in gen["calls"] if c.get("request_id") in contributed)
                      for k in ("prompt_tokens","completion_tokens","total_tokens")}
    if "evidence_plan" in reply:
        plan=reply["evidence_plan"]
        unresolved=all(r["kind"] in ("unresolved_comparison","incomplete_section",*qualified) for r in reports)
        if has_conditions:
            unresolved=not conflicts
        plan["stop"]=("covered" if attributed_only and has_conditions else
                      "source_comparison_unresolved" if unresolved else "source_disagreement")
        by_id={r["id"]:r for r in coverage}
        for item in plan["items"]:
            row=by_id.get(item["id"],{})
            if item["id"] in affected and resolved and item.get("status")=="answered":
                anchors=[point for report in reports for a in report["alternatives"]
                         for point in [*a["scope_evidence"],a["operation_evidence"],a]]
                item.update(status="answered",read_state="read_supported")
                row.update(status="answered",missing="",coverage_basis="applicable_original",originals=anchors,
                           evidence=[],source_groups_verified=[])
            elif item["id"] in affected:
                item.update(status="missing",read_state="read_unverified" if unresolved else "read_conflict")
                row.update(status="missing",missing=gap or row.get("missing"),evidence=[],source_groups_verified=[])
            elif item.get("status")=="answered" and not any(item["id"] in c.get("subquestions",()) for c in eligible_claims(gen)):
                if ASK_EXPORT.search(item["question"]) and re.search(r"\bhow\b|怎样|怎么|如何",item["question"],re.I):
                    row.update(evidence=[],source_groups_verified=[],coverage_basis="shared_original_step",originals=steps)
                    if applicability:
                        row["scope_evidence"]=applicability
                else:
                    reason="此项仍需核实。" if zh else "This part still needs review."
                    item["status"]="missing"
                    row.update(status="missing",missing=reason,evidence=[],source_groups_verified=[])
                    reply["missing"].append(item["question"]+" — "+reason)
                    reply["answer"]+="\n\n"+reply["missing"][-1]
        if has_conditions and any(item["status"]!="answered" for item in plan["items"]) and reply["status"]=="evidence":
            reply["status"]="partial"
            gen["status"]="review_incomplete"
            plan["stop"]="source_comparison_unresolved"
