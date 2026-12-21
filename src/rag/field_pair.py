"""A current, object-scoped field definition followed by its literal assignment."""
import re

from .field_relation import _name, _request, _scope_warning


def inspect_pair(question, claim):
    wanted = _request(question)
    originals = claim.get("cited_originals", [])
    if len(wanted) != 2 or len(originals) != 1 or claim.get("source_window") != "section":
        return None
    original = originals[0]
    lines = original["text"].splitlines()
    if not lines or original["start"] != 1 or not lines[0].startswith("# "):
        return None
    owner = re.escape(wanted[0])
    # The defining document names itself as the speaker. A different owner,
    # additional qualifier or example in its heading cannot inherit that role.
    header = re.fullmatch(rf"(?:the )?{owner} (?P<document>[A-Za-z]+)", lines[0][2:], re.I)
    if not header:
        return None
    document = re.escape(header["document"])
    topic = rf"For (?P<owner>(?:the )?{owner})(?: only)?"
    label = r"[A-Za-z]+(?:[ -][A-Za-z]+){0,4}?"
    lhs,rhs=rf"(?P<left>{label})",rf"(?P<right>{label})"
    # Both voices of the existing naming relation describe the same two fields;
    # an explicit equality has the same semantics without a naming verb.
    relations = [rf"(?:the |this ){document} calls the {lhs} the {rhs}",
                 rf"the {lhs} is (?:also )?called the {rhs}",rf"{lhs} = {rhs}"]
    results=[]
    for i,text in enumerate(lines):
        for relation in relations:
            m = re.fullmatch(rf"{topic}[,:] {relation}\.",text,re.I)
            if m and wanted[1] in {_name(m["left"]),_name(m["right"])}:
                results.append((i,m))
    if not results:
        return None
    packet = {"valid":False}
    if len(results) != 1:
        return packet
    i, declaration = results[0]
    asked = "left" if _name(declaration["left"]) == wanted[1] else "right"
    stored = "right" if asked == "left" else "left"
    if i+1 >= len(lines) or _name(declaration[stored]) == wanted[1]:
        return packet
    target = re.escape(declaration[stored])
    entry = re.fullmatch(rf"(?:Its |(?:the )?{owner}['’]s )(?P<stored>{target}) is "
                         r"(?P<value>[\w-]+)\.",lines[i+1],re.I)
    if not entry:
        return packet
    value = entry["value"]
    if not re.search(r"(?<![\w-])"+re.escape(value)+r"(?![\w-])",claim["text"]):
        return packet
    coordinates = []
    for n, match, roles in [(i+1,declaration,{"owner":"owner",asked:"asked",stored:"defined_field"}),
                            (i+2,entry,{"stored":"assigned_field","value":"value"})]:
        for key,role in roles.items():
            coordinates.append({"role":role,"line":n,"start":match.start(key),"end":match.end(key),"text":match[key]})
    terms = [wanted[0],wanted[1],declaration[stored].casefold(),value.casefold()]
    other = {}
    for j,line in enumerate(lines[1:],2):
        if j in (i+1,i+2) or not line.strip():
            continue
        if (line.lstrip().startswith(("#",">","|","```")) or _scope_warning(line)
                or any(re.search(r"(?<![\w-])"+re.escape(term)+r"(?![\w-])",line,re.I) for term in terms)):
            return packet
        other[str(j)] = line
    return {"valid":True,"path":original["path"],"version":original["version"],
            "value_line":i+2,"definition_line":i+1,"coordinates":coordinates,"other":other,
            "owner":wanted[0],"statement":f"The {declaration[asked]} of {declaration['owner']} is {value}. "
                                          f"(Original lines {i+1}–{i+2}.)"}


def unbound_value(question, claim, line):
    """A pronoun's differently labelled assignment cannot itself answer the field."""
    wanted = _request(question)
    assigned = re.fullmatch(r"Its ([A-Za-z]+(?:[ -][A-Za-z]+){0,4}) is ([\w-]+)\.",line,re.I)
    return bool(len(wanted)==2 and assigned and _name(assigned[1])!=wanted[1]
                and re.search(r"(?<![\w-])"+re.escape(assigned[2])+r"(?![\w-])",claim["text"]))


def proposed_relations(packet):
    rows = packet["claims_to_review"]
    if len(rows) != 1 or packet.get("subquestions"):
        return {}
    witness = inspect_pair(packet["question"],rows[0])
    if not witness or not witness["valid"] or not witness["other"]:
        return {}
    return {"proposed_field_binding":{
        "source_roles":witness["coordinates"],
        "other_lines_to_assess":[{"line":int(n),"verbatim":text} for n,text in witness["other"].items()],
    }}


def contract(packet, instruction, schema):
    rows = packet["claims_to_review"]
    if not packet.get("_numbered_originals") or len(rows)!=1 or packet.get("subquestions"):
        return instruction,schema
    proposal = inspect_pair(packet["question"],rows[0])
    if not proposal or not proposal["valid"] or not proposal["other"]:
        return instruction,schema
    slots={n:{"type":"string","enum":["unrelated","limits","conflicts","unclear"]} for n in proposal["other"]}
    field={"type":"object","properties":slots,"required":list(slots),"additionalProperties":False}
    instruction += (" Independently check the proposed_field_binding against the numbered original. Classify "
                    "each other_lines_to_assess row by its own verbatim text, for the specified owner and field. "
                    "Use unrelated when it reports a separate fact and leaves the named value and its applicability "
                    "unchanged. Use conflicts only if it actually gives an incompatible value or denies this binding; "
                    "limits for an applicable restriction and unclear when the effect cannot be determined.")
    return instruction,{**schema,"required":[*schema["required"],"other_lines"],
                        "properties":{**schema["properties"],"other_lines":field}}


def checked(proposal, original, opened, selected_line, response):
    if not proposal["valid"] or selected_line not in (proposal["definition_line"],proposal["value_line"]):
        return False
    remaining=response.get("other_lines",{})
    if remaining != {n:"unrelated" for n in proposal["other"]}:
        return False
    records=[s for s in opened if s.get("path")==original["path"]]
    if not records or not re.fullmatch(r"[a-f0-9]{64}",original.get("version") or ""):
        return False
    for source in records:
        section=source.get("section_evidence") or {}
        bounds={"start":original["start"],"end":original["end"]}
        if (source.get("version")!=original["version"] or source.get("text")!=original["text"]
                or source.get("start")!=bounds["start"] or source.get("end")!=bounds["end"]
                or source.get("total_lines")!=bounds["end"] or section.get("status")!="original"
                or section.get("opened")!=bounds or section.get("section")!=bounds or section.get("required_ranges")
                or source.get("lifecycle") not in (None,"current","unspecified")
                or any(source.get(k) for k in ("metadata_conflicts","truncated","links","table_context","passage_review"))):
            return False
    return not any(s.get("path")!=original["path"] and proposal["owner"] in (s.get("text") or "").casefold() for s in opened)
