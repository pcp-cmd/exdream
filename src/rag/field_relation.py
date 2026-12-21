"""Verify a catalog field against one complete, versioned assignment."""
import re

from .source_records import complete_field_source


def _name(text):
    text = " ".join(text.strip("《》").casefold().split())
    return text.removeprefix("the ")


def _request(question):
    q = question.strip().rstrip("?？").strip()
    match = re.fullmatch(r"(?:what|who) is (.+)", q, re.I)
    if match:
        parts = re.split(r"\s+of\s+", match[1], flags=re.I)
        if len(parts) > 1:
            return [_name(x) for x in reversed(parts)]
        poss = re.fullmatch(r"(.+?)['’]s (.+)", match[1], re.I)
        if poss:
            return [_name(poss[1]), _name(poss[2])]
    match = re.fullmatch(r"(.+?)是(?:什么|谁|多少)", q)
    if match and "的" in match[1]:
        return [_name(x) for x in match[1].split("的")]
    return []


# Each optional alias clause belongs grammatically to this particular field.
# Preserve its declaration separately from its spelling and from the assigned value.
_LABEL = r"[\w -]+?"
_ALIAS_EN = rf"(?: \((?P<definition>also called|also known as) (?:its |the )?(?P<alias>{_LABEL})\))?"
_ALIAS_ZH = rf"(?:（(?P<definition>又称|亦称)(?P<alias>{_LABEL})）)?"
_VALUE = r"(?:[\w-]+|(?-i:[A-Z][a-z]+(?: [A-Z][a-z]+){1,3}))"
_GRAMMAR = [
    re.compile(rf"(?P<owner>.+?)['’]s (?P<field>{_LABEL}){_ALIAS_EN} is (?P<value>{_VALUE})[.]?", re.I),
    re.compile(rf"(?:The )?(?P<field>{_LABEL}){_ALIAS_EN} of (?P<owner>.+?) is (?P<value>{_VALUE})[.]?", re.I),
    re.compile(rf"(?P<owner>.+?)的(?P<field>{_LABEL}){_ALIAS_ZH}(?:是|为)(?P<value>[\w-]+)[。.]?"),
]
# Only registered field-shaped records enter this check. It never selects a source or
# upgrades a rejected model verdict. Unsupported clauses cannot establish completeness.
_DECLARATION = [
    re.compile(rf"(?P<owner>.+?)['’]s (?P<field>{_LABEL}) is (?P<definition>also called|also known as) "
               rf"its (?P<alias>{_LABEL})[.]?", re.I),
    re.compile(rf"(?P<owner>.+?)的(?P<field>{_LABEL})(?P<definition>又称|亦称)(?P<alias>{_LABEL})[。.]?"),
]


def _locations(parsed, line):
    return {k:{"text":v, "line":line, "start":parsed.start(k), "end":parsed.end(k)}
            for k,v in parsed.groupdict().items() if v is not None}


_RECORD = re.compile(r"['’]s .+?\bis\b|\bof\b.+?\bis\b|的.+?(?:是|为)", re.I)


def _scope_warning(text):
    from .citation_review import NEGATE
    from .manual_review import QUALIFIER
    from .reviewed_context import SCOPE
    from .section_field import UNCERTAIN
    return (NEGATE.search(text) or SCOPE.search(text) or UNCERTAIN.search(text)
            or any(m[0].casefold() != "for" for m in QUALIFIER.finditer(text)))


def check_field(question, source, witness):
    wanted = _request(question)
    lines = source["text"].splitlines()
    if len(wanted) < 2 or not any(_RECORD.search(line) for line in lines if not line.startswith("#")):
        return None
    proof = dict(requested=wanted, path=source["path"], version=source["version"], verdict="unproven")
    if (not re.fullmatch(r"[a-f0-9]{64}", proof["version"] or "")
            or witness.get("path") != proof["path"] or witness.get("version") != proof["version"]
            or not complete_field_source(source) or len(lines) != source["end"]):
        return proof
    numbered = [(n,s) for n,s in enumerate(lines,1) if s.strip()]
    if len(numbered) < 2 or not numbered[0][1].startswith("# "):
        return proof
    chosen = [(n, text) for n, text in numbered[1:] if n == witness.get("start")]
    if len(chosen) != 1:
        return proof
    line, statement = chosen[0]
    if witness.get("end") != line or witness.get("text") != statement:
        return proof
    parsed = next((m for pattern in _GRAMMAR if (m := pattern.fullmatch(statement))), None)
    if not parsed or _name(parsed["owner"]) != wanted[0]:
        return proof
    fields = {_name(parsed["field"])}
    if parsed["alias"]:
        fields.add(_name(parsed["alias"]))
    canonical = _name(parsed["field"])
    direct = len(wanted) == 2 and wanted[1] == canonical
    title = numbered[0][1][2:]
    registered = _name(title) == wanted[0]
    if not registered and (not direct or _scope_warning(title)):
        return proof
    ordinary = not registered
    support = [_locations(parsed, line)]
    cited_statement = statement
    other_rows = []
    for n, other in numbered[1:]:
        if n == line:
            continue
        if other.lstrip().startswith("#"):
            return proof
        alias = next((m for pattern in _DECLARATION if (m := pattern.fullmatch(other))), None)
        if alias and _name(alias["owner"]) == wanted[0] and _name(alias["field"]) == canonical:
            fields.add(_name(alias["alias"]))
            support.append(_locations(alias, n))
            cited_statement += " " + other
            continue
        other_rows.append(other)
    # Compare other values only after resolving declarations, irrespective of their order.
    for other in other_rows:
        record = next((m for pattern in _GRAMMAR if (m := pattern.fullmatch(other))), None)
        if record:
            other_fields = {_name(v) for v in (record["field"],record["alias"]) if v}
            owner = _name(record["owner"])
            if ((owner in wanted[0] or wanted[0] in owner) and other_fields & (fields | {wanted[1]})
                    and record["value"] != parsed["value"]):
                return proof
            continue
        # Only an ordinary direct assignment may retain its existing semantic
        # review in a larger prose section. Never infer an alias or a further
        # relationship from unrelated narrative or from an absent restriction.
        if (not direct or _scope_warning(other)
                or any(term in _name(other) for term in (wanted[0], canonical, _name(parsed["value"])))):
            return proof
        ordinary = True
    if wanted[1] not in fields:
        return proof
    proof.update(line=line, statement=cited_statement, spans=support,
                 verdict="complete" if len(wanted)==2 else "intermediate",
                 coverage="retained_original_review" if ordinary else "registered_assignment")
    return proof
