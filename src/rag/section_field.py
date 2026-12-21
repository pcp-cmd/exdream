"""Read a literal, uniquely assigned field from one complete, scoped original."""
import re

from .source_records import complete_field_source


IDENT = r"(?=[A-Za-z0-9-]*[0-9])[A-Za-z][A-Za-z0-9-]{1,31}"
FIELD_EN = r"(?:[A-Za-z]+ ){0,3}(?:code|identifier|label|name|number|color|colour)"
FIELD_ZH = r"[\u3400-\u9fff]{0,7}(?:口令|代码|编号|型号|名称|颜色)"
QUESTION_EN = re.compile(rf"What is the (?P<field>{FIELD_EN}) (?:for |of )?(?P<subject>{IDENT})\??", re.I)
QUESTION_ZH = re.compile(rf"(?:编号\s*)?(?P<subject>{IDENT})\s*的\s*(?P<field>{FIELD_ZH})\s*是什么[？?]?")
VALUE = r"[A-Za-z0-9\u3400-\u9fff][A-Za-z0-9_\u3400-\u9fff-]{0,39}"
UNCERTAIN = re.compile(
    r"\b(?:not|instead|except|obsolete|previous|former|draft|fictional|example|sample|incorrect|invalid|deprecated|"
    r"withdrawn|replaced|superseded|proposed|unknown|unassigned|none|unset|pending|illustrative|hypothetical|"
    r"never|cancelled|tentative|error|but|actually|alternatively|otherwise|unless|or|"
    r"test|dummy|mock|wrong|false|retired|historic|historical|training|tbd|placeholder|counterexample)\b|"
    r"未定|未知|暂无|缺失|待定|作废|撤回|错误|示例|例外|草案|弃用|旧版|曾经|更正|改为|改用|更改|另用|假设|禁止|不得|仅供参考|反例|"
    r"视情况|测试|占位|失效|废止|否则|或改|或用",
    re.I)


# Free-form headings can negate or attribute the assignment below them.
FIELD_HEADINGS = {"fields", "field values", "record", "identifiers", "字段", "字段值", "记录", "标识符"}


def _field_value(line, asked, zh):
    field = re.escape(asked["field"])
    subject = re.escape(asked["subject"])
    if zh:
        match = re.fullmatch(rf"(?:编号\s*)?{subject}\s*的\s*{field}\s*(?:为|是)\s*(?:「({VALUE})」|({VALUE}))[。.]?", line)
    else:
        match = re.fullmatch(rf"(?i:(?:the )?{field} (?:for |of )?){subject}(?i: is) ({VALUE})[.]?", line)
    return next((v for v in match.groups() if v is not None), None) if match else None


def _condition(line, value, zh):
    if zh:
        return re.fullmatch(r"(?:仅|只)(?:在|限于)[\u3400-\u9fffA-Za-z0-9 、]{2,95}(?:使用|适用|生效)[。.]?", line)
    target = re.escape(value)
    return re.fullmatch(rf"(?i:Only use) (?:{target}|the code|it) (?i:(?:after|for|when|if)) [A-Za-z0-9 -]{{2,100}}[.]?", line)


def match_original(question, sources, scope):
    asked = QUESTION_ZH.fullmatch(question.strip())
    zh = asked is not None
    asked = asked or QUESTION_EN.fullmatch(question.strip())
    if not asked or len(sources) != 1 or not isinstance(scope.get("path"), str):
        return None
    source = sources[0]
    if (scope["path"].casefold() != source["path"].casefold()
            or not re.fullmatch(r"[a-f0-9]{64}", source.get("version") or "") or not complete_field_source(source)):
        return None
    text = source["text"]
    if len(text) > 1600 or UNCERTAIN.search(text):
        return None
    raw_lines = text.splitlines()
    if len(raw_lines) != source["end"] or any(s and s[0].isspace() for s in raw_lines):
        return None
    lines = [(n, s.rstrip()) for n, s in enumerate(raw_lines, 1) if s.strip()]
    if not 2 <= len(lines) <= 6:
        return None
    title = re.fullmatch(r"# ([A-Za-z0-9\u3400-\u9fff -]{1,72})", lines[0][1])
    if not title or (title[1] != asked["subject"] and title[1].casefold() not in FIELD_HEADINGS):
        return None
    assigned = [(n, line, value) for n, line in lines[1:] if (value := _field_value(line, asked, zh))]
    if len(assigned) != 1:
        return None
    number, statement, value = assigned[0]
    conditions = [(n, line) for n, line in lines[1:] if n != number]
    if any(not _condition(line, value, zh) for _, line in conditions):
        return None
    return dict(subject=asked["subject"], field=asked["field"], value=value, line=number,
                statement=statement, heading=title[1], heading_line=lines[0][0],
                conditions=[{"line": n, "text": line} for n, line in conditions])
