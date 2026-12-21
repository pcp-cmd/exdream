"""Use mentions as retrieval hints while keeping the original question for publication."""
import re

from .policy_time import contains_calendar_day, is_snapshot_literal, reported, request, separator

_QUOTE = re.compile(r'“(?P<curly>[^”\n]+)”|「(?P<cjk>[^」\n]+)」|"(?P<plain>[^"\n]+)"')
_HEADING = re.compile(r"^#\s+(.+?)\s*$")


def retrieval_question(question):
    """A dated quotation in a separate statement is not a mandatory search literal."""
    def visible(match):
        tail = question[match.end():]
        lead = separator.split(question[:match.start()])[-1]
        if not separator.search(tail) or not (re.search(r"[?？]", tail) or reported.search(lead) and request.search(tail)):
            return match[0]
        quoted = match[match.lastgroup].strip()
        if is_snapshot_literal(quoted) or (quoted.endswith(("?", "？")) and contains_calendar_day(quoted)):
            return " "
        return match[0]
    return _QUOTE.sub(visible, question)


def _document_title(row):
    lines = row.get("text", "").splitlines()
    if row.get("start") != 1 or not lines:
        return ""
    match = _HEADING.fullmatch(lines[0])
    return match[1].strip() if match else ""


def _mentions(text, title):
    left = r"(?<![\w-])" if title[0].isascii() else ""
    right = r"(?![\w-])" if title[-1].isascii() else ""
    return bool(re.search(left + re.escape(title) + right, text, re.I))


def _role_words(text):
    roots = {re.sub(r"(?:ing|ed|ers?|ors?)$", "", token) for token in re.findall(r"[a-z]{4,}", text.casefold())}
    for phrase in re.findall(r"[\u3400-\u9fff]+", text):
        roots.update(phrase[i:i+2] for i in range(len(phrase)-1))
    return roots


def _names_role(body, name, roles):
    for clause in re.split(r"[.?!;:,，。！？；\n]", body):
        if not _mentions(clause, name):
            continue
        before = clause[:clause.casefold().find(name.casefold())]
        if re.search(r"\b(?:not|never|without)\b|并非|并不|不是|未曾", before, re.I):
            continue
        binding = re.search(r"([a-z-]+)\s+(?:by|is|was)\s*$|([\u3400-\u9fff]+?)(?:为|是|由)\s*$", before, re.I)
        if binding and roles & _role_words(binding[1] or binding[2]):
            return True
    return False


def linked_opening(question, source, remaining):
    """Select a unique named document inside the existing candidate budget. It still needs a physical read."""
    title = _document_title(source)
    if not title or not _mentions(question, title):
        return None
    body = source["text"].partition("\n")[2]
    roles = _role_words(re.sub(re.escape(title), "", question, flags=re.I))
    targets = {}
    for i, row in enumerate(remaining):
        if row["path"] == source["path"]:
            continue
        name = _document_title(row)
        if not name or row.get("heading") != name:
            continue
        # A parenthetical qualifier disambiguates catalog titles. Only inherit the short
        # mention when a single eligible original has that identity.
        base = re.sub(r"\s+[（(][^()（）]+[)）]$", "", name)
        if len(base) >= 3 and _names_role(body, base, roles):
            targets.setdefault((row["path"], row["version"]), i)
    return next(iter(targets.values())) if len(targets) == 1 else None
