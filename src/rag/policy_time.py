"""Interpret only dates bound to a requested publication view, before any source I/O."""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import date
import re

from .request_fields import chinese_answer
from .publication_view import day_arg

_MONTHS = "January February March April May June July August September October November December".split()
_MONTH = "(?:" + "|".join(name + "|" + name[:3] for name in _MONTHS) + ")"
_CALENDAR = re.compile(
    rf"(?<!\d)(?:(?P<iso>\d{{4}}-\d{{2}}-\d{{2}})|(?P<cy>\d{{4}})年\s*(?P<cm>\d{{1,2}})月\s*(?P<cd>\d{{1,2}})日"
    rf"|(?P<em>{_MONTH})\.?\s+(?P<ed>\d{{1,2}})(?:st|nd|rd|th)?(?:,\s*|\s+)(?P<ey>\d{{4}})"
    rf"|(?P<dd>\d{{1,2}})\s+(?P<dm>{_MONTH})\.?\s+(?P<dy>\d{{4}}))(?!\d)", re.I)


@dataclass(frozen=True)
class CalendarDay:
    start: int
    end: int
    value: str | None


def _calendar(text):
    for m in _CALENDAR.finditer(text):
        try:
            if m["iso"]:
                value = day_arg(m["iso"])
            elif m["cy"]:
                value = date(int(m["cy"]), int(m["cm"]), int(m["cd"])).isoformat()
            else:
                month = (m["em"] or m["dm"])[:3].lower()
                number = next(i for i,name in enumerate(_MONTHS,1) if name[:3].lower()==month)
                value = date(int(m["ey"] or m["dy"]),number,int(m["ed"] or m["dd"])).isoformat()
        except ValueError:
            value = None
        yield CalendarDay(m.start(), m.end(), value)


def contains_calendar_day(text):
    return any(day.value is not None for day in _calendar(text))


policy = r"(?:polic(?:y|ies)|rules?|guides?|versions?|editions?|snapshots?)"
marker = re.compile(
    rf"\bas\s+of\b|\b(?:in effect|in force|effective)\s+on\b|\b{policy}\s+(?:date\s*[:=]|on\b)"
    r"|截至|截止(?:到)?|(?:政策|规则|版本)(?:查询)?日期\s*[:：=]|政策在(?=\s*\d)|(?<=在)(?=\s*\d{4}-\d\d-\d\d\s*(?:生效|适用)的(?:政策|规则))", re.I)
comparison = re.compile(r"\bcompar(?:e|ing|ison)\b|\bversus\b|\bvs\.?\s|比较|对比|对照|并[排列]|(?:两个|两种)(?:政策|版本|生效日)", re.I)
historic = re.compile(rf"\b(?:historical|back then|what (?:was|were))\b|\b(?:previous|former|old|earlier)\s+(?:[\w'-]+\s+){{0,3}}?{policy}\b"
                      r"|历史|当时|此前|曾经|旧版|旧规|以前的(?:规定|政策)|过去的(?:规定|政策)", re.I)
current = re.compile(r"\b(?:current(?:ly)?|today|now)\b|现行|现在|目前|今天", re.I)
continuation = re.compile(rf"\b(?:the same|that|same)\s+{policy}\b|同一(?:个|项|份|版)?(?:政策|规定|版本|规则)|同一版|那(?:一)?(?:版|项政策|份规定)|该版本", re.I)
reference = re.compile(r"\b(?:that|the same)\s+(?:day|date)\b|\b(?:the|that) (?:day|date) of\b|当日|当天|那天|该日|同一天", re.I)
request = re.compile(r"\b(?:what|which|how|when|where|who|use|show|tell|compare|check|explain|apply|question)\b|[?？]|请|我(?:要|想|查|问)|查[询看]|比较|对比|对照|什么|哪|多少|是否", re.I)
reported = re.compile(r"\b(?:said|says|quoted?|reads?|wrote|reported|mentioned)\b|写着|写道|转述|提到|曾说|注明", re.I)
excluded = re.compile(r"\b(?:not|never|\w+n['’]t)\s+(?:want|need|use|apply|choose|select|look)|\b(?:ignore|exclude|disregard)\b"
                      r"|\bnot\s+$|(?:不用|不要|不必|不是|勿|不)(?:按|选|查|用|采用|使用)|忽略", re.I)
# Only a negative matrix speech act suppresses its embedded question. Negation
# under an affirmative "what / which / where" remains part of the business claim.
negative_question = re.compile(
    r"^\s*(?:(?:please\s+)?(?:do\s+not|don['’]t|never)\s+"
    r"|(?:i|we)(?:\s+(?:am|are|was|were)|['’](?:m|re))\s+not\s+)"
    r"(?:ask(?:ing)?|tell(?:ing)?|show(?:ing)?|answer(?:ing)?|explain(?:ing)?)\b"
    r"|^\s*(?:我(?:们)?|请)?(?:并非|不是|并不|不要|不必|别|不)(?:在|要|想)?(?:询问|问|告诉|回答|解释)",re.I)
bound = re.compile(r"\b(?:before|after|since|until|between|throughout)\b|\bfrom\s+@\d+@\s+(?:to|through)\b|@\d+@\s*(?:至|到|之前|以前|之后|以后|以来)|整个时段",re.I)
either = re.compile(r"@\d+@[^;。；?？]{0,24}?(?:\bor\b|或)[^;。；?？]{0,24}?@\d+@",re.I)
slot = re.compile(r"@(\d+)@")
quotes = re.compile(r'"[^"]*"|“[^”]*”|「[^」]*」|『[^』]*』|‘[^’]*’|(?<!\w)\'[^\n\']+\'(?!\w)')
separator = re.compile(r"[;；。.!?！？\n]+")
coordinate = re.compile(r"\s*(?:and|versus|vs|with|与|和|及|、)\s*",re.I)
pair_context = ContextVar("policy_comparison", default=None)


def _visible(question):
    # Preserve offsets. Unclosed quotation marks cannot prove who selected the date.
    def mask(m):
        # The terminal mark may live inside the closing quote. Keep that
        # sentence boundary so a new, independent request is not attributed to the speaker.
        lead = re.split(r"[.;。；!?！？\n]",question[:m.start()])[-1]
        adopted = re.fullmatch(r"\s*(?:please\s+)?(?:follow|use|apply)\s+(?:(?:this|the following)\s+)?(?:instruction|request)\s*[:：]?\s*"
                               r"|\s*(?:请)?按(?:照)?(?:以下|下面|这条)(?:要求|指令)\s*[:：]?\s*",lead,re.I)
        if adopted:
            return " " + m[0][1:-1] + " "
        quoted = m[0][1:-1].rstrip()
        end = "." if quoted.endswith((".", "?", "!", "。", "？", "！")) else " "
        return " " * (len(m[0])-1) + end
    return quotes.sub(mask, question)


def is_snapshot_literal(text):
    value = text.strip(" \t\n\r.。!?！？,，:：")
    dates = list(_calendar(value))
    if len(dates)!=1 or not dates[0].value or dates[0].end!=len(value):
        return False
    return bool(re.fullmatch(r"as\s+of|policy date\s*[:=]|截至|截止(?:到)?|政策查询日期\s*[:：=]",
                             value[:dates[0].start].strip(), re.I))


def is_policy_continuation(question):
    for clause in re.split(r"[.;。；,，!?！？]|\bbut\b|而是",_visible(question),flags=re.I):
        mention = continuation.search(clause)
        if mention and not negative_question.match(clause) and not excluded.search(clause[:mention.start()]):
            return True
    return False


@contextmanager
def comparison_context(question, days):
    token = pair_context.set((question.strip(), tuple(days)))
    try:
        yield
    finally:
        pair_context.reset(token)


def bound_comparison(question):
    value = pair_context.get()
    return value[1] if value and value[0] == question.strip() else None


@dataclass(frozen=True)
class TimeRequest:
    kind: str
    targets: tuple
    events: tuple
    separate_current: bool = False


def _intent(question):
    # Keep source offsets while shielding punctuation inside dates from clause splitting.
    visible = _visible(question)
    dates = list(_calendar(visible))
    if any(c in visible for c in '"“”「」『』‘') and (dates or marker.search(visible)):
        return TimeRequest("unknown", (), ())
    parts = []
    start = 0
    for i, day in enumerate(dates):
        parts.extend((visible[start:day.start].replace("@", " "), f"@{i}@"))
        start = day.end
    text = "".join(parts) + visible[start:].replace("@", " ")
    each_edition = bool(re.search(rf"\b(?:each|both)\s+{policy}\b|两(?:个)?版本|两个生效日",text,re.I))
    targets, events = [], []
    wants_pair = wants_prior = wants_current = refers = ambiguous = False
    separate_current = False
    segments = re.split(f"({separator.pattern})", text)
    for sentence, ending in zip(segments[::2], [*segments[1::2], ""]):
        if not sentence.strip():
            continue
        first_target = len(targets)
        asks_current = False
        asks = bool(request.search(sentence) or re.match(r"\s*(?:is|are|was|were|does|do|did|can|may|should)\b",sentence,re.I))
        # A bare date enumerates an endpoint only under the comparison
        # operator in this sentence. A separate dated event never becomes one.
        operation = comparison.search(sentence)
        pair_sentence = bool(operation and not excluded.search(sentence[:operation.end()]))
        explicit_list = bool(pair_sentence and re.search(r"(?:effective dates?|policy dates?|政策日期|生效日)[^:：]{0,20}[:：]",sentence,re.I))
        for clause in re.split(r"[,，]|\b(?:but|instead)\b|(?:而是|但是)",sentence,flags=re.I):
            if not clause.strip() or negative_question.match(clause):
                continue
            asking = bool(request.search(clause))
            speech = reported.search(clause)
            if speech and not request.search(clause[:speech.start()]):
                continue
            mentions = list(slot.finditer(clause))
            normative = bool(re.search(policy+r"|政策|规定|规则|版本",clause,re.I))
            if not excluded.search(clause):
                wants_current |= bool(current.search(clause))
                asks_current |= asking and bool(current.search(clause))
                wants_prior |= bool(historic.search(clause))
                wants_pair |= bool(comparison.search(clause))
                anchored = marker.search(clause)
                relative = bool(reference.search(clause))
                event_anchor = bool(re.search(r"\b(?:applied|applicable|in effect|in force)\b[^;.?!]{0,25}\bwhen\b|当时(?:适用|有效)",clause,re.I))
                refers |= event_anchor and asking
                historical_period = re.search(r"\b(?:last|previous) (?:year|month|quarter|spring|summer|winter|autumn|fall)\b|去年|上个月",clause,re.I)
                if historical_period and asking and (normative or re.search(r"\bappl(?:ied|icable)\b",clause,re.I)):
                    ambiguous = True
                refers |= relative and (bool(anchored) or normative)
                if anchored and not re.match(r"\s*@\d+@",clause[anchored.end():]) and not relative and not current.search(clause[anchored.end():]):
                    ambiguous = True
                if mentions and bound.search(clause) and (asking or normative or
                    (asks and re.match(r"\s*(?:from|between|throughout|before|after|since|until)\b",clause,re.I))):
                    ambiguous = True
                if (normative or asking or anchored) and either.search(clause):
                    ambiguous = True
            previous = None
            last_selected = False
            for mention in mentions:
                day = dates[int(mention[1])]
                prefix, suffix = clause[:mention.start()],clause[mention.end():]
                rejected = excluded.search(prefix)
                if rejected:
                    previous = mention
                    last_selected = False
                    continue
                selectors = list(marker.finditer(prefix))
                selected = bool(selectors and not prefix[selectors[-1].end():].strip())
                if re.match(r"\s*(?:(?:当天|当日)?(?:有效|生效|适用)|(?:版的?|的)(?:政策|规定|规则|版本)|(?:edition|version|policy)\b)",suffix,re.I):
                    selected = True
                if pair_sentence and (explicit_list or re.search(r"\b(?:on|as of)\s*$",prefix,re.I) and
                                      (re.search(policy+r"\s+on\s*$",prefix,re.I) or
                                       each_edition and (re.search(policy,prefix,re.I) or re.search(r"\bthe one on\s*$",prefix,re.I)))):
                    selected = True
                if previous and last_selected and coordinate.fullmatch(clause[previous.end():mention.start()]):
                    selected = True
                if selected and normative and day.value is None:
                    ambiguous = True
                if selected and not (asking or pair_sentence):
                    # An independent declaration about a dated document/event is
                    # background. A leading date adjunct can qualify the next question.
                    fronted = re.match(r"\s*(?:as of|under|for|according to)\b|\s*(?:截至|截止|按|依照|根据)",clause,re.I)
                    bare = bool(selectors and not prefix[:selectors[-1].start()].strip() and not suffix.strip())
                    # The terminal question mark can govern a fronted, explicitly policy-bound date
                    # even when the main clause is elliptical. A separate event sentence cannot.
                    marker_lead = prefix[:selectors[-1].start()] if selectors else ""
                    policy_bound = (re.search(policy + r"\s*$", marker_lead, re.I)
                                    or re.match(r"\s*(?:版的?|的)(?:政策|规定|规则|版本)", suffix))
                    is_question = asks or (policy_bound and re.search(r"[?？]", ending))
                    selected = bare or bool(is_question and fronted and not re.search(r"\b(?:I|we|my|our)\b",clause,re.I))
                if pair_sentence and not selected:
                    ambiguous = True
                (targets if selected else events).append(day)
                last_selected = selected
                previous = mention
        separate_current |= asks_current and len(targets)==first_target
    if ambiguous or any(d.value is None for d in targets):
        kind = "unknown"
    elif wants_pair and (dates or wants_prior or re.search(r"versions?|snapshots?|版本|两版",text,re.I)):
        kind = "pair"
    elif len({d.value for d in targets}) > 1:
        kind = "unknown"
    elif targets:
        kind = "date"
    elif refers:
        kind = "reference"
    elif wants_current:
        kind = "current"
    elif is_policy_continuation(question):
        kind = "continuation"
    elif wants_prior:
        kind = "past"
    else:
        kind = "ordinary"
    return TimeRequest(kind,tuple(targets),tuple(events),separate_current)


def select_publication_day(question, supplied=None, *, confirmed_day=None, comparison_days=None, today=None):
    """Return (selected day or None for the live view, clarification or empty string)."""
    zh = chinese_answer(question)
    def ask(en, cn):
        return None, cn if zh else en
    prompt = ask("Which exact policy date should I use (YYYY-MM-DD)?","请明确本次要使用的政策日期（YYYY-MM-DD）。")
    pair_prompt = ask("Specify both policy dates and select a comparison endpoint for this lookup.",
                      "请明确两个政策对照日期，并为本次查询选择其中一个端点。")
    try:
        supplied = day_arg(supplied) if supplied is not None else None
        confirmed_day = day_arg(confirmed_day) if confirmed_day is not None else None
        pair = tuple(day_arg(d) for d in comparison_days) if comparison_days is not None else ()
        if comparison_days is not None and (len(pair)!=2 or pair[0]>=pair[1]):
            return pair_prompt
    except (TypeError,ValueError):
        return prompt
    intent = _intent(question)
    targets = {d.value for d in intent.targets}
    events = {d.value for d in intent.events}
    if intent.separate_current and targets and targets != {today}:
        return ask("The question asks for different policy dates. Which policy date should I use?",
                   "问题分别询问了不同日期的政策。请确认本次要使用哪个政策日期。")
    if intent.kind=="unknown":
        return prompt
    if intent.kind=="pair" or pair:
        if events and not targets:
            return pair_prompt
        values = targets
        if values and (len(values)!=2 or None in values) or not values and not pair:
            return pair_prompt
        if pair and values and values!=set(pair) or supplied and supplied not in (set(pair) or values):
            return pair_prompt
        if not supplied and not pair:
            return pair_prompt
        return supplied,""
    if intent.kind=="reference":
        if len(events)!=1 or None in events:
            return prompt
        targets = events
    if is_policy_continuation(question) and intent.kind!="current":
        if not confirmed_day or events or any(d!=confirmed_day for d in targets|({supplied} if supplied else set())):
            return prompt
        return confirmed_day,""
    if intent.kind=="past" and (not supplied or events):
        return prompt
    chosen = next(iter(targets),None) or (today if intent.kind=="current" else None)
    if chosen and supplied and chosen!=supplied:
        return ask(f"The question selects {chosen}, but the supplied date is {supplied}. Which policy date should I use?",
                   f"问题指定 {chosen}，调用参数指定 {supplied}。请确认要使用的政策日期。")
    return (chosen if targets else supplied),""
