from collections import defaultdict
from functools import lru_cache
from typing import NamedTuple
from unicodedata import normalize
from datetime import date
import re

TEXT = {"type": "string", "minLength": 1, "maxLength": 200}
MAX_RECORD_CHARS = 8192
STATES = ("actual", "planned", "negated", "withdrawn", "uncertain")
OPS = ("earliest", "latest", "equal")
COMPARISON_OPS = (*OPS, "more")
MAX_COUNT = (1 << 53) - 1
DURATION_KIND = "duration_minutes"
DURATION_NUMBERS = {
    **dict(zip("zero one two three four five six seven eight nine ten eleven twelve".split(), range(13))),
    "a": 1, "an": 1, "sixty": 60,
}
DURATION_UNITS = {u: 60 for u in ("hour", "hours", "hr", "hrs", "h", "小时")}
DURATION_UNITS.update({u: 1 for u in ("minute", "minutes", "min", "mins", "分钟")})
DURATION = re.compile(
    r"(?:(?:duration|runtime|running time)\s*(?::|=|\bis\b|\bwas\b)\s*|"
    r"(?:it|the (?:program|episode|film|event)) (?:runs for|ran for|lasts|lasted)\s+|"
    r"(?:时长|片长|运行时长)\s*[:：]\s*)"
    r"(?P<literal>(?P<number>[0-9]{1,16}|[a-z]{1,10})\s*(?P<unit>hours?|hrs?|h|minutes?|mins?|小时|分钟))"
    r"[.。]?",
    re.IGNORECASE,
)
SENTENCE_BREAK = re.compile(r"(?<=[。！？])|(?<=[.!?])(?=\s)")
OPPOSED = {"actual": {"negated", "withdrawn"}, "negated": {"actual"}, "withdrawn": {"actual"}}
MONTHS = {name: i for i, name in enumerate(
    "january february march april may june july august september october november december".split(), 1)}
MONTHS |= {name[:3]: i for name, i in MONTHS.items()}
def schema(fields, required=None):
    return {"type": "object", "properties": fields, "required": list(fields if required is None else required),
            "additionalProperties": False}
def enum(choices):
    return {"type": "string", "enum": list(choices)}
def array(item, maximum, minimum=0):
    return {"type": "array", "items": item, "minItems": minimum, "maxItems": maximum}

KEY_FIELDS = ("subject", "relation", "state")
KEY_SCHEMA = {k: TEXT for k in KEY_FIELDS} | {"state": enum(STATES)}
BOUND = {"type": ["integer", "null"], "minimum": 0, "maximum": MAX_COUNT}
COUNT_BOUNDS = schema({"lower": BOUND, "upper": BOUND})
FACT_SCHEMA = schema({
    "requirements": array(schema(KEY_SCHEMA | {"id": TEXT, "kind": enum(("text", "date", "folded_text", "count", DURATION_KIND)),
                                                "criterion": TEXT}, (*KEY_FIELDS, "id", "kind")), 12, 1),
    "observations": array(schema(KEY_SCHEMA | {"evidence_id": TEXT, "quote": TEXT | {"maxLength": MAX_RECORD_CHARS},
                                                "value": {"oneOf": [TEXT, COUNT_BOUNDS]}, "criterion": TEXT,
                                                "review_id": TEXT,
                                                "basis": enum(("source_record", "host_interpretation", "reviewed_derivation", "duration_literal"))},
                                 (*KEY_FIELDS, "evidence_id", "quote", "value", "basis")), 40),
    "operation": schema({"op": enum(OPS), "slots": array(TEXT, 2, 2)}),
    "comparison": schema({"op": enum(COMPARISON_OPS), "slots": array(TEXT, 2, 2)}, ()),
}, ("requirements", "observations"))


def fail():
    from .evidence_proof import Rejected
    raise Rejected("invalid_fact_contract")


def checked(obj, fields, optional=()):
    if type(obj) is not dict or not set(fields) <= obj.keys() <= set(fields) | set(optional):
        fail()


def token(s, limit=200):
    if (type(s) is not str or not s or len(s) > limit or s != s.strip()
            or any(ord(c) < 32 or 0xD800 <= ord(c) <= 0xDFFF for c in s)):
        fail()
    return s


def original_day(value):
    if re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value):
        try:
            return date.fromisoformat(value).isoformat()
        except ValueError:
            return None

    numeric = re.fullmatch(r"([0-9]{4})年\s*([0-9]{1,2})月\s*([0-9]{1,2})日", value)
    day_first = re.fullmatch(r"([0-9]{1,2})\s+([a-z]+)\s+([0-9]{4})", value.casefold())
    month_first = re.fullmatch(r"([a-z]+)\s+([0-9]{1,2}),\s+([0-9]{4})", value.casefold())
    if numeric:
        y, m, d = map(int, numeric.groups())
    elif day_first or month_first:
        first, second, year = (day_first or month_first).groups()
        day, month = (first, second) if day_first else (second, first)
        y, m, d = int(year), MONTHS.get(month, 0), int(day)
    else:
        return None
    try:
        return date(y, m, d).isoformat()
    except ValueError:
        return None


class FactKey(NamedTuple):
    subject: str
    relation: str
    state: str
    criterion: str | None = None

    @classmethod
    def parse(cls, row):
        criterion = token(row["criterion"]) if "criterion" in row else None
        key = cls(*(token(row[k]) for k in KEY_FIELDS), criterion)
        if key.state not in STATES:
            fail()
        return key

    @property
    def group(self):
        return self.subject, self.relation, self.criterion


class CountBounds(NamedTuple):
    lower: int | None
    upper: int | None

    @classmethod
    def parse(cls, row):
        checked(row, ("lower", "upper"))
        bounds = cls(row["lower"], row["upper"])
        a, b = bounds
        if (not any(v is not None for v in bounds)
                or any(v is not None and (type(v) is not int or not 0 <= v <= MAX_COUNT) for v in bounds)
                or (a is not None and b is not None and a > b)):
            fail()
        return bounds

    def strictly_more_than(self, other):
        return self.lower is not None and other.upper is not None and self.lower > other.upper

    def equality(self, other):
        if self.strictly_more_than(other) or other.strictly_more_than(self):
            return False
        if self.lower is not None and self.lower == self.upper == other.lower == other.upper:
            return True
        return None


def literal_duration(body, quote, literal):
    match = DURATION.fullmatch(quote)
    if not match or match["literal"] != literal:
        return None
    if not any(part.strip() == quote for line in body.split("\n") for part in SENTENCE_BREAK.split(line)):
        return None
    number, unit = match["number"].casefold(), match["unit"].casefold()
    quantity = int(number) if number.isascii() and number.isdecimal() else DURATION_NUMBERS.get(number)
    factor = DURATION_UNITS.get(unit)
    if quantity is None or factor is None or (minutes := quantity * factor) > MAX_COUNT:
        return None
    return CountBounds(minutes, minutes)


def fact_value(value):
    return CountBounds.parse(value) if type(value) is dict else token(value)


def parse_row(row, group):
    entry = FACT_SCHEMA["properties"][group]["items"]
    checked(row, entry["required"], entry["properties"])
    for k, item in row.items():
        if k == "value":
            continue
        rule = entry["properties"][k]
        value = token(item, rule.get("maxLength", 200))
        if "enum" in rule and value not in rule["enum"]:
            fail()
    return row


def decode_record(line):
    from .evidence_proof import strict_json
    if len(line) > MAX_RECORD_CHARS or not line.startswith("{"):
        return None
    try:
        row = strict_json(line)
        if type(row) is dict and {*KEY_FIELDS, "value"} <= row.keys() <= {*KEY_FIELDS, "value", "criterion"}:
            return FactKey.parse(row), fact_value(row["value"])
    except (ValueError, RecursionError):
        pass
    return None


def index_observations(observations, bodies, keys, *, review_scoped=False):
    from .evidence_proof import Rejected
    indexed = defaultdict(lambda: defaultdict(set))
    record = lru_cache(maxsize=256)(decode_record)
    structured = False
    declared = set()
    for row in observations:
        obs = parse_row(row, "observations")
        key, value = FactKey.parse(obs), fact_value(obs["value"])
        id_, quote, basis = (obs[k] for k in ("evidence_id", "quote", "basis"))
        review_id = obs.get("review_id")
        body = bodies.get(id_, "")
        if basis == "duration_literal":
            if review_id is not None or type(value) is not str:
                fail()
            if quote not in body:
                raise Rejected("fact_quote_unverified")
            value = literal_duration(body, quote, value)
        elif basis == "reviewed_derivation":
            if not review_id or not isinstance(value, CountBounds):
                fail()
            if quote not in body:
                raise Rejected("fact_quote_unverified")
        elif review_id is not None:
            fail()
        elif basis == "source_record":
            if quote not in body.split("\n") or record(quote) != (key, value):
                raise Rejected("fact_quote_unverified")
            structured = True
        elif type(value) is not str or quote not in body or value not in quote:
            raise Rejected("fact_quote_unverified")
        indexed[key.group][key.state].add((value, id_, basis, review_id))
        declared.add(key)
    if structured or review_scoped:
        watched = {key.group for key in keys}
        for id_, body in bodies.items():
            for line in body.split("\n"):
                if line.startswith("{") and (item := record(line)) and item[0].group in watched:
                    key, value = item
                    indexed[key.group][key.state].add((value, id_, "source_record", None))
    return indexed, declared


class Comparison(NamedTuple):
    op: str
    slots: tuple[str, str]
    relation: str
    state: str
    kind: str
    criterion: str


def comparison_intent(packet, required):
    intent = packet["comparison"]
    checked(intent, (), ("op", "slots"))
    if "operation" in packet:
        return None, "ambiguous_comparison_operation"
    if set(intent) != {"op", "slots"}:
        return None, "comparison_operation_required"
    op, slots = intent["op"], intent["slots"]
    if op not in COMPARISON_OPS or type(slots) is not list or len(slots) != 2:
        fail()
    a, b = map(token, slots)
    if a == b or a not in required or b not in required:
        return None, "comparison_operands_required"
    left, kind = required[a]
    right, right_kind = required[b]
    if (left.subject == right.subject or kind != right_kind or left.relation != right.relation
            or left.state != right.state or not left.criterion or left.criterion != right.criterion):
        return None, "incompatible_comparison_operands"
    if (op == "more" and kind != "count") or (op in ("earliest", "latest") and kind != "date"):
        return None, "incompatible_comparison_operation"
    return Comparison(op, (a, b), left.relation, left.state, kind, left.criterion), None


def compute(op, slots, values):
    a, b = slots
    x, y = values[a], values[b]
    if op == "more":
        winner = a if x.strictly_more_than(y) else b if y.strictly_more_than(x) else None
        if winner is None:
            return None
        result = {"winner": winner}
    elif op == "equal":
        equal = x.equality(y) if isinstance(x, CountBounds) else x == y
        if equal is None:
            return None
        result = {"equal": equal}
    else:
        result = {"winner": None if x == y else a if (x < y) == (op == "earliest") else b}
    return {"op": op, "slots": list(slots), **result}


def resolve(packet, bodies):
    checked(packet, FACT_SCHEMA["required"], ("operation", "comparison"))
    requirements, observations = packet["requirements"], packet["observations"]
    if (type(requirements) is not list or not 1 <= len(requirements) <= 12
            or type(observations) is not list or len(observations) > 40):
        fail()
    required = {}
    for row in requirements:
        item = parse_row(row, "requirements")
        slot = item["id"]
        if slot in required:
            fail()
        required[slot] = FactKey.parse(item), item["kind"]
    if len({key for key, _ in required.values()}) != len(required):
        fail()
    comparison = None
    comparison_error = None
    new_comparison = "comparison" in packet
    if new_comparison:
        comparison, comparison_error = comparison_intent(packet, required)
    operation = packet.get("operation")
    if not new_comparison and "operation" in packet:
        checked(operation, ("op", "slots"))
        op, slots = operation["op"], operation["slots"]
        if op not in OPS or type(slots) is not list or len(slots) != 2:
            fail()
        a, b = map(token, slots)
        if a == b or a not in required or b not in required or required[a][1] != required[b][1] or (
                required[a][1] in ("count", DURATION_KIND) or (op != "equal" and required[a][1] != "date")):
            fail()

    indexed, declared = index_observations(observations, bodies, (key for key, _ in required.values()),
                                           review_scoped=new_comparison)
    results, resolved = {}, {}
    for slot, (key, kind) in required.items():
        group = indexed[key.group]
        by_value = defaultdict(set)
        invalid = False
        for value, id_, basis, review_id in group[key.state]:
            if kind in ("count", DURATION_KIND):
                normalized = (kind == DURATION_KIND) == (basis == "duration_literal")
                v = value if normalized and isinstance(value, CountBounds) else None
            elif type(value) is not str:
                v = None
            else:
                v = original_day(value) if kind == "date" else normalize("NFC", value)
            if kind == "folded_text" and v is not None:
                v = " ".join(v.casefold().split())
            if v is None:
                invalid = True
            else:
                by_value[v].add((id_, basis, review_id))
        states = sorted(state for state, rows in group.items() if state != key.state and rows)
        if new_comparison and key not in declared:
            results[slot] = {"status": "missing", "other_states": states}
        elif len(by_value) > 1 or (by_value and (invalid or OPPOSED.get(key.state, set()).intersection(states))):
            results[slot] = {"status": "conflicting", "other_states": states}
        elif by_value:
            value, hits = next(iter(by_value.items()))
            resolved[slot] = value
            bases = {b for _, b, _ in hits}
            results[slot] = {"status": "filled", "value": value._asdict() if isinstance(value, CountBounds) else value,
                             "basis": next(b for b in ("source_record", "reviewed_derivation", "host_interpretation",
                                                      "duration_literal") if b in bases),
                             "evidence_ids": sorted({i for i, _, _ in hits})}
            if refs := sorted({r for _, _, r in hits if r is not None}):
                results[slot]["external_review_refs"] = refs
        else:
            results[slot] = {"status": "missing", "other_states": states}
    pending = [slot for slot in required if slot not in resolved]
    status = "needs_evidence" if pending else "ready_on_supplied_facts"
    computed = None
    detail = {}
    if new_comparison:
        receipt = {"verification": "supplied_facts_only"}
        if comparison:
            receipt.update(criterion=comparison.criterion, relation=comparison.relation,
                           state=comparison.state, kind=comparison.kind)
            if comparison.kind == DURATION_KIND:
                receipt["unit"] = "minute"
        if comparison_error:
            status = "unresolved_comparison"
            receipt.update(status="unresolved", reason=comparison_error)
        elif pending:
            receipt.update(status="needs_evidence", reason="comparison_facts_missing")
        else:
            computed = compute(comparison.op, comparison.slots, resolved)
            if computed is None:
                status = "unresolved_comparison"
                receipt.update(status="unresolved",
                               reason="bounds_do_not_establish_equality" if comparison.op == "equal"
                               else "bounds_do_not_establish_winner")
            else:
                receipt.update(status="computed", reason=None)
        detail["comparison"] = receipt
    elif not pending and operation is not None:
        computed = compute(op, (a, b), resolved)
    return {"status": status, "pending": pending, "slots": results, "computed": computed,
            "semantic_authority": "not_verified_by_program", **detail}
