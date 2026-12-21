"""Check a bounded grammar of percentage bindings against cited, versioned original lines."""
from collections import defaultdict
from dataclasses import dataclass
from decimal import Decimal
import re
import unicodedata

from .table_context import cited_row


def norm(text):
    return unicodedata.normalize("NFKC", text).casefold().strip()


NUMBER = r"[+-]?\d+(?:\.\d+)?"
PERCENT = re.compile(rf"({NUMBER})\s*(?:%|per cent\b|percent\b)|百分之\s*({NUMBER})")
METRICS = {
    "disapproval": r"\b(?:disapproval|disapproved|opposition)(?: rate)?\b|反对(?:率|者)?|不赞(?:成|同)(?:率|者)?",
    "approval": r"\b(?:approval|approved|support)(?: rate| rating)?\b|(?:支持|赞成|赞同)(?:率|者)?",
    "adjusted r2": r"(?:\badjusted|调整(?:后|的)?)\s*r\s*(?:\^?2|平方)",
    "r2": r"(?:(?:\b(?:ordinary|regular|unadjusted)|普通|未调整(?:的)?)\s*)?r\s*(?:\^?2|平方)",
}
LABEL = re.compile("|".join(f"(?P<m{i}>{p})" for i,p in enumerate(METRICS.values())))
# U+FFFC stands only for an actual numeric percentage token in the input.
V = "\ufffc"
SUBJECT = re.compile(r"^(?:the )?([a-z][a-z0-9_-]*)\s*(?:survey (?:found|reported)\s+|调查(?:中有|显示|的)?\s*|的\s*)")
SPLIT = re.compile(r"\s*(?:[,;，；。!?！？]|\.(?!\d)|\n|\b(?:while|whereas)\b|\band\b(?!\s+after)|以及|并且|和(?=[^。%，]{1,12}(?:率|者)))\s*")
# Capture the actual added predictor. Translations are aliases, never a source of values.
CONDITION = re.compile(r"^(?:adding ([a-z][\w -]{0,48}?)\s+changes?\s+|加入([\w -]{1,32}?)后\s*)")
PERCENT_WORDS = re.compile(r"\bpercent\b|\bper cent\b|[%％]|百分之")

def predictor(name):
    return {"cooking temp":"cooking temperature","加工温度":"cooking temperature"}.get(name,name)

UP = r"(?:rose|increased|grew|上升|升|增加|增长)"
DOWN = r"(?:fell|decreased|declined|下降|降|减少)"
FLAT = r"(?:remained|stayed|held|kept|保持|维持)"
POINT = rf"(?:#\s*(?:was|is|at|of|为|是|占|达到|:)?\s*{V}|{V}\s*(?:的受访者表示\s*)?#)"
TRANSITION = rf"#\s*(?P<verb>{UP}|{DOWN}|{FLAT}|changed)?\s*(?:from|由|从)\s*{V}\s*(?P<link>{UP}|{DOWN}|{FLAT})?\s*(?:to|到|至|在)\s*{V}"
TO_FROM = rf"#\s*(?P<verb>{UP}|{DOWN}|{FLAT}|changed|went)\s+to\s*{V}\s+from\s*{V}"
STABLE = rf"(?:#\s*(?:{FLAT}\s*(?:at)?|先后均为|前后均为)\s*{V}(?:\s*before and after)?|(?:leaves?\s+)?#\s*at\s*{V}\s*before and after)"
BAD = object()


@dataclass(frozen=True)
class Fact:
    metric: str
    values: tuple
    subject: str = ""
    condition: str = ""


def metric_name(match):
    return list(METRICS)[int(match.lastgroup[1:])]


def prose(text):
    """Consume complete percentage clauses. Unsupported grammar has no affirmative verdict."""
    text = norm(text)
    facts = []
    condition = ""
    subject = ""
    for clause in SPLIT.split(text):
        clause = clause.strip()
        added = CONDITION.match(clause)
        if added:
            condition = predictor((added[1] or added[2]).strip())
            clause = clause[added.end():]
        if not clause:
            continue
        if not PERCENT.search(clause):
            # Dropping an unparsed prefix can turn a conditional observation into a fact.
            return None
        if V in clause or "#" in clause:
            return None
        values = tuple(Decimal(m[1] or m[2]) for m in PERCENT.finditer(clause))
        marked = PERCENT.sub(V,clause)
        labels = list(LABEL.finditer(marked))
        if len(labels) != 1:
            # A generic labelled measurement uses an explicit, unambiguous key-value syntax.
            field = re.fullmatch(rf"([a-z][\w -]{{0,48}}|[\u3400-\u9fff]{{1,16}})\s*:\s*{V}",marked)
            if not field:
                return None
            facts.append(Fact(field[1].strip(), values, subject, condition))
            continue
        label = labels[0]
        metric = metric_name(label)
        shape = marked[:label.start()] + "#" + marked[label.end():]
        prefix = SUBJECT.match(shape)
        if prefix:
            subject = prefix[1]
            shape = shape[prefix.end():]
        else:
            named = re.match(r"^(?:the )?([a-z][\w-]*)\s+(?=#)", shape)
            if named and named[1] not in ("leaves","leave"):
                subject = named[1]
                shape = shape[named.end():]
        if re.fullmatch(POINT,shape):
            facts.append(Fact(metric,values,subject,condition))
            continue
        if re.fullmatch(STABLE,shape):
            facts.append(Fact(metric,values*2,subject,condition))
            continue
        ordered = re.fullmatch(TRANSITION,shape)
        if ordered:
            directions = ordered["verb"],ordered["link"]
        else:
            reversed_order = re.fullmatch(TO_FROM,shape)
            if not reversed_order:
                return None
            values = values[::-1]
            directions = (reversed_order["verb"],)
        a,b = values
        for word in directions:
            if word and ((re.fullmatch(UP,word) and b<=a) or (re.fullmatch(DOWN,word) and b>=a)
                         or (re.fullmatch(FLAT,word) and a!=b)):
                return BAD
        facts.append(Fact(metric,values,subject,condition))
    return facts


def metric_key(label):
    match = LABEL.fullmatch(label)
    return metric_name(match) if match else label

UNIT = re.compile(r"(?:%|\bpercent(?:age)?\b|百分比)")
UNIT_SUFFIX = re.compile(r"\s*[\[(]?(?:%|percent(?:age)?|百分比)[\])]?\s*$")
BEFORE = {"before","前","之前"}
AFTER = {"after","后","之后"}
SUBJECT_FIELDS = {"subject","survey","site","group","调查","对象","组别"}
PHASE_FIELDS = {"time","period","phase","时点","阶段"}


def cell_value(cell,unit):
    match = PERCENT.fullmatch(cell)
    if match:
        return Decimal(match[1] or match[2])
    if unit and re.fullmatch(NUMBER,cell):
        return Decimal(cell)
    return None


def table_facts(rows):
    """Bind values to their labelled axes in one original table and immutable revision."""
    columns,units = rows[0][2:4]
    names = [norm(c) for c in columns]
    titles = [UNIT_SUFFIX.sub("",n).strip() for n in names]
    if len(set(titles)) != len(titles):
        return set()
    percent = [bool(UNIT.search(name+" "+norm(unit))) for name,unit in zip(names,units)]
    data = {line:tuple(map(norm,values)) for _,line,_,_,values in rows}.values()
    values = {row:tuple(cell_value(c,u) for c,u in zip(row,percent)) for row in data}
    facts = set()
    if titles[0] in ("metric","measure","指标"):
        before = [j for j,t in enumerate(titles) if t in BEFORE]
        after = [j for j,t in enumerate(titles) if t in AFTER]
        if len(before)==len(after)==1:
            for row,nums in values.items():
                pair = nums[before[0]],nums[after[0]]
                if None not in pair:
                    facts.add(Fact(metric_key(row[0]),pair))
        return facts

    measures = {j for j in range(len(titles)) if any(nums[j] is not None for nums in values.values())}
    dimensions = set(range(len(titles))) - measures
    subjects = [j for j in dimensions if titles[j] in SUBJECT_FIELDS]
    phases = [j for j in dimensions if titles[j] in PHASE_FIELDS]
    models = [j for j in dimensions if titles[j] in ("model","模型")]
    if len(subjects)>1 or len(phases)>1 or len(models)>1:
        return facts
    for row,nums in values.items():
        subject = row[subjects[0]] if subjects else ""
        for j in measures:
            if nums[j] is not None:
                facts.add(Fact(metric_key(titles[j]),(nums[j],),subject))
        for other,following in values.items():
            changed = {j for j in dimensions if row[j]!=other[j]}
            if phases and changed==set(phases) and row[phases[0]] in BEFORE and other[phases[0]] in AFTER:
                condition = ""
            elif models and not phases and len(changed-set(models))==1:
                added, = changed-set(models)
                if row[added] or other[added]!="x" or added in subjects:
                    continue
                condition = predictor(titles[added])
            else:
                continue
            for j in measures:
                if nums[j] is not None and following[j] is not None:
                    facts.add(Fact(metric_key(titles[j]),(nums[j],following[j]),subject,condition))
    return facts


def located_lines(parent,span):
    for n,line in enumerate(span["text"].splitlines(),span["start"]):
        yield parent,dict(start=n,end=n,text=line)


def sentence_witnesses(parent,w):
    """A substring cannot remove a modifier from the sentence used as numeric evidence."""
    lines = parent["text"].splitlines()
    for n in range(w["start"],w["end"]+1):
        line = lines[n-parent["start"]]
        lo = w.get("start_column",1)-1 if n==w["start"] else 0
        hi = w.get("end_column",len(line)) if n==w["end"] else len(line)
        for sentence in re.finditer(r".+?(?:[。！？!?]|\.(?!\d)(?=\s|$)|$)",line):
            if sentence.start()+len(sentence[0])-len(sentence[0].lstrip())>=lo and sentence.end()<=hi:
                yield sentence[0]


MESSAGES = {
    "contradicted": ("The percentage and its metric or ordered endpoints conflict with the evidence.",
                     "百分数与指标或前后时点的对应关系有冲突。"),
    "needs_review": ("The cited percentage binding needs further review.", "所引百分数与指标或时点的对应关系仍需进一步核查。"),
}


def check_percentages(claim, witnesses):
    """witnesses are (trusted read_source result, exact located quote) pairs."""
    if not PERCENT.search(norm(claim)):
        return "needs_review" if PERCENT_WORDS.search(norm(claim)) else "not_applicable"
    wanted = prose(claim)
    if wanted is BAD:
        return "contradicted"
    if not wanted:
        return "needs_review"
    groups = defaultdict(set)
    tables = defaultdict(list)
    for parent,w in witnesses:
        key = (parent["path"],parent["version"])
        row = cited_row(parent,w)
        if row:
            tables[row[0]].append(row)
        elif not (parent["path"].lower().endswith((".csv",".tsv")) or any(
                table["header"]["start"] <= w["end"] and w["start"] <= table["table_end"]
                for table in parent.get("table_context",()))):
            for sentence in sentence_witnesses(parent,w):
                parsed = prose(sentence)
                if isinstance(parsed,list):
                    groups[key].update(parsed)
    for key,rows in tables.items():
        groups[key].update(table_facts(rows))

    # All bindings in one claim need a common original/subject. Conflicting witnesses
    # cannot be resolved by their order, even if another original supports the values.
    possible = None
    conflict = False
    ambiguous = False
    for requested in wanted:
        contexts = set()
        observations = set()
        for key,facts in groups.items():
            for f in facts:
                if (f.metric != requested.metric or f.condition != requested.condition
                        or len(f.values) != len(requested.values)
                        or requested.subject and f.subject != requested.subject):
                    continue
                observations.add((f.subject,f.values))
                if f.values == requested.values:
                    contexts.add((key,f.subject))
        if len(observations)>1:
            ambiguous = True
        elif observations and not contexts:
            conflict = True
        possible = contexts if possible is None else possible & contexts
    if ambiguous:
        return "needs_review"
    if conflict:
        return "contradicted"
    return "supported_bindings" if possible else "needs_review"
