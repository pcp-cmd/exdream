"""Resolve separately asked facts through bounded searches and pinned original reads."""
from .source_records import anchor_key as _key, contains as _contains, overlaps as covers, original_text
from dataclasses import dataclass, field, replace
from itertools import combinations
from os.path import commonprefix
from pathlib import PurePosixPath
import re

from .request_fields import chinese_answer
from .passage_plan import paragraph_ranges as _body_options
from .citation_review import eligible_claims
from .sources import ROUND, is_markdown, rounds, terms, wiki_uses


ASK = r"(?:what|which|when|where|how|why|who|whether|under what|does|did|is|are)\b"
ZH_ASK = r"(?:能否|是否|如何|谁|哪|何时|为什么|为何|有哪些|有何|什么|怎么|在(?:什么|哪)|还需)"
SPLIT = re.compile(
    r"[?？;；]+|(?:以及|并且|并)?(?=分别说明|同时说明)|"
    r"[，,、]\s*(?=(?:后来|随后|此外|此前|最初|目前|还|又)*" + ZH_ASK + r"|" + ASK + r")|"
    r"\band\s+(?=" + ASK + r")", re.I,
)
COMPARISON = re.compile(r"分别|各自|相比|比较|对比|区别|各有什么|compare|contrast|respectively|differ", re.I)
PREMISE = re.compile(r"前提|假设|若|只有|仅当|要求|除非|\b(?:if|only when|provided|assum\w*|requires?|unless)\b", re.I)
OUTCOME = re.compile(r"结论|则|所以|因此|推出|当且仅当|反例|失效|\b(?:then|therefore|conclusion|implies?|fails?)\b", re.I)
ASK_PREMISE = re.compile(r"前提|条件|假设|\b(?:assumptions?|hypothes[ei]s|premises?|conditions?)\b", re.I)
ASK_OUTCOME = re.compile(r"结论|后果|推出|\b(?:conclusions?|consequences?|implications?)\b", re.I)
STOP = set("what which when where why how who does did can could will was were under the a an to is "
           "and of in on are it its with do for this that be from or as at by".split())
QUERY_FILLER = re.compile(r"请(?:问|说明|查找)?|能否|是否|什么|哪些|如何|为什么|有没有|哪份|分别|[?？。，,;；]"
                          r"|\b(?:what|which|how|does|did|can|could|is|are|the|please|explain)\b", re.I)
ANSWER_DIRECTION = re.compile(r"^(?:please\s+)?(?:cite|quote)\b|^请?(?:引用|引出|引(?:原文|试验|实验|记录|报告))", re.I)
DIRECTION_REFERENCE = re.compile(r"\b(?:recorded (?:change|result|finding)|this|that|its|supporting (?:your|the) answer)\b|"
                                 r"该|这(?:项|次|个)|试验记录|实验记录|原文|实际记载", re.I)
DETAILS = {
    "quantities": re.compile(r"数值|数量|数字|多少|几次|变化|\b(?:how many|how much|amount|quantity|counts?|numeric\w*|number of|change[ds]?)\b", re.I),
    "applicability": re.compile(r"范围|适用|覆盖|哪类|未测|\b(?:scope|applicab\w*|which (?:types?|kinds?)|untested|excluded)\b", re.I),
    "recorded_evidence": re.compile(r"\b(?:cite|quote)\b|请引|引出|引用",re.I),
}
LOOKUP_FILLER = set("more evidence information missing source sources original originals find please lookup need needed specific".split())



def _words(value):
    return set(terms(value)) - STOP


@dataclass
class Item:
    id: str
    question: str
    query: str
    wanted_rounds: list
    anchors: list = field(default_factory=list)
    choices: list = field(default_factory=list)
    tried: set = field(default_factory=set)
    required_basis: str = ""
    role_sources: dict = field(default_factory=dict)
    requested_roles: tuple = ()
    requested_details: tuple = ()

    def missing_roles(self):
        return [role for role in self.requested_roles if role not in self.role_sources]

    def payload(self):
        return {"id": self.id, "question": self.question, "passages": self.anchors.copy(),
                "choices": self.choices.copy(), "required_basis": self.required_basis,
                "required_roles": list(self.requested_roles),
                "requested_details": list(self.requested_details),
                "missing_roles": self.missing_roles()}

    def located(self):
        return self.anchors + self.choices


def obligations(question, archive=False):
    # Treat punctuation inside quoted names, math and code as literal material.
    protected = re.compile(r'`[^`]*`|“[^”]*”|"[^"]*"|\$[^$\n]+\$')
    fragments = []
    def hide(match):
        fragments.append(match.group())
        return f"\ue000{len(fragments)-1}\ue001"
    masked = protected.sub(hide, question)
    parts = [p.strip(" 。,.，；;") for p in SPLIT.split(masked)]
    parts = [re.sub("\ue000(\\d+)\ue001", lambda m: fragments[int(m[1])], p) for p in parts if p.strip()]
    combined = []
    for part in parts:
        content = _words(ANSWER_DIRECTION.sub("",part))
        prior = set().union(*(_words(p) for p in combined)) if combined else set()
        if combined and ANSWER_DIRECTION.search(part) and (DIRECTION_REFERENCE.search(part) or content and content <= prior):
            combined[-1] += ("。" if chinese_answer(part) else "? ") + part
        else:
            combined.append(part)
    parts = combined
    # Keep a source or context preface attached to the question following its comma.
    if (len(parts)>1 and re.match(r"^(?:in|according to|based on|using|given|from|for)\b|^(?:根据|按照|在|对于)",parts[0],re.I)
            and not re.search(r"\b(?:what|which|when|how|why|who|whether)\b|什么|哪些|如何",parts[0],re.I)):
        parts[:2] = [parts[0] + ", " + parts[1]]
    names = rounds(question) if archive else []
    if len(names) > 1 and COMPARISON.search(question) and not all(len(rounds(p)) == 1 for p in parts):
        parts = [f"{name} {ROUND.sub(' ', question).strip()}" for name in names]
    items = []
    for part in dict.fromkeys(parts):
        query = part
        if items and not (archive and rounds(part)) and not (_words(part) & _words(parts[0])):
            # A second question can be elliptical. Keep a short subject from the first clause.
            subject = re.split(r"在什么|如何|能否|是否|有没有|为什么|[，,]|\b(?:requires?|needs?|does|is)\b",
                               parts[0], maxsplit=1, flags=re.I)[0].strip()
            if subject and len(subject) <= 70:
                query = f"{subject} {part}"
        roles = tuple(name for name, label, _ in ROLE_CUES if label.search(part))
        if (roles == ("outcome",) and re.search(r"该结论|这个结论|这一结论|(?:scope|applicability) of (?:this|that|the) conclusion",part,re.I)
                and DETAILS["applicability"].search(part)
                and not re.search(r"结论是什么|给出.{0,8}结论|\bwhat (?:is|are) .{0,16}conclusions?\b", part, re.I)):
            roles = ()
        if roles == ("premise",) and re.search(r"结果|\b(?:results?|outcomes?)\b",part,re.I):
            roles += ("outcome",)
        # A request to identify a document can mention a conclusion as its subject.
        if len(roles) == 1 and re.search(r"哪份|哪篇|which (?:document|file|record)", part, re.I):
            roles = ()
        items.append(Item(f"Q{len(items)+1}", part, query, (rounds(part) or names) if archive else [],
                          requested_roles=roles,
                          requested_details=tuple(name for name, pattern in DETAILS.items() if pattern.search(part))))
    return items


def paired_readings(item, hits, matches):
    """Find two distinct names explicitly compared within one family of indexed headings."""
    from .citation_review import NEGATE
    question = re.sub(r'`[^`]*`|"[^"]*"|“[^”]*”|「[^」]*」', " ", item.question)
    if not COMPARISON.search(question) or NEGATE.search(question) or item.wanted_rounds or item.requested_roles:
        return []
    def heading(hit):
        lines = hit.get("text", "").splitlines()
        name = hit.get("heading")
        if (name and len(name) <= 120 and hit.get("start") == 1 and lines
                and lines[0].strip() == "# " + name and hit.get("version") and matches(hit)):
            return name
        return ""
    by_name = {}
    for hit in hits:
        if name := heading(hit):
            by_name.setdefault(name, set()).add((hit["path"], hit["version"]))
    pairs = {}
    for a, b in combinations(hits[:3], 2):
        left, right = heading(a), heading(b)
        if (not left or not right or left == right or a["path"] == b["path"]
                or len(by_name[left]) != 1 or len(by_name[right]) != 1):
            continue
        for prefix in (True, False):
            x, y = (left, right) if prefix else (left[::-1], right[::-1])
            for width in range(len(commonprefix((x,y))), 1, -1):
                stems = [t[width:] if prefix else t[:-width] for t in (left,right)]
                names = [v.strip(" -:：|") for v in stems]
                if min(map(len,names)) < 2:
                    continue
                if any(all(n.casefold() in h["text"].partition("\n")[2].casefold() for n in names) for h in (a,b)):
                    continue
                names = [re.escape(n) for n in names]
                join = r"\s*(?:、|和|与|及|\band\b|&)\s*"
                alternatives = [names[0]+join+names[1], names[1]+join+names[0]]
                if re.search(r'(?<![A-Za-z0-9_-])(?:'+'|'.join(alternatives)+r')(?![A-Za-z0-9_-])',question,re.I):
                    pairs[(a["path"],b["path"])] = (a,b)
                    break
    return next(iter(pairs.values())) if len(pairs) == 1 else []


def choose(item, hits, all_items, matches):
    focus = _words(item.question)
    shared = set().union(*(_words(peer.question) for peer in all_items if peer is not item))
    distinctive = focus - shared
    alternatives = []
    seen = set()
    for rank, hit in enumerate(hits, 1):
        if (not hit.get("text") or not hit.get("version") or not matches(hit)
                or (item.wanted_rounds and hit.get("round") not in item.wanted_rounds)):
            continue
        heading_words = _words(str(hit.get("heading") or "") + " " + PurePosixPath(hit["path"]).stem)
        for start, end, body in _body_options(hit):
            key = (hit["path"], hit["version"], start, end)
            if key in item.tried or key in seen or re.fullmatch(r"\s*\[\[.*?\]\]\s*", body):
                continue
            seen.add(key)
            words = _words(body)
            targeted = len(words & distinctive) / max(1, len(distinctive))
            overlap = len(words & focus) / max(1, len(focus))
            subject = len(heading_words & focus) / max(1, len(focus))
            # Reciprocal rank still contributes if lexical terms differ across languages.
            vector = hit.get("vector_score")
            vector_prior = 0.9 / hit["vector_rank"] if vector and vector > 0 and hit.get("vector_rank") else 0
            score = 2 * targeted + overlap + .45 * subject + .75 / rank + vector_prior
            alternatives.append((score, rank, hit, start, end, body, key))
    return sorted(alternatives, key=lambda row: (-row[0], row[1], row[3]))


def support_ranges(parent, start, end):
    """Keep the verified proposition together. In large sections retain contiguous statement blocks."""
    def anchor(lo, hi):
        return {"path": parent["path"], "version": parent["version"], "start": lo, "end": hi}
    if len(parent["text"]) <= 2600:
        return [anchor(parent["start"], parent["end"])]
    selected = [(start, end)]
    paragraphs = list(_body_options(parent))
    headings = [(parent["start"] + index, line.lstrip("#").strip()) for index, line in
                enumerate(parent["text"].splitlines()) if re.match(r"^#{1,6}\s", line)]
    for cue in (PREMISE, OUTCOME):
        nearby = []
        for lo, hi, text in paragraphs:
            title = next((title for line, title in reversed(headings) if line <= lo), "")
            if len(text) <= 1800 and (cue.search(title) or cue.search(text)):
                nearby.append((lo, hi))
        if nearby:
            pick = min(nearby, key=lambda p: min(abs(start - p[1]), abs(end - p[0])))
            if pick not in selected:
                selected.append(pick)
    return [anchor(lo, hi) for lo, hi in sorted(selected)]


ROLE_CUES = (
    ("premise", ASK_PREMISE, re.compile(
        r"若|只有|仅当|要求|除非|假设(?!(?:和|与|、|及|等))|"
        r"\b(?:if|only when|provided|assum(?:e[ds]?|ing)|requires?|unless)\b", re.I)),
    ("outcome", ASK_OUTCOME, re.compile(
        r"则|所以|因此|推出|当且仅当|反例|失效|结论(?:不?成立|不?适用)|"
        r"\b(?:therefore|consequently|hence|implies?|yields?|fails?)\b|\bif\b.+?\bthen\b", re.I)),
)
ROLE_FILLER = re.compile(r"\b(?:lemma|theorem|proposition|state|give|describe|explain|requires?)\b|"
                         r"请说明|请给出|请列出|引理|定理|命题|分别|哪些|什么|如何|给出|[的与和]", re.I)


def role_ranges(question, requested, parent, start, end, witness=None):
    """Locate role statements under the matching subject in the pinned original."""
    focus = _words(ROLE_FILLER.sub(" ", ASK_OUTCOME.sub(" ", ASK_PREMISE.sub(" ", question))))
    headings = [(parent["start"] + i, len(m[1]), m[2]) for i, line in enumerate(parent["text"].splitlines())
                if (m := re.match(r"^(#{1,6})\s+(.+)", line))]
    scope = {}
    index = 0
    identified = {}
    for lo, hi, body in _body_options(parent):
        while index < len(headings) and headings[index][0] < lo:
            _, level, title = headings[index]
            scope = {k: v for k, v in scope.items() if k < level}
            scope[level] = title
            index += 1
        if witness is not None:
            if hi < start or lo > end:
                continue
            body = witness
        if focus and not focus.intersection(_words(body + " " + " ".join(scope.values()))):
            continue
        title = next(reversed(scope.values()), "")
        for name, label, cue in ROLE_CUES:
            labelled = bool(label.fullmatch(title.strip(" :：.")))
            stated = re.search(r"(?:" + label.pattern + r")\s*(?:[:：]|\bis\b|\bare\b|是|为)\s*\S", body, re.I)
            if name in requested and (labelled or stated or cue.search(body)):
                rank = (not labelled, min(abs(lo - end), abs(hi - start)))
                if name not in identified or rank < identified[name][0]:
                    identified[name] = rank, (lo, hi)
    return {role: {"path": parent["path"], "version": parent["version"], "start": lo, "end": hi}
            for role, (_, (lo, hi)) in identified.items()}


def expressed_role(role, claim, witness):
    """Compare the delivered assertion to the appropriate side of a cited conditional."""
    statement = claim.strip().rstrip("。.!！")
    if not statement or statement.endswith(("?", "？")):
        return False
    conditional = re.search(r"(?:\bif\s+|如果|若)(.+?)(?:[,，]?\s*\bthen\s+|[，,]?\s*则)(.+)", witness, re.I)
    target = conditional[1 if role == "premise" else 2] if conditional else witness
    target = target.strip(" ,，.。")
    if target and target.casefold() in statement.casefold():
        return True
    meaningful = lambda value: _words(ROLE_FILLER.sub(" ",ASK_PREMISE.sub(" ",ASK_OUTCOME.sub(" ",value))))
    source_terms = meaningful(target) - {"then","therefore","if","requires"}
    shared = source_terms & meaningful(statement)
    cue = next(c for name, _, c in ROLE_CUES if name == role)
    return bool(shared and (source_terms <= shared or
                (cue.search(statement) and (not conditional or len(shared) >= min(2,len(source_terms))))))


def missing_cited_roles(item, claims, citations, originals, diagnostics=None):
    """A role needs a delivered witness, even when another sentence shares its line."""
    missing = list(item.get("required_roles", ()))
    cited_roles = set()
    for claim in claims:
        if not missing or item["id"] not in claim.get("subquestions", ()):
            continue
        for quote in claim.get("quotes", ()):
            eid = quote.get("evidence_id")
            if eid not in claim["evidence"] or eid not in citations:
                continue
            span = {**citations[eid], "start": quote["start"], "end": quote["end"]}
            for parent in originals:
                if not _contains(parent, span) or not _contains(citations[eid], span):
                    continue
                text = quote.get("text", "")
                if not text or text not in (original_text(parent,span["start"],span["end"]) or ""):
                    continue
                supported = role_ranges(item["question"], missing, parent, span["start"], span["end"], text)
                cited_roles.update(supported)
                missing = [role for role in missing if role not in supported
                           or not expressed_role(role,claim.get("text",""),text)]
    if diagnostics is not None:
        diagnostics["uncited_roles"] = [r for r in missing if r not in cited_roles]
        diagnostics["unwritten_roles"] = [r for r in missing if r in cited_roles]
    return missing


def verify(result, items, originals=(), role_gaps=None):
    """Check returned per-claim IDs against the actual evidence cited in this delivered answer."""
    gen = result["generation"]
    citations = {c.get("evidence_id"): c for c in result["citations"] if c.get("evidence_id")}
    reported = {r["id"]: r for r in gen.get("plan_coverage", [])}
    finished = set()
    for item in items:
        report = reported.get(item.id, {})
        claims = [c for c in eligible_claims(gen) if item.id in c.get("subquestions", [])]
        refs = {k for claim in claims for k in claim.get("evidence", [])}
        original_ids = (set(report.get("evidence", [])) & refs & citations.keys()
                        & set(gen.get("used_evidence_ids", [])))

        missing = missing_cited_roles(item.payload(), claims, {k: citations[k] for k in original_ids}, originals)
        if role_gaps is not None:
            role_gaps[item.id] = missing
        if missing or result.get("passage_review", {}).get("missing"):
            continue

        def direct_support(group, fact, require_quote):
            witnesses = [q for q in fact.get("quotes", []) if isinstance(q, dict)]
            for k in original_ids.intersection(fact["evidence"]):
                for a in group:
                    if _contains(citations[k], a) and (not require_quote or any(
                        q.get("evidence_id") == k and q.get("start", 0) <= a["end"]
                        and q.get("end", 0) >= a["start"] for q in witnesses
                    )):
                        return True
            return False

        def supported(group, allow_neighbour=False):
            if any(direct_support(group, claim, item.required_basis and not allow_neighbour) for claim in claims):
                return True
            if not allow_neighbour:
                return False
            # A verifier may use a different paragraph of the very same pinned parent. Verify
            # the group identity, actual read bounds and the delivered quote's precise coordinates.
            expected = {_key(anchor) for anchor in group}
            for mapping in report.get("source_groups_verified", []):
                anchors = {_key(a) for a in mapping.get("anchors", [])}
                ids = set(mapping.get("evidence_ids", [])) & original_ids
                if anchors == expected and any(_contains(parent, anchor) and _contains(parent, citations[k])
                                               for parent in originals for anchor in group for k in ids):
                    return True
            return False

        connected = item.required_basis != "source_link_and_target" or any(
            all(direct_support([a], claim, True) for a in item.anchors) for claim in claims)
        if (connected and gen.get("status") in ("generated","source_answer") and report.get("status") == "answered" and item.located()
                and all(supported([a]) for a in item.anchors)
                and (not item.choices or supported(item.choices, allow_neighbour=True))):
            finished.add(item.id)
    return finished


def _retained(item, result):
    """Only promote old ranges to required premises if they supported an independently accepted claim."""
    refs = {key for claim in eligible_claims(result["generation"]) if item.id in claim.get("subquestions", [])
            for key in claim.get("evidence", [])}
    cited = [c for c in result["citations"] if c.get("evidence_id") in refs]
    return [a for a in item.anchors if any(covers(c, a) for c in cited)]


def _unsupported(trace, key):
    error = str(trace[-1].get("error", "")).casefold() if trace else ""
    return key in error and any(word in error for word in ("unknown", "unexpected", "unsupported", "additional"))


def navigation_files(initial, originals):
    """Only first-search files at the same revision that may contain an unread section."""
    files = list(dict.fromkeys((h["path"], h["version"]) for h in initial[:3]))
    eligible = []
    for path, version in files:
        existing = [s for s in originals if s["path"] == path and s["version"] == version]
        total = max((s.get("total_lines", 0) for s in existing), default=0)
        last = 0
        for row in sorted(existing, key=lambda r: r["start"]):
            if row["start"] > last + 1:
                break
            last = max(last, row["end"])
        if not total or last < total:
            eligible.append((path, version))
    return eligible



def run(items, question, initial, mode, call, answer, remaining, matches, safe_query, trace,
        can_verify, select_passages, evidence_epoch=None, ordinary_followup=False, paired=()):
    """Search each unresolved item, read its parent passage, then check the assembled answer."""
    cache = {}
    refused = set()
    passage_context = True
    pools = {item.id: list(initial) for item in items}
    searches = set()
    links_read = set()
    selected_by_model = False
    navigation_checked = False
    navigation = {}
    results = []
    best_index = 0
    answered = set()
    reserved = 0
    invalidated = set()

    def discard(path):
        invalidated.add(path)
        for key in [key for key, parent in cache.items() if parent["path"] == path]:
            del cache[key]
        for item in items:
            item.anchors = [a for a in item.anchors if a["path"] != path]
            item.choices = [a for a in item.choices if a["path"] != path]
            item.role_sources = {role:a for role,a in item.role_sources.items() if a["path"] != path}

    def available():
        return max(0, remaining() - reserved)

    def lookup(item, text):
        key = (item.id, text)
        if not text.strip() or key in searches or text.strip() == question.strip() or available() < 2:
            return []
        searches.add(key)
        args = {"query": text, "mode": mode, "limit": 10}
        found = yield from call("search", args)
        additions = [hit for hit in found.get("results", []) if matches(hit)]
        for hit in additions:
            if any(parent["path"] == hit["path"] and parent["version"] != hit["version"] for parent in cache.values()):
                discard(hit["path"])
        pools[item.id] = additions + pools[item.id]
        return additions

    def open_one(item, retained=(), hits=None, alternative=False, allow_read=True, read_indexed_section=False,
                 bridge=False):
        nonlocal passage_context
        ranked = choose(item, pools[item.id] if hits is None else hits, items, matches)
        for _, _, hit, start, end, text, key in ranked:
            item.tried.add(key)
            if key in refused:
                continue
            point = {"path":hit["path"],"version":hit["version"],"start":start,"end":end}
            args = {"path":hit["path"],"start":start,"end":end,"context":"passage","expected_version":hit["version"]}
            parent = next((c for c in cache.values() if _contains(c,point)),None)
            if parent is None:
                if not allow_read or not available():
                    item.tried.discard(key)
                    continue
                if read_indexed_section or not passage_context:
                    # Search already supplied the complete indexed section. The navigation
                    # branch gets one read, including when a file changes before it opens.
                    args.pop("context")
                    args.update(start=hit["start"], end=hit["end"])
                allow_read = False
                parent = yield from call("read_source", args)
                if "context" in args and _unsupported(trace, "context"):
                    passage_context = False
                    item.tried.discard(key)
                    return False
            if (not _contains(parent,point) or not matches(parent)
                    or not parent.get("text") or original_text(parent,start,end)!=text):
                refused.add(key)
                discard(hit["path"])
                continue
            cache[_key(parent)] = parent
            additions = support_ranges(parent, start, end)
            if not bridge and all(a in item.located() for a in additions):
                continue
            if bridge:
                # A linked answer needs the original linking statement and the target fact.
                for a in [*retained, point]:
                    if a not in item.anchors:
                        item.anchors.append(a)
                item.choices = []
                item.required_basis = "source_link_and_target"
                return True
            roles = role_ranges(item.question, item.requested_roles, parent, start, end) if item.requested_roles else {}
            if len(item.requested_roles) == 1:
                # Keep the parent available for context. The delivered quotation is
                # checked against the requested role even for a single obligation.
                item.role_sources.update(roles)
            elif roles and item.required_basis != "source_link_and_target":
                previous = dict(item.role_sources)
                for role, span in roles.items():
                    if role not in previous or (not alternative and previous[role] not in retained):
                        item.role_sources[role] = span
                if previous == item.role_sources:
                    continue
                item.anchors = list({_key(a): a for a in item.role_sources.values()}.values())
                item.required_basis = ("requested_premise_and_conclusion" if len(item.requested_roles) == 2
                                       else "requested_" + item.requested_roles[0])
                item.choices = []
                return True
            # A selected paragraph and its neighbouring matches are candidates for one fact.
            # Finding more matches never creates another premise the user must have cited.
            if not item.anchors:
                ordered = item.choices + additions if alternative else additions + item.choices
                item.choices = list({_key(a): a for a in ordered}.values())
                return True
        return False

    def navigate(item, query, best):
        nonlocal navigation_checked
        if navigation_checked or mode not in ("hybrid", "keyword") or available() < 2:
            return False
        navigation_checked = True
        targets = navigation_files(initial, cache.values())
        known = {_key(hit) for hit in initial}
        candidates = []
        for path, version in targets:
            if available() < 2:
                break
            args = {"query": query, "mode": "keyword", "limit": 20,
                    "path": path, "version": version}
            response = yield from call("search", args)
            for rank, hit in enumerate(response.get("results", [])):
                if (hit.get("path") != path or hit.get("version") != version or _key(hit) in known
                        or not matches(hit)
                        or any(_contains(parent, hit) for parent in cache.values())):
                    continue
                # All these FTS scores use the same query and corpus statistics. On a tie,
                # keep the backend's order within each file, then its initial file order.
                score = hit.get("keyword_score") or hit.get("score") or 0
                candidates.append((score, -rank, hit))
        if not candidates or not available():
            return False
        hit = max(candidates, key=lambda row: row[:2])[2]
        retained = _retained(item, best)
        changed = yield from open_one(item, retained, [hit], read_indexed_section=True)
        navigation.update(subquestion=item.id, path=hit["path"], version=hit["version"],
                          start=hit["start"], end=hit["end"], verified=changed)
        return changed

    def offer_leading(reserve):
        changed = False
        for hit in initial[:3]:
            ranked = [(options[0][0], item) for item in items
                      if (options := choose(item, [hit], items, matches))]
            ranked.sort(key=lambda pair: pair[0], reverse=True)
            for index, (_, item) in enumerate(ranked):
                # Read one scoped parent for this search hit. Other questions may use it
                # as a competing source without spending another tool call.
                opened = yield from open_one(item, hits=[hit], alternative=bool(item.located()),
                                             allow_read=(index == 0 and available() > reserve))
                changed = changed or opened
        return changed

    def follow_bridge(item):
        if available() < 2 or len(links_read) >= 2:
            return False
        origins = [s for s in cache.values() if any(covers(s, a) for a in item.located())]
        related = []
        for source in origins:
            # A missing answer can be reached through a linked entity even when the user did
            # not use the word 'depends'. Only follow links actually occurring in the anchor.
            body = source["text"].splitlines()
            anchors = [a for a in item.located() if covers(source, a)]
            mentioned = {link: source["start"] + offset for offset, link in wiki_uses(body,strict=is_markdown(source["path"]))
                         if any(a["start"] <= source["start"] + offset <= a["end"] for a in anchors)}
            for link in source.get("links", []):
                if not isinstance(link, str) or link in links_read:
                    continue
                if link not in mentioned:
                    continue
                named = rounds(link)
                if named and item.wanted_rounds and not set(named) & set(item.wanted_rounds):
                    continue
                related.append((len(_words(link) & _words(item.query)), link, source, mentioned[link]))
        if not related:
            return False
        _, link, origin, line = max(related, key=lambda candidate: candidate[0])
        links_read.add(link)
        locator = yield from call("read_source", {"path": link})
        if not locator.get("version") or not locator.get("text") or not matches(locator):
            return False
        # A resolved alias is only a locator. Re-read the actual passage at the returned SHA.
        keep = [{"path": origin["path"], "version": origin["version"], "start": line, "end": line}]
        pools[item.id] = [locator] + pools[item.id]
        return (yield from open_one(item, keep, [locator], bridge=True))

    paired_incomplete = False
    active_items = items
    presented = {item.id: set() for item in active_items}
    for index, item in enumerate(active_items):
        later = len(active_items) - index - 1
        reserved = min(remaining(), later)
        options = choose(item, initial, items, matches)
        peers = set().union(*(_words(other.question) for other in active_items if other is not item))
        focus = _words(item.question) - peers
        relevant = any(focus & _words(row[5] + " " + str(row[2].get("heading", "")) + " " + row[2]["path"])
                       for row in options)
        hits = None
        if len(active_items) > 1 and not relevant and available() >= 2:
            hits = (yield from lookup(item, item.query)) or None
        reserved = 0
        if paired:
            member_anchors = []
            for member in paired:
                if (yield from open_one(item, hits=[member])):
                    # One verified selected paragraph is sufficient per subject, irrespective of
                    # how many contextual passages were opened for a single long section.
                    member_anchors.append(next(a for a in item.choices
                                               if (a["path"],a["version"])==(member["path"],member["version"])))
            # Answers for distinct named subjects each require their own verified original.
            # Record only actual reads. A failed read must never supply a citation.
            paired_incomplete = len(member_anchors) < len(paired)
            if not paired_incomplete:
                item.anchors, item.choices = member_anchors, []
                item.required_basis = "requested_subjects"
        else:
            yield from open_one(item, hits=hits)
    if not ordinary_followup:
        yield from offer_leading(reserve=2)

    def read_pending(pending):
        changed = False
        # When another draft/review pair fits, split the remaining reads across both windows.
        reserve = remaining() // 2 if can_verify(2) else 0
        while remaining() and (not changed or remaining() > reserve):
            progress = False
            for item in pending:
                before = len(item.tried), remaining()
                opened = yield from open_one(item)
                changed |= opened
                progress |= before != (len(item.tried), remaining())
            if not progress:
                break
        return changed

    while True:
        if results:
            best = results[best_index][0]
            pending = [item for item in active_items if item.id not in answered]
            changed = False if ordinary_followup else (yield from read_pending(pending))
            # Verify newly opened originals before asking for new searches.
            followups = [] if changed else pending
            gaps = {r["id"]: r for r in best["generation"].get("plan_coverage", [])}
            for index, item in enumerate(followups):
                later = len(followups) - index - 1
                reserved = min(2, remaining() // (later + 1)) * later
                if not available():
                    continue
                if (yield from follow_bridge(item)):
                    changed = True
                    continue
                gap = gaps.get(item.id, {})
                suggestion = gap.get("next_query")
                if ordinary_followup:
                    if (not isinstance(suggestion,str) or not suggestion.strip()
                            or not (_words(suggestion) - LOOKUP_FILLER)):
                        continue
                    text = safe_query(question, suggestion)
                    additions = yield from lookup(item,text)
                    focus = _words(suggestion) - LOOKUP_FILLER
                    subject = _words(item.query) - LOOKUP_FILLER
                    novel = [hit for hit in additions if focus & _words(hit["text"]+" "+hit["path"]+" "+str(hit.get("heading", "")))
                             and subject & _words(hit["text"]+" "+hit["path"]+" "+str(hit.get("heading", "")))
                             and not any(_contains(parent,hit) for parent in cache.values())]
                    if novel and (yield from open_one(item,_retained(item,best),novel)):
                        changed = True
                    continue
                suggestion = suggestion or (best["generation"].get("next_query") if len(items)-len(answered)==1 else "")
                if suggestion:
                    text = safe_query(question, suggestion)
                elif (item.id, item.query) not in searches and item.query != question:
                    text = item.query
                else:
                    text = " ".join(QUERY_FILLER.sub(" ", item.query).split())
                if (yield from navigate(item, text or item.query, best)):
                    changed = True
                    continue
                yield from lookup(item, text)
                plan = None
                if not selected_by_model and mode == "hybrid" and available() >= 2:
                    plan = select_passages(item, pools[item.id])
                    selected_by_model = plan is not None
                selected = []
                novel = []
                if plan:
                    selected = plan["passages"]
                    seen = {_key(hit) for hit in pools[item.id]}
                    for suggestion in plan["queries"][:2]:
                        found = yield from lookup(item, safe_query(question, suggestion))
                        for hit in found:
                            identity = _key(hit)
                            if identity not in seen:
                                seen.add(identity)
                                novel.append(hit)
                        if choose(item,novel,items,matches):
                            break
                retained = _retained(item, best)
                if novel and (yield from open_one(item, retained, novel)):
                    changed = True
                elif selected and (yield from open_one(item, retained, selected)):
                    changed = True
                elif (yield from open_one(item, retained)):
                    changed = True
            reserved = 0
            if followups and not ordinary_followup:
                changed |= (yield from read_pending(followups))
            if not changed and not invalidated and (evidence_epoch is None or
                    evidence_epoch() == best["generation"].get("evidence_epoch", evidence_epoch())):
                break
        window = []
        for item in active_items:
            choices = item.choices
            fresh = [a for a in choices if _key(a) not in presented[item.id]]
            if results and fresh:
                choices = [a for a in choices if a in fresh or any(covers(c, a) for c in best["citations"])]
            window.append(replace(item, choices=choices))
        payload = [it.payload() for it in window]
        active = [a for it in window for a in it.located()]
        sources = [s for s in cache.values() if any(covers(s, a) for a in active)]
        unread = any(choose(it, pools[it.id], items, matches) for it in active_items if it.id not in answered)
        result = yield from answer(sources, evidence_plan=payload, reserve_followup=bool(remaining() and unread))
        if result.get("answer_policy") == "posted-price-records":
            result["evidence_plan"] = {"stop":"documentary_price_check", "items":[
                {**it.payload(),"status":"answered" if n==1 and result["citations"] else "missing"}
                for n,it in enumerate(window)]}
            result["generation"]["plan_coverage"] = [
                {"id":it.id,"question":it.question,"status":"missing" if n==0 or not result["citations"] else "answered",
                 "evidence":[c["evidence_id"] for c in result["citations"]] if n==1 else [],
                 "missing":result["missing"][0] if n==0 or not result["citations"] else ""}
                for n,it in enumerate(window)]
            return result
        role_gaps = {}
        covered = verify(result, window, sources, role_gaps)
        if paired_incomplete:
            covered.clear()
        snapshot = [it.payload() for it in [*window, *items[len(window):]]]
        for entry in snapshot:
            if entry["id"] in role_gaps:
                entry["missing_roles"] = role_gaps[entry["id"]]
        context = {_key(span) for span in result["generation"].get("context", ())}
        for it in window:
            presented[it.id].update(_key(a) for a in it.choices if _key(a) in context)
        results.append((result, snapshot))
        old_claims = len(eligible_claims(results[best_index][0]["generation"]))
        epoch_changed = (len(results)>1 and result["generation"].get("evidence_epoch",0) >
                         results[best_index][0]["generation"].get("evidence_epoch",0))
        if (len(results) == 1 or invalidated or epoch_changed or
                (len(covered), len(eligible_claims(result["generation"]))) > (len(answered), old_claims)):
            best_index, answered = len(results) - 1, covered
        invalidated.clear()
        if len(answered) == len(items):
            break
        pending_ids = {it.id for it in items} - answered
        blocked_ids = {row["id"] for row in result["generation"].get("plan_coverage",[])
                       if row.get("blocking_constraint")=="draft_claim_limit"}
        if pending_ids and pending_ids <= blocked_ids:
            break
        if (not remaining() or not can_verify()
                or result["generation"]["status"] == "review_incomplete"
                or (not unread and result["generation"]["status"] in ("unavailable", "timeout"))):
            break

    best, best_items = results[best_index]
    gen = best["generation"]
    if best_index:
        gen.setdefault("previous_attempts", [])[0:0] = [r["generation"] for r, _ in results[:best_index]]
    if best_index + 1 < len(results):
        gen.setdefault("followup_attempts", []).extend(r["generation"] for r, _ in results[best_index+1:])
    missing = [it for it in items if it.id not in answered]
    best["evidence_plan"] = {
        "items": [{**it, "status": "answered" if it["id"] in answered else "missing"} for it in best_items],
        "stop": ("covered" if not missing else "budget_or_deadline" if not remaining() or not can_verify()
                 else "no_further_verified_answer"),
    }
    final_coverage = {row["id"]:row for row in gen.get("plan_coverage",[])}
    for item, record in zip(items, best["evidence_plan"]["items"]):
        report = final_coverage.get(item.id,{})
        for field in ("blocking_constraint","uncited_roles","unwritten_roles"):
            if report.get(field):
                record[field] = report[field]
        options = choose(item, pools[item.id], items, matches)
        record["unread_candidates"] = sum(row[-1] not in refused and not any(
            parent["path"] == row[2]["path"] and parent["version"] == row[2]["version"]
            and parent["start"] <= row[3] <= row[4] <= parent["end"] for parent in cache.values()
        ) for row in options)
        if record["status"] == "missing":
            record["read_state"] = ("read_unverified" if record.get("blocking_constraint") else
                                    "candidates_unread" if record["unread_candidates"] else
                                    "read_without_support" if item.located() else "no_verified_read")
    if navigation:
        best["evidence_plan"]["section_navigation"] = navigation
    if missing:
        gaps = []
        by_id = {it["id"]: it for it in best_items}
        for item in missing:
            saved = by_id[item.id]
            roles = saved.get("missing_roles", [])
            coverage = next((row for row in gen.get("plan_coverage",[]) if row["id"]==item.id),{})
            if chinese_answer(question):
                detail = "；尚缺" + "、".join("前提" if r=="premise" else "结论" for r in roles) + "的已核验陈述" if roles else ""
                reason = "尚未答全：" + item.question + detail
            else:
                detail = " Missing verified " + ", ".join(roles) + "." if roles else ""
                reason = "Incomplete: " + item.question + detail
            if coverage.get("blocking_constraint") or coverage.get("percentage_check"):
                reason += " " + coverage["missing"]
            gaps.append(reason)
            for report in gen.get("plan_coverage", []):
                if report["id"] == item.id and report["status"] == "answered":
                    report.update(status="missing", missing=reason)
        best["missing"] = list(dict.fromkeys(best["missing"] + gaps))
        best["status"] = "partial" if best["citations"] else "insufficient"
        best["answer"] = "\n".join(gaps) + "\n\n" + best["answer"]
    if "plan_coverage" not in gen:
        gen["plan_coverage"] = [
            {"id": it["id"], "question": it["question"], "status": "missing", "evidence": [],
             "missing": "没有已核对并用于回答该项的原文。" if chinese_answer(question) else "No verified original supports this answer."} for it in best_items
        ]
    return best
