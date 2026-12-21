"""Decide when to stop *retrieval*, not whether a final answer is factually certified.

Requires frozen sibling anchor_request (sha256 32c1401d...f444e8). No I/O or model.
The host pins a question/decomposition to one authorized live reading session; the
same external reader inspects semantics. Delivered evidence and history are host inputs.
"""
from collections import defaultdict
import unicodedata
from math import isfinite

if __package__:
    from .anchor_request import MAX_QUERY, MAX_QUOTE, _lines, _range, _text, plan_supplement
else:
    from anchor_request import MAX_QUERY, MAX_QUOTE, _lines, _range, _text, plan_supplement

MAX_ATOMS = 64
MAX_CITATIONS = 16
CITATION_FIELDS = {"path", "version", "start", "end", "quote"}
META_FIELDS = {"round", "edition"}
UNCERTAIN = {"located", "conflict", "uncertain"}


def _decision(kind, reason, action, atom=None, query=None):
    return {"decision": kind, "reason": reason, "atom_id": atom, "query": query, "action": action}


def _review(reason, action, atom=None):
    return _decision("REVIEW", reason, action, atom)


def _id(s):
    return _text(s, 128, line=True) and s == s.strip()


def _substantive(s):
    # IDs, numbers, CJK and mathematical/currency/diagram glyphs can be real
    # targets. Bare punctuation, whitespace and ellipses don't describe a fact.
    return isinstance(s, str) and any(c.isalnum() or unicodedata.category(c) in ("Sm", "Sc", "So") for c in s)


def _wire_query(s):
    # Applied to the FIRST ACTUAL v3 dispatch too. Never assume an embedder maps
    # two raw inputs to the same vector. Keep internal space, case and Unicode.
    return s.strip(" \t\n\r")


def validate_goal(goal):
    """Validate immutable server-owned task definition; raise ValueError on failure."""
    if (type(goal) is not dict or not set(goal) <= {"id", "question", "atoms", "required_metadata"}
            or not _id(goal.get("id")) or not _text(goal.get("question"), MAX_QUERY)):
        raise ValueError("invalid pinned goal: id, question and atoms are required")
    atoms = goal.get("atoms")
    if type(atoms) is not list or not 1 <= len(atoms) <= MAX_ATOMS:
        raise ValueError("invalid goal: provide between 1 and 64 required atomic facts")
    ids = set()
    for atom in atoms:
        if (type(atom) is not dict or set(atom) != {"id", "need"} or not _id(atom["id"])
                or atom["id"] in ids or not _text(atom["need"], MAX_QUERY) or not _substantive(atom["need"])):
            raise ValueError("invalid goal: each required fact needs a distinct id and a specific fact to establish")
        ids.add(atom["id"])
    meta = goal.get("required_metadata", {})
    if (type(meta) is not dict or not set(meta) <= META_FIELDS
            or any(not _text(v, 1200, line=True) for v in meta.values())):
        raise ValueError("invalid goal: bind single canonical edition/round strings only")


def _claim_value(value):
    # Zero and false are not missing answers. Do not require a derived answer
    # to appear verbatim in a quote; validating the answer is not this layer's job.
    return (_text(value, 12000) or type(value) in (int, bool) or
            (type(value) is float and isfinite(value)))


def _valid_ref(c):
    if (type(c) is not dict or set(c) != CITATION_FIELDS or
            not _text(c["path"], 4096, line=True) or not _text(c["version"], 512, line=True)
            or not _range(c["start"], c["end"]) or not _text(c["quote"], MAX_QUOTE)):
        return False
    lines = c["quote"].split("\n")
    return len(lines) == c["end"] - c["start"] + 1 and lines[0].strip() and lines[-1].strip()


def _reports(goal, report):
    if type(report) is not dict or not set(report) <= {"goal_id", "atoms", "gap"}:
        return _review("invalid_report", "send_only_goal_slots_and_an_optional_gap")
    if report.get("goal_id") != goal["id"]:
        return _review("wrong_goal", "use_the_current_host_goal")
    claims = report.get("atoms")
    if type(claims) is not list or len(claims) != len(goal["atoms"]):
        return _review("incomplete_coverage", "report_every_frozen_atom_once")
    by_id = {}
    for claim in claims:
        if type(claim) is not dict or not _id(claim.get("id")) or claim["id"] in by_id:
            return _review("invalid_atom", "report_each_frozen_atom_once")
        by_id[claim["id"]] = claim
    required = [a["id"] for a in goal["atoms"]]
    if set(required) != set(by_id):
        return _review("atom_set_changed", "keep_all_original_facts_under_their_pinned_ids")
    supported, missing = {}, []
    for aid in required:
        claim = by_id[aid]
        state = claim.get("state")
        if type(state) is not str:
            return _review("invalid_state", "mark_the_evidence_state_explicitly", aid)
        if state in UNCERTAIN:
            return _review(state, {"located":"inspect_what_the_passage_actually_supports",
                                   "conflict":"resolve_conflicting_evidence_before_stopping",
                                   "uncertain":"resolve_or_mark_a_specific_fact_missing"}[state], aid)
        if state == "missing":
            if set(claim) != {"id", "state"}:
                return _review("invalid_missing", "put_a_missing_fact_search_in_gap_not_a_claim", aid)
            missing.append(aid)
            continue
        if state != "supported" or set(claim) != {"id", "state", "value", "basis", "citations"}:
            return _review("unsupported_claim", "specify_value_semantic_assessment_and_citations", aid)
        if claim["basis"] != "reader_checked" or not _claim_value(claim["value"]):
            return _review("semantic_assessment_needed", "same_reader_must_assess_support_not_just_locate_text", aid)
        refs = claim["citations"]
        if type(refs) is not list or not 1 <= len(refs) <= MAX_CITATIONS or not all(map(_valid_ref, refs)):
            return _review("invalid_citations", "cite_actual_delivered_lines_for_this_fact", aid)
        supported[aid] = refs
    return supported, missing


def _meta_ok(c, rows, expected):
    # Rank context or an unrelated line in an anthology is not this witness.
    # If two receipts overlap the cited lines they must agree about this scope.
    if not expected:
        return True
    for r in rows:
        if r.get("version") != c["version"] or not _range(r.get("start"), r.get("end")):
            continue  # exact-version/coordinate integrity is checked by _lines
        if r["end"] < c["start"] or c["end"] < r["start"]:
            continue
        if any(r.get(k) != v for k, v in expected.items()):
            return False
        conflicts = r.get("metadata_conflicts") or []
        if (not isinstance(conflicts, list) or
                any(not isinstance(item, dict) or item.get("field") in expected for item in conflicts)):
            return False
    return True


def _witness(c, rows, meta):
    if not _meta_ok(c, rows, meta):
        return "metadata_mismatch"
    segment = _lines(c, rows)  # frozen v2 exact line/version/coverage and contradictory-byte checks
    if isinstance(segment, dict):
        return segment["status"]
    pos = segment.find(c["quote"])
    if pos < 0:
        return "quote_mismatch"
    if segment.find(c["quote"], pos + 1) != -1:
        return "ambiguous_quote"
    return None


def _empty_attempts(attempts, frontier, ids):
    """An exhausted *query at one delivered frontier*, never the entire repository."""
    blocked = set()
    for r in attempts:
        if (not isinstance(r, dict) or not _id(r.get("atom_id")) or r["atom_id"] not in ids or
                not _text(r.get("query"), MAX_QUERY) or type(r.get("frontier")) is not int or
                not 0 <= r["frontier"] <= frontier or type(r.get("new_windows")) is not int or r["new_windows"] < 0):
            raise ValueError("invalid host attempt")
        if r["frontier"] == frontier and r["new_windows"] == 0:
            blocked.add((r["atom_id"], _wire_query(r["query"])))
    return blocked


def decide_evidence(goal, report, delivered, *, frontier=0, attempts=()):
    """Pure state transition. Only SEARCH has a query and authorizes *planning* a search.

    goal.id belongs to the active host session (never reused across readers/editions).
    delivered: one-pass iterable of raw, previously delivered rows that are still
    authorized under its pinned corpus/ACL/publication. Do not pass caller "receipts".
    attempts/frontier: host-only data scoped to this goal and corpus. Never use a
    count of attempts as a substitute for exhausted evidence or a fixed hop limit.
    """
    try:
        validate_goal(goal)
    except ValueError:
        return _review("invalid_goal", "reopen_with_a_nonempty_locked_question_and_facts")
    if type(frontier) is not int or frontier < 0:
        return _review("invalid_frontier", "reopen_the_authorized_reading_session")
    summary = _reports(goal, report)
    if isinstance(summary, dict):
        return summary
    supported, missing = summary
    # All bound facts supported -> verify witnesses and stop, even if the reader
    # left a stale proposed search attached. A plan is not an evidence obligation.
    gap = report.get("gap")
    has_gap = bool(missing) and gap is not None
    if has_gap:
        if (type(gap) is not dict or set(gap) != {"atom_id", "request"} or
                not _id(gap.get("atom_id")) or gap["atom_id"] not in missing or
                type(gap.get("request")) is not dict or gap["request"].get("mode") not in ("anchored", "direct")):
            return _review("invalid_gap", "target_one_registered_missing_fact_without_changing_scope")
    request = gap["request"] if has_gap else {}
    if has_gap:
        target = request.get("missing_relation") if request["mode"] == "anchored" else request.get("query")
        if not _substantive(target):
            return _review("need_concrete_search", "describe_a_missing_fact_not_just_punctuation", gap["atom_id"])
    # The frozen coverage gate may receive a one-shot lazy iterator. Materialize
    # only paths used by well-formed evidence claims/anchor references; never open paths.
    paths = {c["path"] for refs in supported.values() for c in refs}
    proposals = request.get("anchors")
    if request.get("mode") == "anchored" and type(proposals) is list and len(proposals) <= 16:
        paths.update(a["path"] for a in proposals if type(a) is dict and _text(a.get("path"),4096,line=True))
    rows = defaultdict(list)
    if paths:
        for r in delivered:
            if not isinstance(r, dict) or not isinstance(r.get("path"), str):
                return _review("invalid_evidence", "refresh_host_delivery_receipts")
            if r["path"] in paths:
                rows[r["path"]].append(r)
    meta = goal.get("required_metadata", {})
    for aid, refs in supported.items():
        for c in refs:
            reason = _witness(c, rows[c["path"]], meta)
            if reason:
                return _review(reason, "recheck_permitted_edition_revision_and_actual_original_lines", aid)
    if not missing:
        return _decision("STOP", "required_evidence_checked", "stop_search_same_reader_may_answer")
    try:
        blocked = _empty_attempts(attempts, frontier, {a["id"] for a in goal["atoms"]})
    except (TypeError, ValueError):
        return _review("invalid_history", "refresh_host_owned_attempts")
    if not has_gap:
        # No new angle declared. Only emit NO_PROGRESS when each outstanding
        # fact actually had a dry query on this exact delivered frontier.
        if all(any(k[0] == aid for k in blocked) for aid in missing):
            return _decision("NO_PROGRESS", "no_new_angle_after_empty_search",
                             "report_missing_evidence_or_propose_a_different_search", missing[0])
        return _review("need_concrete_search", "choose_one_missing_fact_and_a_concrete_search", missing[0])
    aid = gap["atom_id"]
    if request["mode"] == "anchored" and type(proposals) is list:
        for a in proposals:
            if (isinstance(a, dict) and _valid_ref({k:a.get(k) for k in CITATION_FIELDS}) and
                    not _meta_ok(a, rows[a["path"]], meta)):
                return _review("metadata_mismatch", "use_originals_from_the_locked_edition_or_round", aid)
    plan = plan_supplement(request, (r for rr in rows.values() for r in rr))
    if plan["status"] != "ready":
        return _review(plan["status"], plan["action"], aid)
    query = _wire_query(plan["query"])
    # Same sendable query -> same retrieval, even if the anchor, requested atom
    # or direct/anchored route is relabelled. NO_PROGRESS is not proof of absence.
    if any(q == query for _, q in blocked):
        return _decision("NO_PROGRESS", "same_gap_same_query_empty_at_this_frontier",
                         "try_a_genuinely_different_angle_or_report_unresolved", aid)
    return _decision("SEARCH", "specific_required_fact_missing", plan["action"], aid, query)
