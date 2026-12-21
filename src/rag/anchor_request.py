"""Evidence-bound search planning. Pure, no IO, no model, no authority to search.
Host supplies only original rows delivered to this reader at its pinned revision and scope.
Any real retrieval still goes through the owner's original scope and live-state checks.
"""
import unicodedata

MAX_QUERY = 4000              # The frozen search API's own query limit.
MAX_QUOTE = 12000             # Bounded verification payload; never truncate evidence.
MAX_ANCHORS = 16              # Wire bound; not a retrieval or reasoning-hop budget.
_FIELDS = {"path", "version", "start", "end", "quote", "entity"}


def _out(status, action, query=None):
    return {"status": status, "query": query, "action": action}


def _text(value, cap, *, line=False):
    if not isinstance(value, str) or not value.strip() or len(value) > cap:
        return False
    return not any((ord(c) < 32 and c not in ("\n", "\t")) or
                   (line and c in "\n\t") or ord(c) == 127 for c in value)


def _range(a, b):
    return type(a) is int and type(b) is int and 1 <= a <= b


def _word(c):
    """Bound alphabetic/digit IDs without treating unsegmented CJK as one word."""
    if not c:
        return False
    # Interoperates with unspaced Chinese text: 项目A4的…; CJK entity segmentation
    # and semantic coreference are the external reader's job, not a local model.
    category = unicodedata.category(c)
    if category == "Pc" or category[0] in "MN":
        return True
    if category[0] != "L":
        return False
    # Width is NOT script: the fullwidth Latin letter Ａ and fullwidth digit ２
    # are parts of an identifier just like A and 2. No offset-changing normalization.
    return not unicodedata.name(c, "").startswith(("CJK UNIFIED IDEOGRAPH-",
        "CJK COMPATIBILITY IDEOGRAPH-", "HIRAGANA LETTER ", "KATAKANA LETTER ", "HANGUL SYLLABLE "))


def _literal_at(s, word, pos):
    before = s[pos - 1] if pos else ""
    j = pos + len(word)
    after = s[j] if j < len(s) else ""
    # A hyphen with word characters on both sides belongs to the same printed ID.
    # A standalone dash or an ordinary punctuation boundary does not.
    hyphens = "-‐‑﹣－"
    prev = _word(before) or (pos >= 2 and before in hyphens and _word(s[pos - 2]))
    following = _word(after) or (j + 1 < len(s) and after in hyphens and _word(s[j + 1]))
    return not ((prev and _word(word[0])) or (_word(word[-1]) and following))


def _positions(s, needle):
    i = s.find(needle)
    while i != -1:
        yield i
        i = s.find(needle, i + 1)


def _bridge(request):
    if not _text(request.get("query"), MAX_QUERY):
        return _out("invalid_request", "provide_original_question")
    if not _text(request.get("missing_relation"), MAX_QUERY, line=True):
        return _out("needs_relation", "specify_one_missing_fact_or_relation")
    anchors = request.get("anchors")
    if type(anchors) is not list or len(anchors) > MAX_ANCHORS:
        return _out("invalid_request", "provide_bounded_anchor_list")
    if not anchors:
        return _out("needs_anchor", "read_or_cite_a_delivered_source_or_choose_direct")
    unique = {}
    for a in anchors:
        if (type(a) is not dict or set(a) != _FIELDS or
            not _text(a["path"], 4096, line=True) or not _text(a["version"], 512, line=True) or
            not _text(a["entity"], MAX_QUERY, line=True) or a["entity"] != a["entity"].strip() or
            not _text(a["quote"], MAX_QUOTE) or not _range(a["start"], a["end"])):
            return _out("invalid_request", "supply_exact_entity_quote_and_coordinates")
        q = a["quote"].split("\n")
        if len(q) != a["end"] - a["start"] + 1 or not q[0].strip() or not q[-1].strip():
            return _out("quote_mismatch", "copy_exact_quote_with_its_actual_line_range")
        # Coalesce byte-identical duplicate submissions only. Same spelling in two
        # sources does not imply identity; never elect the first proposed bridge.
        key = tuple(a[k] for k in ("entity", "path", "version", "start", "end", "quote"))
        unique[key] = a
    if len(unique) != 1:
        return _out("ambiguous", "resolve_competing_evidence_then_propose_one_bridge")
    return next(iter(unique.values()))


def _lines(a, delivered):
    """Collect the cited coordinates only; never concatenate around missing lines."""
    path, version, lo, hi = (a[k] for k in ("path", "version", "start", "end"))
    lines = {}
    for row in delivered:
        if not isinstance(row, dict):
            return _out("invalid_evidence", "host_must_supply_delivered_original_rows")
        if row.get("path") != path:
            continue
        if row.get("version") != version:
            return _out("stale_version", "reopen_current_authorized_revision")
        left, right, text = (row.get(k) for k in ("start", "end", "text"))
        if not _range(left, right) or not isinstance(text, str):
            return _out("invalid_evidence", "refresh_host_delivery_receipts")
        if right < lo or left > hi:
            continue
        parts = text.split("\n")
        if len(parts) != right - left + 1:
            return _out("invalid_evidence", "refresh_host_delivery_receipts")
        for i in range(max(left, lo), min(right, hi) + 1):
            value = parts[i - left]
            if lines.setdefault(i, value) != value:
                return _out("invalid_evidence", "refresh_host_delivery_receipts")
    if len(lines) != hi - lo + 1:
        return _out("anchor_not_delivered", "cite_only_lines_received_in_this_session")
    return "\n".join(lines[i] for i in range(lo, hi + 1))


def plan_supplement(request, delivered):
    """Return {status, query, action}; only 'ready' authorizes *planning* a search.

    The caller is responsible for semantic selection of all plausible bridge
    candidates and for the missing relation. A ready anchor proves the literal
    entity and its coordinates were delivered, NOT a world fact or an ACL grant.
    Direct/sufficient never materialize delivered, and invalid paths are not opened.
    """
    if type(request) is not dict:
        return _out("invalid_request", "send_a_typed_supplement_request")
    mode = request.get("mode")
    if mode == "direct":
        if set(request) == {"mode", "query"} and _text(request["query"], MAX_QUERY):
            return _out("ready", "search_direct", request["query"])
        return _out("invalid_request", "send_only_mode_and_direct_query")
    if mode == "sufficient":
        if set(request) == {"mode"} or (set(request) == {"mode", "query"} and _text(request["query"], MAX_QUERY)):
            return _out("sufficient", "stop_no_retrieval")
        return _out("invalid_request", "send_sufficient_without_search_parameters")
    if mode != "anchored" or not set(request) <= {"mode", "query", "missing_relation", "anchors"}:
        return _out("invalid_request", "send_anchored_direct_or_sufficient_without_scope_or_answers")
    a = _bridge(request)
    if "status" in a:
        return a
    segment = _lines(a, delivered)
    if isinstance(segment, dict):
        return segment
    q, e = a["quote"], a["entity"]
    qp = segment.find(q)
    if qp < 0:
        return _out("quote_mismatch", "copy_exact_quote_with_its_actual_line_range")
    if segment.find(q, qp + 1) != -1:
        return _out("ambiguous", "quote_more_context_to_identify_one_passage")
    hits = (i for i in _positions(q, e) if _literal_at(segment, e, qp + i))
    if next(hits, None) is None:
        return _out("entity_mismatch", "cite_the_entity_verbatim_in_the_delivered_quote")
    if next(hits, None) is not None:
        return _out("ambiguous", "quote_the_single_relevant_entity_occurrence")
    relation = request["missing_relation"].strip()
    if relation == e:
        return _out("needs_relation", "state_what_is_unknown_about_the_entity")
    # Use reader's missing fact, NOT its original potentially pronoun-only question.
    # Avoid giving the entity extra ranking weight if it is already in the relation.
    query = relation if any(_literal_at(relation, e, p) for p in _positions(relation, e)) else f"{e} {relation}"
    if len(query) > MAX_QUERY:
        return _out("invalid_request", "shorten_missing_relation_without_truncating_the_entity")
    return _out("ready", "search_anchored", query)
