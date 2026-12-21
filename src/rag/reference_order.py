"""Opt-in bounded source-name preference over *already authorized* hybrid candidates."""
import html
import re
import unicodedata

from .sources import digest


def _norm(s):
    s = unicodedata.normalize("NFKC", html.unescape(s)).casefold()
    return " " + " ".join(re.findall(r"[^\W_]+", s)) + " "


def _name(title):
    if not title or len(title) > 256:
        return ""
    key = _norm(re.sub(r"\s+\([^()]+\)\s*$", "", title))
    return key if len(key.strip()) >= 3 and any(c.isalpha() for c in key) else ""


def linked_order(db, ranked, query, sources):
    """Keep first three, reserve at most two following positions for literal references.

    The database is the original read transaction. Never expand the candidate set;
    downstream file/version validation, authorizations and excerpt limits still apply.
    """
    if len(ranked) < 5:
        return ranked
    probes = ranked[:30]
    query_text = _norm(query)
    marks = ",".join("?" for _ in ranked)
    inspect = ",".join("?" for _ in probes)
    rows = db.execute(f"""SELECT id,substr(heading,1,257),
        CASE WHEN id IN ({inspect}) THEN substr(text,1,8192) END
        FROM chunks WHERE id IN ({marks})""", [*probes, *ranked])
    names, bodies = {}, {}
    for cid, title, passage in rows:
        names[cid] = _name(title)
        if passage is not None:
            first, _, rest = passage.partition("\n")
            bodies[cid] = rest if first.startswith("#") else passage
    a, b = ranked[:2]
    anchor, second = names[a], names[b]
    if not anchor or not second:
        return ranked
    left, right = _norm(bodies[a]), _norm(bodies[b])
    from_first, direct, from_second, double, single = [], [], [], [], []
    for cid in ranked[3:]:
        name = names[cid]
        if not name:
            continue
        if name not in anchor and name in left:
            from_first.append(cid)
        elif name not in anchor and name in query_text:
            direct.append(cid)
        elif name not in second and name in right:
            from_second.append(cid)
        elif cid in bodies and anchor not in name:
            text = _norm(bodies[cid])
            if anchor in text:
                (double if second not in anchor and second in text else single).append(cid)
    refs = (from_first + direct + from_second + double + single[:1])[:2]
    if not refs:
        return ranked
    # Never let a stale anchor or a stale promotion reorder the live tail.
    check = ranked[:3] + refs
    marks = ",".join("?" for _ in check)
    versions = db.execute(f"""SELECT d.path, d.version FROM chunks c JOIN docs d ON c.path=d.path
        WHERE c.id IN ({marks})""", check)
    try:
        if any(digest(sources.resolve(p).read_bytes()) != v for p, v in versions):
            return ranked
    except (OSError, ValueError):
        return ranked
    return [*ranked[:3], *refs, *(cid for cid in ranked[3:] if cid not in refs)]
