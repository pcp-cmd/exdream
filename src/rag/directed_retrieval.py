"""Session-bound, local-only continuation of an explicitly scoped hybrid search."""
from collections import OrderedDict
from dataclasses import dataclass
from hashlib import file_digest, sha256
from secrets import token_urlsafe
from threading import Lock
import json

from .scope import compile_scope
from .sources import is_markdown, wiki_uses


def _difference(lo, hi, prior):
    """Inclusive ranges; subtract the union, not just the last opened chunk."""
    for left, right in sorted(prior):
        if right < lo:
            continue
        if left > hi:
            break
        if lo < left:
            yield lo, left - 1
        lo = max(lo, right + 1)
    if lo <= hi:
        yield lo, hi


class Coverage:
    """Server-owned physical coordinates. Never store text returned to the external reader."""
    def __init__(self):
        self.versions = {}
        self.spans = {}

    def remember(self, rows):
        for row in rows:
            path, version = row["path"], row["version"]
            if self.versions.setdefault(path, version) != version:
                raise ValueError("source revision changed; start a new search")
            spans = self.spans.setdefault(path, [])
            spans.append((row["start"], row["end"]))
            merged = []
            for lo, hi in sorted(spans):
                if merged and lo <= merged[-1][1] + 1:
                    merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
                else:
                    merged.append((lo, hi))
            self.spans[path] = merged

    def novel(self, row, page, room):
        path, version, lo, hi = (row[k] for k in ("path","version","start","end"))
        previous = self.versions.get(path, version)
        if previous != version:
            raise ValueError("source revision changed; start a new search")
        prior = list(self.spans.get(path, ()))
        prior.extend((r["start"],r["end"]) for r in page if (r["path"],r["version"]) == (path,version))
        lines = None
        for start, end in _difference(lo, hi, prior):
            if room <= 0:
                break
            if (start, end) == (lo, hi):
                yield row
            else:
                if lines is None:
                    lines = row["text"].split("\n")
                    if len(lines) != hi-lo+1:
                        raise ValueError("source text does not match its coordinates")
                    # Clipping can remove the start of a fence or comment. Parse before slicing.
                    uses = tuple(wiki_uses(lines, strict=is_markdown(path)))
                text = "\n".join(lines[start-lo:end-lo+1])
                if not text.strip():
                    continue  # A separator is not a new evidence window.
                yield dict(row, start=start, end=end, text=text,
                           links=list(dict.fromkeys(t for i,t in uses if start <= lo+i <= end)))
            room -= 1

    def revalidate(self, sources):
        # The index catches syncs, this catches changes to delivered originals before re-index.
        for path, expected in self.versions.items():
            with sources.resolve(path).open("rb") as source:
                if file_digest(source, "sha256").hexdigest() != expected:
                    raise ValueError("previously delivered source changed; start a new search")


@dataclass(frozen=True)
class Reading:
    scope_json: str
    corpus_pin: tuple
    generation: int
    as_of: str | None
    publication: str | None
    coverage: Coverage
    # External read receipts can suppress duplicate text, but do not prove this tool delivered it.
    returned: Coverage | None
    # Only open_evidence_task binds an immutable goal and a server-owned progress ledger.
    task: object | None = None


class DirectedSearch:
    """Cursors live in one Knowledge/MCP session; they expire on rotation, eviction or restart."""
    def __init__(self, owner):
        self.owner = owner
        self.sessions = OrderedDict()
        self.lock = Lock()

    def _corpus_pin(self):
        source = self.owner.sources
        db = self.owner.database
        stat = db.stat()
        return (self.owner.library, str(source.root), tuple(sorted(source.extensions)),
                str(db.resolve()), stat.st_dev, stat.st_ino)

    def _issue(self, state):
        key = token_urlsafe(24)
        with self.lock:
            self.sessions[key] = state
            if len(self.sessions) > 128:  # Memory bound, not a question/hop budget.
                self.sessions.popitem(last=False)
        return key

    def open(self, query, scope, limit, publication_as_of, publication_revision, *, task=None):
        if not isinstance(scope, dict) or scope.get("library") != self.owner.library:
            raise ValueError("an explicit original scope including the configured library is required")
        bounds = compile_scope(scope)
        pin = self._corpus_pin()
        result = self.owner.search(query, mode="hybrid", limit=limit, scope=bounds,
                                   publication_as_of=publication_as_of, publication_revision=publication_revision)
        if self._corpus_pin() != pin:
            raise ValueError("corpus or source permissions changed; start a new search")
        state = Reading(json.dumps(bounds, sort_keys=True), pin, result["generation"],
                        result.get("publication_as_of"), result.get("publication_revision"), Coverage(),
                        Coverage() if self.owner.config.get("experimental_anchor_request") is True or task is not None else None,task)
        state.coverage.remember(result["results"])
        if state.returned is not None:
            state.returned.remember(result["results"])
        result["continuation"] = self._issue(state)
        return result

    def _record_opened(self, state, receipts):
        """Optional: verify exact ranges from independent read_source calls before suppressing them."""
        if not isinstance(receipts, list) or len(receipts) > 64:
            raise ValueError("expected at most 64 opened-source receipts per request")
        scope = json.loads(state.scope_json)
        cache = {}
        for r in receipts:
            if not isinstance(r, dict) or set(r) != {"path","version","start","end","text_sha256"}:
                raise ValueError("invalid opened-source receipt")
            path = r["path"]
            if not isinstance(path,str) or not isinstance(r["version"],str) or state.coverage.versions.get(path) != r["version"]:
                raise PermissionError("opened receipt must refer to a previously delivered source revision")
            src = self.owner.read_source(path, start=r["start"], end=r["end"], expected_version=r["version"],
                                         scope=scope, publication_as_of=state.as_of,
                                         publication_revision=state.publication, _excerpt_pass=cache)
            if ((src["start"],src["end"]) != (r["start"],r["end"])
                    or sha256(src["text"].encode()).hexdigest() != r["text_sha256"]):
                raise ValueError("opened receipt does not match original lines")
            state.coverage.remember([src])

    def _take(self, token, *, guarded=False):
        if not isinstance(token, str) or len(token) != 32:
            raise ValueError("invalid continuation")
        # Consume once under lock. A concurrent/replayed call cannot re-emit previous evidence.
        with self.lock:
            state = self.sessions.get(token)
            if state is None:
                raise ValueError("unknown or consumed continuation; start a new search")
            if guarded != (state.task is not None):
                # Leave a legitimate token live when its owner accidentally uses the wrong API.
                raise ValueError("wrong continuation family; use the matching task or legacy tool")
            del self.sessions[token]
        if state.corpus_pin != self._corpus_pin():
            raise ValueError("corpus or source permissions changed; start a new search")
        return state

    def more(self, query, token, limit, opened=None):
        if type(limit) is not int or not 1 <= limit <= 3:
            raise ValueError("a supplement may return one to three new windows")
        if not isinstance(query, str) or not query.strip() or len(query)>4000:
            raise ValueError("a nonempty gap query of at most 4000 characters is required")
        state = self._take(token)
        return self._resume(query, state, limit, opened)

    def _resume(self, query, state, limit, opened=None, *, issue=True):
        if opened is not None:
            self._record_opened(state, opened)
        result = self.owner._search(query, mode="hybrid", limit=limit, scope=json.loads(state.scope_json),
                                    publication_as_of=state.as_of, publication_revision=state.publication,
                                    _reading=state)
        if (result.get("publication_as_of"),result.get("publication_revision")) != (state.as_of,state.publication):
            raise ValueError("publication changed; start a new search")
        state.coverage.remember(result["results"])
        if state.returned is not None:
            state.returned.remember(result["results"])
        state.coverage.revalidate(self.owner.sources)
        self.owner._publication_view(state.as_of, state.publication)
        if state.corpus_pin != self._corpus_pin():
            raise ValueError("corpus or source permissions changed; start a new search")
        if issue:
            result["continuation"] = self._issue(state)
        result["new_windows"] = len(result["results"])
        result["supplement_status"] = "new_windows" if result["results"] else "no_new_window_in_ranked_pool"
        return result
