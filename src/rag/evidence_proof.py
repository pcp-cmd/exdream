"""Stateless proof of current originals and computations on selected spans."""
from dataclasses import asdict, dataclass
from datetime import date
from hashlib import sha256
import json
from pathlib import PurePosixPath
import re

from .scope import FIELDS, compile_scope
from .fact_contract import FACT_SCHEMA, resolve, schema as _schema, array as _array


FORMAT = "evidence-proof-v1"
TOOL = "verify_evidence"
MAX_EVIDENCE = 50
MAX_CHECKS = 20
MAX_PACKET_BYTES = 4 * 1024 * 1024 - 4096
ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}")
DIGEST = re.compile(r"[0-9a-f]{64}")
ISO_DAY = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
STRING = {"type": "string"}
LINE = {"type": "integer", "minimum": 1}
COLUMN = {"type": "integer", "minimum": 0}


_WITNESS_FIELDS = ("id", "path", "version", "start", "end", "text_sha256")
_OPERAND_FIELDS = ("evidence_id", "line", "start_col", "end_col")
_CHECK_FIELDS = ("id", "op", "left", "right")
_REQUIRED = ("scope", "evidence")
_OPTIONAL = ("required_evidence", "checks", "claim", "publication_as_of", "publication_revision", "fact_contract")
_OPERAND_SCHEMA = _schema({"evidence_id": STRING, "line": LINE, "start_col": COLUMN, "end_col": COLUMN})
PROOF_SCHEMA = {
    "name": TOOL,
    "description": "Reopen exact original file revisions and line windows under native scope. "
                   "Optionally resolve facts and run explicitly scoped comparisons on supplied operands. Does not judge free-text meaning.",
    "annotations": {"readOnlyHint": True},
    "inputSchema": _schema({
        "scope": _schema({k: {"oneOf": [STRING, _array(STRING, 64, 1)]}
                          for k in (*FIELDS, "extension")}, ("library",)),
        "evidence": _array(_schema({"id": STRING, "path": STRING, "version": STRING,
                                     "start": LINE, "end": LINE, "text_sha256": STRING}), MAX_EVIDENCE, 1),
        "required_evidence": _array(STRING, MAX_EVIDENCE),
        "checks": _array(_schema({"id": STRING, "op": {"type": "string", "enum": ["date_compare"]},
                                  "left": _OPERAND_SCHEMA, "right": _OPERAND_SCHEMA}), MAX_CHECKS),
        "claim": {"type": "string", "maxLength": 3800},
        "publication_as_of": STRING, "publication_revision": STRING, "fact_contract": FACT_SCHEMA,
    }, _REQUIRED),
}


class DuplicateField(ValueError):
    pass


def strict_json(raw):
    def object_from_pairs(pairs):
        data = dict(pairs)
        if len(data) != len(pairs):
            raise DuplicateField("duplicate JSON field")
        return data

    return json.loads(raw, object_pairs_hook=object_from_pairs)


class Rejected(ValueError):
    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason


def _fields(data, required, optional=(), *, reason="invalid_packet"):
    if type(data) is not dict or not set(required) <= data.keys() <= {*required, *optional}:
        raise Rejected(reason)


def _match(regex, value):
    return type(value) is str and regex.fullmatch(value) is not None


def _bounded_list(value, limit, *, minimum=0, reason="invalid_packet"):
    if type(value) is not list or not minimum <= len(value) <= limit:
        raise Rejected(reason)
    return value


def _day(value, reason):
    if not _match(ISO_DAY, value):
        raise Rejected(reason)
    try:
        return date.fromisoformat(value)
    except ValueError:
        raise Rejected(reason) from None


@dataclass(frozen=True)
class Witness:
    id: str
    path: str
    version: str
    start: int
    end: int
    text_sha256: str

    @classmethod
    def parse(cls, obj):
        _fields(obj, _WITNESS_FIELDS, reason="invalid_evidence")
        row = cls(**obj)
        p = row.path
        if (not _match(ID, row.id) or type(p) is not str or not p or len(p) > 1200
                or "\\" in p or any(ord(c) < 32 or 0xD800 <= ord(c) <= 0xDFFF for c in p)
                or p != p.strip() or p.startswith("/") or any(v in ("", ".", "..") for v in p.split("/"))
                or PurePosixPath(p).as_posix() != p
                or not _match(DIGEST, row.version) or not _match(DIGEST, row.text_sha256)
                or type(row.start) is not int or type(row.end) is not int
                or not 1 <= row.start <= row.end or row.end - row.start + 1 > 5000):
            raise Rejected("invalid_evidence")
        return row

    @property
    def locator(self):
        return self.path, self.version, self.start, self.end

    def open(self, owner, scope, policy, pass_cache):
        try:
            reply = owner.read_source(self.path, start=self.start, end=self.end, expected_version=self.version,
                                      context="lines", scope=scope, _excerpt_pass=pass_cache, **policy)
        except PermissionError:
            raise Rejected("original_scope_denied") from None
        except FileNotFoundError:
            raise Rejected("original_unavailable") from None
        except ValueError as exc:
            if str(exc) == "source revision changed; search again":
                raise Rejected("source_revision_changed") from None
            if str(exc).startswith("publication "):
                raise Rejected("publication_view_changed") from None
            raise Rejected("original_unverified") from None
        except (OSError, RuntimeError):
            raise Rejected("original_unavailable") from None
        if ((reply.get("path"), reply.get("version"), reply.get("start"), reply.get("end")) != self.locator
                or reply.get("library") != owner.library or reply.get("truncated")
                or any(reply.get(key) != value for key, value in policy.items())):
            raise Rejected("original_span_mismatch")
        body = reply.get("text")
        if (type(body) is not str or body.count("\n") != self.end - self.start
                or sha256(body.encode("utf-8")).hexdigest() != self.text_sha256):
            raise Rejected("original_text_mismatch")
        return body


@dataclass(frozen=True)
class Operand:
    evidence_id: str
    line: int
    start_col: int
    end_col: int

    @classmethod
    def parse(cls, obj, witnesses):
        _fields(obj, _OPERAND_FIELDS, reason="invalid_operand")
        arg = cls(**obj)
        if not _match(ID, arg.evidence_id) or arg.evidence_id not in witnesses:
            raise Rejected("missing_operand")
        if (type(arg.line) is not int or type(arg.start_col) is not int or type(arg.end_col) is not int
                or not witnesses[arg.evidence_id].start <= arg.line <= witnesses[arg.evidence_id].end
                or not 0 <= arg.start_col < arg.end_col or arg.end_col - arg.start_col != 10):
            raise Rejected("invalid_operand_span")
        return arg

    def select_day(self, witnesses, bodies):
        line = bodies[self.evidence_id].split("\n")[self.line - witnesses[self.evidence_id].start]
        if self.end_col > len(line):
            raise Rejected("invalid_operand_span")
        return _day(line[self.start_col:self.end_col], "invalid_date")


@dataclass(frozen=True)
class DateComparison:
    id: str
    left: Operand
    right: Operand

    @classmethod
    def parse(cls, obj, witnesses):
        _fields(obj, _CHECK_FIELDS, reason="invalid_check")
        if not _match(ID, obj["id"]) or obj["op"] != "date_compare":
            raise Rejected("invalid_check")
        return cls(obj["id"], Operand.parse(obj["left"], witnesses), Operand.parse(obj["right"], witnesses))

    def evaluate(self, witnesses, bodies):
        a, b = (arg.select_day(witnesses, bodies) for arg in (self.left, self.right))
        return {
            "id": self.id, "op": "date_compare", "order": "lt" if a < b else "gt" if a > b else "eq",
            "verification": "selected_original_spans_only", "left": asdict(self.left), "right": asdict(self.right),
        }


def _policy(owner, packet):
    sent = {f: packet[f] for f in ("publication_as_of", "publication_revision") if f in packet}
    if owner.config.get("publication_registry") is None:
        if sent:
            raise Rejected("publication_view_not_configured")
        return {}
    if len(sent) != 2 or not _match(DIGEST, sent.get("publication_revision")):
        raise Rejected("publication_view_required")
    _day(sent["publication_as_of"], "invalid_publication_date")
    return sent


def _report(reason=None, *, evidence=(), checks=(), **context):
    return {
        "format": FORMAT, "status": "verified_originals" if reason is None else "rejected",
        "originals": "verified" if reason is None else "unverified", "semantic_support": "unresolved",
        "reason": reason, "evidence": list(evidence), "checks": list(checks), **context,
    }


def verify(owner, packet):
    try:
        _fields(packet, _REQUIRED, _OPTIONAL)
        if "claim" in packet and (type(packet["claim"]) is not str or len(packet["claim"]) > 3800):
            raise Rejected("invalid_claim")
        scoped = packet["scope"]
        if type(scoped) is not dict or type(scoped.get("library")) is not str or scoped["library"] != owner.library:
            raise Rejected("conflicting_scope")
        rows = tuple(map(Witness.parse, _bounded_list(packet["evidence"], MAX_EVIDENCE, minimum=1)))
        witnesses = {r.id: r for r in rows}
        if len(witnesses) != len(rows) or len({r.locator for r in rows}) != len(rows):
            raise Rejected("ambiguous_evidence")
        try:
            scope = compile_scope(scoped)
            bounds = {r.id: compile_scope(scope, {"path": r.path}) for r in rows}
            for r in rows:
                compile_scope(scope, {"version": r.version})
        except ValueError:
            raise Rejected("conflicting_scope") from None

        required = _bounded_list(packet.get("required_evidence", []), MAX_EVIDENCE)
        if any(not _match(ID, k) or k not in witnesses for k in required):
            raise Rejected("missing_required_evidence")
        if len(set(required)) != len(required):
            raise Rejected("ambiguous_required_evidence")
        operations = tuple(DateComparison.parse(o, witnesses) for o in _bounded_list(packet.get("checks", []), MAX_CHECKS))
        if len({op.id for op in operations}) != len(operations):
            raise Rejected("ambiguous_check")
        policy = _policy(owner, packet)
        by_path = sorted(rows, key=lambda row: row.path)
        pass_cache = {}
        bodies = {r.id: r.open(owner, bounds[r.id], policy, pass_cache) for r in by_path}
        pass_cache.clear()
        results = [op.evaluate(witnesses, bodies) for op in operations]
        fact = {"fact_readiness": resolve(packet["fact_contract"], bodies)} if "fact_contract" in packet else {}
        if policy:
            try:
                owner.publication_status(scope=scope, evidence=[
                    {"path": r.path, "version": r.version, "start": r.start, "end": r.end,
                     "text_sha256": r.text_sha256} for r in by_path], **policy)
            except (OSError, RuntimeError, ValueError):
                raise Rejected("publication_view_unverified") from None
        else:
            for r in by_path:
                if r.open(owner, bounds[r.id], policy, pass_cache) != bodies[r.id]:
                    raise Rejected("original_changed_during_verification")
        return _report(evidence=map(asdict, rows), checks=results, scope=scope, **policy, **fact)
    except Rejected as exc:
        return _report(reason=exc.reason)
