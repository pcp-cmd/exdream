"""Exact, maintainer-enrolled FAQ answers. All reads go through the publication gate."""
from hashlib import sha256
import base64
import json
from pathlib import Path
import subprocess
import tempfile

from .publication_view import day_arg



def digest(value):
    return sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                             allow_nan=False, separators=(",", ":")).encode()).hexdigest()


def snapshot(pin):
    return digest([pin.library, pin.coverage, pin.revision, pin.eligible])


def verify(packet, signature, public, expected_key):
    if (len(packet) > 4_000_000 or len(public) > 8192 or len(signature) > 1024
            or sha256(public).hexdigest() != expected_key):
        raise ValueError("Untrusted FAQ signing key or oversized packet")
    with tempfile.TemporaryDirectory() as directory:
        folder = Path(directory)
        for name, data in (("key",public), ("packet",packet), ("sig",signature)):
            (folder/name).write_bytes(data)
        subprocess.run(["openssl","pkeyutl","-verify","-pubin","-inkey",str(folder/"key"),"-rawin",
                        "-in",str(folder/"packet"),"-sigfile",str(folder/"sig")],
                       capture_output=True, check=True, timeout=3)


def select(config, request, pin):
    record = config.get("maintainer_faq")
    if (not config.get("_publication_config_guard") or not isinstance(record, dict)
            or not config.get("maintainer_key_sha256") or request.get("source") or request.get("scope")
            or request.get("previous") or config.get("scope_adapter")
            or request.get("mode", "auto") not in ("auto", "hybrid")):
        return None
    try:
        raw = record["packet"].encode()
        if len(raw) > 4_000_000:
            return None
        packet = json.loads(raw)
        if packet["schema"] != "maintainer-faq-v1" or packet["library"] != pin.library:
            return None
        cards = [c for c in packet["entries"] if c["question"] == request["question"]]
        if len(cards) != 1:
            return None
        card = cards[0]
        if (card["view"] != snapshot(pin) or not day_arg(card["from"]) <= pin.as_of < day_arg(card["until"])
                or (card["path"], card["version"]) not in pin.eligible):
            return None
        verify(raw, base64.b64decode(record["signature"], validate=True),
               record["public_key"].encode(), config["maintainer_key_sha256"])
        return card
    except (AttributeError, KeyError, TypeError, ValueError, OSError, subprocess.SubprocessError):
        return None


def read_answer(card, request):
    from .publication_gate import Unverified
    path, version, line = card["path"], card["version"], card["line"]
    locator = dict(path=path, version=version)
    hit = yield dict(tool="search", arguments=dict(query="", mode="metadata", limit=1, scope=locator))
    if not any((r["path"], r["version"]) == (path, version) for r in hit.get("results", [])):
        raise Unverified
    args = dict(path=path, expected_version=version, start=line, end=line, scope=locator)
    row = yield dict(tool="read_source", arguments=args)
    if (row.get("text"), row.get("start"), row.get("end")) != (card["answer"], line, line):
        raise Unverified
    cite = {k: row[k] for k in ("library", "path", "version", "start", "end", "text")}
    cite["label"] = path
    answer = card["answer"]
    return dict(status="evidence", answer=f"{answer} [1]\n\n[1] {path} L{line} · {version[:12]}",
                citations=[cite], missing=[], requested_mode=request.get("mode", "auto"),
                trace=[dict(tool="search", mode="metadata"), dict(tool="read_source", arguments=args)],
                answer_policy="maintainer-faq-v1",
                generation=dict(status="maintainer_faq", calls=[], claims=[
                    dict(text=answer, sources=[1], citation_status="verified")]))
