"""Resolve paths relative to the trusted deployment configuration."""
from hashlib import sha256
import ipaddress
import json
import re
from pathlib import Path
from urllib.parse import urlsplit


def local_endpoint(value):
    url = urlsplit(value)
    if (url.scheme != "http" or url.username or url.password or url.query or url.fragment
            or url.path not in ("", "/") or not url.port
            or not ipaddress.ip_address(url.hostname or "").is_loopback):
        raise ValueError("endpoint must be a numeric loopback HTTP address with a port")
    return value.rstrip("/")


def load_config(path):
    origin = Path(path).absolute()
    path = origin.resolve(strict=True)
    raw = path.read_bytes()
    config = json.loads(raw.decode("utf-8-sig"))
    config.pop("_publication_config_guard",None)
    if config.get("publication_registry") is not None:
        config["_publication_config_guard"]=(str(origin),sha256(raw).hexdigest())
    def resolve(value):
        return str((path.parent / value).resolve())
    if not re.fullmatch(r"[\w.-]{1,80}", config["library"]) or config["library"] in (".", ".."):
        raise ValueError("invalid library identifier")
    for name in ("vault", "state"):
        if not config[name]:
            raise ValueError(f"missing {name}")
        config[name] = resolve(config[name])
    vault, state = map(Path, (config["vault"], config["state"]))
    if not vault.is_dir() or state.is_relative_to(vault) or vault.is_relative_to(state):
        raise ValueError("vault must exist and be separate from the state directory")
    if "offline_context" in config:
        from .contextual import mode
        oc=config["offline_context"]
        if not isinstance(oc,dict):raise ValueError("offline_context must be an object")
        if set(oc)-{"mode","snapshot"}:raise ValueError("unknown offline_context setting")
        if mode(config)!="off":
            if not isinstance(oc.get("snapshot"),str) or not oc["snapshot"].strip():raise ValueError("a separate context snapshot is required")
            oc["snapshot"]=resolve(oc["snapshot"])
            if Path(oc["snapshot"]).is_relative_to(vault):raise ValueError("store backgrounds outside originals")
    if config.get("scope_adapter") not in (None, "round_archive"):
        raise ValueError("unknown scope adapter")
    config.setdefault("extensions", [".md", ".txt", ".csv", ".tsv", ".json"])
    emb = config["embedding"]
    for name in ("model", "binary"):
        if emb.get(name):
            emb[name] = resolve(emb[name])
    emb["endpoint"] = local_endpoint(emb.get("endpoint", "http://127.0.0.1:18641"))
    if "index_endpoint" in emb:
        emb["index_endpoint"] = local_endpoint(emb["index_endpoint"])
    for flag in ("experimental_middle_order","section_evidence", "typed_locator_review", "named_exception_reader",
                 "qualified_expense_policy", "section_field_answers", "citation_verification"):
        if type(config.get(flag, False)) is not bool:
            raise ValueError(f"{flag} must be a boolean")
    planner = config.get("local_planner")
    if planner and planner.get("provider", "loopback") not in {"loopback", "workbuddy"}:
        raise ValueError("unknown answer provider")
    if planner and planner.get("provider") == "workbuddy":
        from .workbuddy import authorize
        authorize(planner, config["library"], vault, path.parent)
    if planner and type(planner.get("citation_verification", False)) is not bool:
        raise ValueError("citation_verification must be a boolean")
    if planner and "model_file" in planner:
        planner["model_file"] = resolve(planner["model_file"])
        planner["binary"] = resolve(planner["binary"]) if planner.get("binary") else emb["binary"]
        if not re.fullmatch(r"[0-9a-f]{64}", planner.get("sha256","")):
            raise ValueError("managed answer model requires its expected sha256")
        if not 2048 <= int(planner.get("context_size",16384)) <= 131072:
            raise ValueError("invalid answer model context size")
    config.setdefault("harness", "python")
    config.setdefault("timeout", 40)
    config.setdefault("tool_limit", 8)
    if config["harness"] not in {"python", "node"}:
        raise ValueError("unknown harness")
    if not 1 <= config["tool_limit"] <= 50 or not 1 <= config["timeout"] <= 600:
        raise ValueError("tool_limit or timeout outside supported range")
    emb["query_timeout"] = min(float(emb.get("query_timeout", 4)), config["timeout"] / 6)
    if not 0 < emb["query_timeout"] <= 60:
        raise ValueError("invalid embedding query_timeout")
    return config
