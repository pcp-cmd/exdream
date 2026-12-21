"""Structured source selection. Corpus authorization stays with the knowledge server."""
from pathlib import PurePosixPath
import re

from .sources import DECLARED_LIFECYCLES, EDITION, KIND_WORDS, editions, requested_kinds, rounds


FIELDS = ("path", "ext", "round", "edition", "kind", "language", "product_version", "lifecycle", "version", "library")
DEFAULT_LIFECYCLES = ("current", "unspecified")
SHA = re.compile(r"[0-9a-f]{64}", re.I)
EXT = re.compile(r"(?i)(?:\.|\b)(md|markdown|json|csv|tsv|txt|pdf|zip|docx?|xlsx?)(?![a-z0-9])")


def normalize(key, value):
    if not isinstance(value, str) or not value.strip() or len(value) > 1200:
        raise ValueError("invalid " + key + " filter")
    value = value.strip()
    if key == "lifecycle" and value.lower() not in (*DECLARED_LIFECYCLES,"unspecified","unknown"):
        raise ValueError("invalid lifecycle filter")
    if key == "path":
        return value.replace("\\", "/")
    if key == "round":
        match = re.fullmatch(r"(?:round\s*|r)?(\d{1,4})([a-z]?)", value, re.I)
        if not match:
            raise ValueError("invalid round")
        return f"R{int(match[1])}{match[2].upper()}"
    if key == "language":
        return value.lower().replace("_","-")
    if key == "ext":
        return value.lower().lstrip(".")
    if key == "edition":
        return ("v" + value if re.fullmatch(r"\d+(?:\.\d+)*", value) else value).lower()
    if key == "kind":
        return next((k for k,v in KIND_WORDS.items() if re.fullmatch(v,value,re.I)),value.lower())
    return value if key == "library" else value.lower()


def within_language(tag, ranges):
    return any(tag==value or tag.startswith(value+"-") for value in ranges)


def compile_scope(*layers):
    """Intersect repeated fields. Arrays select alternatives within one field."""
    bounds = {}
    for layer in layers:
        if layer is None:
            continue
        if not isinstance(layer, dict):
            raise ValueError("scope must be an object")
        for key, raw in layer.items():
            key = "ext" if key == "extension" else key
            if key not in FIELDS:
                raise ValueError("unsupported scope filter: " + key)
            values = raw if isinstance(raw,list) else [raw]
            if not 1 <= len(values) <= 64:
                raise ValueError("invalid number of scope values")
            if key == "version":
                hashes = [isinstance(v,str) and bool(SHA.fullmatch(v.strip())) for v in values]
                if any(hashes) and not all(hashes):
                    raise ValueError("select hashes or document editions in one version filter")
                if not any(hashes):
                    key = "edition"
            if key == "edition":
                # A structured label is a single identifier, not prose. Never strip its suffix.
                values = [editions(v)[0] if isinstance(v, str) and EDITION.fullmatch(v.strip()) else v for v in values]
            values = list(dict.fromkeys(normalize(key,v) for v in values))
            if key == "library" and len(values) != 1:
                raise ValueError("scope must select one library")
            if key in bounds:
                previous = bounds[key] if isinstance(bounds[key],list) else [bounds[key]]
                if key == "language":
                    common = dict.fromkeys(previous+values)
                    values = [tag for tag in common if within_language(tag,previous) and within_language(tag,values)]
                else:
                    values = [v for v in previous if v in values]
                if not values:
                    raise ValueError("conflicting scope filter: " + key)
            bounds[key] = values[0] if len(values) == 1 else values
    return bounds


def options(scope, key):
    value = scope.get(key, [])
    return value if isinstance(value,list) else [value]


def matches(scope, record, *, publication=None):
    if publication is not None and not publication.allows(record):
        return False
    if publication is None and "lifecycle" not in scope and record.get("lifecycle","unspecified") not in DEFAULT_LIFECYCLES:
        return False
    for key in scope:
        actual = PurePosixPath(record.get("path", "")).suffix.lstrip(".") if key=="ext" else record.get(key)
        if key=="language" and actual and within_language(normalize(key,actual),options(scope,key)):
            continue
        if not actual or normalize(key,actual) not in options(scope,key):
            return False
    return True


def where(scope, allowed, columns, *, publication=None):
    sql, params = [], []
    def include(column, values):
        sql.append(column + " IN (" + ",".join("?" for _ in values) + ")")
        params.extend(values)
    include("d.ext", sorted(allowed))
    if publication is not None:
        gate, value = publication.sql("lifecycle" in columns)
        sql.append(gate)
        params.append(value)
    elif "lifecycle" in columns and "lifecycle" not in scope:
        include("d.lifecycle", DEFAULT_LIFECYCLES)
    for key in scope:
        if key=="library":
            continue
        if key not in columns:
            raise ValueError("reindex required for scope field " + key)
        values = options(scope,key)
        if key=="language":
            sql.append("("+ " OR ".join("(d.language=? OR instr(d.language,?||'-')=1)" for _ in values)+")")
            params.extend(v for value in values for v in (value,value))
        else:
            include("d."+key, ["."+v for v in values] if key=="ext" else values)
    return " AND ".join(sql), params


def archive_scope(text):
    """Optional adapter for the historical round-labelled research archive."""
    return {key: values for key,values in (("round",rounds(text)),("kind",requested_kinds(text)),
            ("edition",editions(text)),("ext",EXT.findall(text))) if values}


def archive_codes(text):
    codes = {x for x in re.findall(r"(?<![A-Za-z0-9])([A-Za-z]{1,10}\d{1,6}[A-Za-z]?)(?![A-Za-z0-9])", text)
             if not rounds(x) and not editions(x)}
    for code, unit in re.findall(r"(?<![A-Za-z0-9])((?:\d{2,5})([A-Z]{1,3}))(?![A-Za-z0-9])",text):
        if unit not in {"MB","GB","TB","KB","HZ","MM","CM","KM","MS","KG","AM","PM"}:
            codes.add(code)
    return sorted(codes)
