"""Opt-in authority view: approved releases before retrieval, not inferred from file names."""
from dataclasses import dataclass
from datetime import date, datetime, timezone
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import re
from zoneinfo import ZoneInfo

from .scope import DEFAULT_LIFECYCLES

DAY = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
_HASH = re.compile(r"[a-f0-9]{64}")
_ARCHIVE_LIFECYCLES = ("archived", "superseded")

def day_arg(day):
    if not isinstance(day,str) or not DAY.fullmatch(day):
        raise ValueError("publication date must be YYYY-MM-DD")
    return date.fromisoformat(day).isoformat()


@dataclass(frozen=True)
class PublicationView:
    library: str
    coverage: str
    as_of: str
    revision: str
    eligible: tuple[tuple[str,str], ...]
    overlaps: tuple[str, ...]
    historical_eligible: frozenset[tuple[str, str]]

    def receipt(self):
        return dict(publication_as_of=self.as_of, publication_revision=self.revision,
                    publication_coverage=self.coverage, publication_role="published",
                    ambiguous_policy_families=len(self.overlaps))

    def _lifecycles(self, key):
        return DEFAULT_LIFECYCLES + (_ARCHIVE_LIFECYCLES if key in self.historical_eligible else ())

    def allows(self, record):
        key = record.get("path"), record.get("version")
        return key in self.eligible and record.get("lifecycle", "unspecified") in self._lifecycles(key)

    def sql(self, has_lifecycle):
        # A lifecycle class shares one key for all of its equivalent metadata states.
        rows = self.eligible
        columns = "d.path,d.version"
        fields = "json_extract(value,'$[0]'),json_extract(value,'$[1]')"
        if has_lifecycle:
            rows = [(*key, 0) for key in self.eligible] + [(*key, 1) for key in self.eligible if key in self.historical_eligible]
            current = ",".join(repr(s) for s in DEFAULT_LIFECYCLES)
            archive = ",".join(repr(s) for s in _ARCHIVE_LIFECYCLES)
            columns += f",CASE WHEN d.lifecycle IN ({current}) THEN 0 WHEN d.lifecycle IN ({archive}) THEN 1 END"
            fields += ",json_extract(value,'$[2]')"
        return (f"({columns}) IN (SELECT {fields} FROM json_each(?))",
                json.dumps(rows, ensure_ascii=False, separators=(",", ":")))

def view(config, library, as_of=None):
    guard=config.get("_publication_config_guard")
    if guard:
        path,digest=guard
        try:
            actual=sha256(Path(path).read_bytes()).hexdigest()
        except OSError as e:
            raise ValueError("publication configuration unavailable") from e
        if actual!=digest:
            raise ValueError("publication configuration changed; refresh")
    registry=config["publication_registry"]
    if (not isinstance(registry,dict) or registry.get("library")!=library or not registry.get("coverage")
            or not isinstance(registry.get("releases"),list)):
        raise ValueError("invalid publication registry")
    encoded=json.dumps(registry,ensure_ascii=False,sort_keys=True,separators=(",",":")).encode()
    revision=sha256(encoded).hexdigest()
    region=registry.get('timezone','UTC')
    zone=timezone.utc if region=='UTC' else ZoneInfo(region)
    today=datetime.now(zone).date().isoformat()
    day=day_arg(as_of) if as_of is not None else today
    scope=registry["coverage"]
    selected={}
    ongoing=set()
    for row in registry["releases"]:
        if row.get("coverage")!=scope:
            continue
        if row.get("state") not in ("draft","published","withdrawn"):
            raise ValueError("unknown release state")
        if row["state"]!="published":
            continue
        series,path,version=(row[k] for k in ("series","path","version"))
        if (not series or not path or PurePosixPath(path).is_absolute() or ".." in PurePosixPath(path).parts
                or not _HASH.fullmatch(version)):
            raise ValueError("invalid release locator")
        begins=date.fromisoformat(row["effective_from"]).isoformat()
        ends=date.fromisoformat(row["effective_until"]).isoformat() if row.get("effective_until") else None
        published=date.fromisoformat(row["published_on"]).isoformat()
        if ends and begins>=ends:
            raise ValueError("invalid release interval")
        if published<=day and begins<=day and (not ends or day<ends):
            selected.setdefault(series,set()).add((path,version))
            if not ends or ends>today:
                ongoing.add((path,version))
    overlaps=tuple(sorted(label for label,records in selected.items() if len(records)>1))
    # An overlapping family is not eligible to serve as an authoritative answer.
    allowed=tuple(sorted({item for k,records in selected.items() if k not in overlaps for item in records}))
    return PublicationView(library,scope,day,revision,allowed,overlaps,frozenset(allowed)-ongoing)
