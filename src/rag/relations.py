"""Operator-reviewed relationships between passages of specific document revisions."""
import re
from collections import defaultdict
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Anchor:
    path: str
    version: str
    start: int
    end: int

    @classmethod
    def parse(cls, data):
        if not isinstance(data, dict) or set(data) != {"path", "version", "start", "end"}:
            raise ValueError("expected path, version, start and end for a passage")
        anchor = cls(**data)
        if (not isinstance(anchor.path, str) or not anchor.path or "\\" in anchor.path
                or ":" in anchor.path or any(not part or part.startswith(".") for part in anchor.path.split("/"))
                or not isinstance(anchor.version, str) or not re.fullmatch(r"[0-9a-f]{64}", anchor.version)
                or type(anchor.start) is not int or type(anchor.end) is not int
                or not 1 <= anchor.start <= anchor.end):
            raise ValueError("invalid relation passage")
        return anchor

    def overlaps(self, other):
        return (self.path == other.path and self.version == other.version
                and self.start <= other.end and other.start <= self.end)


@dataclass(frozen=True)
class Relation:
    kind: str
    source: Anchor
    target: Anchor

    def record(self):
        return {"kind": self.kind, "source": asdict(self.source), "target": asdict(self.target)}


class PassageRelations:
    def __init__(self, rows):
        if not isinstance(rows, list):
            raise ValueError("source_relations must be a list")
        self.by_path = defaultdict(list)
        for row in rows:
            if (not isinstance(row, dict) or set(row) != {"kind", "source", "target"}
                    or row["kind"] not in ("corrects", "withdraws", "uses", "disputes")):
                raise ValueError("invalid source relation")
            edge = Relation(row["kind"], Anchor.parse(row["source"]), Anchor.parse(row["target"]))
            if edge.source.overlaps(edge.target):
                raise ValueError("a passage cannot relate to itself")
            for path in {edge.source.path, edge.target.path}:
                if edge not in self.by_path[path]:
                    self.by_path[path].append(edge)

    def read(self, sources, selection, line_count, include_sources=False, accepts=None):
        verified = []
        impacts = []
        unavailable = 0
        revisions = {selection.path: (selection.version, line_count)}

        def current(anchor):
            if anchor.path not in revisions:
                try:
                    _, sha, lines = sources.load(anchor.path)
                    revisions[anchor.path] = sha, len(lines)
                except (OSError, ValueError):
                    revisions[anchor.path] = None, 0
            sha, length = revisions[anchor.path]
            return sha == anchor.version and anchor.end <= length

        for edge in self.by_path.get(selection.path, ()):
            ends = [a for a in (edge.source, edge.target) if a.path == selection.path]
            if not any(a.start <= selection.end and selection.start <= a.end for a in ends):
                continue
            if not (current(edge.source) and current(edge.target)):
                unavailable += 1
                continue
            verified.append(edge.record())
            if edge.kind != "uses" or not selection.overlaps(edge.source):
                continue
            for change in self.by_path[edge.target.path]:
                if (change.kind in ("corrects", "withdraws", "disputes")
                        and change.target.overlaps(edge.target)):
                    if current(change.source) and current(change.target):
                        impacts.append({"status": "needs_review", "dependency": edge.record(),
                                        "change": change.record()})
                    else:
                        unavailable += 1
        review = {"records": verified, "dependency_impacts": impacts, "unavailable": unavailable}
        if include_sources:
            declarations = [impact["change"] for impact in impacts] + verified
            anchors = dict.fromkeys(Anchor.parse(record[side]) for record in declarations for side in ("source", "target"))
            excerpts, remaining = [], 0
            for anchor in anchors:
                if (anchor.path == selection.path and anchor.version == selection.version
                        and selection.start <= anchor.start and anchor.end <= selection.end):
                    continue
                if len(excerpts) >= 6 or anchor.end - anchor.start >= 48:
                    remaining += 1
                    continue
                try:
                    _, sha, lines = sources.load(anchor.path)
                except (OSError, ValueError):
                    sha, lines = None, []
                if sha != anchor.version or anchor.end > len(lines):
                    review["unavailable"] += 1
                    continue
                if accepts and not accepts(anchor.path,sha,lines):
                    review["out_of_scope"] = review.get("out_of_scope",0) + 1
                    continue
                body = "\n".join(lines[anchor.start-1:anchor.end])
                if len(body.encode("utf-8")) > 4096:
                    remaining += 1
                    continue
                excerpts.append({**asdict(anchor), "text": body})
            review.update(source_passages=excerpts, requires_separate_read=remaining)
        return review
