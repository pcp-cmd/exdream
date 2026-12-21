"""Resolve incoming wiki links against one live corpus, preserving the citing line."""
import posixpath
import re
import sqlite3
from contextlib import closing
from pathlib import PurePosixPath

from .sources import digest, is_markdown, named_section, parsing_recipe, wiki_uses


EDGE_RECIPE = "wiki-line-offset-v2"
TEXT_EXTENSIONS = {".md",".markdown",".txt",".csv",".tsv",".json"}


def target_key(target):
    name = PurePosixPath(target.split("#",1)[0].strip().replace("\\","/")).name
    path = PurePosixPath(name)
    return (path.stem if path.suffix.lower() in TEXT_EXTENSIONS else name).casefold()


def index_links(db,chunk_id,text,path=""):
    edges = []
    for offset,target in wiki_uses(text.splitlines(),strict=is_markdown(path)):
        if key:=target_key(target):
            edges.append((chunk_id,offset,key,target))
    db.executemany("INSERT INTO wiki_edges(chunk_id,line_offset,target_key,target) VALUES(?,?,?,?)",edges)


def matches_file(raw,source,target,candidates):
    path = raw.strip().replace("\\","/")
    if not path or path.startswith("/") or ":" in path or "\0" in path:
        return False
    explicit_extension = PurePosixPath(path).suffix.lower() in TEXT_EXTENSIONS
    if "/" not in path:
        def identifier(candidate):
            p = PurePosixPath(candidate)
            return p.name if explicit_extension else p.stem
        resolved = [f for f in candidates if identifier(f).casefold()==path.casefold()]
    else:
        relative = posixpath.normpath(posixpath.join(posixpath.dirname(source),path))
        names = {relative.casefold()}
        if not path.startswith(("./","../")):
            names.add(posixpath.normpath(path).casefold())
        def identifier(candidate):
            return candidate if explicit_extension else str(PurePosixPath(candidate).with_suffix(""))
        resolved = [f for f in candidates if identifier(f).casefold() in names]
    return resolved==[target]


def anchored_lines(anchor,lines,path="target.md"):
    if anchor.startswith("^"):
        pattern = re.compile(r"(?:^|\s)"+re.escape(anchor)+r"\s*$")
        matches = [i for i,line in enumerate(lines,1) if pattern.search(line)]
        return (matches[0],matches[0]) if len(matches)==1 else None
    span = named_section(path,lines,anchor)
    return span[:2] if span else None


def incoming(owner,path,version,lines,lo,hi,limit=8,accepts=None):
    from .indexing import check_meta,readonly
    if not owner.database.exists():
        return [],"no_index"
    try:
        with closing(readonly(owner.database)) as db:
            db.execute("BEGIN")
            meta = check_meta(owner,db)
            if meta.get("edges")!=parsing_recipe(EDGE_RECIPE,owner.sources.extensions):
                return [],"reindex_required"
            doc = db.execute("SELECT version FROM docs WHERE path=?",(path,)).fetchone()
            if not doc or doc[0]!=version:
                return [],"target_unindexed"
            key = target_key(path)
            rows = db.execute("""SELECT c.path,c.start,c.end,c.heading,e.line_offset,e.target,
                    d.version,d.round,d.edition,d.kind FROM wiki_edges e JOIN chunks c ON c.id=e.chunk_id
                    JOIN docs d ON d.path=c.path WHERE e.target_key=? AND d.path!=?
                    ORDER BY CASE d.kind WHEN 'correction' THEN 0 WHEN 'recovery' THEN 1 ELSE 2 END,
                    d.path,c.start,e.line_offset""",(key,path))
            result, seen, validated = [],set(),{}
            candidates = None
            anchors = {}
            for row in rows:
                source = row["path"]
                if source in seen or PurePosixPath(source).suffix.lower() not in owner.sources.extensions:
                    continue
                if candidates is None:
                    candidates = [f for f in owner.sources.files(key,wiki=True) if target_key(f)==key]
                name,_,anchor = row["target"].partition("#")
                if not matches_file(name,source,path,candidates):
                    continue
                if anchor:
                    if anchor not in anchors:
                        anchors[anchor] = anchored_lines(anchor.strip(),lines,path)
                    span = anchors[anchor]
                    if span is None or span[0]>hi or span[1]<lo:
                        continue
                if source not in validated:
                    try:
                        if accepts:
                            _, sha, content = owner.sources.load(source)
                            validated[source] = sha == row["version"] and accepts(source,sha,content)
                        else:
                            validated[source] = digest(owner.sources.resolve(source).read_bytes())==row["version"]
                    except (OSError,ValueError):
                        validated[source] = False
                if not validated[source]:
                    continue
                line_no = row["start"]+row["line_offset"]
                result.append(dict(path=source,start=line_no,end=line_no,context_start=row["start"],
                    context_end=row["end"],version=row["version"],round=row["round"],kind=row["kind"],
                    edition=row["edition"],heading=row["heading"],library=owner.library,target_path=path,
                    target_version=version,target_section=anchor.strip(),relation="wikilink"))
                seen.add(source)
                if len(result)>=limit:
                    break
            return result,"ok"
    except (sqlite3.Error,OSError,ValueError):
        return [],"index_unavailable"
