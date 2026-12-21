"""Publish one coherent generation of passages, FTS and vectors in a WAL transaction."""
from __future__ import annotations

import json
import math
import sqlite3
import time
from array import array
from contextlib import closing
from hashlib import sha256
from pathlib import Path

from .sources import scan, describe, digest, is_markdown, parsing_recipe, passages, terms, wiki_uses
from .links import EDGE_RECIPE,index_links


SCHEMA_VERSION = "1"
PASSAGE_RECIPE = "heading-lemma-siblings-v2"
SCHEMA = """
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY,value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS docs(path TEXT PRIMARY KEY,version TEXT NOT NULL,round TEXT NOT NULL,
    edition TEXT NOT NULL,kind TEXT NOT NULL,ext TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS chunks(id INTEGER PRIMARY KEY,path TEXT NOT NULL REFERENCES docs ON DELETE CASCADE,
    chunk_key TEXT NOT NULL,start INTEGER NOT NULL,end INTEGER NOT NULL,heading TEXT NOT NULL,text TEXT NOT NULL,
    links TEXT NOT NULL,vector BLOB,UNIQUE(path,chunk_key));
CREATE INDEX IF NOT EXISTS doc_identity ON docs(round,kind,ext);
CREATE TABLE IF NOT EXISTS wiki_edges(chunk_id INTEGER NOT NULL REFERENCES chunks(id) ON DELETE CASCADE,
    line_offset INTEGER NOT NULL,target_key TEXT NOT NULL,target TEXT NOT NULL,PRIMARY KEY(chunk_id,line_offset,target));
CREATE INDEX IF NOT EXISTS wiki_target ON wiki_edges(target_key);
CREATE VIRTUAL TABLE IF NOT EXISTS words USING fts5(title,heading,body);
CREATE TRIGGER IF NOT EXISTS remove_words AFTER DELETE ON chunks BEGIN DELETE FROM words WHERE rowid=old.id; END;
"""


def pack(vector):
    if not vector or not all(math.isfinite(x) for x in vector):
        raise ValueError("embedding contains no finite vector")
    norm = math.sqrt(sum(x*x for x in vector))
    if not math.isfinite(norm) or not norm:
        scale = max(abs(x) for x in vector)
        if not scale:
            raise ValueError("zero embedding")
        vector = [x/scale for x in vector]  # extreme but finite magnitudes
        norm = math.sqrt(sum(x*x for x in vector))
    return array("f",(x/norm for x in vector)).tobytes()


def readonly(database):
    conn = sqlite3.connect(database.resolve().as_uri()+"?mode=ro",uri=True,timeout=8)
    conn.row_factory = sqlite3.Row
    return conn


def identity(owner):
    parts=[str(owner.sources.root),owner.library]
    mode=(owner.config.get("offline_context") or {}).get("mode","off")
    # Keep the legacy raw identity byte-compatible. Even an unmodified old binary refuses a contextual state.
    if mode!="off":parts.extend(["offline-index-v1",mode])
    return json.dumps(parts,ensure_ascii=False)


def check_meta(owner, db):
    try:
        meta = dict(db.execute("SELECT key,value FROM meta"))
    except sqlite3.OperationalError:
        if db.execute("SELECT 1 FROM sqlite_schema WHERE name NOT GLOB 'sqlite_*' LIMIT 1").fetchone():
            raise
        return {}  # No committed generation after an interrupted first build.
    if meta and (meta.get("identity") != identity(owner) or meta.get("schema") != SCHEMA_VERSION):
        raise PermissionError("index belongs to a different corpus or schema; choose a fresh state directory")
    if meta and (meta.get("context_mode","off") != (owner.config.get("offline_context") or {}).get("mode","off")):
        raise ValueError("index has another contextual mode; choose a separate state directory")
    return meta


def writable_index(owner, db):
    """Only a blank database or this corpus's initialized index may be written."""
    objects = dict(db.execute("SELECT name,type FROM sqlite_schema WHERE name NOT GLOB 'sqlite_*'"))
    if not objects:
        return {}
    tables = {name for name,kind in objects.items() if kind=="table"}
    if "meta" in tables and {"key","value"} <= {r[1] for r in db.execute("PRAGMA table_info(meta)")}:
        meta = check_meta(owner,db)
        if meta:
            return meta
        # A pre-RC2 failed first build could have committed its *empty* schema.
        known = {"meta","docs","chunks","wiki_edges","words","words_data","words_idx",
                 "words_content","words_docsize","words_config"}
        other = set(objects)-tables-{"doc_identity","wiki_target","remove_words"}
        if not other and {"docs","chunks","words"} <= tables <= known and not any(
                db.execute(f"SELECT 1 FROM {t} LIMIT 1").fetchone() for t in ("docs","chunks","words")):
            return {}
    raise PermissionError("refusing to initialize a nonempty, unowned database")


def create_schema(db):
    # executescript() implicitly commits, so execute each complete statement in
    # the caller's transaction (the DELETE trigger contains its own semicolon).
    sql = ""
    for line in SCHEMA.splitlines(keepends=True):
        sql += line
        if sqlite3.complete_statement(sql):
            db.execute(sql)
            sql = ""


def permission_signature(owner):
    return ",".join(sorted(owner.sources.extensions))


def refresh(owner, vectors=True):
    started = time.monotonic()
    owner.state.mkdir(parents=True, exist_ok=True)
    report = dict(files=0,changed_files=0,removed_files=0,new_chunks=0,removed_chunks=0,
                  moved_chunks=0,embedded=0,cached=0,vectors=bool(vectors),status="complete",
                  rejected_files=[],metadata_conflicts=[],quarantined_from_search=0,
                  retention={"embedding_cache":"retained","session_history":"retained"})
    embedder = owner.embedder() if vectors else None
    model = embedder.fingerprint if vectors else ""
    batch_size = max(1,min(128,int(owner.config.get("embedding",{}).get("batch_size",12))))
    with closing(sqlite3.connect(owner.database,timeout=2)) as db:
        writable_index(owner,db)  # Before mutating the journal mode of an existing file.
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("BEGIN IMMEDIATE")
        # Construct the context view under the writer lock: the last writer must not restore an older snapshot.
        ctx=None
        if (owner.config.get("offline_context") or {}).get("mode","off")!="off":
            from .contextual import View, prefix, H
            ctx=View(owner)
            report["offline_context"]={"mode":ctx.mode,"problem":ctx.problem,"background_chunks":0,"raw_fallback_chunks":0}
        meta = writable_index(owner,db)  # Recheck after obtaining the writer lock.
        create_schema(db)
        if ctx:
            db.execute("CREATE TABLE IF NOT EXISTS offline_doc(path TEXT PRIMARY KEY REFERENCES docs(path) ON DELETE CASCADE,signature TEXT NOT NULL)")
            db.execute("CREATE TABLE IF NOT EXISTS offline_chunk(cid INTEGER PRIMARY KEY REFERENCES chunks(id) ON DELETE CASCADE,context TEXT NOT NULL)")
        columns = {r[1] for r in db.execute("PRAGMA table_info(docs)")}
        extra = ("language","product_version","metadata_conflicts","lifecycle")
        migrate_metadata = any(field not in columns for field in extra)
        for field in extra:
            if field not in columns:
                db.execute(f"ALTER TABLE docs ADD COLUMN {field} TEXT NOT NULL DEFAULT ''")
        known = dict(db.execute("SELECT path,version FROM docs"))
        passage_recipe = parsing_recipe(PASSAGE_RECIPE,owner.sources.extensions)
        edge_recipe = parsing_recipe(EDGE_RECIPE,owner.sources.extensions)
        changed_recipe = meta.get("passages") != passage_recipe
        changed_edges = meta.get("edges") != edge_recipe
        changed_model = model != meta.get("model","")
        if changed_model:
            db.execute("UPDATE chunks SET vector=NULL WHERE vector IS NOT NULL")
        def remove_doc(path):
            report["removed_chunks"] += db.execute("SELECT count(*) FROM chunks WHERE path=?",(path,)).fetchone()[0]
            return db.execute("DELETE FROM docs WHERE path=?",(path,)).rowcount

        for path,source in scan(owner.sources,report["rejected_files"]):
            report["files"] += 1
            if source is None:
                continue  # Leave the old path in known; the same transaction will remove it.
            raw = source.read_bytes()
            version = digest(raw)
            unchanged = known.pop(path,None) == version and not changed_recipe and not migrate_metadata
            if unchanged and not ctx:
                continue
            try:
                decoded = raw.decode("utf-8-sig")
            except UnicodeDecodeError as exc:
                report["rejected_files"].append(dict(path=path,version=version,error="invalid_utf8",byte_offset=len(raw)-len(exc.object)+exc.start))
                report["quarantined_from_search"] += remove_doc(path)
                continue
            if ctx:
                contexts,signature = ctx.for_doc(path,version,decoded)
                if unchanged and db.execute("SELECT signature FROM offline_doc WHERE path=?",(path,)).fetchone() == (signature,):
                    continue
            lines = decoded.splitlines()
            doc = describe(path,lines)
            previous_meta = db.execute("SELECT round,edition,kind FROM docs WHERE path=?",(path,)).fetchone()
            db.execute("""INSERT INTO docs(path,version,round,edition,kind,ext,language,product_version,lifecycle,metadata_conflicts) VALUES(?,?,?,?,?,?,?,?,?,?) ON CONFLICT(path) DO UPDATE SET
                    version=excluded.version,round=excluded.round,edition=excluded.edition,kind=excluded.kind,
                    ext=excluded.ext,language=excluded.language,product_version=excluded.product_version,
                    lifecycle=excluded.lifecycle,metadata_conflicts=excluded.metadata_conflicts""",
                       (path,version,doc["round"],doc["edition"],doc["kind"],source.suffix.lower(),doc["language"],doc["product_version"],doc["lifecycle"],
                        json.dumps(doc["metadata_conflicts"],ensure_ascii=False) if doc.get("metadata_conflicts") else ""))
            report["changed_files"] += 1
            existing = {key:(cid,lo,hi) for key,cid,lo,hi in db.execute(
                "SELECT chunk_key,id,start,end FROM chunks WHERE path=?",(path,))}
            title_terms = " ".join(terms(source.stem+" "+doc["round"]+" "+doc["edition"]+" "+doc["kind"]))
            if previous_meta and previous_meta!=(doc["round"],doc["edition"],doc["kind"]):
                db.execute("UPDATE words SET title=? WHERE rowid IN (SELECT id FROM chunks WHERE path=?)",
                           (title_terms,path))
            if ctx:db.execute("INSERT OR REPLACE INTO offline_doc VALUES(?,?)",(path,signature))
            for part in passages(path,lines):
                background=""
                if ctx:
                    match=contexts.get(part.key)
                    if match and match[0]==H(part.text):background=match[1]
                    report["offline_context"]["background_chunks" if background else "raw_fallback_chunks"]+=1
                old = existing.pop(part.key,None)
                if old:
                    if ctx:
                        oldctx=db.execute("SELECT context FROM offline_chunk WHERE cid=?",(old[0],)).fetchone()
                        if (oldctx[0] if oldctx else "")!=background:
                            if ctx.mode in ("bm25","both"):db.execute("UPDATE words SET body=? WHERE rowid=?",(" ".join(terms(prefix(background,part.text))),old[0]))
                            if ctx.mode in ("vector","both"):db.execute("UPDATE chunks SET vector=NULL WHERE id=?",(old[0],))
                            db.execute("INSERT OR REPLACE INTO offline_chunk VALUES(?,?)",(old[0],background))
                    if (part.start,part.end)!=old[1:]:
                        db.execute("UPDATE chunks SET start=?,end=? WHERE id=?",(part.start,part.end,old[0]))
                        report["moved_chunks"] += 1
                    continue
                cid = db.execute("""INSERT INTO chunks(path,chunk_key,start,end,heading,text,links)
                    VALUES(?,?,?,?,?,?,?)""",(path,part.key,part.start,part.end,part.heading,part.text,
                    json.dumps(part.links,ensure_ascii=False))).lastrowid
                if ctx:db.execute("INSERT INTO offline_chunk VALUES(?,?)",(cid,background))
                lexical_body=prefix(background,part.text) if ctx and ctx.mode in ("bm25","both") else part.text
                db.execute("INSERT INTO words(rowid,title,heading,body) VALUES(?,?,?,?)",
                           (cid,title_terms," ".join(terms(part.heading))," ".join(terms(lexical_body))))
                if not changed_edges:
                    index_links(db,cid,part.text,path)
                report["new_chunks"] += 1
            db.executemany("DELETE FROM chunks WHERE id=?",[(item[0],) for item in existing.values()])
            report["removed_chunks"] += len(existing)
        for path in known:
            remove_doc(path)
        report["removed_files"] = len(known)
        if changed_edges:
            db.execute("DELETE FROM wiki_edges")
            for cid,path,body in db.execute("SELECT id,path,text FROM chunks"):
                index_links(db,cid,body,path)
                links = list(dict.fromkeys(t for _,t in wiki_uses(body.splitlines(),strict=is_markdown(path))))
                db.execute("UPDATE chunks SET links=? WHERE id=?",(json.dumps(links,ensure_ascii=False),cid))
        report["wiki_links"] = db.execute("SELECT count(*) FROM wiki_edges").fetchone()[0]
        if vectors:
            # The cache survives an interrupted build. Readers can see only values committed to the live index.
            with closing(sqlite3.connect(owner.state/"embedding-cache.sqlite3",timeout=2)) as cache:
                cache.execute("CREATE TABLE IF NOT EXISTS vectors(model TEXT,key TEXT,vector BLOB NOT NULL,PRIMARY KEY(model,key))")
                context_join = ctx and ctx.mode in ("vector","both")
                select = ("SELECT c.id,c.path,c.heading,c.text,o.context FROM chunks c LEFT JOIN offline_chunk o ON o.cid=c.id"
                          if context_join else "SELECT c.id,c.path,c.heading,c.text,NULL FROM chunks c")
                todo = db.execute(select+" WHERE c.vector IS NULL ORDER BY c.id")
                dims = int(meta.get("dimension","0")) if not changed_model else 0
                while rows:=todo.fetchmany(batch_size):
                    inputs, row_keys = {}, []
                    for cid,path,heading,body,background in rows:
                        text = Path(path).stem+"\n"+heading+"\n"+(prefix(background,body) if background else body)
                        key = sha256(text.encode()).hexdigest()
                        inputs[key] = text
                        row_keys.append((cid,key))
                    slots = ",".join("?" for _ in inputs)
                    values = dict(cache.execute(f"SELECT key,vector FROM vectors WHERE model=? AND key IN ({slots})",(model,*inputs)))
                    report["cached"] += sum(key in values for _,key in row_keys)
                    missing = [key for key in inputs if key not in values]
                    if missing:
                        output = embedder.embed([inputs[key] for key in missing],"document")
                        if len(output) != len(missing):
                            raise ValueError("embedding batch returned the wrong number of rows")
                        values.update((key,pack(vec)) for key,vec in zip(missing,output))
                        report["embedded"] += len(missing)
                    if not dims:
                        dims = len(next(iter(values.values())))//4
                    if not dims or any(not isinstance(raw,bytes) or len(raw)!=dims*4 for raw in values.values()):
                        raise ValueError("embedding dimension changed within one model")
                    cache.executemany("INSERT OR IGNORE INTO vectors VALUES(?,?,?)",
                                      ((model,key,values[key]) for key in missing))
                    cache.commit()
                    db.executemany("UPDATE chunks SET vector=? WHERE id=?",((values[key],cid) for cid,key in row_keys))
                report["dimension"] = dims
        generation = int(meta.get("generation","0"))
        if not generation or changed_model or changed_recipe or changed_edges or report["changed_files"] or report["quarantined_from_search"] or known or meta.get("permissions")!=permission_signature(owner):
            generation += 1
        if ctx:db.execute("INSERT OR REPLACE INTO meta VALUES('context_mode',?)",(ctx.mode,))
        db.executemany("INSERT OR REPLACE INTO meta VALUES(?,?)",{
            "schema":SCHEMA_VERSION,"identity":identity(owner),"model":model,"generation":str(generation),
            "permissions":permission_signature(owner),"passages":passage_recipe,"edges":edge_recipe,
            "dimension":str(report.get("dimension",0))}.items())
        report["chunks"] = db.execute("SELECT count(*) FROM chunks").fetchone()[0]
        if ctx:
            # Refresh counters are deltas; acceptance requires coverage of the entire committed generation.
            n = report["chunks"]
            covered = db.execute("SELECT count(*) FROM offline_chunk WHERE context != ''").fetchone()[0]
            status = ("unavailable" if ctx.problem else "empty" if not n else "complete" if covered == n else
                      "partial" if covered else "raw_only")
            report["offline_context"]["coverage"] = dict(status=status,total=n,background=covered,raw=n-covered)
            report["offline_context"]["lane_counts"] = dict(keyword=covered if ctx.mode in ("bm25","both") else 0,
                                                            vector=covered if vectors and ctx.mode in ("vector","both") else 0)
            if ctx.problem or covered < n:
                report["status"] = "partial"
        if report["rejected_files"]:
            report["status"] = "partial"
        report["metadata_conflicts"] = [dict(path=name,fields=json.loads(fields)) for name,fields in db.execute(
            "SELECT path,metadata_conflicts FROM docs WHERE metadata_conflicts != '' ORDER BY path")]
        report["generation"] = generation
        if owner._dense is not None:
            # The writer lock already excludes all other writers. Fresh installs
            # need no per-row guards until the first transaction is ready to publish.
            from .vector_snapshot import protect,seal
            seal(db,protect(db))
        db.commit()
    report["seconds"] = round(time.monotonic()-started,3)
    return report
