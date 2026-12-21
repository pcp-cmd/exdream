"""A corpus-bound, read-only knowledge interface; the indexer is a separate entry point."""
from __future__ import annotations

import json
import math
import re
from http.client import HTTPException
from contextlib import closing
from pathlib import Path, PurePosixPath
from collections import deque
from itertools import islice

from .indexing import check_meta, pack, readonly, refresh
from .table_context import table_context
from .links import incoming
from .relations import Anchor, PassageRelations
from .sources import is_markdown, named_section, source_headings, Sources, describe, digest, passages, terms, visible_headings, wiki_uses
from .manual_sections import instruction_metadata
from .scope import archive_codes, archive_scope, compile_scope, matches as scope_matches, options, where as scope_where


CANDIDATE_DEPTH = 128
SECTION_CHAR_LIMIT = 12000
SECTION_CHAR_DEFAULT = 4000


def _section_window(lines, first, last):
    """Use physical headings, not the title text. Direct body stops at any next heading."""
    heads = list((n+1, len(m[1]), m[2]) for n,m in visible_headings(lines,strict=True))
    n = next((i for i in range(len(heads)-1,-1,-1) if heads[i][0] <= first), -1)
    lo,level,title = heads[n] if n >= 0 else (1,0,"")
    nxt = heads[n+1] if n+1 < len(heads) else None
    hi = nxt[0]-1 if nxt else len(lines)
    if not lo <= first <= last <= hi:
        return None
    # A nonempty enclosing section may narrow applicability; nested sections
    # may state exceptions. Don't silently assume the direct body is sufficient.
    needed = []
    if n >= 0:
        rank = level
        for i in range(n-1,-1,-1):
            row,depth,_ = heads[i]
            if depth < rank:
                stop = heads[i+1][0]-1
                if any(line.strip() for line in lines[row:stop]):
                    needed.append({"start":row,"end":stop})
                rank = depth
    if nxt and nxt[1] > level and n >= 0:
        stop = next((head[0]-1 for head in heads[n+1:] if head[1] <= level),len(lines))
        needed.append({"start":nxt[0],"end":stop})
    return lo,hi,title,sorted(needed,key=lambda pair:pair["start"])



def _fts(db,where,params,query,max_candidates,paths=()):
    words = list(dict.fromkeys(terms(query)))[:80]
    if not words:
        return []
    expression = " OR ".join('"'+word.replace('"','""')+'"' for word in words)
    # One named original is a common lookup. Bound the FTS postings too, not
    # just the later SQL join. Keep the original scope and global BM25 statistics.
    if len(paths) == 1:
        lo, hi = db.execute("SELECT min(id),max(id) FROM chunks WHERE path=?",paths).fetchone()
        if lo is None:
            return []
        where += " AND words.rowid BETWEEN ? AND ?"
        params = [*params,lo,hi]
    rows = db.execute(f"""SELECT c.id,bm25(words,5.0,3.0,1.0) AS s FROM words
        JOIN chunks c ON c.id=words.rowid JOIN docs d ON d.path=c.path
        WHERE words MATCH ? AND {where} ORDER BY s,c.id LIMIT ?""",
                      [expression,*params,max_candidates])
    return [(r[0],-r[1]) for r in rows]


def _vectors(db,where,params,query_vector,max_candidates,snapshot=None,key=None):
    from .vector_scan import exact_topk
    q = memoryview(pack(query_vector)).cast("f")
    try:
        import numpy as np
    except ImportError:
        np = None
    def rows():
        return db.execute(f"""SELECT c.id,c.vector FROM chunks c JOIN docs d ON d.path=c.path
                            WHERE c.vector IS NOT NULL AND {where}""",params)
    if snapshot is not None:
        return snapshot.search(key,rows,q,max_candidates,np)
    return exact_topk(rows(),q,max_candidates,np)


def _hybrid_order(db, lex, vec):
    """Anthropic weighted reciprocal rank. Keep the existing candidate pool."""
    scores = {}
    for weight, arm in ((0.8, vec), (0.2, lex)):
        for rank, (cid, _) in enumerate(arm, 1):
            scores[cid] = scores.get(cid, 0.0) + weight * (1 / rank)
    if not scores:
        return [], scores
    if len(scores) == len(set(scores.values())):
        return sorted(scores, key=scores.__getitem__, reverse=True), scores
    # Identity only decides genuine ties, commonly a handful out of the full union.
    from collections import Counter
    counts = Counter(scores.values())
    tied = [cid for cid,s in scores.items() if counts[s] > 1]
    placeholders = ",".join("?" for _ in tied)
    identity = {cid: (path, start, end, key) for cid, path, start, end, key in db.execute(
        f"SELECT id,path,start,end,chunk_key FROM chunks WHERE id IN ({placeholders})", tied)}
    if len(identity)!=len(tied):
        raise ValueError("candidate identity missing from the read transaction")
    return sorted(scores, key=lambda cid: (scores[cid],identity.get(cid,())), reverse=True), scores


def _cover_requested_rounds(db,ranked,wanted):
    if len(wanted)<2 or not ranked:
        return deque([iter(ranked)])
    placeholders = ",".join("?" for _ in ranked)
    found = dict(db.execute(f"""SELECT c.id,d.round FROM chunks c JOIN docs d ON c.path=d.path
                                 WHERE c.id IN ({placeholders})""",ranked))
    groups = {name:[] for name in wanted}
    for cid in ranked:
        groups.setdefault(found[cid], []).append(cid)
    return deque(iter(group) for group in groups.values() if group)


class Knowledge:
    def __init__(self, config):
        self.config = config
        self.library = config["library"]
        self.sources = Sources(config["vault"],config.get("extensions",[".md",".txt",".json",".csv",".tsv"]))
        self.state = Path(config["state"]).resolve()
        if self.state.is_relative_to(self.sources.root) or self.sources.root.is_relative_to(self.state):
            raise ValueError("state and vault directories must be disjoint")
        self.database = self.state/"knowledge.sqlite3"
        self._embedder = self._dense = None
        cap = config.get("vector_snapshot_mib",0)
        if type(cap) is not int or cap:
            from .vector_snapshot import VectorSnapshot
            self._dense = VectorSnapshot(cap)
        self.relations = PassageRelations(config.get("source_relations", []))
        self._directed = None
        if config.get("experimental_directed_retrieval") is True:
            from .directed_retrieval import DirectedSearch
            self._directed = DirectedSearch(self)


    def embedder(self):
        if self._embedder is None:
            from .embedding import Embedder
            self._embedder = Embedder(self.config["embedding"])
        return self._embedder

    def sync(self, vectors=True):
        if self._dense is not None:
            self._dense.invalidate()
        return refresh(self,vectors)

    def _publication_view(self, as_of, revision=None):
        if self.config.get("publication_registry") is None:
            if as_of is not None or revision is not None:
                raise ValueError("publication date requires an approved registry")
            return None
        from .publication_view import view
        pin = view(self.config,self.library,as_of)
        if revision is not None and revision!=pin.revision:
            raise ValueError("publication changed; search again")
        return pin

    def publication_status(self, publication_as_of, publication_revision, scope, evidence):
        pin = self._publication_view(publication_as_of, publication_revision)
        if pin is None or not isinstance(evidence,list) or len(evidence)>50:
            raise ValueError("invalid publication status request")
        bounds=compile_scope(scope)
        self._check_library(bounds.get("library"))
        opened = None
        for wanted in evidence:
            path,version=wanted["path"],wanted["version"]
            if (path,version) not in pin.eligible:
                raise PermissionError("publication evidence outside scope")
            if opened is None or opened[0] != path:
                opened = self.sources.load(path,alias=False)
            canonical,live,lines = opened
            lo,hi=wanted["start"],wanted["end"]
            if (canonical!=path or live!=version or type(lo) is not int or type(hi) is not int or not 1<=lo<=hi<=len(lines)
                    or digest("\n".join(lines[lo-1:hi]).encode())!=wanted["text_sha256"]
                    or not scope_matches(bounds,dict(path=path,version=live,library=self.library,**describe(path,lines)),
                                         publication=pin)):
                raise PermissionError("publication evidence changed")
        if self._publication_view(publication_as_of, publication_revision) != pin:
            raise ValueError("publication changed; search again")
        return dict(library=self.library,**pin.receipt())

    def search(self,query,mode="hybrid",limit=5,scope_query=None,scope=None,publication_as_of=None,publication_revision=None,**filters):
        return self._search(query,mode,limit,scope_query,scope,publication_as_of,publication_revision,**filters)

    def open_evidence_search(self, query, *, scope, limit=5, publication_as_of=None, publication_revision=None):
        if self._directed is None:
            raise ValueError("directed retrieval is disabled")
        return self._directed.open(query, scope, limit, publication_as_of, publication_revision)

    def search_additional(self, query, *, continuation, limit=3, opened=None):
        if self._directed is None:
            raise ValueError("directed retrieval is disabled")
        return self._directed.more(query, continuation, limit, opened)

    def search_anchored(self, request, *, continuation, limit=1):
        """Validate a host-proposed anchor, or explicitly keep the legacy gap query."""
        if self._directed is None or self.config.get("experimental_anchor_request") is not True:
            raise ValueError("anchored retrieval is disabled")
        from .anchored_retrieval import supplement
        return supplement(self._directed, request, continuation, limit)

    def open_evidence_task(self, goal, *, scope, limit=5, publication_as_of=None, publication_revision=None):
        """Pin required facts before the unchanged first search. New opt-in session family."""
        if self._directed is None or self.config.get("experimental_stop_decision") is not True:
            raise ValueError("evidence decision is disabled")
        from .governed_retrieval import start
        return start(self._directed,goal,scope,limit,publication_as_of,publication_revision)

    def advance_evidence(self, report, *, continuation, limit=1):
        """Audit one external reader's per-fact report. Only a concrete missing fact may execute a search."""
        if self._directed is None or self.config.get("experimental_stop_decision") is not True:
            raise ValueError("evidence decision is disabled")
        from .governed_retrieval import advance
        return advance(self._directed,report,continuation,limit)

    def _reader_search(self,*args,**kwargs):
        return self._search(*args,**kwargs)

    def _search(self,query,mode="hybrid",limit=5,scope_query=None,scope=None,publication_as_of=None,publication_revision=None,*, _reading=None, **filters):
        if mode not in {"exact","keyword","vector","hybrid","metadata"} or not isinstance(query,str):
            raise ValueError("invalid search mode or query")
        if mode!="metadata" and not query.strip():
            raise ValueError("invalid search mode or query")
        if type(limit)!=int or not 1<=limit<=30:
            raise ValueError("limit must be 1..30")
        legacy = self.config.get("scope_adapter") == "round_archive" and scope is None
        if scope_query is not None and not legacy:
            raise ValueError("scope_query requires the round_archive adapter; pass structured scope")
        if scope_query is not None and (not isinstance(scope_query,str) or not 1 <= len(scope_query.strip()) <= 4000):
            raise ValueError("invalid scope_query")
        publication=self._publication_view(publication_as_of,publication_revision)
        explicit = compile_scope(scope,{k:v for k,v in filters.items() if v is not None})
        self._check_library(explicit.get("library"))
        rejected = False
        bounds = explicit
        if legacy:
            try:
                bounds = compile_scope(explicit, archive_scope(query), archive_scope(scope_query or ""))
            except ValueError:
                rejected = True
        codes = archive_codes(query) if legacy else []
        if mode=="metadata" and (query or scope_query or not (explicit.keys()-{"library"})):
            raise ValueError("metadata listing requires an empty query and an explicit source filter")
        archive_lookup = mode=="exact" and legacy and bool(archive_scope(query) or codes)
        match_type = ("archive_locator" if archive_lookup else
                      {"exact":"literal_text","metadata":"source_metadata"}.get(mode))
        if not self.database.exists():
            raise FileNotFoundError("knowledge index missing; run the index command")
        response = dict(library=self.library,requested_mode=mode,mode=mode,degraded=False,reason=None,
                        stale_skipped=0,results=[])
        if publication:
            response.update(publication.receipt())
        if archive_lookup:
            response["mode"] = "archive_lookup"
        with closing(readonly(self.database)) as db:
            db.execute("BEGIN")
            meta = check_meta(self,db)
            if not meta:
                raise ValueError("index has no committed generation")
            response["generation"] = int(meta["generation"])
            if _reading is not None and response["generation"] != _reading.generation:
                raise ValueError("index generation changed; start a new search")
            columns = {r[1] for r in db.execute("PRAGMA table_info(docs)")}
            where,params = scope_where(bounds,self.sources.extensions,columns,publication=publication)
            if rejected:
                where += " AND 0"
            if codes:
                where += " AND c.id IN (SELECT rowid FROM words WHERE words MATCH ?)"
                params.append(" OR ".join('"'+code.lower()+'"' for code in codes))
            metadata = "".join(",d."+k for k in ("language","product_version","metadata_conflicts","lifecycle") if k in columns)
            vector=None
            for attempt in range(2):
                stale_paths=set()
                pool = CANDIDATE_DEPTH
                lex = []
                vec = []
                if response["mode"] in {"vector","hybrid"}:
                    try:
                        if not meta.get("model"):
                            raise RuntimeError("no vector index")
                        encoder = self.embedder()
                        if encoder.fingerprint!=meta["model"]:
                            raise RuntimeError("model fingerprint changed; rebuild index")
                        if vector is None:
                            vector = encoder.embed([query],"query")[0]
                        key = None
                        if self._dense is not None and not codes:
                            from .vector_snapshot import epoch
                            stamp = epoch(db,meta)
                            if stamp:
                                key = (stamp,str(self.database.resolve()),meta["identity"],meta["generation"],meta["model"],
                                       meta.get("permissions"),where,tuple(params),len(vector),
                                       publication.revision if publication else None,publication.as_of if publication else None)
                        vec = _vectors(db,where,params,vector,pool,self._dense,key)
                    except (RuntimeError,OSError,HTTPException,ValueError,IndexError,KeyError,TypeError) as exc:
                        response.update(mode="keyword",degraded=True,reason=str(exc)[:240])
                if response["mode"] in {"keyword","hybrid","archive_lookup"}:
                    lex = _fts(db,where,params,query,pool,options(bounds,"path"))
                elif response["mode"]=="exact":
                    rows = db.execute(f"""SELECT c.id FROM chunks c JOIN docs d ON d.path=c.path
                        WHERE {where} AND instr(lower(c.text),lower(?))>0
                        ORDER BY d.path,c.start LIMIT ?""",[*params,query,pool])
                    literals = [r[0] for r in rows]
                    # No literal hits means there is nothing to score. Never relax
                    # this user-visible mode to keyword retrieval on a miss.
                    lexical = dict(_fts(db,where,params,query,pool,options(bounds,"path"))) if literals else {}
                    lex = sorted(((cid,lexical.get(cid,0.0)) for cid in literals),key=lambda item:-item[1])
                elif mode=="metadata":
                    # One original opening range per document; a listing makes no text-match claim.
                    rows = db.execute(f"""SELECT id FROM (
                          SELECT c.id,d.path,ROW_NUMBER() OVER (PARTITION BY d.path ORDER BY c.start,c.id) AS ordinal
                          FROM chunks c JOIN docs d ON d.path=c.path WHERE {where}
                        ) WHERE ordinal=1 ORDER BY path LIMIT ?""",[*params,pool])
                    lex = [(r[0],0.0) for r in rows]
                reciprocal = {}
                if response["mode"]=="hybrid":
                    ranked_ids,reciprocal = _hybrid_order(db,lex,vec)
                    response["fusion_method"] = "anthropic_weighted_reciprocal_rank"
                    wanted_rounds = options(bounds,"round")
                    if (self.config.get("experimental_reference_order", True) is True and not wanted_rounds
                            and not legacy and self._directed is None and _reading is None and "lifecycle" in columns):
                        from .reference_order import linked_order
                        ranked_ids = linked_order(db,ranked_ids,query,self.sources)
                        response["reference_order"] = "bounded-title-v1"
                    scores = None
                else:
                    scores = dict(vec if response["mode"]=="vector" else lex)
                    ranked_ids = list(scores)
                    wanted_rounds = ()
                streams = _cover_requested_rounds(db,ranked_ids,wanted_rounds)
                response["candidate_depth"] = pool
                live_versions = {}
                legacy_lifecycles = {}
                lex_scores,vec_scores = dict(lex),dict(vec)
                lex_ranks = {cid:i for i,(cid,_) in enumerate(lex,1)}
                vec_ranks = {cid:i for i,(cid,_) in enumerate(vec,1)}
                # Limit prefetch to one group. Multi-round scheduling rotates only after a verified hit.
                page = min(limit,20) if len(streams)==1 else 1
                sql = f"""SELECT c.id AS _cid,d.path,d.version,d.round,d.edition,d.kind,c.start,c.end,
                        c.heading,c.text,c.links{metadata} FROM chunks c JOIN docs d ON d.path=c.path"""
                def hydrate(ids):
                    while batch:=list(islice(ids,page)):
                        marks=",".join("?" for _ in batch)
                        found={r["_cid"]: r for r in db.execute(f"{sql} WHERE c.id IN ({marks})",batch)}
                        for cid in batch:
                            yield cid,found[cid]
                streams=deque(hydrate(it) for it in streams)
                rank = 0
                while streams:
                    item = next(streams[0], None)
                    if item is None:
                        streams.popleft()
                        continue
                    rank += 1
                    cid,row = item
                    path = row["path"]
                    if path not in live_versions:
                        try:
                            raw = self.sources.resolve(path).read_bytes()
                            live_versions[path] = digest(raw)
                            if "lifecycle" not in columns:
                                legacy_lifecycles[path] = describe(path,raw.decode("utf-8-sig").splitlines())["lifecycle"]
                        except (OSError,ValueError):
                            live_versions[path] = None
                    if live_versions[path] != row["version"]:
                        stale_paths.add(path)
                        response["stale_skipped"] += 1
                        continue
                    result = dict(row)
                    del result["_cid"]
                    if path in legacy_lifecycles:
                        result["lifecycle"] = legacy_lifecycles[path]
                        if not scope_matches({},result,publication=publication):
                            continue
                    conflicts = result.pop("metadata_conflicts",None)
                    if conflicts:
                        result["metadata_conflicts"] = json.loads(conflicts)
                    score = 1/rank if scores is None else scores[cid]
                    result.update(links=json.loads(row["links"]),library=self.library,score=score,
                                  keyword_score=lex_scores.get(cid),vector_score=vec_scores.get(cid),
                                  keyword_rank=lex_ranks.get(cid),vector_rank=vec_ranks.get(cid),rrf_score=reciprocal.get(cid))
                    if match_type:
                        result["match_type"] = match_type
                    if mode=="metadata":
                        result.update(keyword_score=None,keyword_rank=None)
                    # Advance to the next requested round only when this one yields a result.
                    streams.rotate(-1)
                    page_rows = response["results"]
                    windows = (result,) if _reading is None else _reading.coverage.novel(result, page_rows, limit - len(page_rows))
                    for window in windows:
                        if path in self.relations.by_path:
                            selection = Anchor(path, row["version"], window["start"], window["end"])
                            if any(selection.overlaps(end) for edge in self.relations.by_path[path]
                                   for end in (edge.source, edge.target)):
                                window["review_declared"] = True
                        page_rows.append(window)
                    if len(response["results"])>=limit:
                        break
                if len(response["results"])>=limit or not stale_paths:
                    break
                response["source_refresh_required"]=True
                if attempt or len(stale_paths)>2*CANDIDATE_DEPTH:
                    break
                where += " AND d.path NOT IN ("+",".join("?" for _ in stale_paths)+")"
                params=[*params,*sorted(stale_paths)]
                response["results"]=[]
                response["stale_retries"]=1
            if response.get("stale_retries") and publication and self._publication_view(publication_as_of,publication.revision)!=publication:
                raise ValueError("publication changed; search again")
        if response["mode"]=="hybrid" and self.config.get("experimental_evidence_pack") is True:
            from .support_pack import pack
            response["evidence_context"] = pack(query,response["results"],True)
        return response

    def _check_library(self, library):
        if library is not None and library != self.library:
            raise PermissionError("corpus is not authorized")

    def read_source(self,path,start=1,end=None,expected_version=None,section=None,library=None,include_review_sources=False,context="lines",scope=None,max_chars=None,publication_as_of=None,publication_revision=None, *, _excerpt_pass=None):
        publication=self._publication_view(publication_as_of,publication_revision)
        if publication and (publication_as_of is None or publication_revision is None or not expected_version):
            raise ValueError("publication read requires a query date, snapshot and exact original revision")
        bounds = compile_scope(scope, {"library":library} if library is not None else {})
        self._check_library(bounds.get("library"))
        if type(include_review_sources) is not bool:
            raise ValueError("include_review_sources must be a boolean")
        if not isinstance(path,str):
            raise ValueError("path must be a string")
        if context not in ("lines","passage","section"):
            raise ValueError("context must be lines, passage or section")
        if max_chars is not None and (context!="section" or type(max_chars)!=int or not 1<=max_chars<=SECTION_CHAR_LIMIT):
            raise ValueError("max_chars requires context=section and an integer between 1 and 12000")
        section_open = context == "section"
        if section_open:
            if (section is not None or include_review_sources or end is None or
                    not isinstance(expected_version,str) or not re.fullmatch(r"[0-9a-f]{64}",expected_version)):
                raise ValueError("section context requires a path, exact start/end and full SHA-256; use a separate call for relations")
            if PurePosixPath(path).suffix.lower() not in (".md",".markdown"):
                raise ValueError("section context requires a Markdown source")
        elif "#" in path or (path.startswith("[[") and path.endswith("]]")):
            wikilink=path.startswith("[[") and path.endswith("]]")
            if wikilink:
                path=path[2:-2].split("|",1)[0]
            literal=False
            if not wikilink and PurePosixPath(path).suffix.lower() in self.sources.extensions:
                try:
                    self.sources.resolve(path,alias=False)
                    literal=True
                except FileNotFoundError:
                    pass
            if not literal:
                path,sep,anchor=path.partition("#")
                section=section or (anchor if sep else None)
        path_bounds = {k:v for k,v in bounds.items() if k in ("path","ext")}
        if path_bounds:
            canonical = self.sources.resolve(path,alias=not section_open).relative_to(self.sources.root).as_posix()
            if not scope_matches(path_bounds,{"path":canonical}):
                raise PermissionError("source outside requested scope")
            path = canonical
        if _excerpt_pass is None:
            path,version,lines = self.sources.load(path,alias=not section_open)
        else:
            if path not in _excerpt_pass:
                _excerpt_pass.clear()
                _excerpt_pass[path] = self.sources.load(path,alias=not section_open)
            path,version,lines = _excerpt_pass[path]
        if publication and (path,version) not in publication.eligible:
            raise PermissionError("source outside the verified publication view")
        metadata = describe(path,lines)
        if publication:
            metadata.update(publication.receipt())
        if not scope_matches(bounds,dict(path=path,version=version,library=self.library,**metadata),
                             publication=publication):
            raise PermissionError("source outside requested scope")
        if expected_version is not None and version!=expected_version:
            raise ValueError("source revision changed; search again")
        if type(start)!=int or start<1 or (end is not None and (type(end)!=int or end<start)):
            raise ValueError("line range must be positive, inclusive and increasing")
        if not lines:
            raise ValueError("empty source")
        heading = ""
        openness = None
        if section_open:
            if end > len(lines):
                raise ValueError("section anchor exceeds source length")
            anchor = {"start":start,"end":end}
            window = _section_window(lines,start,end)
            cap = max_chars if max_chars is not None else SECTION_CHAR_DEFAULT
            missing = None
            if window is None:
                missing = "cross_section_anchor"
            else:
                lo,hi,heading,required = window
                # Measure before constructing the expanded text. Never return a
                # prefix as a complete section (a condition may be on its last line).
                if hi-lo+1>5000 or sum(len(line) for line in lines[lo-1:hi])+(hi-lo)>cap:
                    missing = "section_budget"
                else:
                    start,end = lo,hi
                openness = dict(status="needs_context" if required else "original",
                                anchor=anchor,opened={"start":start,"end":end},
                                section={"start":lo,"end":hi},
                                required_ranges=required, max_chars=cap)
            if missing:
                result = dict(library=self.library,path=path,version=version,
                              start=anchor["start"],end=anchor["end"],**metadata)
                # Do not echo a multi-section anchor, nor a large anchor, as an excerpt.
                if window is None or end-start+1>5000 or sum(len(line) for line in lines[start-1:end])+(end-start)>cap:
                    result["section_evidence"] = dict(status="need_original",reason=missing,anchor=anchor,max_chars=cap)
                    return result
                openness.update(status="anchor_only",reason=missing)
        lower_bound = 1
        bound = len(lines)
        if section:
            span = named_section(path,lines,section)
            if span is None:
                raise ValueError("section missing or ambiguous; use a line range")
            lower_bound,bound,heading = span
            start = max(start,lower_bound)
        if start>bound:
            raise ValueError("line range starts beyond source or section")
        if context == "passage":
            anchor_end = min(end if end is not None else start,bound)
            if anchor_end < start:
                raise ValueError("requested line range does not overlap the section")
            # Reuse indexing boundaries, including protected lemma blocks, on the verified live file.
            for part in passages(path,lines):
                if part.start > anchor_end:
                    break
                if part.end >= start:
                    start = max(lower_bound,min(start,part.start))
                    end = min(bound,max(anchor_end,part.end))
            if end is None:
                end = anchor_end
            if end-start+1 > 5000:
                raise ValueError("expanded passage exceeds 5000 lines; request explicit line ranges")
        requested_end = min(end,bound) if end is not None else bound
        if requested_end<start:
            raise ValueError("requested line range does not overlap the section")
        stop = min(requested_end,start+(4999 if end is not None or section else 47))
        body = "\n".join(lines[start-1:stop])
        if len(body.encode("utf-8")) > 1024*1024:
            raise ValueError("selection exceeds 1 MiB; request a smaller range")
        if _excerpt_pass is not None:
            return dict(library=self.library,path=path,version=version,start=start,end=stop,
                        text=body,truncated=stop<requested_end,**(publication.receipt() if publication else {}))
        if not heading:
            for _,match in source_headings(path,lines[:start]):
                heading = match[2]
        def accepts(name,sha,content):
            return scope_matches(bounds,dict(path=name,version=sha,library=self.library,**describe(name,content)),
                                 publication=publication)
        tables = table_context(path,version,lines,start,stop)
        if section_open:
            # No related file read, backlinks or out-of-budget table text is
            # returned from the new path. Existing focused tools retain those.
            backlinks,backlinks_status,relations = [],"not_requested",{}
            metadata["section_evidence"] = openness
            tables = [t for t in tables if start <= t["header"]["start"] <= t["header"]["end"] <= stop
                      and ("units" not in t or start <= t["units"]["start"] <= t["units"]["end"] <= stop)]
        else:
            backlinks,backlinks_status = incoming(self,path,version,lines,start,stop,accepts=accepts)
            relations = self.relations.read(self.sources,Anchor(path,version,start,stop),len(lines),include_review_sources,accepts)
            if expected_version and metadata["lifecycle"]=="current" and metadata["product_version"]:
                metadata.update(instruction_metadata(lines,start,stop) or {})
        if tables:
            metadata["table_context"] = tables
        if publication:
            metadata["publication_excerpt_sha256"]=digest(body.encode())
        return dict(library=self.library,path=path,start=start,end=stop,text=body,version=version,
                    passage_review=relations,backlinks=backlinks,backlinks_status=backlinks_status,
                    heading=heading,links=list(dict.fromkeys(t for i,t in wiki_uses(islice(lines,stop),strict=is_markdown(path)) if start<=i+1)),truncated=stop<requested_end,
                    next_start=stop+1 if stop<requested_end else None,total_lines=len(lines),**metadata)
