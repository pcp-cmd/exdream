"""A single bounded exact-vector snapshot. Only a coherently published SQLite epoch may be reused."""
import secrets
import sqlite3
import threading

# Any ordinary write to the corpus rows makes an old epoch unusable immediately
# within that transaction. An old indexer can still write: it simply cannot rearm the cache.
TRIGGERS = {
    f"dense_epoch_{table}_{verb.lower()}":
        f"CREATE TRIGGER dense_epoch_{table}_{verb.lower()} AFTER {verb} ON {table} "
        "BEGIN DELETE FROM meta WHERE key='dense_epoch'; END"
    for table in ("docs","chunks") for verb in ("INSERT","UPDATE","DELETE")
}


def _guards(db):
    return dict(db.execute("SELECT name,sql FROM sqlite_schema WHERE type='trigger' AND name GLOB 'dense_epoch_*'"))


def protect(db):
    """Create missing guards transactionally. A different pre-existing guard is not trusted."""
    current = _guards(db)
    cookie = db.execute("SELECT value FROM meta WHERE key='dense_epoch_schema'").fetchone()
    if current != TRIGGERS or not cookie or cookie[0] != str(db.execute("PRAGMA schema_version").fetchone()[0]):
        # Unknown history/guard repair: never re-sign the previously cached epoch.
        db.execute("DELETE FROM meta WHERE key='dense_epoch'")
    for name,sql in TRIGGERS.items():
        if name not in current:
            db.execute(sql)
    if _guards(db) != TRIGGERS:
        db.execute("DELETE FROM meta WHERE key='dense_epoch'")
        return False
    return True


def seal(db, protected):
    if not protected:
        return
    db.execute("INSERT OR IGNORE INTO meta(key,value) VALUES('dense_epoch',?)",(secrets.token_hex(16),))
    schema = str(db.execute("PRAGMA schema_version").fetchone()[0])
    db.execute("INSERT OR REPLACE INTO meta VALUES('dense_epoch_schema',?)",(schema,))


def epoch(db, meta):
    value = meta.get("dense_epoch")
    if not value:
        return None
    try:
        if meta.get("dense_epoch_schema") != str(db.execute("PRAGMA schema_version").fetchone()[0]):
            return None
        # Do not trust a DB merely because it contains a plausible token.
        return value if _guards(db)==TRIGGERS else None
    except sqlite3.DatabaseError:
        return None  # Optional acceleration cannot make an unverifiable epoch usable.


class VectorSnapshot:
    """There is one retained entry per owner and at most one active builder, even across threads."""
    def __init__(self, mib=48):
        if type(mib) is not int or not 0<=mib<=256:
            raise ValueError("vector_snapshot_mib must be an integer between 0 and 256")
        self.limit = mib * 1024**2
        self.lock = threading.Lock()
        self.key = self.entry = None
        self.building = False

    def invalidate(self):
        with self.lock:
            self.key = self.entry = None

    def search(self,key,rows,q,k,np):
        from .vector_scan import exact_topk
        try:
            return self._search(key,rows,q,k,np)
        except MemoryError:
            self.invalidate()
        # Release the failed NumPy call's traceback and its arrays before retrying.
        try:
            return exact_topk(rows(),q,k,None)
        except MemoryError as exc:
            raise RuntimeError("insufficient memory for exact vector search") from exc

    def _search(self,key,rows,q,k,np):
        from .vector_scan import exact_topk, blocks, score_blocks
        if not self.limit or np is None or key is None:
            self.invalidate()
            return exact_topk(rows(),q,k,np)
        with self.lock:
            if self.key != key:
                self.key,self.entry = key,None
            cached = self.entry
            build = cached is None and not self.building
            if build:
                self.building = True
        if cached is not None:
            return score_blocks(cached,q,k,np)
        if not build:
            return exact_topk(rows(),q,k,np)
        retained = []
        used = 0
        def capture():
            nonlocal used
            for block in blocks(rows(),len(q),np):
                used += block[0].nbytes + block[1].nbytes + 1024
                if used <= self.limit:
                    retained.append(block)
                else:
                    retained.clear()
                yield block
        try:
            result = score_blocks(capture(),q,k,np)
            with self.lock:
                if self.key == key and used <= self.limit:
                    self.entry = tuple(retained)
            return result
        finally:
            with self.lock:
                self.building = False
