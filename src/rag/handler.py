"""A durable local inbox and one reply slot per message in its original session."""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import sqlite3
import subprocess
import sys
import time
import uuid
from .transport import PACKAGE
from . import answer_reuse


_HISTORY_JOB = "_handler_history_job"


MESSAGE_SCHEMAS = [
    {"name": "list_pending", "description": "Read pending messages in this library.",
     "inputSchema": {"type": "object", "additionalProperties": False,
                     "properties": {"limit": {"type": "integer", "minimum": 1, "maximum": 100}}}},
    {"name": "submit_reply", "description": "Store one reply in the original session.",
     "inputSchema": {"type": "object", "additionalProperties": False,
                     "properties": {"session_id": {"type": "string"}, "message_id": {"type": "string"},
                                    "reply": {"type": "object", "required": ["answer"],
                                              "properties": {"answer": {"type": "string"}}}},
                     "required": ["session_id", "message_id", "reply"]}},
]


def encode(item):
    return json.dumps(item, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _id(value):
    if not isinstance(value, str) or not value.strip() or len(value) > 256 or any(ord(c) < 32 for c in value):
        raise ValueError("Session and message IDs must contain 1–256 printable characters")
    return value


class MessageStore:
    def __init__(self, config):
        self.library = config["library"]
        vault = os.path.normcase(str(Path(config["vault"]).resolve()))
        scope = hashlib.sha256(encode([self.library, vault]).encode()).hexdigest()
        state = Path(config["state"])
        state.mkdir(parents=True, exist_ok=True)
        self.database = state / f"messages-{scope}.sqlite3"
        with self.connection() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("""CREATE TABLE IF NOT EXISTS messages (
                session TEXT NOT NULL, id TEXT NOT NULL, request TEXT NOT NULL,
                created REAL NOT NULL, lease TEXT, expiry REAL, reply TEXT, replied REAL,
                PRIMARY KEY(session,id))""")
            # Legacy rows and public submit_reply calls have no local issuance record.
            db.execute("""CREATE TABLE IF NOT EXISTS handler_issues (
                session TEXT NOT NULL, id TEXT NOT NULL, PRIMARY KEY(session,id))""")
            db.execute("""CREATE TABLE IF NOT EXISTS reusable_publications(
                session TEXT NOT NULL, signature TEXT NOT NULL, id TEXT NOT NULL,
                body TEXT NOT NULL, digest TEXT NOT NULL, PRIMARY KEY(session,signature))""")

    @contextmanager
    def connection(self):
        db = sqlite3.connect(self.database, timeout=5)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def _record(self, row):
        return {"library": self.library, "session_id": row["session"], "message_id": row["id"],
                "status": "replied" if row["reply"] else "pending",
                "reply": json.loads(row["reply"]) if row["reply"] else None}

    def receive(self, session, id_, request):
        _id(session)
        _id(id_)
        if not isinstance(request.get("question"), str) or not 0 < len(request["question"].strip()) <= 3800:
            raise ValueError("Question must contain 1–3800 characters")
        payload = encode(request)
        with self.connection() as db:
            db.execute("INSERT INTO messages(session,id,request,created) VALUES (?,?,?,?) ON CONFLICT DO NOTHING",
                       (session, id_, payload, time.time()))
            row = db.execute("SELECT * FROM messages WHERE session=? AND id=?", (session, id_)).fetchone()
            if row["request"] != payload:
                raise ValueError("This message ID already identifies a different request in this session")
            return self._record(row)

    def claim(self, session, id_, seconds):
        lease = uuid.uuid4().hex
        now = time.time()
        with self.connection() as db:
            changed = db.execute("""UPDATE messages SET lease=?,expiry=? WHERE session=? AND id=?
                AND reply IS NULL AND (lease IS NULL OR expiry<=?)""", (lease, now + seconds, session, id_, now))
            if changed.rowcount:
                row = db.execute("SELECT request FROM messages WHERE session=? AND id=?", (session, id_)).fetchone()
                return lease, json.loads(row["request"])
        return None

    def get(self, session, id_):
        with self.connection() as db:
            row = db.execute("SELECT * FROM messages WHERE session=? AND id=?", (_id(session), _id(id_))).fetchone()
        if not row:
            raise ValueError("Unknown session or message")
        return self._record(row)

    def previous(self, session, id_):
        with self.connection() as db:
            row = db.execute("""SELECT request FROM messages WHERE session=? AND id!=? AND reply IS NOT NULL
                AND replied <= (SELECT created FROM messages WHERE session=? AND id=?) ORDER BY replied DESC LIMIT 1""",
                (session, id_, session, id_)).fetchone()
        return {"question": json.loads(row["request"])["question"]} if row else None

    def previous_issuance(self, job, request):
        if not isinstance(job, (list,tuple)) or len(job)!=3 or not all(isinstance(v,str) for v in job):
            return None
        with self.connection() as db:
            row = db.execute("""SELECT current.request, prior.request AS before, prior.reply
                FROM messages AS current JOIN messages AS prior ON prior.rowid=(
                    SELECT max(rowid) FROM messages WHERE session=current.session AND rowid<current.rowid)
                JOIN handler_issues AS issued ON issued.session=prior.session AND issued.id=prior.id
                WHERE current.session=? AND current.id=? AND current.lease=? AND current.expiry>?
                AND current.reply IS NULL AND prior.replied<=current.created""", (*job,time.time())).fetchone()
        if row:
            stored=json.loads(row["request"])
            for key in ("previous", _HISTORY_JOB):
                stored.pop(key,None)
            if stored==request:
                return json.loads(row["before"]), json.loads(row["reply"])

    def list_pending(self, limit=20):
        if type(limit) is not int or not 1 <= limit <= 100:
            raise ValueError("limit must be an integer between 1 and 100")
        with self.connection() as db:
            rows = db.execute("""SELECT * FROM messages WHERE reply IS NULL AND (lease IS NULL OR expiry<=?)
                               ORDER BY created,session,id LIMIT ?""", (time.time(), limit)).fetchall()
        return {"library": self.library, "messages": [
            {**self._record(row), "request": json.loads(row["request"])} for row in rows]}

    def submit_reply(self, session_id, message_id, reply):
        return self.finish(session_id, message_id, reply, None)

    def finish(self, session, id_, reply, lease, reuse=None):
        if not isinstance(reply, dict) or not isinstance(reply.get("answer"), str) or not reply["answer"].strip():
            raise ValueError("A reply must contain a nonempty answer")
        payload = encode(reply)
        if len(payload.encode()) > 8 * 1024 * 1024:
            raise ValueError("Reply exceeds the local message size limit")
        with self.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT * FROM messages WHERE session=? AND id=?", (_id(session), _id(id_))).fetchone()
            if row is None:
                raise ValueError("Unknown session or message")
            if row["reply"] is not None:
                if row["reply"] != payload:
                    raise ValueError("This message already has a different reply")
                return self._record(row)
            if lease is not None and row["lease"] != lease:
                raise ValueError("Message lease was lost")
            if lease is None and row["lease"] is not None and row["expiry"] > time.time():
                raise ValueError("A handler is processing this message")
            db.execute("UPDATE messages SET reply=?,replied=?,lease=NULL,expiry=NULL WHERE session=? AND id=?",
                       (payload, time.time(), session, id_))
            if (lease is not None and row["expiry"]>time.time() and reply.get("publication")
                    and reply.get("citations") and reply.get("status") in ("evidence","partial")):
                db.execute("INSERT INTO handler_issues(session,id) VALUES (?,?)",(session,id_))
                answer_reuse.remember(db,session,id_,reply,reuse,json.loads(row["request"])["question"])
        return self.get(session, id_)

    def release(self, session, id_, lease):
        with self.connection() as db:
            db.execute("UPDATE messages SET lease=NULL,expiry=NULL WHERE session=? AND id=? AND lease=?",
                       (session, id_, lease))


def continuation_context(config, request):
    """Resolve a leased handler turn; no date or previous reply is accepted from the request."""
    from .knowledge import Knowledge
    from .publication_gate import select_publication_day, witness
    from .scope import archive_scope, compile_scope

    config = dict(config, _confirmed_followup_day=None)
    request = dict(request)
    request.pop("previous", None)
    job = request.pop(_HISTORY_JOB, None)
    prior = MessageStore(config).previous_issuance(job,request) if job else None
    if prior is None:
        return config, request
    before, reply = prior
    try:
        def bounds(turn):
            legacy = config.get("scope_adapter")=="round_archive" and "scope" not in turn
            return compile_scope(turn.get("scope"),archive_scope(turn["question"]) if legacy else None)
        scope = bounds(request)
        if scope!=bounds(before) or request.get("source")!=before.get("source"):
            return config, request
        pin = reply["publication"]
        day = pin["publication_as_of"]
        selected, clarification = select_publication_day(request["question"],request.get("publication_as_of"),confirmed_day=day)
        if clarification or selected!=day:
            return config, request
        cites = reply["citations"]
        origins = {(c["path"],c["version"]) for c in cites}
        if len(origins)!=1 or not all(c.get("publication")==pin for c in cites):
            return config, request
        path, version = next(iter(origins))
        bound = compile_scope(scope, {"path": path, "version": version})
        checked = Knowledge(config).publication_status(day,pin["publication_revision"],bound,[witness(c) for c in cites])
        if checked==pin:
            config["_confirmed_followup_day"] = day
            request.update(scope=bound,previous={"question":before["question"]})
    except (KeyError,TypeError,ValueError,OSError):
        pass
    return config, request


@contextmanager
def _worker_group(proc):
    if os.name != "nt":
        def terminate():
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        yield terminate
        return
    import ctypes
    from ctypes import wintypes
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    kernel.CreateJobObjectW.restype = wintypes.HANDLE
    kernel.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    kernel.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    job = kernel.CreateJobObjectW(None, None)
    try:
        if not job or not kernel.AssignProcessToJobObject(job, int(proc._handle)):
            raise ctypes.WinError(ctypes.get_last_error())
        def terminate():
            if not kernel.TerminateJobObject(job, 1):
                raise ctypes.WinError(ctypes.get_last_error())
        yield terminate
    finally:
        if job:
            kernel.CloseHandle(job)
        if proc.poll() is None:
            proc.kill()
            proc.wait()


def launch(config_path, config, request, harness):
    timeout = float(config.get("timeout", 60))
    limit = int(config.get("tool_limit", 6))
    if harness == "node":
        node = shutil.which("node")
        if node is None:
            raise ValueError("Node.js is required for the node harness")
        command = [node, str(PACKAGE / "harness" / "node.mjs"), sys.executable, config_path,
                   str(max(1, int(timeout * 1000) - 50)), str(limit)]
    elif harness == "python":
        command = [sys.executable, "-m", "rag.python_harness", config_path]
    else:
        raise ValueError("Unknown harness")
    proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            encoding="utf-8", cwd=PACKAGE, start_new_session=(os.name != "nt"),
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                            env=dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8"))
    with _worker_group(proc) as terminate:
        try:
            stdout, stderr = proc.communicate(encode(request) + "\n", timeout=timeout)
        except subprocess.TimeoutExpired:
            terminate()
            proc.communicate()
            raise TimeoutError("Agent deadline exceeded; the message can be retried") from None
    if proc.returncode:
        raise RuntimeError((stderr.strip().splitlines() or ["Agent process failed"])[-1][:500])
    reply = json.loads(stdout)
    reply["harness"] = harness
    return reply


class Handler:
    def __init__(self, config_path):
        from .config import load_config
        self.path = str(Path(config_path).resolve())
        self.config = load_config(self.path)
        self.store = MessageStore(self.config)

    def ask(self, session_id, message_id, question, *, mode="auto", harness=None,
            source=None, start=1, end=None, scope=None, publication_as_of=None):
        from .request_fields import MODES
        if mode not in MODES or harness not in (None, "python", "node"):
            raise ValueError("Invalid search mode or harness")
        request = {"question": question, "mode": mode, "harness": harness or self.config.get("harness", "python")}
        if publication_as_of is not None:
            from .publication_gate import day_arg
            if self.config.get("publication_registry") is None:
                raise ValueError("historical policy date requires an approved registry")
            request["publication_as_of"] = day_arg(publication_as_of)
        if scope is not None:
            from .scope import compile_scope
            request["scope"] = compile_scope(scope)
        if source is not None:
            request.update(source=source, start=start, end=end)
        row = self.store.receive(session_id, message_id, request)
        return self._deliver_stored(row) if row["reply"] else self.process(session_id, message_id)

    def _deliver_stored(self, row):
        signed = row["reply"].get("answer_policy") == "maintainer-faq-v1"
        if not signed and not (row["reply"].get("publication") and row["reply"].get("citations")):
            return row
        with self.store.connection() as db:
            stored = db.execute("SELECT request FROM messages WHERE session=? AND id=?",
                                (row["session_id"], row["message_id"])).fetchone()
        request = json.loads(stored["request"])
        if signed:
            request["_revalidate_maintainer_faq"] = True
            reply = launch(self.path, self.config, request, request.get("harness", self.config["harness"]))
            if reply.get("publication") and any(reply.get(k) != row["reply"].get(k)
                                                 for k in ("publication", "answer", "citations")):
                from .publication_gate import stop
                reply = stop(request,"unverified")
        else:
            from .publication_gate import verify_redelivery
            reply = verify_redelivery(self.path,self.config,request,row["reply"])
        return dict(row, reply=reply)

    def process(self, session, id_):
        timeout = float(self.config.get("timeout", 60))
        deadline = time.monotonic() + timeout
        while True:
            job = self.store.claim(session, id_, timeout + 2)
            if job:
                break
            current = self.store.get(session, id_)
            if current["reply"]:
                return self._deliver_stored(current)
            if time.monotonic() >= deadline:
                raise TimeoutError("Another handler has this message; replay its message ID to retrieve the reply")
            time.sleep(0.08)
        lease, request = job
        try:
            request.pop(_HISTORY_JOB, None)
            request.pop(answer_reuse.JOB, None)
            continuing = False
            if self.config.get("publication_registry") is not None:
                from .publication_gate import is_policy_continuation
                continuing = is_policy_continuation(request["question"])
            if continuing:
                request.pop("previous",None)
                request[_HISTORY_JOB] = (session,id_,lease)
            else:
                request["previous"] = self.store.previous(session, id_)
                if self.config.get("publication_registry") and (self.config.get("local_planner") or {}).get("model_file"):
                    request[answer_reuse.JOB]=(session,id_,lease)
            reply = launch(self.path, self.config, request, request.get("harness", self.config.get("harness", "python")))
            return self.store.finish(session, id_, reply, lease, reuse=reply.pop(answer_reuse.ISSUE,None))
        finally:
            self.store.release(session, id_, lease)
