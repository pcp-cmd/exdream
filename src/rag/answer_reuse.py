"""Reuse a previously issued review only after this request retrieved the identical evidence."""
import hashlib
from contextlib import closing
from http.client import HTTPException
import json
from pathlib import Path
import re
import sqlite3
import time

from .request_fields import chinese_answer

JOB = "_handler_review_job"
ISSUE = "_pending_review_record"
MAX_AGE = 3600
OUTPUT_FIELDS = ("status","answer","citations","missing","generation","requested_mode","answer_policy")


def _digest(value):
    return hashlib.sha256(json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(",",":"),
                                     allow_nan=False).encode()).hexdigest()


def qualified(reply, question):
    generation=reply.get("generation",{})
    claims=generation.get("claims",[])
    notes=reply.get("citations",[])
    calls=generation.get("calls",[])
    review=generation.get("verification_request_id")
    if (reply.get("status")!="evidence" or reply.get("missing") or generation.get("next_query")
            or any(generation.get(k) for k in ("previous_attempts","followup_attempts","reused_calls"))
            or generation.get("citation_assurance")!="verified" or not claims or not notes
            or generation.get("status") not in ("generated","source_answer")
            or not review or not any(c.get("request_id")==review and c.get("http_status")==200 for c in calls)):
        return False
    zh=chinese_answer(question)
    for claim in claims:
        text=claim.get("text","")
        if (not text or claim.get("citation_status")!="verified"
                or (zh and not re.search(r"[\u3400-\u9fff]",text))
                or (not zh and not re.search(r"[A-Za-z]",text))):
            return False
        # Only complete literal sentences carrying their own verified final footnote qualify.
        supported=False
        for line in reply["answer"].splitlines():
            body,sep,tail=line.rpartition(" [")
            if body!=text or not sep or not re.fullmatch(r"[1-9]\d*\]",tail):
                continue
            number=int(tail[:-1])
            if 1<=number<=len(notes) and text in notes[number-1].get("text","").splitlines():
                supported=True
                break
        if not supported:return False
    return True


def key_for(config,request,pin,sources,trace,plan):
    """The caller already obtained these rows via the registered, scope-checked tool chain."""
    from .indexing import readonly
    from .embedding import model_digest
    from .runtime import AnswerRuntime
    local=config.get("local_planner") or {}
    guard=config.get("_publication_config_guard")
    if (not pin or not guard or not request.get(JOB) or request.get("source") or not sources
            or not config.get("citation_verification",local.get("citation_verification",False))
            or not local.get("model_file") or not local.get("sha256") or local.get("provider","loopback")!="loopback"
            or any(t.get("degraded") or t.get("error") for t in trace)):
        return None
    try:
        if model_digest(local["model_file"])!=local["sha256"]:return None
        AnswerRuntime(local).check()
        package=Path(__file__).resolve().parent
        files=sorted(package.glob("*.py"))+sorted((package.parent/"harness").glob("*.mjs"))
        code=[(p.relative_to(package.parent).as_posix(),hashlib.sha256(p.read_bytes()).hexdigest()) for p in files]
        binary=model_digest(local["binary"])
        ordinary={k:v for k,v in request.items() if k not in (JOB,"previous")}
        with closing(readonly(Path(config["state"])/"knowledge.sqlite3")) as db:
            index=dict(db.execute("SELECT key,value FROM meta"))
        if not index.get("generation"):return None
        return _digest([guard,code,binary,index,ordinary,pin.revision,pin.as_of,sorted(pin.eligible),sources,trace,plan])
    except (KeyError,TypeError,ValueError,OSError,RuntimeError,HTTPException,sqlite3.Error):
        return None


def lookup(store,job,request,key,trace):
    if not key or not isinstance(job,(tuple,list)) or len(job)!=3:return None
    clean={k:v for k,v in request.items() if k not in (JOB,"previous")}
    with store.connection() as db:
        row=db.execute("""SELECT active.request, previous.reply, issued.body, issued.digest, previous.id
            FROM messages AS active JOIN reusable_publications AS issued ON issued.session=active.session
            JOIN messages AS previous ON previous.session=issued.session AND previous.id=issued.id
            JOIN handler_issues AS local ON local.session=previous.session AND local.id=previous.id
            WHERE active.session=? AND active.id=? AND active.lease=? AND active.expiry>?
            AND active.reply IS NULL AND issued.signature=? AND previous.replied<=active.created
            AND previous.replied>=?""",(*job,time.time(),key,time.time()-MAX_AGE)).fetchone()
    if row is None or json.loads(row[0])!=clean:return None
    reply=json.loads(row[1]);body=row[2]
    if _digest([key,body,reply])!=row[3] or not qualified(reply,clean["question"]):return None
    result={k:reply[k] for k in OUTPUT_FIELDS}
    result["answer"]=body
    result["trace"]=trace
    generation=result["generation"]
    calls=generation.pop("calls")
    generation["reused_publication"]={"message_id":row[4],"calls":calls}
    generation.update(calls=[],usage={},total_usage={})
    return result


def answer(config,request,pin,sources,trace,plan,generate):
    key=key_for(config,request,pin,sources,trace,plan)
    if not key:return generate()
    from .handler import MessageStore
    try:
        found=lookup(MessageStore(config),request[JOB],request,key,trace)
    except (OSError,sqlite3.Error,ValueError,TypeError,KeyError):
        found=None
    if found is not None:return found
    fresh=generate()
    if qualified(fresh,request["question"]):
        fresh[ISSUE]=(key,fresh["answer"])
    return fresh


def remember(db,session,message,reply,signed,question):
    if not signed or not qualified(reply,question):return
    signature,body=signed
    if not reply.get("publication") or not reply["answer"].endswith("\n\n"+body):return
    db.execute("""INSERT OR REPLACE INTO reusable_publications(session,signature,id,body,digest)
                  VALUES (?,?,?,?,?)""",(session,signature,message,body,_digest([signature,body,reply])))
    # A hit never extends the expiry of an original review. Bound the extra per-session index.
    db.execute("""DELETE FROM reusable_publications WHERE session=? AND rowid NOT IN
               (SELECT rowid FROM reusable_publications WHERE session=? ORDER BY rowid DESC LIMIT 64)""",(session,session))
