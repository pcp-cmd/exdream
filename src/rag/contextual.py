"""Offline document context: original documents and source-reader payloads are never rewritten."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from hashlib import sha256
from time import monotonic
import ipaddress,json,os,re,sqlite3,tempfile,urllib.request,urllib.parse,uuid
from typing import Protocol
FMT='document-context-1'
# Only these released prompt bytes own unqualified v1 cache keys.
LEGACY_PROMPT_SHA='91633fc9134991957e6d4585c95f3a663e46dee549b78e2f42fa4b279c28d267'
P=Path(__file__).with_name('context_prompt.json')
def H(x):return sha256(x.encode() if isinstance(x,str) else x).hexdigest()
_encode=json.JSONEncoder(ensure_ascii=False,sort_keys=True,separators=(',',':')).encode
def seal(x):return H(_encode(x))
def atomic(f,value):
 f=Path(f);f.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
 with tempfile.NamedTemporaryFile(mode='w',encoding='utf8',dir=f.parent,prefix='.context-',delete=False) as tmp:
  try:json.dump(value,tmp,ensure_ascii=False,separators=(',',':'));tmp.flush();os.fsync(tmp.fileno())
  except BaseException:tmp.close();Path(tmp.name).unlink(missing_ok=True);raise
 os.replace(tmp.name,f)
def _formats(raw):
 p=json.loads(raw);return p['DOCUMENT_CONTEXT_PROMPT'],p['CHUNK_CONTEXT_PROMPT']
def messages(doc,chunk,formats=None):
 a,b=_formats(P.read_bytes()) if formats is None else formats
 return [a.format(doc_content=doc),b.format(chunk_content=chunk)]
class Writer(Protocol):
 fingerprint:str
 def write(self,full_document:str,current_chunk:str)->tuple[str,dict]:...
class ReplayOnly:
 def __init__(self,fingerprint):self.fingerprint=fingerprint
 def write(self,*args):raise LookupError('no matching frozen context')
class NoRedirect(urllib.request.HTTPRedirectHandler):
 def redirect_request(self,*args):raise ValueError('offline generator may not redirect')
class LoopbackWriter:
 def __init__(self,endpoint,model,model_digest,*,max_tokens=192,slot=0,timeout=550):
  u=urllib.parse.urlsplit(endpoint)
  if u.scheme!='http' or not ipaddress.ip_address(u.hostname or '').is_loopback or u.username or u.password or u.query or u.fragment or u.path.rstrip('/') not in ('','/v1'):raise ValueError('only explicit direct loopback model endpoints are supported')
  if not re.fullmatch('[0-9a-f]{64}',model_digest) or not model.strip() or not 8<=max_tokens<=2048:raise ValueError('pin model digest, model name and output limit')
  self.url=f'{u.scheme}://{u.netloc}/v1/chat/completions';self.model=model;self.cap=max_tokens;self.slot=slot;self.timeout=timeout;self.opener=urllib.request.build_opener(urllib.request.ProxyHandler({}),NoRedirect())
  raw=P.read_bytes();self._formats=_formats(raw);self.prompt_sha=H(raw)
  self.checked=False;self.fingerprint=seal([FMT,'loopback-chat-v1',model,model_digest,self.prompt_sha,max_tokens,0])
 def write(self,full_document,current_chunk):
  if not self.checked:
   with self.opener.open(self.url.removesuffix('/chat/completions')+'/models',timeout=min(15,self.timeout)) as f: inventory=json.loads(f.read(200001))
   if self.model not in [m.get('id') for m in inventory['data'] if isinstance(m,dict)]:raise ValueError('local generator alias does not match')
   self.checked=True
  a,b=messages(full_document,current_chunk,self._formats);r=urllib.request.Request(self.url,data=json.dumps(dict(model=self.model,messages=[dict(role='user',content=a+b)],temperature=0,seed=0,max_tokens=self.cap,cache_prompt=True,id_slot=self.slot,stream=False)).encode(),headers={'Content-Type':'application/json'})
  now=monotonic()
  with self.opener.open(r,timeout=self.timeout) as f:raw=f.read(256001)
  if len(raw)>256000:raise ValueError('oversize writer reply')
  yy=json.loads(raw);item=yy['choices'][0]
  if item.get('finish_reason')!='stop':raise ValueError('background incomplete')
  return item['message']['content'],{'seconds':round(monotonic()-now,4),'usage':yy.get('usage',{}),'timings':yy.get('timings',{})}
@dataclass(frozen=True)
class Segment:
 key:str
 text:str
 source_text:str|None=None
@dataclass(frozen=True)
class Document:
 path:str
 version:str
 text:str
 segments:tuple[Segment,...]
class _Corpus:
 def __init__(self,owner):self.rejected_sources=[];self._it=_documents(owner,self.rejected_sources)
 def __iter__(self):return self
 def __next__(self):return next(self._it)
def corpus(owner):return _Corpus(owner)
def _documents(owner,rejected):
 from .sources import passages,digest,scan
 for path,f in scan(owner.sources,rejected):
  if f is None:continue
  raw=f.read_bytes()
  try:s=raw.decode('utf-8-sig')
  except UnicodeDecodeError as exc:
   rejected.append({"path":path,"error":"invalid_utf8","byte_offset":len(raw)-len(exc.object)+exc.start});continue
  lines=s.splitlines();kept=s.splitlines(keepends=True)
  # Quote the target with its original internal line endings even on a CRLF vault.
  ps=tuple(Segment(p.key,p.text,''.join(kept[p.start-1:p.end-1])+lines[p.end-1]) for p in passages(path,lines))
  yield Document(path,digest(raw),s,ps)
def _key(library,writer,path,version,body_hash,key,chunk_hash):return seal([FMT,library,writer,path,version,body_hash,key,chunk_hash])
def _header(library,writer):
 return dict(format=FMT,library=library,writer=writer,prompt_sha=H(P.read_bytes()))
def _records(envelope,header):
 if not isinstance(envelope,dict) or any(envelope.get(k)!=v for k,v in header.items()) or not isinstance(envelope.get('documents'),dict):
  raise ValueError('incompatible or invalid context snapshot')
 return envelope['documents']
def _cache_writer(header):
 return header['writer'] if header['prompt_sha']==LEGACY_PROMPT_SHA else [header['writer'],header['prompt_sha']]
def identity(library,writer,doc,part):return _key(library,_cache_writer(_header(library,writer)),doc.path,doc.version,H(doc.text),part.key,H(part.text))
def valid(rec,k,chunk_hash=None):
 if not isinstance(rec,dict) or rec.get('key')!=k or not isinstance(rec.get('text'),str) or not 0<len(rec['text'].strip())<=1800 or chr(0) in rec['text']:return False
 if not isinstance(rec.get('chunk_hash'),str) or not re.fullmatch('[0-9a-f]{64}',rec['chunk_hash']):return False
 if chunk_hash is not None and rec['chunk_hash']!=chunk_hash:return False
 return rec.get('text_sha')==H(rec['text']) and rec.get('seal')==seal([k,rec['text_sha']])
def clean_reply(reply):
 if not isinstance(reply,(list,tuple)) or len(reply)!=2 or not isinstance(reply[0],str):raise ValueError('invalid writer result')
 txt=reply[0].strip();m=reply[1] if isinstance(reply[1],dict) else {}
 if not txt or len(txt)>1800 or chr(0) in txt:raise ValueError('invalid background text')
 usage=m.get('usage');timing=m.get('timings');meta={'usage':{},'timings':{}}
 if isinstance(usage,dict):
  meta['usage']={k:v for k,v in usage.items() if k in ('prompt_tokens','completion_tokens','total_tokens') and type(v) is int and 0<=v<=100000000}
 if isinstance(timing,dict):
  meta['timings']={k:v for k,v in timing.items() if isinstance(k,str) and len(k)<64 and type(v) in (int,float) and 0<=v<100000000000}
 if type(m.get('seconds')) in (float,int) and 0<=m['seconds']<10000000:meta['seconds']=m['seconds']
 return txt,meta
def prepare(documents,library,writer,snapshot,cache,*,restore=None,on_document=None):
 """Single writer. Store each finished chunk immediately; publish the new snapshot by atomic rename."""
 store=Path(cache);store.mkdir(mode=0o700,parents=True,exist_ok=True);target=Path(snapshot)
 try:lk=os.open(store/'.preparing',os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
 except FileExistsError:raise RuntimeError('another preparation or interrupted lock; verify writer stopped before recovering')
 os.write(lk,str(os.getpid()).encode());os.close(lk);start=monotonic();records={};report=dict(documents=0,segments=0,new=0,reused=0,restored=0,failed=0,failures=[],input_tokens=0,output_tokens=0)
 try:
  header=_header(library,writer.fingerprint);cache_writer=_cache_writer(header)
  if getattr(writer,'prompt_sha',header['prompt_sha'])!=header['prompt_sha']:raise ValueError('writer was bound to another prompt; create a new writer')
  prior=_records(json.loads(Path(restore).read_bytes()),header) if restore else {}
  for doc in documents:
   if doc.path in records:raise ValueError('duplicate source path')
   report['documents']+=1;ds=records[doc.path]={'version':doc.version,'source_hash':H(doc.text),'segments':{}};old=prior.get(doc.path,{})
   known=old.get('segments',{}) if isinstance(old,dict) else {}
   if not isinstance(known,dict):known={}
   seen=set()
   for part in doc.segments:
    if part.key in seen:raise ValueError('duplicate original chunk key')
    seen.add(part.key)
    part_sha=H(part.text);report['segments']+=1;k=_key(library,cache_writer,doc.path,doc.version,ds['source_hash'],part.key,part_sha);dest=store/k[:2]/(k+'.json');r=None
    try:
     # One read, not a separate stat before every cache hit. Corrupt entries still regenerate.
     try:r=json.loads(dest.read_bytes())
     except (ValueError,OSError):r=None
     if valid(r,k,part_sha):report['reused']+=1
     elif valid(r:=known.get(part.key),k,part_sha):report['restored']+=1;atomic(dest,r)
     else:
      txt,m=clean_reply(writer.write(doc.text,part.source_text if part.source_text is not None else part.text));r=dict(key=k,chunk_hash=part_sha,text=txt,text_sha=H(txt),meta=m);r['seal']=seal([k,r['text_sha']])
      if not valid(r,k):raise ValueError('invalid background')
      if not hasattr(writer,'prompt_sha') and H(P.read_bytes())!=header['prompt_sha']:raise ValueError('context prompt changed during generation')
      atomic(dest,r);report['new']+=1;usage=m.get('usage',{});report['input_tokens']+=int(usage.get('prompt_tokens',0));report['output_tokens']+=int(usage.get('completion_tokens',0))
     ds['segments'][part.key]=r
    except (ValueError,KeyError,TypeError,LookupError,OSError,TimeoutError,RuntimeError,AttributeError) as e:
     report['failed']+=1;report['failures'].append([doc.path,part.key,type(e).__name__])
   if on_document:on_document(doc,ds,report)
  if H(P.read_bytes())!=header['prompt_sha']:raise ValueError('context prompt changed during preparation; retry')
  atomic(target,{**header,'documents':records});report['seconds']=round(monotonic()-start,4);report['status']='complete' if not report['failed'] else ('raw_only' if report['failed']==report['segments'] else 'partial')
  if rejected:=getattr(documents,'rejected_sources',None):
   report['rejected_files']=list(rejected)
   if report['status']=='complete':report['status']='partial' if records else 'raw_only'
  return report
 finally:(store/'.preparing').unlink(missing_ok=True)
def mode(cfg):
 oc=cfg.get('offline_context') or {};v=oc.get('mode','off')
 if v not in ('off','bm25','vector','both'):raise ValueError('invalid offline_context.mode')
 return v
class View:
 def __init__(self,owner):
  self.library=owner.library;self.mode=mode(owner.config);self.docs={};self.writer='';self.problem=''
  if self.mode=='off':return
  try:
   p=owner.config['offline_context']['snapshot'];v=json.loads(Path(p).read_bytes())
   if not isinstance(v,dict) or not isinstance(v.get('writer'),str):raise ValueError()
   header=_header(self.library,v['writer']);self.docs=_records(v,header);self.writer=v['writer'];self._cache_writer=_cache_writer(header)
  except (OSError,ValueError,KeyError,TypeError,AttributeError):self.problem='missing_or_invalid_snapshot'
 def for_doc(self,path,version,text):
  src=self.docs.get(path,{})
  if not isinstance(src,dict) or not isinstance(src.get('segments'),dict):return {},''
  body_hash=H(text)
  if src.get('version')!=version or src.get('source_hash')!=body_hash:return {},''
  ds={}
  for pk,r in src['segments'].items():
   if not isinstance(r,dict):continue
   k=_key(self.library,self._cache_writer,path,version,body_hash,pk,r.get('chunk_hash'))
   if valid(r,k):ds[pk]=(r['chunk_hash'],r['text'])
  return ds,seal(sorted((k,h,H(s)) for k,(h,s) in ds.items())) if ds else ''
def prefix(context,original):return context+'\n\n'+original if context else original
