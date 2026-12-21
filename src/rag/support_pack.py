"""An optional experimental read policy over one already authorized candidate pool.
Neither titles nor lexical scores establish factual support; only original excerpts are returned.
"""
from collections import Counter
from dataclasses import dataclass
import math,re
from .sources import terms

@dataclass(frozen=True)
class Passage:
    cid:int
    path:str
    heading:str
    body:str

_MULTI=re.compile(r'[;；?？!！\n]+|\b(?:and|compared with|compared to|versus)\b|(?:分别|此外|另外|以及|并且)',re.I)
def facets(q):
    parts=[' '.join(terms(s)) for s in _MULTI.split(q) if len(set(terms(s)))>=2]
    return [set(s.split()) for s in parts[:4]] if 1<len(parts)<=4 else []
def title(h,t):
    h=h.strip()
    if not h and (m:=re.match(r'^#{1,6}\s+([^\n]{2,150})',t)):h=m[1]
    ts=terms(h.strip('# '));return tuple(ts) if 0<len(ts)<=12 and (len(ts)>1 or len(ts[0])>=5) else ()
def has_phrase(words,phrase):
    if not phrase:return False
    n=len(phrase);return any(tuple(words[i:i+n])==phrase for i,x in enumerate(words) if x==phrase[0])
def choose(q,batch,cap):
    n=len(batch)
    if n<2:return list(range(n)),{'bridge_choices':0,'facet_choices':0,'reason':'one_or_zero'}
    qset=set(terms(q));asks=facets(q)
    token=[terms(b.body) for b in batch];sets=list(map(set,token))
    titles=[title(b.heading,b.body) for b in batch];tpaths={}
    for b,t in zip(batch,titles):
        if t:tpaths.setdefault(t,set()).add(b.path)
    names=[t if t and len(tpaths[t])==1 else () for t in titles];worddf=Counter(w for s in sets for w in s)
    weights={w:math.log((n+1)/(1+worddf[w])) for g in asks for w in g if worddf[w]}
    denom=[sum(weights.get(w,0) for w in g) for g in asks]
    strength=[[sum(weights.get(w,0.) for w in g&s)/v if v else 0. for g,v in zip(asks,denom)] for s in sets]
    # Exact linked names, not a repeated-parent budget. Resolve only titles in this pool.
    # Keep one source's multiple complementary ranges eligible; an identical body adds no new evidence.
    refs=[];unique=set(names)-{()}
    for b,t,words,wordset in zip(batch,titles,token,sets):
        refs.append({u for u in unique if u!=t and u[0] in wordset and has_phrase(words,u)})
    if not asks and not any(refs):return list(range(n)),{'bridge_choices':0,'facet_choices':0,'reason':'no_observable_obligation_or_link'}
    taken=[0];seen={0};usedtitles={names[0]} if names[0] else set();seenbody={(batch[0].path,' '.join(token[0]))};covered=strength[0][:];pending=set(refs[0]);bridges=0;newfacets=0
    while len(taken)<min(cap,n):
        choices=[]
        for j in range(1,n):
            if j in seen:continue
            linked=bool(names[j] and names[j] in pending and names[j] not in usedtitles)
            gain=max((max(0.,x-y) for x,y in zip(strength[j],covered)),default=0.)
            if (batch[j].path,' '.join(token[j])) in seenbody:gain=0.;linked=False
            bonus=max(float(linked),gain)
            choices.append(((1+bonus)/(60+j+1),-j,j,linked,gain))
        _,_,j,b,gn=max(choices);bridges+=int(b);newfacets+=int(gn>0 and not b);taken.append(j);seen.add(j)
        if names[j]:usedtitles.add(names[j])
        pending.update(refs[j]);covered=[max(x,y) for x,y in zip(covered,strength[j])];seenbody.add((batch[j].path,' '.join(token[j])))
    return taken+[j for j in range(n) if j not in seen],{'bridge_choices':bridges,'facet_choices':newfacets,'reason':'same_pool_marginal_coverage'}
def rerank(db,where,params,prior,q):
    if not prior:return prior,{'reason':'empty','bridge_choices':0,'facet_choices':0}
    ids=','.join('?' for _ in prior)
    entries={c:Passage(c,path,head,body) for c,path,head,body in db.execute(f"""SELECT c.id,c.path,c.heading,c.text FROM chunks c JOIN docs d ON d.path=c.path
                                  WHERE c.id IN ({ids}) AND {where}""",[*prior,*params])}
    if set(entries)!=set(prior):return prior,{'reason':'pool_not_verifiable','bridge_choices':0,'facet_choices':0}
    choice,reason=choose(q,[entries[c] for c in prior],30)
    return [prior[j] for j in choice],reason

def pack(q,read_rows,aware,slots=6,characters=1800):
    rows=[];qwords=set(terms(q));dup=set()
    for rnk,r in enumerate(read_rows):
        for offset,line in enumerate(r['text'].splitlines()):
            if not line.strip() or line.lstrip().startswith('#') or r['start']+offset>r['end']:continue
            norm=' '.join(terms(line));key=(r['path'],r['version'],r['start']+offset)
            if not norm or key in dup:continue
            dup.add(key)
            rows.append((rnk,offset,Passage(len(rows),r['path'],r.get('heading',''),line),dict(path=r['path'],version=r['version'],start=key[2],end=key[2],text=line)))
    if not rows:return []
    # Common query-only line prioritizer; same in control and experimental pack.
    ws=[set(terms(row[2].body)) for row in rows];cnt=Counter(w for z in ws for w in z)
    w={t:math.log((len(ws)+1)/(1+cnt[t])) for t in qwords if cnt[t]};weights=[sum(w[t] for t in w.keys()&s) for s in ws];mx=max(weights)
    perm=sorted(range(len(rows)),key=lambda j:(-(1+weights[j]/mx if mx else 1)/(1+rows[j][0]),rows[j][1],j))
    sorted_rows=[rows[j] for j in perm]
    if aware:
        idx,_=choose(q,[r[2] for r in sorted_rows],min(30,len(sorted_rows)));sorted_rows=[sorted_rows[j] for j in idx]
    answer=[];seen=set();size=0
    for _,_,p,r in sorted_rows:
        norm=(r['path'],r['version'],' '.join(terms(p.body)))
        if norm in seen or size+len(p.body)>characters:continue
        answer.append(r);seen.add(norm);size+=len(p.body)
        if len(answer)>=slots:break
    return answer
