"""Offer a bounded menu of original paragraphs to the optional local reading planner."""
import math
import re
from collections import Counter
from itertools import chain, zip_longest

from .sources import terms


def paragraph_ranges(item, *, skip_front_matter=True, heading=re.compile(r"^\s*#{1,6}\s+\S")):
    """Yield body paragraphs with their original, inclusive line numbers."""
    lines = item["text"].splitlines()
    first = 0
    if skip_front_matter and item["start"] == 1 and lines and lines[0].strip() == "---":
        first = next((i+1 for i, line in enumerate(lines[1:], 1) if line.strip() in ("---", "...")), 0)
    separators = (i for i in range(first, len(lines)) if not lines[i].strip() or heading.match(lines[i]))
    for stop in chain(separators, (len(lines),)):
        if first < stop:
            yield item["start"] + first, item["start"] + stop - 1, "\n".join(lines[first:stop])
        first = stop + 1


def round_robin(groups):
    """Visit each source's next item in order, omitting exhausted sources."""
    for turn in zip_longest(*groups):
        yield from (item for item in turn if item is not None)


def menu(question, hits, budget=16000):
    """Keep alternatives from lower-ranked files and independently verifiable source positions."""
    words=set(terms(question))
    if not words:
        return []
    groups=[];frequency=Counter()
    for rank,item in enumerate(hits[:20],1):
        h=set(terms(str(item.get("heading") or "")))
        options=[]
        for start,end,text in paragraph_ranges(item, skip_front_matter=False, heading=re.compile(r"^\s*#{1,6}\s")):
            if not 16 <= len(text) <= 1800 or re.fullmatch(r"[\W_]+", text):
                continue
            match=words.intersection(terms(text))
            frequency.update(match)
            options.append((match,dict(rank=rank,path=item["path"],version=item["version"],start=start,end=end,
                                       text=text,round=item.get("round",""),language=item.get("language",""),heading=item.get("heading",""))))
        groups.append((h,options))
    n=sum(len(g) for _,g in groups)
    weights={w:1+math.log((1+n)/(1+frequency[w])) for w in words}
    ordered=[]
    for heading,parts in groups:
        def priority(entry):
            matching,part=entry
            # Headings can identify the subject. A paragraph must supply its own predicate.
            lexical=sum(weights[x] for x in matching)
            return lexical*(1+.15*len(heading & matching)/max(1,len(matching))) / (1+.10*math.log1p(len(part["text"])/200))
        ordered.append([p for _,p in sorted(parts,key=priority,reverse=True)])
    result=[];seen=set();size=0
    for part in round_robin(ordered):
        key=part["path"],part["version"],part["start"],part["end"]
        if key in seen:continue
        seen.add(key)
        cost=len(part["text"])+len(part["path"])+48
        if size+cost>budget:continue
        result.append(dict(part,id=f"P{len(result)+1}"));size+=cost
        if len(result)>=72:return result
    return result


def reading_set(question, options, chosen):
    """Keep a single original focused, and reconcile disagreement across independent sources."""
    from .sources import rounds
    if len(chosen)<2:
        return chosen,"direct"
    multi=(len(rounds(question))>1 or len(re.findall(r"[?？]",question))>1
           or bool(re.search(r"分别|逐一|各自|respectively|compare|contrast",question,re.I)))
    if not multi:
        if chosen[0]["path"]!=chosen[1]["path"]:
            # Multiple different originals competing for one answer need the broader read.
            return [],"competing_sources"
        return chosen[:1],"primary_then_expand"
    if all(x["rank"]>5 for x in chosen[:2]):
        # A multi-part selector can miss the strongest search evidence for an entire side.
        # Re-read the first paragraph from each leading hit and its strongest alternative.
        primary={}
        for candidate in options:
            if candidate["rank"]<=5:
                primary.setdefault(candidate["rank"],candidate)
        distinct={x["id"]:x for x in [*primary.values(),chosen[0]]}
        return list(distinct.values())[:6],"reconcile_search"
    return chosen,"distinct_parts"
