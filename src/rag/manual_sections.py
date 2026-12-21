"""Markdown coordinates for comparing pinned reads, including the scope of each instruction."""
from dataclasses import dataclass, field
from hashlib import sha256
import re

from .sources import HEADING


SCOPE_HEADING = re.compile(
    r"\b(?:applicability|assumptions?|conditions?|prerequisites?|limitations?|restrictions?|exceptions?|"
    r"requirements?)\b|适用|前提|条件|限制|例外", re.I)
APPLICABILITY = re.compile(r"\b(?:if|unless|except|only|before|after|appl(?:ies|icable)|must|requires?|"
                           r"profiles?|modes?|steps?|procedure|columns?|checks?)\b|如果|仅|除非|适用|模式|条件|步骤|列名|核对",re.I)


ANCILLARY = re.compile(r"support|contacts?|service hours|publication history|change ?log|references|"
                       r"技术支持|联系方式|服务时间|出版记录|更新日志|参考资料",re.I)


@dataclass(eq=False)
class Section:
    line: int
    level: int
    name: str
    parents: tuple
    end: int = 0
    children: list = field(default_factory=list)


def instruction_metadata(lines,start,end):
    if not lines or lines[0].strip()!="---":
        return None
    stop=next((n for n,s in enumerate(lines[1:160],1) if s.strip() in ("---","...")),None)
    if stop is None:
        return None
    first=next((n for n in range(stop+1,len(lines)) if lines[n].strip()),None)
    if first is None or not lines[first].startswith("# "):
        return None
    declarations=[]
    for line in lines[1:stop]:
        key,sep,_=line.partition(":")
        if not sep or key.strip().lower() not in ("version","revision","edition","版本","status"):
            declarations.append(line.rstrip())

    nodes=[]
    path=[]
    fence=None
    last_text=first+1
    for n,line in enumerate(lines[first:],first+1):
        mark=re.match(r"^ {0,3}(\x60{3,}|~{3,})",line)
        heading=HEADING.match(line) if not fence and not mark else None
        if heading:
            level=len(heading[1])
            while path and path[-1].level>=level:
                path.pop()
            if nodes:
                nodes[-1].end=last_text
            node=Section(n,level,heading[2],tuple(path))
            if path:
                path[-1].children.append(node)
            path.append(node)
            nodes.append(node)
        if mark:
            if not fence:
                fence=mark[1]
            elif mark[1][0]==fence[0] and len(mark[1])>=len(fence) and not line[mark.end():].strip():
                fence=None
        if line.strip():
            last_text=n
    if not nodes:
        return None
    nodes[-1].end=last_text

    def bounds(node):
        return (node.line,node.end)

    def scope_block(node):
        return bool(SCOPE_HEADING.search(node.name))

    def attached(node):
        if scope_block(node) or APPLICABILITY.search(node.name):
            return True
        return any(APPLICABILITY.search(s) for s in lines[node.line:node.end]) or any(
            attached(child) for child in node.children)

    def subtree(node):
        yield bounds(node)
        for child in node.children:
            yield from subtree(child)

    sections=[]
    for node in nodes:
        if not (node.line<=end and node.end>=start):
            continue
        root=node.parents[0] if node.parents else node
        required=[]
        unresolved=[]
        for parent in node.parents:
            if parent is root:
                lo=parent.line if APPLICABILITY.search(parent.name) else parent.line+1
                if lo<=parent.end:
                    required.append((lo,parent.end))
            else:
                required.append(bounds(parent))
            for child in parent.children:
                if child is not node and child not in node.parents and scope_block(child):
                    required.extend(subtree(child))
        for child in node.children:
            if attached(child):
                required.extend(subtree(child))
            elif child.children or not ANCILLARY.fullmatch(child.name):
                ranges=list(subtree(child))
                required.extend(ranges)
                unresolved.extend(ranges)
        if node is not root or APPLICABILITY.search(root.name):
            required.append((node.line,node.line))
        sections.append(dict(title=root.name,heading_line=node.line,end=node.end,
                             scope_ranges=sorted(set(required)),unresolved_scope=unresolved))
    if not sections:
        return {}
    digest=sha256("\n".join(declarations).encode()).hexdigest()
    result={"instruction_sections":dict(metadata_sha256=digest,sections=sections)}
    if (start<=first+1<=end and last_text<=end and
            not any(line.lstrip().startswith("#") for line in lines[first+1:end])):
        result["comparison_context"]=dict(title=lines[first][2:].strip(),title_line=first+1,metadata_sha256=digest)
    return result
