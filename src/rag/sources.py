"""Read the configured corpus and address evidence by immutable revision and line."""
from __future__ import annotations

import hashlib
import os
import re
import stat
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path, PurePosixPath


WIKI = re.compile(r"(?<!\\)\[\[([^\]|]+)(?:\|[^\]]*)?\]\]")
ROUND = re.compile(r"(?i)(?<![a-z0-9])(?:r(?:ound)?[\s_-]*0*(\d{1,4})([a-z]?)|第\s*0*(\d{1,4})\s*轮)(?![a-z0-9])")
EDITION = re.compile(r"(?i)(?<![a-z0-9])(?:v(?:er(?:sion)?)?\.?\s*|版本\s*)\d+(?:\.\d+)*(?![a-z0-9]|\.\d)")
KIND_WORDS = {
    "correction": r"更正稿?|勘误|修订稿|corr(?:ection|igenda)s?",
    "recovery": r"恢复稿?|recovery",
    "original": r"原始稿|原稿|原件稿|originals?",
    "index": r"轮次索引|目录索引|round.index",
    "draft": r"草稿|初稿|draft",
    "final": r"终稿|最终稿|定稿|final",
}
MATH = re.compile(r"(?i)^\s*(?:\d+(?:\.\d+)*[.)、]?\s*)?[\s*$]*(?:引理|命题|定理|推论|lemma\b|proposition\b|theorem\b|corollary\b)")
FORMAL_HEADING = re.compile(r"引理|命题|定理|推论|\b(?:lemma|proposition|theorem|corollary)\b",re.I)
PREMISE_HEADING = re.compile(r"^(?:[\d.、()]+\s*)?(?:假设|前提|条件|assumptions?\b|hypothese?s?\b|hypothesis\b)",re.I)
CONTINUATION = re.compile(r"^(?:[\d.、()]+\s*)?(?:假设|前提|条件|结论|证明|推导|assumptions?\b|hypothese?s?\b|hypothesis\b|conclusions?\b|proof\b)",re.I)
HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


_FENCE = re.compile(r"^\s{0,3}(`{3,}|~{3,})")


def is_markdown(path):
    return PurePosixPath(path).suffix.lower() in {".md",".markdown"}

def parsing_recipe(base,extensions):
    return base+"-md-fence2" if {".md",".markdown"}.intersection(extensions) else base

def markdown_fence(current, line, *, strict=False):
    """Return the next delimiter and whether the line belongs to the fenced block."""
    marker = _FENCE.match(line)
    if marker is None:
        return current, current is not None
    token = marker[1]
    if current is None:
        return token, True
    if token[0] == current[0] and len(token) >= len(current) and (not strict or not line[marker.end():].strip(' \t')):
        return None, True
    return current, True


def wiki_uses(lines, *, strict=False):
    fence = None
    comment = False
    for offset,line in enumerate(lines):
        if not comment and "[" not in line and "<!--" not in line and "```" not in line and "~~~" not in line:
            continue
        fence, hidden = markdown_fence(fence, line,strict=strict)
        if hidden:
            continue
        if comment:
            _,closed,line = line.partition("-->")
            if not closed:
                continue
            comment = False
        line = re.sub(r"<!--.*?-->","",line)
        if "<!--" in line:
            line = line.partition("<!--")[0]
            comment = True
        line = re.sub(r"(`+).*?\1","",line)
        for target in dict.fromkeys(WIKI.findall(line)):
            yield offset,target


def terms(text: str) -> list[str]:
    normalized = unicodedata.normalize("NFKC", text).casefold()
    if normalized.isascii():
        return re.findall(r"[^\W_]+",normalized)
    words = re.findall(r"[\u3400-\u9fff]+|[^\W_]+", normalized)
    result = []
    for word in words:
        if any("\u3400" <= c <= "\u9fff" for c in word):
            for part in re.findall(r"[\u3400-\u9fff]+|[^\u3400-\u9fff]+", word):
                if "\u3400" <= part[0] <= "\u9fff":
                    result.extend(part[i:i+2] for i in range(max(1, len(part)-1)))
                else:
                    result.append(part)
        else:
            result.append(word)
    return result


def editions(name: str) -> list[str]:
    return ["v" + re.search(r"\d+(?:\.\d+)*", item.group()).group() for item in EDITION.finditer(name)]


def rounds(name: str) -> list[str]:
    return list(dict.fromkeys("R"+str(int(m[1] or m[3]))+(m[2] or "").upper() for m in ROUND.finditer(name)))


def infer_kind(name: str) -> str:
    for kind, pattern in KIND_WORDS.items():
        if re.search(pattern, name, re.I):
            return kind
    return "note"


def requested_kinds(query: str) -> list[str]:
    """Treat an action such as “能否恢复” separately from an explicit recovery document."""
    kinds = []
    for kind,pattern in KIND_WORDS.items():
        if not re.search(pattern,query,re.I):
            continue
        if kind=="recovery":
            document = re.search(r"恢复(?:稿|版|文件|文档|备忘|记录|报告|说明|清单|笔记)|\brecovery\b",query,re.I)
            label = ROUND.sub("",query).strip(" \t.,，。?？:：")=="恢复"
            if not document and not label:
                continue
        kinds.append(kind)
    return kinds


DECLARED_LIFECYCLES = ("current","superseded","withdrawn","archived")


def describe(path: str, lines: list[str]) -> dict:
    stem = PurePosixPath(path).stem
    front = {}
    states = set()
    if lines and lines[0].strip() == "---" and any(l.strip() in ("---","...") for l in lines[1:160]):
        for line in lines[1:160]:
            if line.strip() in {"---", "..."}:
                break
            key, sep, value = line.partition(":")
            if sep:
                front[key.strip().lower()] = value.strip(" '\"")
                if key.strip().lower()=="status":
                    states.add(front["status"].casefold())
    names = rounds(stem)
    if not names:
        tail = re.search(r"(?i)(?:[a-z_]|[^\x00-\x7f])(\d{2,3})(?:_original)?$", stem)
        names = ["R"+str(int(tail[1]))] if tail else []
    raw_round = front.get("round") or front.get("轮次","")
    number = re.fullmatch(r"(?:(?:R|round)\s*)?(\d{1,4})([a-z]?)",raw_round,re.I)
    stated_round = f"R{int(number[1])}{number[2].upper()}" if number else raw_round
    stated_kind = front.get("kind") or front.get("类型","")
    if stated_kind and infer_kind(stated_kind) != "note":
        stated_kind = infer_kind(stated_kind)
    stated_edition = next((front[k] for k in ("revision","edition","version","版本") if front.get(k)), "")
    if re.fullmatch(r"\d+(?:\.\d+)*",stated_edition):
        stated_edition = "v"+stated_edition
    filename = {"round":names[0] if names else "", "edition":" ".join(editions(stem)), "kind":infer_kind(stem)}
    declared = {"round":stated_round,"edition":stated_edition.lower(),"kind":stated_kind.lower()}
    description = {field:declared[field] or filename[field] for field in declared}
    conflicts = [{"field":field,"declared":value,"filename":filename[field]} for field,value in declared.items()
                 if value and filename[field] not in ("","note",value)]
    if not states:
        lifecycle = "unspecified"
    elif len(states)==1 and next(iter(states)) in DECLARED_LIFECYCLES:
        lifecycle = next(iter(states))
    else:
        lifecycle = "unknown"
        if len(states)>1:
            conflicts.append({"field":"status","declarations":sorted(states)})
    if conflicts:
        description["metadata_conflicts"] = conflicts
    return {**description, "lifecycle":lifecycle, "language":front.get("language","").lower().replace("_","-"),
            "product_version":front.get("product_version","").lower()}


@dataclass(frozen=True)
class Passage:
    key: str
    start: int
    end: int
    heading: str
    text: str
    links: list[str]


def visible_headings(lines, *, strict=False):
    """Yield offset and ATX heading match outside fenced examples."""
    fence = None
    for i,line in enumerate(lines):
        fence, hidden = markdown_fence(fence, line,strict=strict)
        if not hidden and (match := HEADING.match(line)):
            yield i,match


def source_headings(path, lines):
    """Markdown ignores fenced examples; plain text retains its line-based convention."""
    if is_markdown(path):
        return visible_headings(lines,strict=True)
    return ((i,m) for i,line in enumerate(lines) if (m:=HEADING.match(line)))


def named_section(path, lines, name):
    """One uniquely named original section as 1-based inclusive lines."""
    match = None
    for i,heading in source_headings(path,lines):
        if match and match[1] is None and len(heading[1]) <= match[2]:
            match[1] = i
        if heading[2].casefold() == name.casefold():
            if match is not None:
                return None
            match = [i+1,None,len(heading[1]),heading[2]]
    return (match[0],match[1] or len(lines),match[3]) if match else None


def passages(path: str, lines: list[str]):
    """Split at headings and paragraph boundaries; retain nested lemma sections as one unit."""
    scope = []
    headings = []
    math_level = None
    markdown=is_markdown(path)
    for i,match in visible_headings(lines,strict=markdown):
        level, title = len(match[1]), match[2]
        if math_level is not None and (level>math_level or (level==math_level and CONTINUATION.match(title))):
            continue
        math_level = level if FORMAL_HEADING.search(title) or PREMISE_HEADING.match(title) else None
        while scope and scope[-1][0] >= level:
            scope.pop()
        scope.append((level, title))
        headings.append((i, " / ".join(title for _,title in scope), math_level is not None))
    if not headings or headings[0][0] > 0:
        headings.insert(0,(0,PurePosixPath(path).stem,False))
    seen = Counter()
    for idx,(lo,title,protected) in enumerate(headings):
        hi = headings[idx+1][0] if idx+1 < len(headings) else len(lines)
        cuts = [lo]
        size = 0
        # If a long section embeds a formal statement in prose, keep its hypotheses and proof together.
        protected = protected or any(MATH.match(line) for line in lines[lo:hi])
        if not protected:
            in_fence, in_math = None, False
            for n in range(lo,hi):
                line = lines[n].strip()
                in_fence, _ = markdown_fence(in_fence, line,strict=markdown)
                if in_fence is None and line.startswith("$$") and line.count("$$") % 2:
                    in_math = not in_math
                size += len(lines[n])+1
                if not line and size >= 2400 and not in_fence and not in_math:
                    cuts.append(n+1)
                    size = 0
        for a,b in zip(cuts,cuts[1:]+[hi]):
            while a<b and not lines[a].strip():
                a += 1
            while b>a and not lines[b-1].strip():
                b -= 1
            if a >= b:
                continue
            body = "\n".join(lines[a:b])
            key = digest((title+"\0"+body).encode())
            occurrence = seen[key]
            seen[key] += 1
            yield Passage(f"{key}:{occurrence}",a+1,b,title,body,list(dict.fromkeys(t for _,t in wiki_uses(lines[a:b],strict=markdown))))


def is_link(path: Path) -> bool:
    if path.is_symlink():
        return True
    if os.name=="nt":
        try:
            return bool(path.lstat().st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT)
        except FileNotFoundError:
            return False
    return False


class InvalidSourcePath(ValueError):
    """A syntactically unsupported name; not an OS read failure."""

class DeniedSourcePath(PermissionError):
    """The path does not satisfy configured corpus policy."""

def scan(sources, rejected):
    """Enumerate every entry. Report policy skips but propagate filesystem failures."""
    for path in sources.files():
        try:
            source = sources.resolve(path)
        except (InvalidSourcePath, DeniedSourcePath):
            rejected.append({"path":path,"error":"unsupported_source_path"})
            source = None
        yield path, source


class Sources:
    def __init__(self, root, extensions):
        self.root = Path(root).resolve(strict=True)
        if not self.root.is_dir():
            raise ValueError("vault must be a directory")
        allowed = {".md",".markdown",".txt",".csv",".tsv",".json"}
        self.extensions = {"."+x.lstrip(".").lower() for x in extensions}
        if not self.extensions or not self.extensions <= allowed:
            raise ValueError("unsupported or empty text extension list")

    def files(self, name=None, *, wiki=False):
        def fail(exc):
            raise exc
        for parent, dirs, files in os.walk(self.root, onerror=fail, followlinks=False):
            base = Path(parent)
            dirs[:] = sorted(d for d in dirs if not d.startswith(".") and not is_link(base/d))
            # Match the raw directory entry first. Still walk the live tree on every
            # call: a new, unindexed namesake must immediately make an alias ambiguous.
            odd_dir = wiki and any("#" in p or "\\" in p for p in base.relative_to(self.root).parts)
            for f in sorted(files if name is None else (
                x for x in files if odd_dir or (wiki and ("#" in x or "\\" in x or x != x.strip()))
                or x.casefold() == name or x.rpartition(".")[0].casefold() == name
            )):
                entry = base/f
                if not f.startswith(".") and entry.suffix.lower() in self.extensions and not is_link(entry):
                    yield entry.relative_to(self.root).as_posix()

    def resolve(self, path: str, alias=False) -> Path:
        if not isinstance(path,str) or not path or len(path)>1200 or "\0" in path:
            raise InvalidSourcePath("invalid source path")
        parts = path.replace("\\","/").split("/")
        if any(not p or p in {".",".."} or p.startswith(".") or ":" in p or
               p.rstrip(" .") != p or re.match(r"(?i)^(?:CON(?:IN\$|OUT\$)?|PRN|AUX|NUL|(?:COM|LPT)[1-9¹²³])(?:\.|$)",p)
               for p in parts):
            raise DeniedSourcePath("source path denied")
        entry = self.root.joinpath(*parts)
        if alias and len(parts)==1 and not entry.is_file():
            matches = [self.root/f for f in self.files(path.casefold())]
            if len(matches)>1:
                raise ValueError("ambiguous source name; specify its vault-relative path")
            if matches:
                entry = matches[0]
        if alias and not entry.exists() and not entry.suffix:
            entry = entry.with_suffix(".md")
        if entry.suffix.lower() not in self.extensions:
            raise DeniedSourcePath("source extension denied")
        # Prove lexical containment once; only check this path and its ancestors
        # beneath the trusted root. Keep a separate check of the resolved path.
        try:
            depth = len(entry.relative_to(self.root).parts)
        except ValueError:
            raise DeniedSourcePath("source path denied") from None
        candidate = entry
        for _ in range(depth):
            if is_link(candidate):
                raise DeniedSourcePath("linked sources are outside the corpus policy")
            candidate = candidate.parent
        actual = entry.resolve(strict=True)
        try:
            parts = actual.relative_to(self.root).parts
        except ValueError:
            raise DeniedSourcePath("source path denied") from None
        if not actual.is_file():
            raise DeniedSourcePath("source path denied")
        if any(component.startswith(".") for component in parts):
            raise DeniedSourcePath("hidden sources are outside the corpus policy")
        return actual

    def load(self, path, alias=False):
        entry = self.resolve(path, alias=alias)
        raw = entry.read_bytes()
        name = entry.relative_to(self.root).as_posix()
        try:
            lines = raw.decode("utf-8-sig").splitlines()
        except UnicodeDecodeError as exc:
            raise ValueError(f"{name}: invalid UTF-8 at byte {len(raw)-len(exc.object)+exc.start}") from exc
        return name,digest(raw),lines
