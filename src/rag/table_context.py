"""Locate table headings on the same immutable original without changing requested line numbers."""
import csv
from pathlib import PurePosixPath
import re

from .sources import markdown_fence


def table_context(path, version, lines, start, end):
    suffix = PurePosixPath(path).suffix.lower()

    def anchor(lo,hi):
        return dict(path=path,version=version,start=lo,end=hi,text="\n".join(lines[lo-1:hi]))

    def units(cells):
        return bool(cells and cells[0].strip().strip(":：").casefold() in ("unit","units","单位","计量单位"))

    if suffix in (".csv",".tsv"):
        reader = csv.reader((line+"\n" for line in lines),delimiter="," if suffix==".csv" else "\t")
        try:
            header = next(reader,[])
            head_end = reader.line_num
            second = next(reader,[])
        except csv.Error:
            return []
        if len(header)<2 or not any(re.search(r"[^\W\d_]",c) for c in header):
            return []
        record = {"header":anchor(1,head_end),"table_end":len(lines)}
        if units(second):
            record["units"] = anchor(head_end+1,reader.line_num)
        # A physical line inside a quoted cell is not an independently labelled record.
        multiline = []
        previous = head_end
        try:
            while previous < end and previous < len(lines):
                if reader.line_num==previous:
                    next(reader)
                if reader.line_num>previous+1 and reader.line_num>=start:
                    multiline.append((previous+1,reader.line_num))
                previous = reader.line_num
        except StopIteration:
            pass
        except csv.Error:
            multiline.append((previous+1,end))
        if multiline:
            record["multiline_records"] = multiline
        return [record]

    if suffix not in (".md",".markdown"):
        return []
    contexts = []
    index = 0
    fence = None
    while index < len(lines) and index < end:
        line = lines[index].strip()
        fence, hidden = markdown_fence(fence, line,strict=True)
        if hidden or "|" not in line:
            index+=1
            continue
        head = index
        while index < len(lines) and "|" in lines[index] and not re.match(r"^\s*(?:\x60{3,}|~{3,})",lines[index]):
            index+=1
        if index-head<2 or index<start:
            continue
        next_line=lines[head+1].strip().strip("|")
        separator=all(re.fullmatch(r":?-{3,}:?",cell.strip()) for cell in next_line.split("|"))
        if not separator and not (line.startswith("|") and line.endswith("|") and lines[head+1].lstrip().startswith("|")):
            continue
        record={"header":anchor(head+1,head+1),"table_end":index}
        first_data=head+2 if separator else head+1
        if first_data<index and units(lines[first_data].strip().strip("|").split("|")):
            record["units"]=anchor(first_data+1,first_data+1)
        contexts.append(record)
    return contexts


def cited_row(parent, witness):
    """Return cells only for a complete cited record under a same-version heading."""
    row = witness["start"]
    if row != witness["end"] or not parent["start"] <= row <= parent["end"]:
        return None
    line = parent["text"].splitlines()[row-parent["start"]]
    if line.strip() != witness["text"].strip():
        return None
    suffix = PurePosixPath(parent["path"]).suffix.lower()

    def cells(line):
        if suffix in (".csv",".tsv"):
            return next(csv.reader(line.splitlines(),delimiter="," if suffix==".csv" else "\t"),[])
        return re.split(r"(?<!\\)\|",line.strip().strip("|"))

    for table in parent.get("table_context",()):
        head = table["header"]
        if head.get("path") != parent["path"] or head.get("version") != parent["version"]:
            continue
        if not head["end"] < row <= table["table_end"]:
            continue
        if any(lo <= row <= hi for lo,hi in table.get("multiline_records",())):
            continue
        columns = cells(head["text"])
        units = cells(table["units"]["text"]) if "units" in table else [""]*len(columns)
        data = cells(line)
        if len(data)!=len(columns) or len(units)!=len(columns):
            continue
        return ((parent["path"],parent["version"],head["start"]),row,
                [c.strip() for c in columns], [c.strip() for c in units], [c.strip() for c in data])
    return None
