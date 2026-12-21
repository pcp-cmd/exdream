"""Propose a literal source sentence; independent full-original review determines support."""
import re

from .source_records import complete_field_source


def source_slot(question, sentences):
    q = question.strip()
    en = re.fullmatch(r"What is ([A-Za-z0-9][A-Za-z0-9 '’-]{2,100})\?", q, re.I)
    zh = re.fullmatch(r"([\u3400-\u9fffA-Za-z0-9· -]{3,90}?)是(?:什么|多少)([\u3400-\u9fff]{0,3})[？?]", q)
    if en:
        pred = re.compile(re.escape(en[1]) + r" is ([^.,;:?!。；！？]+)\.", re.I)
    elif zh:
        pred = re.compile(re.escape(zh[1]) + r"是([^，,；;。！？?!]+)" + re.escape(zh[2]) + "。")
    else:
        return None
    matches = [(key, text) for key, text in sentences if pred.fullmatch(text)]
    if len(matches) == 1 and len(matches[0][1]) <= 220:
        return matches[0][0]
    return None


def complete_body(source):
    return (re.fullmatch(r"[0-9a-f]{64}", source.get("version", "")) is not None
            and source["start"] == 1 and source["end"] == source.get("total_lines")
            and complete_field_source(source) and not source.get("backlinks"))
