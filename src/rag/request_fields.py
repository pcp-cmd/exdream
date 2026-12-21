"""Shared public request vocabulary, independent of the retrieval and generation engines."""
import re

MODES = ("auto", "keyword", "vector", "hybrid", "exact")


def chinese_answer(question):
    requested = re.search(r"(?:用|以)(中文|汉语|英文|英语)(?:来)?(?:回答|作答|回复)|"
                          r"\b(?:answer|respond|reply) in (Chinese|English)\b",question,re.I)
    if requested:
        return (requested[1] or requested[2]).casefold() in ("中文","汉语","chinese")
    if re.search(r"\b(?:what|which|why|how|please explain|could you)\b",question,re.I):
        return False
    return bool(re.search(r"[\u3400-\u9fff]",question))
