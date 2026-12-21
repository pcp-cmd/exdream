"""Optional search expressions carried by an existing local reading-plan response."""
from .sources import rounds


QUERY_INSTRUCTION = (
    "仅在缺证时提供检索词。topic 使用相关原文的语言，保留用户追问的对象、条件、符号和专名。"
    "若资料中有互补表述，可用 aliases 补充。没有需要时留空。"
    "不要翻译整句，每条仅列二至六个有区分力的关键词。不要回答、证明、"
    "臆造实体、文件名、轮次或结果。没有可靠的补查表达就填空字符串。"
)
QUERY_FIELDS = ("topic", "aliases")


def extend_instruction(instruction):
    return instruction + QUERY_INSTRUCTION


def extend_schema(schema):
    """Copy the caller's response schema; leave its evidence-selection contract intact."""
    return {
        **schema,
        "properties": {**schema["properties"], **{k: {"type": "string"} for k in QUERY_FIELDS}},
        "required": [*schema.get("required", ()), *QUERY_FIELDS],
    }


def read_queries(response, question, archive=False):
    """Return distinct, bounded suggestions. The caller carries the structured scope separately."""
    if not isinstance(response, dict):
        return []
    allowed_rounds = set(rounds(question)) if archive else set()
    seen = {" ".join(question.split()).casefold()}
    suggestions = []
    for key in QUERY_FIELDS:
        value = response.get(key)
        if not isinstance(value, str):
            continue
        value = " ".join(value.split())
        if not 2 <= len(value) <= 220 or value.casefold() in seen:
            continue
        if archive and set(rounds(value)) - allowed_rounds:
            continue
        suggestions.append(value)
        seen.add(value.casefold())
    return suggestions
