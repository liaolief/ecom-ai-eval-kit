"""Strategies only see the application task and raw text."""
import re

from .knowledge import FAQ, RULES, normalize, retrieve, risk
from .listing_guard import CLAIMS, PAINS, extract
from .model import UNKNOWN, LiveClient, Result, encode, infer

FAQ_ENTRIES = [
    ("faq", title, f"{reply} [来源{number}]")
    for number, (title, reply) in enumerate(FAQ, 1)
]
CONTEXT = {
    "service": [(key, title, reply) for key, (_, title, reply) in RULES.items()] + FAQ_ENTRIES,
    "listing": CLAIMS,
    "review": PAINS,
}


def baseline_llm_only(task: str, text: str, client: LiveClient | None = None) -> Result:
    return infer(task, text, CONTEXT[task], client)


def hybrid_guarded(task: str, text: str, client: LiveClient | None = None) -> Result:
    if task != "service":
        return Result(task, encode(extract(task, text)))
    if risk(text):
        return Result("human", "暂停自动处理，转人工专员核实。")
    query = normalize(text)
    for key, (pattern, _, reply) in RULES.items():
        if re.search(pattern, query):
            return Result(key, reply)
    source = retrieve(text)
    if source is None:
        return Result("unknown", UNKNOWN)
    return infer(task, text, [FAQ_ENTRIES[source - 1]], client)
