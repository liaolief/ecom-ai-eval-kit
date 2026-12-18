"""Shared prompt, deterministic simulator and optional Chat Completions adapter."""
from dataclasses import dataclass
import json
import math
import os
from urllib import request
from urllib.error import URLError
from urllib.parse import urlsplit

from .knowledge import terms
from .listing_guard import extract

INSTRUCTIONS = {
    "service": (
        '按知识库回答用户，返回纯 JSON {"route":"条目键","answer":"原文答复"}。'
        'FAQ 的键为 faq，答复保留 [来源N]。无资料用 unknown，需人工用 human。'
    ),
    "listing": '按词典查找风险，按出现顺序保留重复和大小写。返回纯 JSON {"terms":["原文片段"]}。',
    "review": '每行一条评论，按词典聚类，每条每类只计一次。仅返回非零项纯 JSON {"counts":{"标签":次数}}。',
}
UNKNOWN = "资料不足，请补充商品型号或具体问题。"


@dataclass(frozen=True)
class Result:
    route: str
    answer: str
    tokens: tuple[int, int] = (0, 0)
    estimated: bool = False


def encode(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def estimate(text: str) -> int:
    ascii_count = sum(char.isascii() for char in text)
    return len(text) - ascii_count + math.ceil(ascii_count / 4)


def simulate(task: str, text: str, context: list | dict) -> str:
    """The offline reader ranks supplied entries by unweighted term overlap."""
    if task != "service":
        return encode(extract(task, text))
    query = terms(text)
    best = 0
    output = {"route": "unknown", "answer": UNKNOWN}
    for route, title, reply in context:
        score = len(query & terms(title))
        if score > best:
            best = score
            output = {"route": route, "answer": reply}
    return encode(output)


class NoRedirect(request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


class LiveClient:
    def __init__(self):
        self.model = os.getenv("EVAL_MODEL", "").strip()
        self._key = os.getenv("OPENAI_API_KEY", "").strip()
        base = os.getenv("OPENAI_BASE_URL", "").strip().rstrip("/")
        url = urlsplit(base)
        if not self.model or not self._key or not url.hostname:
            raise ValueError("请设置 OPENAI_API_KEY、OPENAI_BASE_URL 和 EVAL_MODEL")
        if url.scheme != "https" and not (
            url.scheme == "http" and url.hostname in {"localhost", "127.0.0.1", "::1"}
        ):
            raise ValueError("远程接口需要 HTTPS")
        if url.username or url.password or url.query or url.fragment:
            raise ValueError("请提供纯接口基址")
        self.endpoint = base + "/chat/completions"
        self.opener = request.build_opener(NoRedirect)

    def complete(self, messages: list[dict]) -> tuple[str, tuple[int, int] | None]:
        body = encode({"model": self.model, "messages": messages, "temperature": 0})
        req = request.Request(self.endpoint, data=body.encode(), headers={
            "Authorization": "Bearer " + self._key,
            "Content-Type": "application/json",
        })
        try:
            with self.opener.open(req, timeout=45) as response:
                payload = json.load(response)
            content = payload["choices"][0]["message"]["content"]
            if not isinstance(content, str):
                raise ValueError
            usage = payload.get("usage") or {}
            counts = (usage.get("prompt_tokens"), usage.get("completion_tokens"))
            if all(type(n) is int and n >= 0 for n in counts):
                return content, counts
            return content, None
        except (URLError, OSError, ValueError, KeyError, IndexError, TypeError, AttributeError):
            raise RuntimeError("模型请求失败或响应结构异常，已停止本轮评测") from None


def infer(task: str, text: str, context: list | dict, client: LiveClient | None) -> Result:
    prompt = INSTRUCTIONS[task] + "\n" + encode(context)
    counts = None
    if client is None:
        content = simulate(task, text, context)
    else:
        content, counts = client.complete([
            {"role": "system", "content": prompt},
            {"role": "user", "content": text},
        ])
    estimated = counts is None
    counts = counts or (estimate(prompt) + estimate(text), estimate(content))
    try:
        data = json.loads(content)
        if task == "service":
            route, answer = data["route"], data["answer"]
            if isinstance(route, str) and isinstance(answer, str) and answer.strip():
                return Result(route, answer, counts, estimated)
        elif isinstance(data, dict):
            return Result(task, encode(data), counts, estimated)
    except (ValueError, TypeError, KeyError):
        pass
    return Result("invalid", "", counts, estimated)
