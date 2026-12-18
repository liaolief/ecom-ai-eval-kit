"""Bilingual example dictionaries. Offsets are half-open Python character ranges."""
import re

CLAIMS = {
    "医疗宣称": ("高", r"治愈|治疗|预防疾病|\b(?:cures?|treats?|prevents disease)\b"),
    "绝对化": ("中", r"全球第一|全网最低价|永久有效|绝对安全|100% guaranteed|\bbest in the world\b"),
    "品牌授权待核": ("高", r"迪士尼|耐克|\b(?:Disney|Nike)\b"),
}
PAINS = {
    "电池续航": r"电池不耐用|续航(?:差|短|太短)|没电了|battery (?:dies|drains) (?:fast|quickly)|short battery life",
    "物流破损": r"包装破损|外箱压坏|物流破损|arrived (?:broken|damaged)|crushed box|box was damaged",
    "配件缺失": r"缺(?:少)?(?:配件|螺丝)|少了(?:充电器|螺丝)|配件缺失|missing (?:parts|screws|accessories)|charger is missing",
    "尺寸偏差": r"尺寸(?:偏差|不符)|太[大小]了|runs small|size is off|too (?:large|small)",
}


def audit(text: str) -> list[dict]:
    hits = []
    for kind, (level, pattern) in CLAIMS.items():
        for match in re.finditer(pattern, text, re.I):
            hits.append(dict(kind=kind, level=level, term=match[0],
                             start=match.start(), end=match.end()))
    return sorted(hits, key=lambda hit: hit["start"])


def cluster(text: str) -> dict:
    """Each nonempty line is one review, with at most one vote per pain."""
    groups = {}
    for label, pattern in PAINS.items():
        evidence = [line for line in text.splitlines() if re.search(pattern, line, re.I)]
        if evidence:
            groups[label] = {"count": len(evidence), "evidence": evidence}
    return dict(sorted(groups.items(), key=lambda item: -item[1]["count"]))


def extract(task: str, text: str) -> dict:
    if task == "listing":
        return {"terms": [hit["term"] for hit in audit(text)]}
    if task == "review":
        return {"counts": {key: group["count"] for key, group in cluster(text).items()}}
    raise ValueError(f"Unknown task: {task}")
