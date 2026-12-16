"""Conservative dictionary expansion using ViLexNorm train alignments."""
import csv
import re
from functools import lru_cache
from pathlib import Path

from src.preprocessing import NoiseNormalizer

ROOT = Path(__file__).resolve().parents[2]
ORIGINAL = NoiseNormalizer()


@lru_cache(maxsize=1)
def expanded():
    counts = {}
    path = ROOT / "reports/normalization/vilexnorm_train_candidates.csv"
    with path.open(encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            counts.setdefault(row["original"], []).append((int(row["aligned_count"]), row["candidate"]))
    mapping = ORIGINAL.teencode_dict.copy()
    for word, options in counts.items():
        count, replacement = max(options)
        if len(word) >= 2 and word.isalpha() and count >= 15 and count >= 0.9 * sum(n for n, _ in options):
            mapping.setdefault(word, replacement)
    return mapping, NoiseNormalizer._compile_regex(mapping)


def normalize(text, mode="context"):
    if mode == "raw":
        return text
    if mode == "dictionary":
        return ORIGINAL.normalize(text)
    if mode not in ("expanded", "context"):
        raise ValueError(mode)
    mapping, pattern = expanded()

    def replace(match):
        token = match.group()
        key = token.lower()
        if mode == "context":
            left = text[:match.start()].lower().rstrip()
            right = text[match.end():].lower().lstrip()
            if key == "k" and re.search(r"\d$", left):
                return token
            if key == "bt" and not re.search(r"\b(làm|giao|nộp|chữa|giải|cho|nhiều)$", left):
                return token
            if key == "qua" and (not re.match(r"(hay|tốt|khó|dễ|tệ|nhanh|chậm)\b", right)
                                 or re.search(r"\b(hôm|thông|bỏ|vừa)$", left)):
                return token
            if key in {"ban", "cung", "kho", "minh", "lam", "it", "ty", "m", "b", "s", "r"}:
                return token
            if key == "hok" and re.match(r"(hiểu|được|thích|có|biết)\b", right):
                return "không"
        return mapping.get(key, token)

    return pattern.sub(replace, text)
