"""Source-linked lexical retrieval baseline; local embedding adapters can follow."""
from collections import Counter
from dataclasses import dataclass
from math import log
import re


@dataclass(frozen=True)
class Evidence:
    key: str
    source_ref: str
    text: str


@dataclass(frozen=True)
class Hit:
    key: str
    source_ref: str
    score: float


def tokens(value: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", value.casefold())


def retrieve(query: str, records: list[Evidence], limit: int = 5) -> tuple[Hit, ...]:
    if limit < 0:
        raise ValueError("Limit cannot be negative")
    if len({r.key for r in records}) != len(records):
        raise ValueError("Duplicate evidence keys")
    if not records or not tokens(query) or not limit:
        return ()
    query_terms = set(tokens(query))
    counts = [Counter(tokens(r.text)) for r in records]
    df = Counter(term for row in counts for term in row)
    n = len(records)
    hits = []
    for record, count in zip(records, counts):
        score = sum((1 + log(1 + count[t])) * log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
                    for t in query_terms if count[t])
        if score > 0:
            hits.append(Hit(record.key, record.source_ref, round(score, 6)))
    return tuple(sorted(hits, key=lambda h: (-h.score, h.key))[:limit])
