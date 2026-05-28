"""JSONL-backed memory for adaptive role plans."""

from __future__ import annotations

import json
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any


_TOKEN_RE = re.compile(r"[A-Za-z0-9\u4e00-\u9fff]{2,}")


def _tokens(text: str) -> set[str]:
    return {token.lower() for token in _TOKEN_RE.findall(text or "")}


def _similarity(a: str, b: str) -> float:
    a_tokens = _tokens(a)
    b_tokens = _tokens(b)
    if not a_tokens or not b_tokens:
        return 0.0
    return len(a_tokens & b_tokens) / len(a_tokens | b_tokens)


def load_role_memory(path: str = "evohive_role_memory.jsonl", limit: int = 200) -> list[dict]:
    memory_path = Path(path)
    if not memory_path.exists():
        return []
    records = []
    for line in memory_path.read_text(encoding="utf-8").splitlines()[-limit:]:
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return records


def find_similar_role_plans(
    problem: str,
    *,
    path: str = "evohive_role_memory.jsonl",
    limit: int = 3,
) -> list[dict]:
    records = load_role_memory(path)
    scored = []
    for record in records:
        score = _similarity(problem, record.get("problem", ""))
        if score <= 0:
            continue
        quality = float(record.get("outcome", {}).get("quality_score", 0.0) or 0.0)
        scored.append((score * 0.7 + quality * 0.3, score, record))
    scored.sort(key=lambda item: item[0], reverse=True)
    return [
        {
            "similarity": round(similarity, 4),
            "problem": record.get("problem", ""),
            "role_plan": record.get("role_plan", {}),
            "outcome": record.get("outcome", {}),
        }
        for _, similarity, record in scored[:limit]
    ]


def append_role_memory(
    *,
    path: str = "evohive_role_memory.jsonl",
    problem: str,
    role_plan: dict,
    outcome: dict[str, Any],
) -> None:
    if not role_plan:
        return
    memory_path = Path(path)
    if memory_path.parent and str(memory_path.parent) != ".":
        os.makedirs(memory_path.parent, exist_ok=True)
    record = {
        "version": "role-memory.v1",
        "created_at": datetime.now().isoformat(),
        "problem": problem,
        "role_plan": role_plan,
        "outcome": outcome,
    }
    with memory_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
