"""Cheap task routing for deciding when EvoHive is worth the extra compute."""

from __future__ import annotations

import re


_COMPLEXITY_TERMS = {
    "strategy", "plan", "design", "architecture", "tradeoff", "compare",
    "risk", "research", "decision", "multi", "optimize", "roadmap",
    "策略", "方案", "设计", "架构", "权衡", "比较", "风险", "研究",
    "决策", "优化", "路线图", "多步骤", "多约束",
}
_SIMPLE_TERMS = {
    "what is", "define", "translate", "summarize", "who is", "when is",
    "是什么", "定义", "翻译", "总结", "谁是", "什么时候",
}


def route_problem(problem: str) -> dict:
    """Return a deterministic recommendation for compute routing.

    The goal is not perfect classification. It is a conservative first pass
    that prevents the system from treating every question as a full evolution
    problem.
    """
    text = " ".join((problem or "").split())
    lower = text.lower()
    tokens = re.findall(r"[A-Za-z0-9\u4e00-\u9fff]+", lower)
    token_count = len(tokens)

    complexity_hits = [
        term for term in _COMPLEXITY_TERMS
        if term in lower or term in text
    ]
    simple_hits = [
        term for term in _SIMPLE_TERMS
        if term in lower or term in text
    ]

    score = 0
    if token_count >= 80:
        score += 3
    elif token_count >= 35:
        score += 2
    elif token_count >= 16:
        score += 1
    score += min(4, len(complexity_hits))
    score -= min(2, len(simple_hits))
    if any(mark in text for mark in ["?", "？"]) and token_count <= 14:
        score -= 1

    if score <= 1:
        route = "single_model"
        reason = "simple_or_low_constraint_question"
        recommended_mode = "single"
    elif score <= 3:
        route = "single_model_with_verifier"
        reason = "moderate_complexity_needs_checking"
        recommended_mode = "verify"
    else:
        route = "evolution"
        reason = "complex_multi_constraint_problem"
        recommended_mode = "evolve"

    return {
        "version": "task-router.v1",
        "route": route,
        "recommended_mode": recommended_mode,
        "complexity_score": score,
        "reason": reason,
        "signals": {
            "token_count": token_count,
            "complexity_terms": complexity_hits[:8],
            "simple_terms": simple_hits[:8],
        },
    }
