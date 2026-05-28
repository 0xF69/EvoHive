"""Adaptive role planner with strict validation guardrails."""

from __future__ import annotations

import json
import math
from collections import defaultdict

from evohive.llm import call_llm, extract_json
from evohive.models import Thinker, ThinkerDNA

from .role_memory import find_similar_role_plans
from .role_registry import FALLBACK_ROLE_PLAN, ROLE_REGISTRY, SCENARIO_RULES, get_role, list_roles_for_prompt


ROLE_PLANNER_SYSTEM = """You are EvoHive's Adaptive Role Planner.
Your job is to compose a small expert-agent team for one user question.

Rules:
- Return compact valid JSON only.
- Choose only role_id values from the provided role registry.
- Do not invent credentials, professional licenses, or unverifiable achievements.
- Weights must sum near 1.0 before validation.
- High-risk questions must include safety/reviewer roles.
- You may customize focus and reason, but not the allowed role IDs.
"""


ROLE_PLANNER_USER = """User question:
{problem}

Available roles:
{roles_json}

Scenario rules:
{rules_json}

Similar historical plans that performed well:
{memory_json}

Return JSON in this shape:
{{
  "version": "adaptive-role-plan.v1",
  "scenario": "defi_research | investment_research | code_architecture | compliance_consulting | product_strategy | content_creation | general_decision",
  "risk_level": "low | medium | high",
  "roles": [
    {{"role_id": "role_from_registry", "weight": 0.35, "reason": "why this role matters", "focus": "question-specific focus"}}
  ],
  "notes": ["short note"]
}}
"""


def _copy_fallback() -> dict:
    return json.loads(json.dumps(FALLBACK_ROLE_PLAN))


def _normalize_weights(roles: list[dict]) -> list[dict]:
    total = sum(max(0.0, float(role.get("weight", 0.0) or 0.0)) for role in roles)
    if total <= 0:
        even = 1.0 / max(1, len(roles))
        for role in roles:
            role["weight"] = even
        return roles
    for role in roles:
        role["weight"] = max(0.0, float(role.get("weight", 0.0) or 0.0)) / total
    return roles


def _role_weight(roles: list[dict], role_id: str) -> float:
    return sum(float(role.get("weight", 0.0) or 0.0) for role in roles if role.get("role_id") == role_id)


def _add_or_boost_role(roles: list[dict], role_id: str, target_weight: float, reason: str) -> None:
    for role in roles:
        if role.get("role_id") == role_id:
            role["weight"] = max(float(role.get("weight", 0.0) or 0.0), target_weight)
            role.setdefault("reason", reason)
            role.setdefault("focus", reason)
            return
    roles.append({"role_id": role_id, "weight": target_weight, "reason": reason, "focus": reason})


def validate_role_plan(plan: dict | None, *, population_size: int) -> dict:
    """Validate and repair an AI-generated role plan."""
    if not isinstance(plan, dict):
        plan = _copy_fallback()

    scenario = str(plan.get("scenario") or "general_decision").strip()
    if scenario not in SCENARIO_RULES:
        scenario = "general_decision"
    rules = SCENARIO_RULES[scenario]
    allowed = set(rules.get("allowed_roles") or ROLE_REGISTRY.keys())

    roles = []
    for raw in plan.get("roles") or []:
        role_id = str(raw.get("role_id", "")).strip()
        if role_id not in ROLE_REGISTRY or role_id not in allowed:
            continue
        roles.append({
            "role_id": role_id,
            "weight": float(raw.get("weight", 0.0) or 0.0),
            "reason": str(raw.get("reason", ""))[:240],
            "focus": str(raw.get("focus", ""))[:240],
        })

    if not roles:
        roles = [
            role for role in _copy_fallback()["roles"]
            if role["role_id"] in allowed
        ] or _copy_fallback()["roles"]

    # Required groups: each group needs at least one role.
    for group in rules.get("required_any", []):
        if not any(_role_weight(roles, role_id) > 0 for role_id in group):
            candidate = next((role_id for role_id in group if role_id in allowed), None)
            if candidate:
                _add_or_boost_role(roles, candidate, 0.15, "required by scenario guardrail")

    safety_roles = [
        role_id for role_id, role in ROLE_REGISTRY.items()
        if role.get("safety_role") and role_id in allowed
    ]
    min_safety = float(rules.get("min_safety_weight", 0.0) or 0.0)
    safety_weight = sum(_role_weight(roles, role_id) for role_id in safety_roles)
    if safety_weight < min_safety and safety_roles:
        _add_or_boost_role(roles, safety_roles[0], min_safety, "minimum safety coverage")

    # Keep the planner from over-concentrating on a single role.
    roles = _normalize_weights(roles)
    for role in roles:
        role["weight"] = min(float(role["weight"]), 0.5)
    roles = _normalize_weights(roles)
    roles.sort(key=lambda role: role["weight"], reverse=True)

    rounded_roles = [
        {
            **role,
            "weight": round(float(role["weight"]), 4),
            "label": ROLE_REGISTRY[role["role_id"]]["label"],
        }
        for role in roles
    ]
    if rounded_roles:
        drift = round(1.0 - sum(role["weight"] for role in rounded_roles), 4)
        rounded_roles[0]["weight"] = round(rounded_roles[0]["weight"] + drift, 4)

    return {
        "version": "adaptive-role-plan.v1",
        "scenario": scenario,
        "risk_level": str(plan.get("risk_level") or "medium").lower(),
        "roles": rounded_roles,
        "notes": list(plan.get("notes") or [])[:5],
        "validation": {
            "status": "repaired" if plan else "fallback",
            "population_size": population_size,
            "min_safety_weight": min_safety,
        },
    }


async def plan_roles(
    problem: str,
    *,
    model: str,
    population_size: int,
    memory_path: str = "evohive_role_memory.jsonl",
) -> dict:
    """Ask an LLM to create a role plan, then validate it deterministically."""
    memory = find_similar_role_plans(problem, path=memory_path, limit=3)
    try:
        response = await call_llm(
            model=model,
            system_prompt=ROLE_PLANNER_SYSTEM,
            user_prompt=ROLE_PLANNER_USER.format(
                problem=problem,
                roles_json=json.dumps(list_roles_for_prompt(), ensure_ascii=False),
                rules_json=json.dumps(SCENARIO_RULES, ensure_ascii=False),
                memory_json=json.dumps(memory, ensure_ascii=False),
            ),
            temperature=0.2,
            max_tokens=1600,
            json_mode=True,
        )
        raw_plan = extract_json(response)
    except Exception:
        raw_plan = _copy_fallback()
    plan = validate_role_plan(raw_plan, population_size=population_size)
    plan["memory_matches"] = memory
    return plan


def _allocate_counts(roles: list[dict], population_size: int) -> list[tuple[dict, int]]:
    if population_size <= 0:
        return []
    raw_counts = [
        (role, float(role.get("weight", 0.0) or 0.0) * population_size)
        for role in roles
    ]
    counts = [(role, int(math.floor(raw))) for role, raw in raw_counts]
    assigned = sum(count for _, count in counts)
    remainders = sorted(
        [(raw - math.floor(raw), index) for index, (_, raw) in enumerate(raw_counts)],
        reverse=True,
    )
    for _, index in remainders[:max(0, population_size - assigned)]:
        role, count = counts[index]
        counts[index] = (role, count + 1)
    return [(role, count) for role, count in counts if count > 0]


def build_thinkers_from_role_plan(
    *,
    problem: str,
    role_plan: dict,
    population_size: int,
    models: list[str],
) -> list[Thinker]:
    """Expand a validated role plan into concrete Thinker objects."""
    models = models or ["deepseek/deepseek-chat"]
    thinkers = []
    model_cursor = 0
    role_index: dict[str, int] = defaultdict(int)

    for planned_role, count in _allocate_counts(role_plan.get("roles", []), population_size):
        role = get_role(planned_role["role_id"])
        if not role:
            continue
        for _ in range(count):
            role_index[role["role_id"]] += 1
            idx = role_index[role["role_id"]]
            focus = planned_role.get("focus") or planned_role.get("reason") or "general analysis"
            thinker = Thinker(
                id=f"role_{role['role_id']}_{idx:03d}",
                dna=ThinkerDNA(
                    persona=f"{role['persona']} Current assignment: {focus}",
                    knowledge_bias=role["knowledge_bias"],
                    constraint=(
                        f"{role['constraint']} Role weight in this run: "
                        f"{planned_role.get('weight', 0):.2f}. User problem: {problem[:240]}"
                    ),
                ),
                model=models[model_cursor % len(models)],
                role_id=role["role_id"],
                role_weight=float(planned_role.get("weight", 0.0) or 0.0),
                role_confidence=float(planned_role.get("confidence", 0.5) or 0.5),
            )
            model_cursor += 1
            thinkers.append(thinker)

    return thinkers[:population_size]
