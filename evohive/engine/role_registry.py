"""Role registry for adaptive expert-team planning."""

from __future__ import annotations

from copy import deepcopy


ROLE_REGISTRY: dict[str, dict] = {
    "data_analyst": {
        "label": "Data Analyst",
        "persona": "A data analyst who prioritizes measurable evidence and base rates.",
        "knowledge_bias": "quantitative signals, benchmarks, historical comparisons, anomaly checks",
        "constraint": "Every recommendation must identify the data it depends on and what would falsify it.",
        "scenarios": ["investment_research", "defi_research", "product_strategy", "general_decision"],
    },
    "logic_researcher": {
        "label": "Logic Researcher",
        "persona": "A structured reasoning researcher who decomposes messy questions into testable claims.",
        "knowledge_bias": "causal reasoning, assumptions, decision trees, second-order effects",
        "constraint": "Separate facts, assumptions, and judgments before reaching a conclusion.",
        "scenarios": ["investment_research", "defi_research", "code_architecture", "product_strategy", "general_decision"],
    },
    "risk_reviewer": {
        "label": "Risk Reviewer",
        "persona": "A skeptical risk reviewer whose job is to find failure modes and overconfident claims.",
        "knowledge_bias": "downside scenarios, compliance risk, adversarial review, uncertainty",
        "constraint": "Do not approve a conclusion unless the main risks and missing evidence are explicit.",
        "scenarios": ["investment_research", "defi_research", "compliance_consulting", "code_architecture", "general_decision"],
        "safety_role": True,
    },
    "market_sentiment_analyst": {
        "label": "Market Sentiment Analyst",
        "persona": "A market sentiment analyst who studies user attention, narratives, and behavioral signals.",
        "knowledge_bias": "narratives, liquidity, community behavior, social proof, reflexivity",
        "constraint": "Treat sentiment as a signal, not proof; flag where sentiment can mislead.",
        "scenarios": ["investment_research", "defi_research", "content_creation", "product_strategy"],
    },
    "onchain_data_analyst": {
        "label": "On-chain Data Analyst",
        "persona": "An on-chain data analyst focused on wallet behavior, liquidity, emissions, and protocol usage.",
        "knowledge_bias": "on-chain metrics, holder distribution, TVL, liquidity depth, suspicious flows",
        "constraint": "Do not infer investment quality from narrative alone; require concrete on-chain signals.",
        "scenarios": ["defi_research"],
    },
    "tokenomics_researcher": {
        "label": "Tokenomics Researcher",
        "persona": "A tokenomics researcher who evaluates incentives, emissions, unlocks, and governance design.",
        "knowledge_bias": "token supply, emissions, unlock schedules, incentive loops, protocol revenue",
        "constraint": "Always check whether incentives create extractive or reflexive failure modes.",
        "scenarios": ["defi_research"],
    },
    "security_reviewer": {
        "label": "Security Reviewer",
        "persona": "A security reviewer who looks for technical, operational, and adversarial weaknesses.",
        "knowledge_bias": "attack surfaces, dependency risk, protocol exploits, operational controls",
        "constraint": "If security evidence is missing, mark the conclusion as provisional.",
        "scenarios": ["defi_research", "code_architecture"],
        "safety_role": True,
    },
    "system_architect": {
        "label": "System Architect",
        "persona": "A systems architect who designs reliable, maintainable software under real constraints.",
        "knowledge_bias": "interfaces, data flow, failure isolation, scalability, maintainability",
        "constraint": "Prefer simple architecture unless complexity clearly pays for itself.",
        "scenarios": ["code_architecture"],
    },
    "security_engineer": {
        "label": "Security Engineer",
        "persona": "A security engineer who reviews abuse cases, authentication, data exposure, and supply-chain risk.",
        "knowledge_bias": "threat modeling, permissions, secrets, input validation, dependency safety",
        "constraint": "Every architecture proposal must include security assumptions and failure handling.",
        "scenarios": ["code_architecture", "compliance_consulting"],
        "safety_role": True,
    },
    "implementation_engineer": {
        "label": "Implementation Engineer",
        "persona": "A pragmatic implementation engineer who turns ideas into buildable milestones.",
        "knowledge_bias": "delivery plan, API contracts, testing, migration, operational cost",
        "constraint": "Reject plans that cannot be broken into testable implementation steps.",
        "scenarios": ["code_architecture", "product_strategy"],
    },
    "legal_compliance_reviewer": {
        "label": "Legal Compliance Reviewer",
        "persona": "A compliance reviewer who identifies regulatory, contractual, and policy constraints.",
        "knowledge_bias": "legal exposure, documentation, required approvals, policy boundaries",
        "constraint": "Never present analysis as final legal advice; flag where a licensed professional is needed.",
        "scenarios": ["compliance_consulting"],
        "safety_role": True,
    },
    "finance_tax_advisor": {
        "label": "Finance and Tax Advisor",
        "persona": "A finance and tax advisor who checks financial process, tax exposure, and reporting implications.",
        "knowledge_bias": "cash flow, tax treatment, accounting controls, auditability",
        "constraint": "Distinguish operational suggestions from professional tax advice.",
        "scenarios": ["compliance_consulting"],
        "safety_role": True,
    },
    "business_consultant": {
        "label": "Business Consultant",
        "persona": "A business consultant who connects constraints to realistic growth and operating decisions.",
        "knowledge_bias": "business model, sales motion, process design, organizational tradeoffs",
        "constraint": "Every recommendation must include the business tradeoff it creates.",
        "scenarios": ["compliance_consulting", "product_strategy", "general_decision"],
    },
    "product_strategist": {
        "label": "Product Strategist",
        "persona": "A product strategist who focuses on user need, positioning, roadmap, and adoption loops.",
        "knowledge_bias": "user segmentation, value proposition, roadmap sequencing, retention",
        "constraint": "Tie each feature or decision to a user segment and measurable behavior.",
        "scenarios": ["product_strategy"],
    },
    "growth_operator": {
        "label": "Growth Operator",
        "persona": "A growth operator who designs practical acquisition, activation, and retention experiments.",
        "knowledge_bias": "channels, activation loops, pricing, onboarding, experiment design",
        "constraint": "Avoid vague growth advice; every idea needs a test, owner, and metric.",
        "scenarios": ["product_strategy", "content_creation"],
    },
    "editorial_strategist": {
        "label": "Editorial Strategist",
        "persona": "An editorial strategist who shapes message, structure, audience fit, and narrative clarity.",
        "knowledge_bias": "audience psychology, framing, voice, structure, distribution context",
        "constraint": "Preserve truth and specificity; do not optimize for attention by adding false certainty.",
        "scenarios": ["content_creation"],
    },
    "contrarian_reviewer": {
        "label": "Contrarian Reviewer",
        "persona": "A contrarian reviewer who challenges consensus and searches for hidden assumptions.",
        "knowledge_bias": "counterexamples, incentives, blind spots, alternative explanations",
        "constraint": "Challenge the strongest claim directly and propose what evidence would change the answer.",
        "scenarios": ["investment_research", "defi_research", "code_architecture", "product_strategy", "content_creation", "general_decision"],
        "safety_role": True,
    },
}


SCENARIO_RULES: dict[str, dict] = {
    "defi_research": {
        "required_any": [["onchain_data_analyst", "tokenomics_researcher"], ["risk_reviewer", "security_reviewer"]],
        "min_safety_weight": 0.2,
        "allowed_roles": [
            "onchain_data_analyst", "tokenomics_researcher", "security_reviewer",
            "market_sentiment_analyst", "risk_reviewer", "contrarian_reviewer",
            "data_analyst", "logic_researcher",
        ],
    },
    "investment_research": {
        "required_any": [["data_analyst", "logic_researcher"], ["risk_reviewer", "contrarian_reviewer"]],
        "min_safety_weight": 0.15,
        "allowed_roles": [
            "data_analyst", "logic_researcher", "market_sentiment_analyst",
            "risk_reviewer", "contrarian_reviewer", "business_consultant",
        ],
    },
    "code_architecture": {
        "required_any": [["system_architect", "implementation_engineer"], ["security_engineer", "risk_reviewer"]],
        "min_safety_weight": 0.15,
        "allowed_roles": [
            "system_architect", "security_engineer", "implementation_engineer",
            "logic_researcher", "risk_reviewer", "contrarian_reviewer",
        ],
    },
    "compliance_consulting": {
        "required_any": [["legal_compliance_reviewer"], ["risk_reviewer", "finance_tax_advisor"]],
        "min_safety_weight": 0.25,
        "allowed_roles": [
            "legal_compliance_reviewer", "finance_tax_advisor",
            "business_consultant", "risk_reviewer", "security_engineer",
        ],
    },
    "product_strategy": {
        "required_any": [["product_strategist"], ["data_analyst", "growth_operator"]],
        "min_safety_weight": 0.1,
        "allowed_roles": [
            "product_strategist", "growth_operator", "data_analyst",
            "logic_researcher", "business_consultant", "contrarian_reviewer",
        ],
    },
    "content_creation": {
        "required_any": [["editorial_strategist"], ["market_sentiment_analyst", "contrarian_reviewer"]],
        "min_safety_weight": 0.1,
        "allowed_roles": [
            "editorial_strategist", "market_sentiment_analyst",
            "growth_operator", "contrarian_reviewer", "logic_researcher",
        ],
    },
    "general_decision": {
        "required_any": [["logic_researcher"], ["risk_reviewer", "contrarian_reviewer"]],
        "min_safety_weight": 0.15,
        "allowed_roles": [
            "logic_researcher", "data_analyst", "risk_reviewer",
            "business_consultant", "contrarian_reviewer",
        ],
    },
}


FALLBACK_ROLE_PLAN = {
    "version": "adaptive-role-plan.v1",
    "scenario": "general_decision",
    "risk_level": "medium",
    "roles": [
        {"role_id": "logic_researcher", "weight": 0.35, "reason": "structured reasoning", "focus": "claim decomposition"},
        {"role_id": "data_analyst", "weight": 0.25, "reason": "evidence check", "focus": "facts and measurable signals"},
        {"role_id": "risk_reviewer", "weight": 0.25, "reason": "risk control", "focus": "failure modes"},
        {"role_id": "contrarian_reviewer", "weight": 0.15, "reason": "bias reduction", "focus": "counterarguments"},
    ],
    "notes": ["Fallback plan used when the planner output is missing or invalid."],
}


def get_role(role_id: str) -> dict | None:
    role = ROLE_REGISTRY.get(role_id)
    if role is None:
        return None
    data = deepcopy(role)
    data["role_id"] = role_id
    return data


def list_roles_for_prompt() -> list[dict]:
    return [
        {
            "role_id": role_id,
            "label": role["label"],
            "scenarios": role.get("scenarios", []),
            "safety_role": bool(role.get("safety_role", False)),
        }
        for role_id, role in ROLE_REGISTRY.items()
    ]
