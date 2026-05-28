"""Development self-audit checks for EvoHive.

This module intentionally checks project hygiene, not answer quality. It is a
cheap guardrail we can run after each development milestone.
"""

from __future__ import annotations

import json
import re
import subprocess
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any


SEVERITY_ORDER = {"info": 0, "warn": 1, "error": 2}

SKIP_DIRS = {
    ".git",
    ".pytest_cache",
    ".venv",
    "__pycache__",
    "evohive.egg-info",
    "evohive_results",
    "evohive_runs",
    "evohive_checkpoints",
    "evohive_benchmarks",
}


@dataclass
class AuditFinding:
    id: str
    severity: str
    title: str
    path: str = ""
    line: int | None = None
    detail: str = ""
    recommendation: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "severity": self.severity,
            "title": self.title,
            "path": self.path,
            "line": self.line,
            "detail": self.detail,
            "recommendation": self.recommendation,
        }


@dataclass
class AuditReport:
    stage: str
    root: str
    generated_at: str
    findings: list[AuditFinding] = field(default_factory=list)

    @property
    def summary(self) -> dict[str, int]:
        counts = {"error": 0, "warn": 0, "info": 0}
        for finding in self.findings:
            counts[finding.severity] = counts.get(finding.severity, 0) + 1
        return counts

    @property
    def status(self) -> str:
        if self.summary["error"] > 0:
            return "fail"
        if self.summary["warn"] > 0:
            return "warn"
        return "pass"

    def has_severity_at_least(self, severity: str) -> bool:
        threshold = SEVERITY_ORDER[severity]
        return any(SEVERITY_ORDER[f.severity] >= threshold for f in self.findings)

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "root": self.root,
            "generated_at": self.generated_at,
            "status": self.status,
            "summary": self.summary,
            "findings": [finding.to_dict() for finding in self.findings],
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=2)

    def to_markdown(self) -> str:
        lines = [
            f"# EvoHive Self Audit: {self.stage}",
            "",
            f"- Status: `{self.status}`",
            f"- Generated: `{self.generated_at}`",
            f"- Summary: errors={self.summary['error']}, warnings={self.summary['warn']}, info={self.summary['info']}",
            "",
        ]
        if not self.findings:
            lines.append("No findings.")
            return "\n".join(lines) + "\n"

        for finding in self.findings:
            location = finding.path
            if finding.line:
                location = f"{location}:{finding.line}"
            lines.extend([
                f"## [{finding.severity.upper()}] {finding.title}",
                "",
                f"- ID: `{finding.id}`",
                f"- Location: `{location or 'project'}`",
                f"- Detail: {finding.detail}",
                f"- Recommendation: {finding.recommendation}",
                "",
            ])
        return "\n".join(lines)


def run_self_audit(
    root: str | Path = ".",
    *,
    stage: str = "manual",
    include_git: bool = True,
) -> AuditReport:
    """Run development self-audit checks against a project root."""
    root_path = Path(root).resolve()
    report = AuditReport(
        stage=stage,
        root=str(root_path),
        generated_at=datetime.now().isoformat(timespec="seconds"),
    )

    report.findings.extend(_scan_placeholder_capabilities(root_path))
    report.findings.extend(_scan_mock_autofallback(root_path))
    report.findings.extend(_scan_empty_packages(root_path))
    report.findings.extend(_scan_legacy_exports(root_path))
    report.findings.extend(_scan_readme_test_count(root_path))
    report.findings.extend(_scan_runtime_artifacts(root_path))
    if include_git:
        report.findings.extend(_scan_git_status(root_path))

    report.findings.sort(key=lambda f: (-SEVERITY_ORDER[f.severity], f.id, f.path, f.line or 0))
    return report


def _scan_placeholder_capabilities(root: Path) -> list[AuditFinding]:
    findings: list[AuditFinding] = []
    tool_refine = root / "evohive" / "engine" / "tool_refine.py"
    if not tool_refine.exists():
        return findings

    text = _read_text(tool_refine)
    lines = text.splitlines()
    placeholder_classes = [
        ("CompetitorAnalysisTool", "competitor_analysis"),
        ("CostEstimationTool", "cost_estimation"),
    ]
    available_block = re.search(r"AVAILABLE_TOOLS\s*:\s*list\[RefineTool\]\s*=\s*\[(.*?)\]", text, re.S)
    available_text = available_block.group(1) if available_block else ""

    for class_name, tool_name in placeholder_classes:
        class_line = _find_line(lines, f"class {class_name}")
        if class_name in text and class_name in available_text:
            findings.append(AuditFinding(
                id=f"placeholder-tool-{tool_name}",
                severity="error",
                title=f"{class_name} 是占位工具但仍在默认工具注册表里",
                path=_rel(root, tool_refine),
                line=class_line,
                detail="真实进化的 refinement 阶段会调用 tool_augmented_refine；占位工具混在默认工具里，会让用户以为系统真的做了竞品或成本分析。",
                recommendation="接入真实工具前，先从 AVAILABLE_TOOLS 移除；如果要保留，必须标成 experimental 并由显式开关启用。",
            ))
        elif class_name in text:
            findings.append(AuditFinding(
                id=f"placeholder-tool-{tool_name}",
                severity="warn",
                title=f"{class_name} 仍是占位工具",
                path=_rel(root, tool_refine),
                line=class_line,
                detail="占位类本身可以保留给后续实现，但不能对外宣称为已完成能力。",
                recommendation="实现真实数据源，或把文档里的能力描述降级为未来计划。",
            ))

    return findings


def _scan_mock_autofallback(root: Path) -> list[AuditFinding]:
    server = root / "server.py"
    if not server.exists():
        return []

    text = _read_text(server)
    if "run_mock_evolution" not in text:
        return []

    lines = text.splitlines()
    findings = [
        AuditFinding(
            id="mock-evolution-in-server",
            severity="warn",
            title="server.py 仍包含完整 mock evolution",
            path=_rel(root, server),
            line=_find_line(lines, "async def run_mock_evolution"),
            detail="这套逻辑适合 demo，但它生成模拟答案、模拟 token 和模拟成本，容易污染真实产品判断。",
            recommendation="移动到独立 demo 模块，或只允许 EVOHIVE_DEMO_MODE=1 时启用。",
        )
    ]
    if re.search(r"else:\s*\n\s*logger\.info\(\"Starting mock evolution", text):
        findings.append(AuditFinding(
            id="mock-evolution-auto-fallback",
            severity="error",
            title="没有 API key 时 WebSocket 会自动跑 mock evolution",
            path=_rel(root, server),
            line=_find_line(lines, "await run_mock_evolution(ws, config)"),
            detail="用户可能以为系统完成了真实进化，实际拿到的是模拟结果。这会直接伤害可信度。",
            recommendation="默认返回缺少 API key 的明确错误；demo/mock 必须由用户显式开启。",
        ))
    return findings


def _scan_empty_packages(root: Path) -> list[AuditFinding]:
    findings: list[AuditFinding] = []
    package_root = root / "evohive"
    if not package_root.exists():
        return findings

    for init_file in package_root.glob("*/__init__.py"):
        parent = init_file.parent
        files = [p for p in parent.iterdir() if p.is_file()]
        dirs = [p for p in parent.iterdir() if p.is_dir() and p.name != "__pycache__"]
        if files == [init_file] and not dirs and init_file.stat().st_size == 0:
            findings.append(AuditFinding(
                id="empty-package",
                severity="warn",
                title="空 package 目录没有实际代码",
                path=_rel(root, init_file),
                detail=f"{parent.name}/ 只有一个空 __init__.py，当前看不到实际用途。",
                recommendation="如果不是近期要用的公开包路径，可以删除该目录，减少项目噪音。",
            ))
    return findings


def _scan_legacy_exports(root: Path) -> list[AuditFinding]:
    refine = root / "evohive" / "engine" / "refine.py"
    if not refine.exists():
        return []

    refs = _grep_project(root, "deep_refine")
    non_definition_refs = [
        item for item in refs
        if not item.endswith("refine.py:7:async def deep_refine(solution_content: str, problem: str, model: str) -> str:")
    ]
    call_refs = [item for item in non_definition_refs if "deep_refine(" in item and "import deep_refine" not in item]
    if call_refs:
        return []

    return [AuditFinding(
        id="legacy-deep-refine",
        severity="info",
        title="deep_refine 看起来是旧版扩写入口",
        path=_rel(root, refine),
        line=7,
        detail="当前主流程使用 tool_augmented_refine；deep_refine 只被导入/export，没有看到真实调用。",
        recommendation="如果不需要兼容旧 SDK，就合并或删除；如果需要兼容，在注释里标明 legacy compatibility。",
    )]


def _scan_readme_test_count(root: Path) -> list[AuditFinding]:
    readme = root / "README.md"
    tests_dir = root / "tests"
    if not readme.exists() or not tests_dir.exists():
        return []

    text = _read_text(readme)
    match = re.search(r"\((\d+)\s+tests\)", text)
    if not match:
        return []

    stated = int(match.group(1))
    actual = 0
    for test_file in tests_dir.glob("test_*.py"):
        actual += len(re.findall(r"^\s*(?:async\s+def|def)\s+test_", _read_text(test_file), re.M))
    if stated == actual:
        return []

    return [AuditFinding(
        id="readme-test-count-stale",
        severity="warn",
        title="README 里的测试数量过期",
        path=_rel(root, readme),
        line=_find_line(text.splitlines(), f"{stated} tests"),
        detail=f"README 写的是 {stated} tests，但静态扫描到 {actual} 个 test 函数。",
        recommendation="更新 README，或删除具体数字，避免每次加测试都过期。",
    )]


def _scan_runtime_artifacts(root: Path) -> list[AuditFinding]:
    findings: list[AuditFinding] = []
    for name in ("evohive_results", "evohive_runs", "evohive_checkpoints", "evohive_benchmarks"):
        path = root / name
        if path.exists():
            findings.append(AuditFinding(
                id="runtime-artifact-dir",
                severity="info",
                title="本地运行产物目录存在",
                path=_rel(root, path),
                detail=f"{name}/ 是运行输出，不应该提交进 git。",
                recommendation="确认 .gitignore 已覆盖；阶段收尾时可以清理不需要的本地结果。",
            ))
    return findings


def _scan_git_status(root: Path) -> list[AuditFinding]:
    try:
        result = subprocess.run(
            ["git", "status", "--short"],
            cwd=root,
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.TimeoutExpired):
        return []

    if result.returncode != 0 or not result.stdout.strip():
        return []

    lines = [line for line in result.stdout.splitlines() if line.strip()]
    return [AuditFinding(
        id="git-dirty-worktree",
        severity="info",
        title="当前工作区有未提交改动",
        detail=f"检测到 {len(lines)} 条 git status 记录。",
        recommendation="阶段审计通过后，把相关改动分组提交；不要把无关改动混进同一个 commit。",
    )]


def _grep_project(root: Path, pattern: str) -> list[str]:
    regex = re.compile(re.escape(pattern))
    hits: list[str] = []
    for path in _iter_text_files(root):
        rel = _rel(root, path)
        for idx, line in enumerate(_read_text(path).splitlines(), start=1):
            if regex.search(line):
                hits.append(f"{rel}:{idx}:{line.strip()}")
    return hits


def _iter_text_files(root: Path):
    allowed_suffixes = {".py", ".md", ".toml", ".yaml", ".yml", ".json"}
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        rel_parts = path.relative_to(root).parts
        if any(part in SKIP_DIRS for part in rel_parts):
            continue
        if path.suffix in allowed_suffixes or path.name in {"server.py", "README.md", "PDR.md"}:
            yield path


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return path.read_text(encoding="utf-8", errors="ignore")


def _find_line(lines: list[str], needle: str) -> int | None:
    for idx, line in enumerate(lines, start=1):
        if needle in line:
            return idx
    return None


def _rel(root: Path, path: Path) -> str:
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)
