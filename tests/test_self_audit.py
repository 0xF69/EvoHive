from evohive.engine.self_audit import run_self_audit


def test_self_audit_flags_placeholder_tools_and_mock_fallback(tmp_path):
    tool_dir = tmp_path / "evohive" / "engine"
    tool_dir.mkdir(parents=True)
    (tool_dir / "tool_refine.py").write_text(
        """
class RefineTool:
    pass

class CompetitorAnalysisTool(RefineTool):
    \"\"\"竞品分析工具（占位实现）\"\"\"

class CostEstimationTool(RefineTool):
    \"\"\"成本估算工具（占位实现）\"\"\"

AVAILABLE_TOOLS: list[RefineTool] = [
    CompetitorAnalysisTool(),
    CostEstimationTool(),
]
""",
        encoding="utf-8",
    )
    (tmp_path / "server.py").write_text(
        """
async def run_mock_evolution(ws, config):
    pass

async def websocket_endpoint(ws):
    if real_mode:
        await run_real_evolution(ws, config)
    else:
        logger.info("Starting mock evolution")
        await run_mock_evolution(ws, config)
""",
        encoding="utf-8",
    )

    report = run_self_audit(tmp_path, include_git=False)
    ids = {finding.id for finding in report.findings}

    assert "placeholder-tool-competitor_analysis" in ids
    assert "placeholder-tool-cost_estimation" in ids
    assert "mock-evolution-auto-fallback" in ids
    assert report.status == "fail"


def test_self_audit_flags_empty_package_and_stale_readme_count(tmp_path):
    empty_package = tmp_path / "evohive" / "templates"
    empty_package.mkdir(parents=True)
    (empty_package / "__init__.py").write_text("", encoding="utf-8")
    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()
    (tests_dir / "test_sample.py").write_text(
        """
def test_one():
    pass

async def test_two():
    pass
""",
        encoding="utf-8",
    )
    (tmp_path / "README.md").write_text("tests suite (1 tests)\n", encoding="utf-8")

    report = run_self_audit(tmp_path, include_git=False)
    ids = {finding.id for finding in report.findings}

    assert "empty-package" in ids
    assert "readme-test-count-stale" in ids


def test_audit_report_can_render_markdown(tmp_path):
    report = run_self_audit(tmp_path, stage="milestone-a", include_git=False)
    markdown = report.to_markdown()

    assert "# EvoHive Self Audit: milestone-a" in markdown
    assert "Status:" in markdown
