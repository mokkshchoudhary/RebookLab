"""AST-only checks for the dependency rules in docs/decisions/0001-module-interfaces.md."""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "src" / "rebooklab"
FORBIDDEN = (
    "rebooklab.evaluation",
    "rebooklab.data",
    "rebooklab.experiments",
    "rebooklab.training",
    "rebooklab.contracts.scenario",
)
RESTRICTED_ROOTS = (
    "rebooklab.serving",
    "rebooklab.dialogue",
    "rebooklab.tools",
    "rebooklab.planning",
    "rebooklab.baselines",
    "rebooklab.models",
    "rebooklab.world",
    "rebooklab.simulator_api",
)


def imported_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    imports: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.add(node.module)
    return imports


def module_graph() -> dict[str, set[str]]:
    graph: dict[str, set[str]] = {}
    for path in SOURCE.rglob("*.py"):
        relative = path.relative_to(SOURCE).with_suffix("")
        module = "rebooklab." + ".".join(relative.parts)
        graph[module] = {name for name in imported_modules(path) if name.startswith("rebooklab.")}
    return graph


def transitive_imports(start: str, graph: dict[str, set[str]]) -> set[str]:
    visited: set[str] = set()
    pending = [start]
    while pending:
        current = pending.pop()
        for imported in graph.get(current, set()):
            if imported not in visited:
                visited.add(imported)
                pending.append(imported)
    return visited


def test_serving_and_runtime_modules_cannot_reach_offline_oracle_packages() -> None:
    graph = module_graph()
    violations = []
    for module in sorted(graph):
        if module.startswith(RESTRICTED_ROOTS):
            for imported in transitive_imports(module, graph):
                if imported.startswith(FORBIDDEN):
                    violations.append(f"{module} -> {imported}")
    assert not violations, "\n".join(violations)


def test_evaluation_checker_imports_only_contract_types() -> None:
    graph = module_graph()
    checker = "rebooklab.evaluation.checker"
    if checker not in graph:
        return
    permitted = ("rebooklab.contracts.world", "rebooklab.contracts.planning", "rebooklab.contracts.base")
    bad = sorted(name for name in transitive_imports(checker, graph) if not name.startswith(permitted))
    assert not bad, f"evaluation.checker reached disallowed modules: {bad}"
