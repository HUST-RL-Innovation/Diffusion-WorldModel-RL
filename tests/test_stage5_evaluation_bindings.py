"""Regression guard against late-bound planning lambdas in Stage5 evaluation."""
import ast
from pathlib import Path


def test_three_planners_capture_their_own_instance():
    source = Path(__file__).resolve().parents[1] / "scripts" / "stage5_evaluate.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    targets = {"wm_sac", "wm_diffusion_bc", "wm_diffusion_rl"}
    seen = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign) or not isinstance(node.value, ast.Lambda):
            continue
        for lhs in node.targets:
            if not isinstance(lhs, ast.Subscript) or not isinstance(lhs.value, ast.Name) or lhs.value.id != "agents":
                continue
            if not isinstance(lhs.slice, ast.Constant) or lhs.slice.value not in targets:
                continue
            seen.add(lhs.slice.value)
            assert len(node.value.args.defaults) >= 1, f"{lhs.slice.value} late-binds `obj`"
            assert any(isinstance(n, ast.Name) and n.id == "obj" for n in node.value.args.defaults)
    assert seen == targets
