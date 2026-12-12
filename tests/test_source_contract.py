"""Simple stability checks; no real checkpoints are shipped in this project."""
from pathlib import Path
import ast


def test_u_pig_module_contains_original_architecture():
    file = Path(__file__).resolve().parents[1] / "app" / "upig_model.py"
    tree = ast.parse(file.read_text(encoding="utf-8"))
    classes = {node.name for node in tree.body if isinstance(node, ast.ClassDef)}
    assert {"ByteURLBranch", "HTMLByteEncoder", "RelGraphLayer", "UPIG", "UPIGStage2",
            "UPIGDetector"}.issubset(classes)
