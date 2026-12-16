"""Stability checks for the model code; they need no checkpoint."""
from pathlib import Path
import ast
import hashlib

import pytest

APP = Path(__file__).resolve().parents[1] / "app"
# sha256 of cell 3 of trainkientrucmoicoxai.ipynb, the module that trained models/xaiv5/upig_v5_xai_best.pt
V5_MODULE_SHA256 = "8c884d73f50f4f66df8097c07574df8a9b65dae844aa02cd77b7a910463cdce8"
# sha256 of cell 3 of upig_v6_htmlfirst_train.ipynb (with the optional ResNet image encoder). The mobile-encoder
# checkpoint in models/xaiv6 gives bit-identical logits with this module and with the one it was trained with.
V6_MODULE_SHA256 = "4da8a63c178e973902f870c3f12b776845c74dde32b661576e5ce13b2ba6338d"
# sha256 of upig_v7_xai.py / upig_v8_xai.py as saved by their training runs (same bytes in the Kaggle result zips)
V7_MODULE_SHA256 = "971891a2da03b38341514f3c54b55fe2a6542fff3990aa9c8167863820d200af"
V8_MODULE_SHA256 = "8b4e202a6bddb2b37053dec56135ea211a197d808488b8ed50e69e14ed56272c"


def _classes(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return {node.name for node in tree.body if isinstance(node, ast.ClassDef)}


@pytest.mark.parametrize("name,sha", [("upig_v5_xai.py", V5_MODULE_SHA256), ("upig_v6_xai.py", V6_MODULE_SHA256),
                                      ("upig_v7_xai.py", V7_MODULE_SHA256), ("upig_v8_xai.py", V8_MODULE_SHA256)])
def test_module_is_verbatim_training_code(name, sha):
    text = (APP / name).read_bytes().decode("utf-8").replace("\r\n", "\n")
    body = text.split("\n", 3)[3]  # three provenance comment lines, then the cell body
    assert hashlib.sha256(body.encode("utf-8")).hexdigest() == sha


def test_modules_contain_architecture():
    common = {"ByteURLBranch", "HTMLByteEncoder", "VisualEncoder", "TypedMessageLayer", "UPIGXAI"}
    assert common.issubset(_classes(APP / "upig_v5_xai.py"))
    assert common | {"ResNetEncoder"} <= _classes(APP / "upig_v6_xai.py")
    for name in ("upig_v7_xai.py", "upig_v8_xai.py"):
        assert common | {"MobileNetV3LargeEncoder"} <= _classes(APP / name)
    assert "UPIGDetector" in _classes(APP / "upig_model.py")
