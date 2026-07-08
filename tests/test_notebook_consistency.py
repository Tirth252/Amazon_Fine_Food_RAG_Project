"""The walkthrough notebook and README must only call APIs that exist in src/."""

import ast
import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def _notebook_code() -> str:
    nb = json.loads((REPO / "notebooks" / "amazon_fine_food_rag.ipynb").read_text())
    return "\n".join(
        "".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"
    )


def _assert_imports_exist(code: str, origin: str) -> None:
    import importlib

    for m in re.finditer(r"^from (src\.\w+) import (.+)$", code, re.MULTILINE):
        module_name, names = m.group(1), m.group(2)
        module = importlib.import_module(module_name)
        for name in [n.strip() for n in names.split(",")]:
            assert hasattr(module, name), f"{origin}: {module_name}.{name} missing"


def test_notebook_imports_exist():
    _assert_imports_exist(_notebook_code(), "notebook")


def test_notebook_code_parses():
    code = _notebook_code()
    for line in ("%pip", "%matplotlib"):  # strip magics before parsing
        code = re.sub(rf"^\s*{re.escape(line)}.*$", "", code, flags=re.MULTILINE)
    ast.parse(code)


def test_readme_snippet_imports_exist():
    readme = (REPO / "README.md").read_text()
    blocks = re.findall(r"```python\n(.*?)```", readme, re.DOTALL)
    assert blocks, "README python example missing"
    for block in blocks:
        ast.parse(block)
        _assert_imports_exist(block, "README")
