import ast
import builtins
import json
import subprocess
import sys


def test_generated_notebook_is_valid_python(tmp_path):
    subprocess.run(
        [
            sys.executable,
            "scripts/make_kaggle_notebook.py",
            "test_tmp",
            "--config",
            "configs/pilot.yaml",
            "--compat",
            "--crosscheck",
            "--compat-only",
            "smoke-awq",
            "--quality",
            "configs/quality.yaml",
        ],
        check=True,
        capture_output=True,
    )
    from pathlib import Path

    d = Path("kaggle/test_tmp")
    try:
        nb = json.loads((d / "notebook.ipynb").read_text())
        trees = []
        for cell in nb["cells"]:
            if cell["cell_type"] == "code":
                # Shell lines (!cmd) are IPython syntax: drop them before parsing.
                src = "\n".join(line for line in cell["source"].splitlines() if not line.lstrip().startswith("!"))
                trees.append(ast.parse(src))
        # Syntax is not enough: a name used before any cell defines it only fails on Kaggle (NameError).
        defined, used = set(dir(builtins)), set()
        for tree in trees:
            for node in ast.walk(tree):
                if isinstance(node, ast.Name):
                    (defined if isinstance(node.ctx, ast.Store) else used).add(node.id)
                elif isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                    defined.add(node.name)
                elif isinstance(node, ast.arg):
                    defined.add(node.arg)
                elif isinstance(node, (ast.Import, ast.ImportFrom)):
                    defined.update((a.asname or a.name).split(".")[0] for a in node.names)
                elif isinstance(node, ast.ExceptHandler) and node.name:
                    defined.add(node.name)
        assert used <= defined, f"undefined names in the notebook: {sorted(used - defined)}"
        assert "'--only', 'smoke-awq'" in json.dumps(nb)
        meta = json.loads((d / "kernel-metadata.json").read_text())
        assert meta["code_file"] == "notebook.ipynb" and meta["enable_gpu"] and meta["is_private"]
    finally:
        for f in d.iterdir():
            f.unlink()
        d.rmdir()
