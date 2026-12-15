import ast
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
        ],
        check=True,
        capture_output=True,
    )
    from pathlib import Path

    d = Path("kaggle/test_tmp")
    try:
        nb = json.loads((d / "notebook.ipynb").read_text())
        for cell in nb["cells"]:
            if cell["cell_type"] == "code":
                # Shell lines (!cmd) are IPython syntax: drop them before parsing.
                src = "\n".join(line for line in cell["source"].splitlines() if not line.lstrip().startswith("!"))
                ast.parse(src)
        meta = json.loads((d / "kernel-metadata.json").read_text())
        assert meta["code_file"] == "notebook.ipynb" and meta["enable_gpu"] and meta["is_private"]
    finally:
        for f in d.iterdir():
            f.unlink()
        d.rmdir()
