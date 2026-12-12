"""Write the code cells of the KITTI notebook to two .py files that the re-analysis scripts read their evaluator from.

nb_all_code.py   every code cell, in order, separated by blank lines
c08_evaluator.py the cell headed "8. EVALUATOR"
usage: python export_notebook_code.py NOTEBOOK_IPYNB OUT_DIR
"""
import json
import sys
from pathlib import Path

nb = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
out = Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
(out / "nb_all_code.py").write_text("\n\n".join(cells) + "\n", encoding="utf-8")
ev = [c for c in cells if "# 8. EVALUATOR" in c.split("\n", 3)[1]]
assert len(ev) == 1, "evaluator cell not found"
(out / "c08_evaluator.py").write_text(ev[0] + "\n", encoding="utf-8")
print(f"{len(cells)} code cells written to {out}")
