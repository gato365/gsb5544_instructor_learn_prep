"""Shared notebook-building helpers for the Week 14 and Week 15 generators.

A notebook is written once as a list of cells; the student and instructor versions are derived from markers.

  md(cells, text)        markdown; «text» -> bold in the solution, `____` in the student version
  code(cells, text)      code shown to everyone; «text» -> text in the solution, ____ in the student version
  answer(cells, text)    "**Answer:** ..." kept in the solution, replaced by a "Your answer" prompt
  note(cells, text)      "**Instructor note.** ..." kept in the solution, dropped from the student version
  work(cells, text)      code the STUDENT must write: the solution shows it, the student gets "# YOUR CODE HERE"
"""

from __future__ import annotations

import copy
import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
JUPYTER = "/opt/anaconda3/bin/jupyter"
SITE = "https://gato365.github.io/gsb5544_instructor_learn_prep/"
BLANK = re.compile(r"«(.*?)»", re.S)
METADATA = {
    "colab": {"provenance": []},
    "kernelspec": {"display_name": "Python 3 (ipykernel)", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "pygments_lexer": "ipython3"},
}
YOUR_CODE = "# YOUR CODE HERE. ADD CELLS AS NEEDED"


def md(cells: list, text: str) -> None:
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n")})


def code(cells: list, text: str) -> None:
    cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": text.strip("\n")})


def answer(cells: list, text: str) -> None:
    md(cells, "**Answer:** " + text.strip())


def note(cells: list, text: str) -> None:
    md(cells, "**Instructor note.** " + text.strip())


def work(cells: list, text: str) -> None:
    cells.append({"cell_type": "code", "execution_count": None, "metadata": {"work": True}, "outputs": [],
                  "source": text.strip("\n")})


def _finish(cell_list: list) -> dict:
    out = []
    for i, c in enumerate(cell_list):
        c = copy.deepcopy(c)
        c["id"] = f"cell-{i:03d}"
        c["metadata"] = {}
        out.append(c)
    return {"cells": out, "metadata": copy.deepcopy(METADATA), "nbformat": 4, "nbformat_minor": 5}


def solution(cells: list, title: str | None = None) -> dict:
    out = []
    for c in cells:
        c = copy.deepcopy(c)
        if c["cell_type"] == "code":
            c["source"] = BLANK.sub(lambda m: m.group(1), c["source"])
        else:
            c["source"] = BLANK.sub(lambda m: f"**{m.group(1)}**", c["source"])
        out.append(c)
    if title:
        out[0]["source"] = title
    return _finish(out)


def student(cells: list, title: str | None = None, answer_prompt: str = "**Your answer:** *(replace this line)*") -> dict:
    out = []
    previous_was_work = False
    for c in cells:
        c = copy.deepcopy(c)
        if c["cell_type"] == "code" and c["metadata"].get("work"):
            if previous_was_work:              # several solution cells in a row -> one empty cell for the student
                continue
            c["source"] = YOUR_CODE
            previous_was_work = True
            out.append(c)
            continue
        previous_was_work = False
        if c["cell_type"] == "code":
            c["source"] = BLANK.sub("____", c["source"])
        elif c["source"].startswith("**Instructor note.**"):
            continue
        elif c["source"].startswith("**Answer:**"):
            c["source"] = answer_prompt
        else:
            c["source"] = BLANK.sub("`____`", c["source"])
        out.append(c)
    if title:
        out[0]["source"] = title
    return _finish(out)


def save(path: Path, nb: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
    print(f"wrote {path.relative_to(ROOT)} ({len(nb['cells'])} cells)")


def execute(path: Path) -> None:
    subprocess.run([JUPYTER, "nbconvert", "--to", "notebook", "--execute", "--inplace",
                    "--ExecutePreprocessor.timeout=1800", "--log-level=ERROR", str(path)], check=True)
    nb = json.loads(path.read_text())
    errors = [(i, o.get("ename"), o.get("evalue")) for i, c in enumerate(nb["cells"]) if c["cell_type"] == "code"
              for o in c.get("outputs", []) if o.get("output_type") == "error"]
    if errors:
        raise SystemExit(f"unexpected errors in {path.name}: {errors}")
    print(f"executed {path.relative_to(ROOT)} (no errors)")
