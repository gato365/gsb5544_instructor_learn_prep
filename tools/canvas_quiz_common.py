"""Shared code for the per-quiz scripts (build_quiz_14_1.py, build_quiz_14_2.py, build_quiz_15_1.py).

Each quiz script holds one QUIZ dictionary and calls main(QUIZ). Without arguments it writes two files into
assignments/practice_activities/week_<n>/instructor/ (gitignored):
    GSB5544_Quiz_<n>_<m>.md        every question in build order with its answer, in the layout of Quiz 11-1
    GSB5544_Lab_<n>_<m>_rubric.md  the rubric, copied from the last cell of the lab answer key
With --post it creates the quiz in Canvas as a **New Quiz** (the "Build" editor), unpublished, through the New
Quizzes API (/api/quiz/v1). Question kinds map to New Quizzes item types:
    "mc"      -> choice            (multiple choice, choices shuffled)
    "numeric" -> numeric           (exact answer, or answer with an absolute margin of error)
    "blanks"  -> rich-fill-blank   (fill in the blank, one dropdown per blank)

Credentials: a file named .env in the repository root (gitignored), one setting per line. Spaces around "=" and
quotes around the value are fine:
    CANVAS_API_KEY = your_token_here
    CANVAS_COURSE_ID = 194426                      (optional; this is the default)
    CANVAS_API_URL = https://canvas.calpoly.edu    (optional; this is the default)
Only `requests` is needed (no canvasapi, no python-dotenv).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PA = ROOT / "assignments" / "practice_activities"
DEFAULT_COURSE_ID = "194426"                       # GSB 5544; same id as week_7/aws_content/canvas_quiz/make_canvas_quiz.py
DEFAULT_API_URL = "https://canvas.calpoly.edu"
KIND_NAME = {"blanks": "Fill in the Blank", "mc": "Multiple Choice", "numeric": "Numeric"}


# ---------------------------------------------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------------------------------------------
def load_env(path: Path = ROOT / ".env") -> None:
    """Read KEY = value lines from .env into os.environ (values already set in the shell win)."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.replace("export ", "").strip()
        value = value.strip().strip("'\"").strip()
        if key and value and key not in os.environ:
            os.environ[key] = value


def settings() -> tuple[str, str, str]:
    load_env()
    api_url = os.getenv("CANVAS_API_URL", DEFAULT_API_URL).rstrip("/")
    course_id = os.getenv("CANVAS_COURSE_ID", DEFAULT_COURSE_ID)
    token = os.getenv("CANVAS_API_KEY", "")
    return api_url, course_id, token


# ---------------------------------------------------------------------------------------------------------------
# Markdown: the quiz in build order, with the key; and the rubric
# ---------------------------------------------------------------------------------------------------------------
def plain(text: str) -> str:
    for a, b in [("<strong>", "**"), ("</strong>", "**"), ("<em>", "*"), ("</em>", "*"), ("<code>", "`"), ("</code>", "`"),
                 ("&minus;", "−"), ("<p>", ""), ("</p>", "")]:
        text = text.replace(a, b)
    return text


def quiz_markdown(quiz: dict, script: str) -> str:
    qs = quiz["questions"]
    out = [f"# {quiz['title']} — questions and answer key", "",
           f"{len(qs)} pts · {len(qs)} questions · 1 point each. Same level and layout as Quiz 11-1.",
           "", plain(quiz["description"]), "",
           f"Post it with `python3 tools/{script} --post` (creates an unpublished New Quiz), or type the questions "
           "into the Canvas quiz builder in this order.", ""]
    for i, q in enumerate(qs, 1):
        out += ["---", "", f"## {i}", f"**{KIND_NAME[q['kind']]}** · 1 point", ""]
        if q["kind"] == "blanks":
            shown = plain(q["text"])
            for b, options in q["blanks"].items():
                shown = shown.replace(f"[{b}]", f"**[ {options[0]} ]**")
            out += [shown, "", "| blank | correct answer | other choices in the dropdown |", "|---|---|---|"]
            out += [f"| {n} | {o[0]} | {' · '.join(o[1:])} |" for n, o in enumerate(q["blanks"].values(), 1)]
        elif q["kind"] == "mc":
            out += [plain(q["text"]), ""]
            out += [f"- {'**' + c + '**  ← correct' if k == 0 else c}" for k, c in enumerate(q["choices"])]
        else:
            margin = f" (accept ± {q['margin']})" if q["margin"] else " (exact)"
            out += [plain(q["text"]), "", f"**Answer: {q['answer']:g}**{margin}"]
        out.append("")
    out += ["---", "", "## Key at a glance", ""]
    for i, q in enumerate(qs, 1):
        if q["kind"] == "blanks":
            key = "; ".join(o[0] for o in q["blanks"].values())
        elif q["kind"] == "mc":
            key = q["choices"][0]
        else:
            key = f"{q['answer']:g}"
        out.append(f"{i}. {key}")
    return "\n".join(out) + "\n"


def rubric_markdown(quiz: dict, folder: Path) -> str | None:
    key = folder / f"{quiz['lab']}-answer_key.ipynb"
    if not key.exists():
        return None
    for cell in json.loads(key.read_text())["cells"]:
        src = "".join(cell["source"]) if isinstance(cell["source"], list) else cell["source"]
        if src.startswith("---\n## Rubric"):
            number, name = quiz["id"].replace("-", "."), quiz["lab"].split("_", 4)[-1].replace("_", " ")
            return f"# Lab {number}: {name} — rubric\n\n" + src.split("\n", 1)[1].lstrip() + "\n"
    return None


def write_files(quiz: dict, script: str) -> None:
    week, part = quiz["id"].split("-")
    folder = PA / f"week_{week}" / "instructor"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"GSB5544_Quiz_{week}_{part}.md"
    path.write_text(quiz_markdown(quiz, script))
    print("wrote", path.relative_to(ROOT))
    rubric = rubric_markdown(quiz, folder)
    if rubric is None:
        print(f"  (no answer key {quiz['lab']}-answer_key.ipynb yet; run the week's notebook builder, then this script again)")
    else:
        rpath = folder / f"GSB5544_Lab_{week}_{part}_rubric.md"
        rpath.write_text(rubric)
        print("wrote", rpath.relative_to(ROOT))


# ---------------------------------------------------------------------------------------------------------------
# New Quizzes items
# ---------------------------------------------------------------------------------------------------------------
def new_id() -> str:
    return str(uuid.uuid4())


def new_quiz_item(q: dict, position: int) -> dict:
    """One question as the `item` object of POST /api/quiz/v1/courses/:id/quizzes/:assignment_id/items."""
    entry = {"title": f"Question {position}", "calculator_type": "none"}
    if q["kind"] == "mc":
        choices = [{"id": new_id(), "position": k + 1, "item_body": f"<p>{c}</p>"} for k, c in enumerate(q["choices"])]
        entry.update(
            interaction_type_slug="choice", item_body=f"<p>{q['text']}</p>",
            interaction_data={"choices": choices},
            properties={"shuffle_rules": {"choices": {"to_lock": [], "shuffled": True}}, "vary_points_by_answer": False},
            scoring_data={"value": choices[0]["id"]}, scoring_algorithm="Equivalence")
    elif q["kind"] == "numeric":
        if q["margin"]:
            value = {"id": new_id(), "type": "marginOfError", "value": f"{q['answer']:g}",
                     "margin": f"{q['margin']:g}", "margin_type": "absolute"}
        else:
            value = {"id": new_id(), "type": "exactResponse", "value": f"{q['answer']:g}"}
        entry.update(interaction_type_slug="numeric", item_body=f"<p>{q['text']}</p>", interaction_data={},
                     properties={}, scoring_data={"value": [value]}, scoring_algorithm="Numeric")
    else:
        body, working, blanks, scoring, shuffle = q["text"], q["text"], [], [], {}
        for n, (marker, options) in enumerate(q["blanks"].items()):
            blank_id = new_id()
            choices = [{"id": new_id(), "position": k + 1, "item_body": option} for k, option in enumerate(options)]
            blanks.append({"id": blank_id, "answer_type": "dropdown", "choices": choices})
            scoring.append({"id": blank_id, "scoring_algorithm": "Equivalence",
                            "scoring_data": {"value": choices[0]["id"], "blank_text": options[0]}})
            shuffle[str(n)] = {"children": {"choices": {"shuffled": True}}}
            body = body.replace(f"[{marker}]", f'<span id="blank_{blank_id}"></span>')
            working = working.replace(f"[{marker}]", f"`{options[0]}`")
        entry.update(
            interaction_type_slug="rich-fill-blank", item_body=f"<p>{body}</p>",
            interaction_data={"blanks": blanks},
            properties={"shuffle_rules": {"blanks": {"children": shuffle}}},
            scoring_data={"value": scoring, "working_item_body": f"<p>{working}</p>"},
            scoring_algorithm="MultipleMethods")
    return {"position": position, "points_possible": 1, "entry_type": "Item", "entry": entry}


def post(quiz: dict, dry_run: bool) -> None:
    api_url, course_id, token = settings()
    items = [new_quiz_item(q, i) for i, q in enumerate(quiz["questions"], 1)]
    quiz_form = {"quiz[title]": quiz["title"], "quiz[points_possible]": len(items), "quiz[instructions]": quiz["description"],
                 "quiz[grading_type]": "points", "quiz[quiz_settings][shuffle_answers]": "true"}
    base = f"{api_url}/api/quiz/v1/courses/{course_id}/quizzes"
    if dry_run:
        print(f"POST {base}")
        print(json.dumps(quiz_form, indent=2))
        for item in items:
            print(f"\nPOST {base}/<new quiz id>/items")
            print(json.dumps({"item": item}, indent=2))
        print(f"\n[DRY RUN] {len(items)} questions, {len(items)} points. Nothing was sent to Canvas.")
        return
    if not token:
        sys.exit(f"No Canvas token. Put a line  CANVAS_API_KEY = your_token  in {ROOT / '.env'}")
    import requests

    headers = {"Authorization": f"Bearer {token}"}
    r = requests.post(base, headers=headers, data=quiz_form, timeout=60)
    if not r.ok:
        sys.exit(f"Canvas refused the quiz ({r.status_code}): {r.text[:500]}")
    quiz_id = r.json()["id"]
    print(f"created '{quiz['title']}' (id {quiz_id}), published = {r.json().get('published')}")
    failed = 0
    for item in items:
        r = requests.post(f"{base}/{quiz_id}/items", headers=headers, json={"item": item}, timeout=60)
        kind = item["entry"]["interaction_type_slug"]
        if r.ok:
            print(f"  question {item['position']:>2} ({kind}) added")
        else:
            failed += 1
            print(f"  question {item['position']:>2} ({kind}) FAILED ({r.status_code}): {r.text[:400]}")
    print(f"\n{len(items) - failed} of {len(items)} questions added. Review and publish it here:")
    print(f"  {api_url}/courses/{course_id}/assignments/{quiz_id}")
    if failed:
        sys.exit(1)


def main(quiz: dict) -> None:
    script = Path(sys.argv[0]).name
    ap = argparse.ArgumentParser(description=f"{quiz['title']}: write the quiz and rubric files, or post the quiz to Canvas.")
    ap.add_argument("--post", action="store_true", help="create the quiz in Canvas as an unpublished New Quiz")
    ap.add_argument("--dry-run", action="store_true", help="with --post: print what would be sent, send nothing")
    args = ap.parse_args()
    if args.post:
        post(quiz, args.dry_run)
    else:
        write_files(quiz, script)
