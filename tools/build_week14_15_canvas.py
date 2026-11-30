#!/usr/bin/env python3
r"""Canvas material for Weeks 14 and 15: the two quizzes and the two lab rubrics.

    python3 tools/build_week14_15_canvas.py                 # write the quiz and rubric files (posts nothing)
    python3 tools/build_week14_15_canvas.py --post 14 --dry-run   # show what would be sent to Canvas for Quiz 14-1
    python3 tools/build_week14_15_canvas.py --post 14       # create Quiz 14-1 in Canvas as an UNPUBLISHED classic quiz
    python3 tools/build_week14_15_canvas.py --post 15

Writes, for each week, into assignments/practice_activities/week_<n>/instructor/ (gitignored: answer keys):
    GSB5544_Quiz_<n>_1.md        every question in build order (type, points, text, choices, answer), ready to type
                                 into the Canvas quiz builder, in the same layout as Quiz 11-1
    GSB5544_Lab_<n>_rubric.md    the rubric table, copied from the last cell of the lab answer key so the two cannot
                                 drift apart (run the week's notebook builder first)

Level: the same as Quiz 11-1. One fill-in-the-blank sentence, a few multiple-choice items and a few one-step
numeric items; 1 point per question (Quiz 14-1 has 10 questions, Quiz 15-1 has 8).

Posting uses the Canvas API through `canvasapi` (pip install canvasapi python-dotenv), with CANVAS_API_KEY and
optionally CANVAS_COURSE_ID / CANVAS_API_URL in a .env file at the repository root, exactly as
week_7/aws_content/canvas_quiz/make_canvas_quiz.py does. Posting has NOT been run by the author of this script; use
--dry-run first, and check the unpublished quiz in Canvas before publishing it. The API creates a Classic Quiz;
for New Quizzes, type the questions in from the .md file.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PA = ROOT / "assignments" / "practice_activities"

TABLE = "<table border='1' cellpadding='4'><tr><th>{h}</th></tr>{rows}</table>"

# ---------------------------------------------------------------------------------------------------------------
# Questions.  kind: "blanks" (fill in the blank, one dropdown per blank), "mc" (one correct), "numeric"
#   blanks : text with [b1] ... markers; blanks = {marker: [correct, wrong, wrong]}
#   mc     : choices (first is correct; Canvas shuffles)
#   numeric: answer, margin
# ---------------------------------------------------------------------------------------------------------------
FIVE_TREES = ("Five bagged classification trees give these predicted probabilities that a passenger survived: "
              "<strong>0.8, 0.3, 0.6, 0.9, 0.4</strong>.")

QUIZZES = {
    14: dict(
        title="Quiz 14-1",
        description="<p>Bagging, random forests and boosting. Ten questions, one point each.</p>",
        lab="GSB5544_Lab_14_Ensembles_for_Heart_Attack_Risk",
        questions=[
            dict(kind="blanks",
                 text=("Bagging fits each tree to a [b1] of the training data and combines the trees by [b2]. "
                       "Boosting fits its trees [b3], and each new tree concentrates on [b4]."),
                 blanks={"b1": ["bootstrap sample", "random subset of the columns", "separate test set"],
                         "b2": ["averaging their predictions", "keeping only the best tree", "multiplying their predictions"],
                         "b3": ["one after another", "independently, in any order", "on separate test sets"],
                         "b4": ["the errors of the trees before it", "a new bootstrap sample", "the observations that are easiest to predict"]}),
            dict(kind="mc",
                 text="A training set has 100 rows. What is a bootstrap sample of it?",
                 choices=["100 rows drawn at random with replacement, so some rows appear more than once and some not at all",
                          "100 rows drawn at random without replacement, so every row appears exactly once",
                          "A random 63 of the 100 rows, each appearing once",
                          "The 100 rows sorted by the target variable"]),
            dict(kind="numeric", text=FIVE_TREES + " What is the bagged predicted probability that the passenger survived?",
                 answer=0.6, margin=0.005),
            dict(kind="mc", text=FIVE_TREES + " Using a threshold of 0.5, what class does the bagged model predict?",
                 choices=["Survived", "Did not survive"]),
            dict(kind="numeric",
                 text=("Three bagged regression trees predict sale prices of <strong>210, 240 and 270</strong> thousand dollars "
                       "for the same house. What is the bagged prediction, in thousands of dollars?"),
                 answer=240, margin=0.5),
            dict(kind="numeric",
                 text=("A random forest is fitted to data with <strong>16</strong> features, using "
                       "<code>max_features=\"sqrt\"</code>. How many features is each split allowed to choose from?"),
                 answer=4, margin=0),
            dict(kind="numeric",
                 text=("A boosted model currently predicts <strong>200</strong> (thousand dollars) for a house. The next tree "
                       "predicts a residual of <strong>50</strong> for that house, and the learning rate is <strong>0.1</strong>. "
                       "What is the model's new prediction for the house, in thousands of dollars?"),
                 answer=205, margin=0.05),
            dict(kind="mc",
                 text="Which statement about the number of trees is correct?",
                 choices=["Adding more trees to a random forest does not cause overfitting; adding too many trees to a boosted model can",
                          "Adding more trees to a boosted model does not cause overfitting; adding too many trees to a random forest can",
                          "Adding more trees causes overfitting in both a random forest and a boosted model",
                          "The number of trees affects only how long the model takes to fit, never its predictions"]),
            dict(kind="mc",
                 text="What is the one difference between a random forest and bagged decision trees?",
                 choices=["At each split, a random forest may only choose among a random subset of the features",
                          "A random forest fits its trees one after another, each to the errors of the last",
                          "A random forest uses the whole training set for every tree instead of bootstrap samples",
                          "A random forest uses small trees of depth 1 to 3 instead of deep trees"]),
            dict(kind="numeric",
                 text=("In boosting, each new tree is fitted to the residuals. A house sold for <strong>300</strong> "
                       "(thousand dollars) and the model so far predicts <strong>260</strong>. What is the residual for this "
                       "house, in thousands of dollars?"),
                 answer=40, margin=0.05),
        ]),
    15: dict(
        title="Quiz 15-1",
        description="<p>Principal component analysis. Eight questions, one point each.</p>",
        lab="GSB5544_Lab_15_Summarizing_Houses_with_Principal_Components",
        questions=[
            dict(kind="blanks",
                 text=("PCA is an [b1] method: it uses [b2]. Each principal component is a [b3] of the standardized "
                       "variables, and the first component is the one with the [b4]."),
                 blanks={"b1": ["unsupervised", "supervised", "classification"],
                         "b2": ["only the explanatory variables", "only the target variable", "the explanatory variables and the target"],
                         "b3": ["weighted sum", "random sample", "product"],
                         "b4": ["largest variance", "smallest variance", "highest correlation with the target"]}),
            dict(kind="numeric",
                 text=("A PCA of four standardized variables gives these proportions of variance explained: "
                       "<strong>0.55, 0.25, 0.12, 0.08</strong>. What proportion of the variance do the first two components "
                       "explain together? (Enter a decimal, e.g., 0.6 instead of 60%)"),
                 answer=0.8, margin=0.005),
            dict(kind="numeric",
                 text=("A PCA of four standardized variables gives these proportions of variance explained: "
                       "<strong>0.55, 0.25, 0.12, 0.08</strong>. How many components are needed to explain at least 90% of "
                       "the variance?"),
                 answer=3, margin=0),
            dict(kind="numeric",
                 text=("A gymnast's standardized scores on two events are <strong>2</strong> and <strong>&minus;1</strong>. "
                       "A principal component has loadings <strong>0.6</strong> and <strong>0.8</strong> on those two events. "
                       "What is the gymnast's score on that component?"),
                 answer=0.4, margin=0.005),
            dict(kind="numeric",
                 text=("Two standardized variables have a correlation of <strong>0.5</strong>. What is the variance of their "
                       "first principal component?"),
                 answer=1.5, margin=0.005),
            dict(kind="mc",
                 text=("Body mass is recorded in grams (standard deviation about 800) and bill depth in millimeters (standard "
                       "deviation about 2). What happens if PCA is run on these variables <em>without</em> standardizing them?"),
                 choices=["The first component is essentially body mass, because it has by far the largest variance",
                          "The first component is essentially bill depth, because it has the smallest variance",
                          "Nothing changes; PCA gives the same components in any units",
                          "PCA cannot be computed on variables with different units"]),
            dict(kind="mc",
                 text=("In a PCA of six gymnastics event scores, the first component has six loadings that are all positive "
                       "and about equal. What does a high score on this component mean?"),
                 choices=["The gymnast scored well across all six events (high overall ability)",
                          "The gymnast is much better at one event than at the other five",
                          "The gymnast's six scores are very different from each other",
                          "The gymnast competed in the final"]),
            dict(kind="mc",
                 text=("You want to use the first few principal components as inputs to a regression and estimate its test "
                       "error by cross-validation. Where should the PCA be done?"),
                 choices=["Inside the pipeline, after the scaler and before the model, so it is refitted on the training folds each time",
                          "Once on the whole data set before cross-validating, so every fold uses the same components",
                          "On the target variable instead of the explanatory variables",
                          "On the test fold only"]),
        ]),
}


# ---------------------------------------------------------------------------------------------------------------
# Markdown: the quiz in Canvas build order, with the key
# ---------------------------------------------------------------------------------------------------------------
KIND_NAME = {"blanks": "Fill in the Blank", "mc": "Multiple Choice", "numeric": "Numeric"}


def strip_tags(text: str) -> str:
    for a, b in [("<strong>", "**"), ("</strong>", "**"), ("<em>", "*"), ("</em>", "*"), ("<code>", "`"), ("</code>", "`"),
                 ("&minus;", "−"), ("<p>", ""), ("</p>", "")]:
        text = text.replace(a, b)
    return text


def quiz_markdown(week: int) -> str:
    quiz = QUIZZES[week]
    qs = quiz["questions"]
    out = [f"# {quiz['title']} — questions and answer key", "",
           f"{len(qs)} pts · {len(qs)} questions · 1 point each. Same level and layout as Quiz 11-1.",
           "", strip_tags(quiz["description"]), "",
           "Type these into the Canvas quiz builder in this order, or post them with "
           f"`python3 tools/build_week14_15_canvas.py --post {week}` (creates an unpublished Classic Quiz).", ""]
    for i, q in enumerate(qs, 1):
        out += ["---", "", f"## {i}", f"**{KIND_NAME[q['kind']]}** · 1 point", ""]
        if q["kind"] == "blanks":
            sentence = strip_tags(q["text"])
            shown = sentence
            for b, options in q["blanks"].items():
                shown = shown.replace(f"[{b}]", f"**[ {options[0]} ]**")
            out += [shown, "", "| blank | correct answer | other choices in the dropdown |", "|---|---|---|"]
            out += [f"| {n} | {o[0]} | {' · '.join(o[1:])} |" for n, o in enumerate(q["blanks"].values(), 1)]
        elif q["kind"] == "mc":
            out += [strip_tags(q["text"]), ""]
            out += [f"- {'**' + c + '**  ← correct' if k == 0 else c}" for k, c in enumerate(q["choices"])]
        else:
            margin = f" (accept ± {q['margin']})" if q["margin"] else " (exact)"
            out += [strip_tags(q["text"]), "", f"**Answer: {q['answer']:g}**{margin}"]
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


def rubric_markdown(week: int) -> str | None:
    lab = QUIZZES[week]["lab"]
    key = PA / f"week_{week}" / "instructor" / f"{lab}-answer_key.ipynb"
    if not key.exists():
        return None
    for cell in json.loads(key.read_text())["cells"]:
        src = "".join(cell["source"]) if isinstance(cell["source"], list) else cell["source"]
        if src.startswith("---\n## Rubric"):
            title = lab.replace("GSB5544_", "").replace("_", " ")
            return f"# {title} — rubric\n\n" + src.split("\n", 1)[1].replace("## Rubric", "## Rubric", 1).lstrip() + "\n"
    return None


# ---------------------------------------------------------------------------------------------------------------
# Canvas payloads (Classic Quizzes API)
# ---------------------------------------------------------------------------------------------------------------
def canvas_question(q: dict, i: int) -> dict:
    payload = {"question_name": f"Question {i}", "points_possible": 1, "position": i}
    if q["kind"] == "mc":
        payload.update(question_type="multiple_choice_question", question_text=f"<p>{q['text']}</p>",
                       answers=[{"answer_text": c, "answer_weight": 100 if k == 0 else 0} for k, c in enumerate(q["choices"])])
    elif q["kind"] == "numeric":
        payload.update(question_type="numerical_question", question_text=f"<p>{q['text']}</p>",
                       answers=[{"numerical_answer_type": "exact_answer", "answer_exact": q["answer"],
                                 "answer_error_margin": q["margin"], "answer_weight": 100}])
    else:
        payload.update(question_type="multiple_dropdowns_question", question_text=f"<p>{q['text']}</p>",
                       answers=[{"blank_id": b, "answer_text": option, "answer_weight": 100 if k == 0 else 0}
                                for b, options in q["blanks"].items() for k, option in enumerate(options)])
    return payload


def post(week: int, dry_run: bool) -> None:
    try:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")
    except ImportError:
        pass
    quiz = QUIZZES[week]
    quiz_payload = {"title": quiz["title"], "description": quiz["description"], "quiz_type": "assignment",
                    "published": False, "shuffle_answers": True, "show_correct_answers": False}
    questions = [canvas_question(q, i) for i, q in enumerate(quiz["questions"], 1)]
    if dry_run:
        print(json.dumps({"quiz": quiz_payload, "questions": questions}, indent=2))
        print("\n[DRY RUN] Nothing was sent to Canvas.")
        return
    api_url = os.getenv("CANVAS_API_URL", "https://canvas.calpoly.edu").rstrip("/")
    api_key, course_id = os.getenv("CANVAS_API_KEY"), os.getenv("CANVAS_COURSE_ID")
    if not api_key or not course_id:
        sys.exit(f"Set CANVAS_API_KEY and CANVAS_COURSE_ID in {ROOT / '.env'} (or the environment) before posting.")
    try:
        from canvasapi import Canvas
    except ImportError:
        sys.exit("canvasapi not installed. Run: pip install canvasapi python-dotenv")
    created = Canvas(api_url, api_key).get_course(int(course_id)).create_quiz(quiz_payload)
    for question in questions:
        created.create_question(question=question)
    print(f"Created '{quiz['title']}' as an unpublished quiz: {api_url}/courses/{course_id}/quizzes/{created.id}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--post", type=int, choices=sorted(QUIZZES), help="create this week's quiz in Canvas (unpublished)")
    ap.add_argument("--dry-run", action="store_true", help="with --post: print the payloads, send nothing")
    args = ap.parse_args()
    if args.post:
        post(args.post, args.dry_run)
        return
    for week in QUIZZES:
        folder = PA / f"week_{week}" / "instructor"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"GSB5544_Quiz_{week}_1.md"
        path.write_text(quiz_markdown(week))
        print("wrote", path.relative_to(ROOT))
        rubric = rubric_markdown(week)
        if rubric is None:
            print(f"  (no lab answer key found for week {week}; run its notebook builder, then re-run this script)")
        else:
            rpath = folder / f"GSB5544_Lab_{week}_rubric.md"
            rpath.write_text(rubric)
            print("wrote", rpath.relative_to(ROOT))


if __name__ == "__main__":
    main()
