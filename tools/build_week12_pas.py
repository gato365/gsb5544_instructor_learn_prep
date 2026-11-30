#!/usr/bin/env python3
r"""Build the Week 12 practice-activity INSTRUCTOR SOLUTION notebooks (PA 12.1 and PA 12.2).

Usage:  python3 tools/build_week12_pas.py            # build + execute both -solution files
        python3 tools/build_week12_pas.py --no-exec  # build without executing

The student notebooks are the source of truth for the questions and are left untouched:
  GSB5544_PA_12_1_Linear_Classifiers_Decision_Boundaries.ipynb  (logistic regression, LDA and a support vector
      classifier on age and cholesterol; the cholesterol at which the prediction changes for a 55-year-old; the
      three decision boundaries on one scatterplot)
  GSB5544_PA_12_2_Multiclass_Classification.ipynb  (chest-pain type, four classes: 10-NN, one-vs-rest logistic
      regressions, one-vs-one logistic regressions scored by ROC-AUC)
For each, this script writes a `-solution.ipynb` sibling in which every EMPTY code cell (one per question, in
document order) is replaced by an answer group: approach, complete runnable code, what the code does, expected
output, common mistakes. PA 12.1 has no title cell, so a title, an introduction and a set-up cell are added on top.
Data (read live from Dropbox): ha_1.csv (204 patients) and heart_attack.csv (273 patients). Needs scikit-learn,
pandas and plotnine in the Anaconda kernel.
"""

from __future__ import annotations

import copy
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WEEK = ROOT / "assignments" / "practice_activities" / "week_12"
JUPYTER = "/opt/anaconda3/bin/jupyter"


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n")}


def code(text: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": text.strip("\n")}


# ============================================================================ #
#  PA 12.1 — Linear classifiers and their decision boundaries
# ============================================================================ #

PA1_TOP = [
    md(r"""
# PA 12.1 — Linear Classifiers and Their Decision Boundaries — INSTRUCTOR SOLUTION

**How to use this notebook.** Each question is answered in five beats: **Approach** → **code** (complete and
executed) → **What the code does** → **Expected output** → **Common mistakes**. The question cells are the student
notebook, unchanged.

**Link to the topic.** Topic 12.3 shows that logistic regression, LDA and the linear support vector classifier all
predict with one score, $s = b + w_{\text{age}}\cdot\text{age} + w_{\text{chol}}\cdot\text{chol}$, and that the
decision boundary is where $s = 0$. Every "how high would the cholesterol need to be" question below is that
equation solved for `chol` with `age = 55`.

**Three things to say out loud.**

1. **Which class is "positive".** The labels are the strings `"Disease"` and `"No Disease"`. scikit-learn sorts
   them, so left alone it treats `"No Disease"` as the positive class and every coefficient describes the chance of
   *no* disease. The set-up cell codes `y = 1` for Disease to avoid that.
2. **The direction is not what the questions expect.** In these 204 patients the Disease group is *younger* (mean
   age 52.0 against 56.1) and has *lower* cholesterol (244 against 254 mg/dl). All three models therefore have
   negative weights on both variables: for a 55-year-old they predict disease when cholesterol is **below** a
   cut-off, not above it. The answers give the cut-off and say which side is which. (Why the data look like this is
   outside the activity; cleaned versions of this heart-disease file are known to circulate with the outcome
   coding reversed relative to the UCI original, and the sample is small.)
3. **Two variables do not separate these groups.** Each model classifies about 58–59 % of the patients correctly;
   predicting "Disease" for everyone scores 56 %. The boundaries are worth comparing; none of them is a good
   diagnostic rule.

The questions ask about the fitted lines, not about test performance, so the models are fitted to all 204 rows.
The one place a choice is made from the data — tuning $C$ — uses cross-validation.
"""),
]

PA1_SETUP = [
    md(r"""
### Set-up (used by every question)
"""),
    code(r"""
import numpy as np
import pandas as pd
from plotnine import *
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GridSearchCV, StratifiedKFold

ha = pd.read_csv("https://www.dropbox.com/scl/fi/0vrpdnq5asmeulc4gd50y/ha_1.csv?rlkey=ciisalceotl77ffqhqe3kujzv&dl=1")

X = ha[["age", "chol"]]
y = (ha["diagnosis"] == "Disease").astype(int)        # 1 = Disease (the positive class), 0 = No Disease

def chol_at(w_age, w_chol, b, age=55, score=0.0):
    # solve  b + w_age*age + w_chol*chol = score  for chol   (score = 0 is the decision boundary)
    return (score - b - w_age * age) / w_chol

print(ha["diagnosis"].value_counts().to_dict(), "  share with disease:", round(y.mean(), 3))
ha.groupby("diagnosis")[["age", "chol"]].mean().round(1)
"""),
]

PA1_Q1 = [
    md(r"""
### Solution 1 — logistic regression

**Approach.** Logistic regression models the log-odds of disease as a linear score,
$\ln\frac{p}{1-p} = b + w_{\text{age}}\,\text{age} + w_{\text{chol}}\,\text{chol}$. The model predicts disease when
$p > 0.5$, which is when the score is above 0; a 90 % chance is a score of $\ln(0.9/0.1) = \ln 9 \approx 2.197$.
Fit, read off the three numbers, and solve for `chol` at `age = 55`.
"""),
    code(r"""
logit = LogisticRegression(max_iter=1000).fit(X, y)
b_log = logit.intercept_[0]
w_log = logit.coef_[0]                         # [weight on age, weight on chol]
print(f"score = {b_log:.3f} + ({w_log[0]:.4f})*age + ({w_log[1]:.5f})*chol")

chol_50 = chol_at(w_log[0], w_log[1], b_log, age=55, score=0)
chol_90 = chol_at(w_log[0], w_log[1], b_log, age=55, score=np.log(0.9 / 0.1))
print(f"\n55-year-old, P(disease) = 0.5 at chol = {chol_50:.1f} mg/dl")
print(f"55-year-old, P(disease) = 0.9 at chol = {chol_90:.1f} mg/dl")

check = pd.DataFrame({"age": 55, "chol": [0, 126, 250, 360, 375, 564]})   # 126 and 564 are the smallest and largest in the data
check["P(disease)"] = logit.predict_proba(check[["age", "chol"]])[:, 1]
check["prediction"] = np.where(logit.predict(check[["age", "chol"]]) == 1, "Disease", "No Disease")
check.round(3)
"""),
    md(r"""
**What the code does.** `intercept_` and `coef_` hold $b$ and the two weights. `chol_at` rearranges
$b + w_{\text{age}}(55) + w_{\text{chol}}\,\text{chol} = \text{score}$ into
$\text{chol} = (\text{score} - b - 55\,w_{\text{age}})/w_{\text{chol}}$. The small table checks the algebra with
`predict_proba` on 55-year-olds across the range of cholesterol in the data.

**Expected output.** Score $\approx 3.240 - 0.0469\,\text{age} - 0.0018\,\text{chol}$. The boundary for a
55-year-old is at **about 368 mg/dl** — but because the weight on `chol` is negative, the model predicts disease
when cholesterol is **below** 368 and no disease above it. So the literal answer to "how high would it need to be
to predict disease" is: it would not; at 55 the doctors' model predicts disease unless cholesterol is above
roughly 368. A **90 % chance is never reached**: the algebra gives about −852 mg/dl, an impossible value. Even at
a cholesterol of 0 a 55-year-old's estimated probability is about 0.66, and at the lowest value in the data (126)
it is about 0.61.

**Common mistakes.** Fitting on the string labels and reading `predict_proba(...)[:, 1]` as P(disease) — it is
P(No Disease), the second label in sorted order (check `logit.classes_`). Solving for the 90 % question with
`0.9` instead of the log-odds $\ln 9$. Reporting −852 as an answer instead of recognizing that it means "never".
Assuming a higher cholesterol must raise the risk without looking at the sign of the weight.
`LogisticRegression` applies a small penalty by default; with `penalty=None` the cut-off moves by less than 0.1.
"""),
]

PA1_Q2 = [
    md(r"""
### Solution 2 — linear discriminant analysis

**Approach.** LDA produces the same kind of score from a formula: $w = S_W^{-1}(\mu_1 - \mu_0)$, built from the
two group means and the pooled within-group covariance, with the cut-off placed between the projected means and
shifted by the group sizes. scikit-learn stores it in the same attributes, so the calculation is identical.
"""),
    code(r"""
lda = LinearDiscriminantAnalysis().fit(X, y)
b_lda = lda.intercept_[0]
w_lda = lda.coef_[0]
print(f"score = {b_lda:.3f} + ({w_lda[0]:.4f})*age + ({w_lda[1]:.5f})*chol")
print(f"\n55-year-old, boundary at chol = {chol_at(w_lda[0], w_lda[1], b_lda, age=55):.1f} mg/dl")

check = pd.DataFrame({"age": 55, "chol": [360, 375]})
check["prediction"] = np.where(lda.predict(check) == 1, "Disease", "No Disease")
check
"""),
    md(r"""
**What the code does.** Fits LDA on the two variables, reads the intercept and weights, and solves score = 0 for
`chol` at `age = 55`. The two-row check confirms which side of the cut-off is which.

**Expected output.** Score $\approx 3.220 - 0.0466\,\text{age} - 0.0018\,\text{chol}$; boundary at **about 368 mg/dl**
for a 55-year-old, with disease predicted **below** it. This is almost exactly the logistic regression line. The
two methods estimate the same linear score in different ways (LDA from means and a covariance matrix, logistic
regression by maximizing the likelihood), and they agree closely when the groups are roughly normal with similar
spread.

**Common mistakes.** Scaling is not needed for LDA; if a scaler is used anyway, the weights are in standardized
units and must be converted back before solving for cholesterol in mg/dl (Solution 3 shows how). Confusing the
projection direction (along $w$) with the boundary (perpendicular to $w$).
"""),
]

PA1_Q3 = [
    md(r"""
### Solution 3 — support vector classifier

**Approach.** A linear SVC also uses a linear score but chooses it to maximize the margin, with the regularization
parameter $C$ setting the price of margin violations. Two requirements: **scale the features** (the margin is a
distance, and cholesterol's numbers are several times larger than age's) and **tune $C$** by cross-validation. The
scaler goes inside a pipeline so that each cross-validation fold is scaled from its own training rows. Because the
fitted weights are in standardized units, convert them back before solving for cholesterol:
$w_j = w_j^{\text{scaled}}/s_j$ and $b = b^{\text{scaled}} - \sum_j w_j^{\text{scaled}} m_j/s_j$.
"""),
    code(r"""
pipe = make_pipeline(StandardScaler(), SVC(kernel="linear"))
grid = GridSearchCV(pipe, {"svc__C": [0.001, 0.01, 0.1, 1, 10, 100]}, scoring="accuracy",
                    cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=5544))
grid.fit(X, y)

results = pd.DataFrame(grid.cv_results_)[["param_svc__C", "mean_test_score"]]
results.columns = ["C", "cross-validated accuracy"]
print(results.round(3).to_string(index=False))
print("\nbest C:", grid.best_params_["svc__C"], "  majority-class baseline:", round(max(y.mean(), 1 - y.mean()), 3))
"""),
    code(r"""
def original_units(model):
    # weights and intercept of a scaler + linear SVC pipeline, converted to years and mg/dl
    scaler, svc = model.named_steps["standardscaler"], model.named_steps["svc"]
    w = svc.coef_[0] / scaler.scale_
    b = svc.intercept_[0] - (svc.coef_[0] * scaler.mean_ / scaler.scale_).sum()
    return w, b

svc_best = grid.best_estimator_
w_svc, b_svc = original_units(svc_best)
print(f"score = {b_svc:.3f} + ({w_svc[0]:.4f})*age + ({w_svc[1]:.5f})*chol      (C = {grid.best_params_['svc__C']})")
print(f"55-year-old, boundary at chol = {chol_at(w_svc[0], w_svc[1], b_svc, age=55):.1f} mg/dl")
print("support vectors:", svc_best.named_steps["svc"].n_support_.sum(), "of", len(X), "patients\n")

for C in [0.01, 0.1, 1, 100]:                     # how much the answer depends on C
    m = make_pipeline(StandardScaler(), SVC(kernel="linear", C=C)).fit(X, y)
    w, b = original_units(m)
    print(f"C = {C:<6} boundary at age 55: chol = {chol_at(w[0], w[1], b):7.1f}   share predicted Disease: {m.predict(X).mean():.2f}")
"""),
    md(r"""
**What the code does.** `GridSearchCV` fits the pipeline for six values of $C$ with 5-fold cross-validation and
keeps the best; `svc__C` addresses the `C` of the pipeline step named `svc`. `original_units` undoes the
standardization so the score can be written in years and mg/dl, then `chol_at` solves score = 0 as before. The
loop repeats the calculation for several values of $C$.

**Expected output.** Cross-validated accuracy is nearly flat, 0.564 to 0.569, against a baseline of 0.564; $C = 1$
is selected (10 and 100 tie with it, and the first is kept). With $C = 1$ the boundary for a 55-year-old is at
**about 313 mg/dl**, again with disease predicted **below** it. The cut-off is sensitive to $C$: about 368 at
$C = 0.1$, and at $C = 0.01$ the margin is so wide that the model predicts Disease for everyone (the boundary is
far outside the data). Almost every patient is a support vector, which is what heavily overlapping groups look like
to an SVM.

**Common mistakes.** Not scaling, or scaling outside the pipeline (the cross-validation folds then share
information). Solving for cholesterol with the standardized weights, which gives a number in standard deviations.
Using the default `kernel="rbf"`, which has no `coef_` and no straight-line boundary. Reading the best $C$ as a
finding: the grid is flat, and a different fold assignment can pick a different $C$ and move the cut-off by tens of
mg/dl.
"""),
]

PA1_Q4 = [
    md(r"""
### Solution 4 — the three decision boundaries

**Approach.** Each boundary is the line score = 0, which in the form `chol = intercept + slope × age` has
slope $-w_{\text{age}}/w_{\text{chol}}$ and intercept $-b/w_{\text{chol}}$. Put the three lines in a small
DataFrame and draw them with `geom_abline` over the scatterplot.
"""),
    code(r"""
lines = pd.DataFrame({
    "model": ["Logistic regression", "LDA", f"SVC (C = {grid.best_params_['svc__C']})"],
    "slope": [-w_log[0] / w_log[1], -w_lda[0] / w_lda[1], -w_svc[0] / w_svc[1]],
    "intercept": [-b_log / w_log[1], -b_lda / w_lda[1], -b_svc / w_svc[1]],
})
lines["chol at age 55"] = lines["intercept"] + lines["slope"] * 55
print(lines.round(1).to_string(index=False))

(ggplot(ha, aes(x="age", y="chol"))
 + geom_point(aes(color="diagnosis"), alpha=0.7, size=2)
 + geom_abline(aes(slope="slope", intercept="intercept", linetype="model"), data=lines, size=1)
 + geom_vline(xintercept=55, color="gray", linetype="dotted")
 + scale_color_manual(values={"Disease": "#d95f02", "No Disease": "#1f77b4"})
 + coord_cartesian(xlim=(28, 78), ylim=(100, 580))
 + labs(title="Three linear separators for heart disease from age and cholesterol",
        subtitle="Each model predicts Disease below / left of its line; dotted line: age 55",
        x="age (years)", y="cholesterol (mg/dl)", color="actual diagnosis", linetype="decision boundary")
 + theme_bw() + theme(figure_size=(8, 6)))
"""),
    code(r"""
for name, model in [("Logistic regression", logit), ("LDA", lda), ("SVC", svc_best)]:
    print(f"{name:20s} share of the 204 patients classified correctly: {model.score(X, y):.3f}")
print(f"{'predict Disease for all':20s} {y.mean():.3f}")
"""),
    md(r"""
**What the code does.** Converts each model's $(w_{\text{age}}, w_{\text{chol}}, b)$ into a slope and an intercept,
prints where each line crosses age 55 (the answers to questions 1–3), and overlays the lines on the patients. The
last cell counts how many patients each line puts on the correct side.

**Expected output.** Three steep, downward-sloping lines: cholesterol at the boundary falls by roughly 18 to 26
mg/dl for each additional year of age. The logistic regression and LDA lines are indistinguishable (both cross age
55 at about 368); the SVC line is slightly less steep and crosses at about 313. Disease is predicted on the
lower-left side (younger, lower cholesterol). The points of the two colors are mixed on both sides of every line:
the models classify 58–59 % correctly against 56 % for "everyone has the disease".

**Common mistakes.** Drawing the SVC line from standardized weights on the original axes. Passing the slope as
$w_{\text{age}}/w_{\text{chol}}$ without the minus sign. Mapping `color` to both the points and the lines, which
merges the legends (use `linetype` for the lines). Concluding from the picture that high cholesterol protects
against heart disease: the plot describes these 204 labelled patients and two variables, not a causal effect.
"""),
]

# ============================================================================ #
#  PA 12.2 — Multiclass classification
# ============================================================================ #

PA2_TITLE = "# Multiclass Classification — INSTRUCTOR SOLUTION"

PA2_INTRO = [
    md(r"""
**How to use this notebook.** Each question is answered in five beats: **Approach** → **code** (complete and
executed) → **What the code does** → **Expected output** → **Common mistakes**. Everything else is the student
notebook, unchanged.

**Conventions.** One stratified 75 / 25 split (`random_state=5544`) is made in Q1 and reused through Q3, so every
"test" score refers to the same 69 patients. Scalers live inside pipelines and are fitted on training rows only.
Q4 and Q5 use 5-fold cross-validation instead, because the two-class subsets are small.

**What to expect, and say so early.** Blood pressure, cholesterol and age carry very little information about the
type of chest pain. Accuracy is near what guessing the most common type would give (47 %), several classes are
never predicted, and the scores for those classes are 0 or undefined. That is the lesson of the activity: with
more than two classes, one accuracy number hides which classes a model can and cannot find, and rare classes
disappear first.
"""),
]

PA2_Q1 = [
    md(r"""
### Solution 1 — 10-nearest neighbors

**Approach.** KNN needs nothing special for four classes: the 10 nearest training patients vote, and the predicted
probability of each class is its share of the votes. Scale the three predictors (they are distances in mm Hg,
mg/dl and years), split, fit on the training rows, then score on the test rows with `classification_report`,
which gives per-class and macro-averaged precision, recall and F1.
"""),
    code(r"""
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_recall_fscore_support, roc_auc_score

predictors = ["trtbps", "chol", "age"]
X = ha[predictors]
y = ha["cp"]                                   # "0", "1", "2", "3" (strings)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=5544, stratify=y)

knn = Pipeline([("scale", StandardScaler()), ("knn", KNeighborsClassifier(n_neighbors=10))])
knn.fit(X_train, y_train)

probs = pd.DataFrame(knn.predict_proba(X_train), columns=[f"P(cp = {c})" for c in knn.classes_], index=X_train.index)
probs["predicted"] = knn.predict(X_train)
probs["actual"] = y_train
probs.head(8)
"""),
    code(r"""
train_plot = X_train.assign(actual=y_train, predicted=knn.predict(X_train))
print("predicted classes, training rows:", train_plot["predicted"].value_counts().sort_index().to_dict())

(ggplot(train_plot, aes(x="trtbps", y="chol", size="age", color="predicted"))
 + geom_point(alpha=0.5)
 + labs(title="10-NN: predicted chest-pain type, training data", x="resting blood pressure (mm Hg)",
        y="cholesterol (mg/dl)", color="predicted cp"))
"""),
    code(r"""
pred_test = knn.predict(X_test)
print("test accuracy:", round(accuracy_score(y_test, pred_test), 3),
      "   always predicting cp = 0 would score:", round((y_test == "0").mean(), 3))
macro = precision_recall_fscore_support(y_test, pred_test, average="macro", zero_division=0)
print(f"macro precision {macro[0]:.3f}   macro recall {macro[1]:.3f}   macro F1 {macro[2]:.3f}\n")
print(classification_report(y_test, pred_test, zero_division=0, digits=3))
print(pd.crosstab(y_test, pred_test, rownames=["actual cp"], colnames=["predicted cp"]))
"""),
    md(r"""
**What the code does.** Splits once, fits a scaled 10-NN on the training rows, shows the four class probabilities
(each a multiple of 0.1) next to the predicted and actual class, plots the training predictions on the same axes
as the notebook's first figure, and scores the 69 test patients. `zero_division=0` tells scikit-learn what to
report when a precision is 0/0.

**Expected output.** Test accuracy **0.362** (25 of 69), below the 0.464 that "always predict type 0" would get.
Macro precision **0.224**, macro recall **0.227**, macro F1 **0.212**. Per class (precision / recall / F1):
type 0: 0.435 / 0.625 / 0.513; type 1: 0.250 / 0.091 / 0.133; type 2: 0.211 / 0.190 / 0.200;
type 3: **0 / 0 / 0**.

**The weird values.** Type 3 is never predicted on the test set, so its recall is 0/5 = 0 and its precision is
0/0, which is undefined; scikit-learn prints 0 (and warns unless `zero_division` is set), and F1 is then 0. The
reason is the vote: only 20 of the 273 patients are type 3, so it is almost impossible for type 3 to hold the
most votes among 10 neighbors when the predictors do not separate the classes. Type 1 nearly disappears for the
same reason. The macro averages weight every class equally, so these zeros pull them well below the accuracy.

**Common mistakes.** Scoring on the training rows and calling it a test score. Forgetting to scale. Comparing
`y_test` with the integer `0`: `cp` was converted to strings for plotting, so the labels are `"0"` to `"3"`.
Reading the 0 for type 3's precision as "every type-3 prediction was wrong" — there were no such predictions.
"""),
]

PA2_Q2 = [
    md(r"""
### Solution 2 — one-vs-rest for class 3

**Approach.** One-vs-rest turns the four-class problem into a yes/no question: "is this patient type 3, or
anything else?" The target is the 0/1 column `cp_is_3`, and a logistic regression gives P(type 3). Use the same
training and test rows as Q1.
"""),
    code(r"""
def fit_ovr(k):
    # logistic regression for "cp is k" vs "cp is anything else", on the Q1 training rows
    target = ha[f"cp_is_{k}"]
    model = Pipeline([("scale", StandardScaler()), ("logit", LogisticRegression())])
    model.fit(X_train, target.loc[X_train.index])
    return model, target.loc[X_train.index], target.loc[X_test.index]

ovr3, y3_train, y3_test = fit_ovr(3)

probs3 = pd.DataFrame(ovr3.predict_proba(X_train), columns=["P(not 3)", "P(cp = 3)"], index=X_train.index)
print("largest P(cp = 3), training rows:", round(probs3["P(cp = 3)"].max(), 3),
      "  test rows:", round(ovr3.predict_proba(X_test)[:, 1].max(), 3))
print("patients predicted to be type 3 — training:", ovr3.predict(X_train).sum(), "  test:", ovr3.predict(X_test).sum())
probs3.sort_values("P(cp = 3)", ascending=False).head(5).round(3)
"""),
    code(r"""
train_plot3 = X_train.assign(predicted=np.where(ovr3.predict(X_train) == 1, "type 3", "not type 3"))
(ggplot(train_plot3, aes(x="trtbps", y="chol", size="age", color="predicted"))
 + geom_point(alpha=0.5)
 + labs(title="One-vs-rest logistic regression for type 3: predicted class, training data",
        x="resting blood pressure (mm Hg)", y="cholesterol (mg/dl)", color="predicted"))
"""),
    code(r"""
def ovr_scores(model, y_true):
    p, r, f, _ = precision_recall_fscore_support(y_true, model.predict(X_test), average="binary", zero_division=0)
    return {"test positives": int(y_true.sum()), "predicted positives": int(model.predict(X_test).sum()),
            "precision": p, "recall": r, "F1": f, "ROC-AUC": roc_auc_score(y_true, model.predict_proba(X_test)[:, 1])}

pd.DataFrame({"cp = 3 vs rest": ovr_scores(ovr3, y3_test)}).T.round(3)
"""),
    md(r"""
**What the code does.** `fit_ovr` fits a scaled logistic regression to one of the binary columns the notebook
created, using the Q1 split. The probabilities, the plot and the scores all come from that model.

**Expected output.** The model predicts **no one** as type 3: the largest estimated probability is about 0.32 on the training rows (0.19 on the
test rows), below the 0.5 threshold, so the plot is one color. With no positive predictions, recall is **0** (0 of the 5 test
patients of type 3), precision is **0/0, undefined** (reported as 0) and F1 is **0**. The ROC-AUC, about 0.63,
shows the probabilities carry a little ranking information; it is the 0.5 threshold that hides it.

**Common mistakes.** Reporting accuracy for this model (about 93 %, earned entirely by saying "not type 3").
Fitting on the string `cp` column instead of `cp_is_3`. Taking column 0 of `predict_proba` as P(type 3).
"""),
]

PA2_Q3 = [
    md(r"""
### Solution 3 — one-vs-rest for the other classes

**Approach.** Repeat Q2 with `cp_is_2`, `cp_is_1` and `cp_is_0`, and collect the four rows in one table.
"""),
    code(r"""
ovr_table = {}
for k in [3, 2, 1, 0]:
    model, _, yk_test = fit_ovr(k)
    ovr_table[f"cp = {k} vs rest"] = ovr_scores(model, yk_test)
pd.DataFrame(ovr_table).T.round(3)
"""),
    md(r"""
**What the code does.** Four separate yes/no models, each scored on the same 69 test patients for its own
positive class.

**Expected output.** Types 3, 2 and 1 behave alike: no positive predictions, so precision is undefined and recall
and F1 are 0. Only **type 0** is ever predicted: 23 predicted positives, precision **0.522**, recall **0.375**,
F1 **0.436**. So the one-vs-rest approach was best at distinguishing **type 0** (asymptomatic) — the only class
it can find at all. That is partly because type 0 is the largest class (47 % of patients), so "type 0 or not" is
the only balanced question of the four. The ROC-AUC column is a caution against over-reading this: all four are
between about 0.51 and 0.63, so none of the four questions is answered well by these predictors.

**Common mistakes.** Declaring type 3 the best because its accuracy is highest (it is the rarest class).
Comparing F1 scores without noticing that three of them are 0 only because of the 0.5 threshold.
"""),
]

PA2_Q4 = [
    md(r"""
### Solution 4 — one-vs-one: type 0 against type 1

**Approach.** One-vs-one keeps only the patients of two types and fits an ordinary two-class model. ROC-AUC
scores the *ranking* of the predicted probabilities, so it needs no threshold and is not thrown off by the
imbalance (128 patients of type 0, 44 of type 1). The subset is small, so estimate it with 5-fold stratified
cross-validation rather than one small test set; the pipeline rescales inside each fold.
"""),
    code(r"""
def ovo_auc(a, b):
    # cross-validated ROC-AUC of a logistic regression that tells cp = a from cp = b
    pair = ha[ha["cp"].isin([a, b])]
    target = (pair["cp"] == b).astype(int)
    model = Pipeline([("scale", StandardScaler()), ("logit", LogisticRegression())])
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=5544)
    aucs = cross_val_score(model, pair[predictors], target, cv=folds, scoring="roc_auc")
    return {"patients": len(pair), "of the second type": int(target.sum()), "ROC-AUC (5-fold mean)": aucs.mean(),
            "lowest fold": aucs.min(), "highest fold": aucs.max()}

pd.DataFrame({"0 vs 1": ovo_auc("0", "1")}).T.round(3)
"""),
    md(r"""
**What the code does.** Filters to the two types, codes type 1 as the positive class, and averages the ROC-AUC
over five folds; each fold's scaler and model are fitted on the other four.

**Expected output.** 172 patients, 44 of type 1; cross-validated ROC-AUC **about 0.64**. A randomly chosen type-1
patient gets a higher predicted probability than a randomly chosen type-0 patient about 64 % of the time: better
than the 50 % of a coin, not by much. The spread between the lowest and highest fold is wide, which is what
folds of about 34 patients give.

**Common mistakes.** Filtering with integers (`isin([0, 1])`) — `cp` holds strings, so the result is empty.
Computing AUC from `predict` (labels) instead of probabilities; `scoring="roc_auc"` uses the probabilities.
Scaling the whole subset before cross-validating.
"""),
]

PA2_Q5 = [
    md(r"""
### Solution 5 — one-vs-one: type 0 against types 2 and 3

**Approach.** The same function with the other two pairs, then compare the three AUCs.
"""),
    code(r"""
ovo_table = pd.DataFrame({f"0 vs {b}": ovo_auc("0", b) for b in ["1", "2", "3"]}).T
ovo_table.round(3)
"""),
    md(r"""
**What the code does.** Three one-vs-one models, each on its own subset of patients, each scored by 5-fold
cross-validated ROC-AUC.

**Expected output.** 0 vs 1: **about 0.64** (172 patients); 0 vs 2: **about 0.59** (209 patients); 0 vs 3:
**about 0.64** (148 patients, only 20 of type 3). The one-vs-one approach was best at distinguishing **type 0 from
type 3**, essentially tied with type 0 from type 1; type 0 against type 2 is the hardest pair. The honest summary
is that all three are weak (0.5 is no information, 1.0 is perfect), and with fold-to-fold ranges this wide the
ordering of the top two could change with a different `random_state`.

**Common mistakes.** Ranking the pairs by accuracy, which rewards the most unbalanced pair (0 vs 3 scores 86 % by
predicting type 0 for everyone). Treating a difference in the third decimal place as a finding. Comparing these
AUCs with Q3's precision and recall as if they measured the same thing: AUC grades the ranking, precision and
recall grade the predictions at one threshold.
"""),
]

# ============================================================================ #
#  Build
# ============================================================================ #

METADATA = {
    "colab": {"provenance": []},
    "kernelspec": {"display_name": "Python 3 (ipykernel)", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "pygments_lexer": "ipython3"},
}

PAS = [
    {"src": "GSB5544_PA_12_1_Linear_Classifiers_Decision_Boundaries.ipynb",
     "top": PA1_TOP, "after_first": PA1_SETUP, "title": None, "intro": [],
     "groups": [PA1_Q1, PA1_Q2, PA1_Q3, PA1_Q4]},
    {"src": "GSB5544_PA_12_2_Multiclass_Classification.ipynb",
     "top": [], "after_first": [], "title": PA2_TITLE, "intro": PA2_INTRO,
     "groups": [PA2_Q1, PA2_Q2, PA2_Q3, PA2_Q4, PA2_Q5]},
]


def source(cell: dict) -> str:
    return "".join(cell["source"]) if isinstance(cell["source"], list) else cell["source"]


def build_solution(spec: dict) -> dict:
    nb = json.loads((WEEK / spec["src"]).read_text())
    out: list[dict] = copy.deepcopy(spec["top"])
    n = 0
    for i, cell in enumerate(nb["cells"]):
        if cell["cell_type"] == "code" and not source(cell).strip():       # an empty answer cell
            if n >= len(spec["groups"]):
                raise SystemExit(f"{spec['src']}: more empty code cells than answer groups (at #{n})")
            out.extend(copy.deepcopy(spec["groups"][n])); n += 1
            continue
        cell = copy.deepcopy(cell)
        if i == 0 and spec["title"]:
            cell["source"] = re.sub(r"^#+[^\n]*", lambda m: spec["title"], source(cell), count=1)
        out.append(cell)
        if i == 0:
            out.extend(copy.deepcopy(spec["intro"]))
            out.extend(copy.deepcopy(spec["after_first"]))
    if n != len(spec["groups"]):
        raise SystemExit(f"{spec['src']}: matched {n} empty code cells, expected {len(spec['groups'])}")
    for i, c in enumerate(out):
        c["id"] = f"cell-{i:03d}"
        c["source"] = source(c)
        if c["cell_type"] == "code":
            c["outputs"], c["execution_count"] = [], None
    nb["cells"] = out
    nb["metadata"] = copy.deepcopy(METADATA)
    nb["nbformat"], nb["nbformat_minor"] = 4, 5
    return nb


def save(path: Path, nb: dict) -> None:
    path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")


def execute(path: Path) -> None:
    subprocess.run([JUPYTER, "nbconvert", "--to", "notebook", "--execute", "--inplace",
                    "--ExecutePreprocessor.timeout=900", str(path)], check=True)
    nb = json.loads(path.read_text())
    errors = [(i, o.get("ename"), o.get("evalue")) for i, c in enumerate(nb["cells"]) if c["cell_type"] == "code"
              for o in c.get("outputs", []) if o.get("output_type") == "error"]
    if errors:
        raise SystemExit(f"unexpected errors: {errors}")
    print(f"executed {path.relative_to(ROOT)} (no errors)")


def main() -> None:
    for spec in PAS:
        src = WEEK / spec["src"]
        dest = src.with_name(src.stem + "-solution.ipynb")
        save(dest, build_solution(spec))
        print(f"wrote {dest.relative_to(ROOT)}")
        if "--no-exec" not in sys.argv:
            execute(dest)


if __name__ == "__main__":
    main()
