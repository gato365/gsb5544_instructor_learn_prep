#!/usr/bin/env python3
r"""Generate the Week 12 Topic notebook on linear classifiers (student + executed solution).

Usage:  python3 tools/build_week12_linear_classifiers.py            # write -empty and -solution, execute the solution
        python3 tools/build_week12_linear_classifiers.py --no-exec  # write both notebooks without executing

Topic 12.3 — Linear Classifiers: LDA and Support Vector Machines
  Connects the mathematics, the picture and the scikit-learn syntax. Order: the linear score w1*x1 + w2*x2 + b and
  the decision boundary it produces; LDA as "maximize the distance between projected group means relative to the
  within-group variation" (Fisher's criterion, the closed-form solution, the shared-covariance assumption); four
  simulated scenarios in a 2-by-2 figure (spread large/small by means close/far) showing that separation is distance
  RELATIVE to spread; LDA on one of the scenarios (projection direction vs decision boundary, by hand and with
  LinearDiscriminantAnalysis); the linear SVM (margin, soft-margin objective, C, support vectors) with
  SVC(kernel="linear") in a scaling pipeline; reading a boundary off the coefficients (the question PA 12.1 asks);
  eight conceptual questions with a short answer key; "lines to keep".
  Simulated data only (numpy seeds fixed), so nothing is downloaded. Needs scikit-learn, pandas, matplotlib.
  PCA is deliberately absent from the student notebook (one instructor note in the solution covers the question).
Markers (same as the earlier builders, plus instructor notes):
  «text»                     inside a code cell  -> "text" in the solution, "____" in the student version
  «text»                     inside markdown    -> bold answer in the solution, inline-code blank in the student version
  **Answer:** ...            as a markdown cell  -> kept in the solution, replaced by a "Your answer" prompt
  **Instructor note.** ...   as a markdown cell  -> kept in the solution, dropped from the student version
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
SITE = "https://gato365.github.io/gsb5544_instructor_learn_prep/"


def md(cells: list[dict], text: str) -> None:
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n")})


def code(cells: list[dict], text: str) -> None:
    cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": text.strip("\n")})


def answer(cells: list[dict], text: str) -> None:
    md(cells, "**Answer:** " + text.strip())


def note(cells: list[dict], text: str) -> None:
    md(cells, "**Instructor note.** " + text.strip())


t: list[dict] = []

md(t, r"""
# GSB 5544 — Topic 12.3: Linear Classifiers — LDA and Support Vector Machines — SOLUTION
*Two classifiers that draw a straight line between two groups. They share one formula for the line and differ only
in how they choose it. This notebook puts the equation, the picture and the scikit-learn code side by side.*

**Definition key:** bold completions in the prose match the `____` blanks in the student notebook.
""")

note(t, r"""
Run of show (about 50 minutes): Part 1 at the board with the score cell on screen (8 min); Part 2 is the
mathematics, taught from the one ratio $J$ (10 min); Part 3 is the four-panel figure, and the place to slow
down: ask for a ranking of the four panels *before* showing the table (10 min); Part 4 (10 min); Part 5 (10 min);
questions as an exit ticket. If time is short, cut the by-hand check in Part 4 and the second panel of the $C$ figure.

Students who have seen PCA may ask whether "projecting onto a direction" is PCA. It is deliberately not in their
notebook. The one-sentence answer: PCA picks a direction using the spread of all points and ignores the group
labels; LDA uses the labels, which is why it can pick a direction along which the cloud is *narrow*.

The lesson leads into PA 12.1 (logistic regression, LDA and a support vector classifier on age and cholesterol) —
Part 5's last cell is exactly the calculation that activity asks for.
""")

md(t, r"""
## The plan

| | | tools |
|---|---|---|
| **1. Linear classifiers** | one score, $w_1x_1 + w_2x_2 + b$; its sign is the prediction; score $= 0$ is the boundary | arithmetic |
| **2. LDA: the idea** | choose the weights that push the projected group means apart *relative to* the within-group variation | means, variances, one covariance |
| **3. Four scenarios** | means close / far × spread large / small; separation is distance **relative to** spread | simulated data, a 2 × 2 figure |
| **4. LDA in pictures and in Python** | projection direction vs decision boundary; fit, predict, interpret | `LinearDiscriminantAnalysis` |
| **5. Linear SVM** | same score, different objective: the widest margin; soft margin and $C$; support vectors | `SVC(kernel="linear")`, `StandardScaler`, `make_pipeline` |
| **6. Conceptual questions** | eight quick ones, with a key | |

**Data:** simulated, two explanatory variables (`x1`, `x2`) and two groups (0 and 1), with fixed seeds so every
run gives the same numbers. Models are scored on a **test set** (a stratified 25 % split, `random_state=5544`), and
anything that is estimated — group means, covariances, the scaler's means and standard deviations — is estimated
from the **training** rows only.
""")

code(t, r"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix

COLORS = {0: "#1f77b4", 1: "#d95f02"}      # group 0 blue circles, group 1 orange triangles, in every figure
MARKERS = {0: "o", 1: "^"}
""")

# --------------------------------------------------------------------------- 1
md(t, r"""
---
## 1. Linear classifiers

**Binary classification** predicts which of «two» groups an observation belongs to. Call the groups 0 and 1.

A **linear classifier** turns the explanatory variables into a single number, the **score**:

$$s(x) = w_1x_1 + w_2x_2 + b$$

| piece | name | what it does |
|---|---|---|
| $x_1, x_2$ | explanatory variables | the observation |
| $w_1, w_2$ | weights | how much each variable pushes the score up or down |
| $b$ | intercept | shifts every score by the same amount |

**The rule.** Predict group 1 when $s(x) > 0$ and group 0 when $s(x) < 0$.

**The decision boundary** is where the rule cannot decide: all points with $s(x) = $ «0». Solving
$w_1x_1 + w_2x_2 + b = 0$ for $x_2$ gives

$$x_2 = -\frac{w_1}{w_2}\,x_1 - \frac{b}{w_2},$$

which is the equation of a «straight line». That is the whole meaning of *linear* classifier: with two
variables the boundary is a line (with three, a plane).

Two facts about the picture:

- The vector $w = (w_1, w_2)$ points **perpendicular** to the boundary, toward the group-1 side.
- The size of the score says how far a point is from the boundary: distance $= |s(x)| / \lVert w \rVert$, where
  $\lVert w \rVert = \sqrt{w_1^2 + w_2^2}$. A score near 0 is a close call.

**LDA** and the **linear SVM** are two linear classifiers. (Logistic regression is a third.) All of them predict
with the formula above. They differ in **how they choose $w$ and $b$** from the training data.
""")

code(t, r"""
# A linear classifier with weights chosen by hand, applied to four points
w = np.array([2.0, -1.0])
b = -1.0

points = pd.DataFrame({"x1": [3, 0, 1, -2], "x2": [1, 2, 1, -1]})
points["score"] = w[0] * points["x1"] + w[1] * points["x2"] + «b»
points["prediction"] = (points["score"] > «0»).astype(int)
points["distance to boundary"] = points["score"].abs() / np.linalg.norm(w)
points
""")

md(t, r"""
The third point has score exactly 0: it sits on the boundary $x_2 = 2x_1 - 1$. The first point has the largest
score and is the farthest from the line.
""")

# --------------------------------------------------------------------------- 2
md(t, r"""
---
## 2. Linear discriminant analysis: the idea

**Step 1: turn two variables into one number.** Pick weights $w_1$ and $w_2$. Every observation gets one number,

$$z = w_1x_1 + w_2x_2$$

called its **projection**. (It is the score from Part 1 without the intercept.) Each choice of weights is a
different way of lining the points up along a single axis.

**Step 2: summarize each group's $z$ values** with statistics you already know.

| symbol | definition | what it tells us |
|---|---|---|
| $\bar z_0,\ \bar z_1$ | the mean of $z$ in group 0 and in group 1 | where each group is centered on the new axis |
| $\bar z_1 - \bar z_0$ | the difference between those two means | how far apart the groups are |
| $s_z^2$ | the variance of $z$ **within** a group (each group measured around its own mean, then averaged over the two groups) | how spread out a group is on the new axis |

**Step 3: choose the weights that make this ratio as large as possible.**

$$J(w_1, w_2) \;=\; \frac{(\bar z_1 - \bar z_0)^2}{s_z^2}
\;=\; \frac{(\text{distance between the projected group means})^2}{\text{within-group variance of the projections}}$$

- The **numerator** is large when the weights pull the two groups «apart».
- The **denominator** is large when the weights leave each group «spread out». Dividing by it penalizes those weights.

So $J$ is a **signal-to-noise ratio**: the gap between the groups compared with the variation inside them. It is
the square of a familiar quantity, "how many standard deviations apart are the two means?" Doubling both weights
doubles the gap and doubles the standard deviation, so $J$ does not change: only the *ratio* $w_1 : w_2$ (the
direction) matters, not the size of the weights.

**How the solution is obtained.** Calculus (set the derivative of $J$ to zero) gives a formula. It uses five
numbers computed from the training data:

| symbol | meaning |
|---|---|
| $d_1,\ d_2$ | difference between the two group means of $x_1$, and of $x_2$ |
| $s_1^2,\ s_2^2$ | within-group variance of $x_1$, and of $x_2$ |
| $s_{12}$ | within-group covariance of $x_1$ and $x_2$ (positive when they rise together inside a group) |

*If $x_1$ and $x_2$ are uncorrelated within the groups* ($s_{12} = 0$), the answer is simple:

$$w_1 = \frac{d_1}{s_1^2}, \qquad w_2 = \frac{d_2}{s_2^2}$$

Each weight is that variable's **difference in means divided by its within-group variance**. A variable gets a
large weight when the groups differ a lot on it and it is not noisy.

*In general*, the covariance adds a correction:

$$w_1 = \frac{s_2^2\,d_1 - s_{12}\,d_2}{s_1^2s_2^2 - s_{12}^2}, \qquad
w_2 = \frac{s_1^2\,d_2 - s_{12}\,d_1}{s_1^2s_2^2 - s_{12}^2}$$

Set $s_{12} = 0$ and these reduce to the simple version. The correction is why a variable can get a nonzero weight
even when the groups have the same mean on it ($d_2 = 0$ gives $w_2 \propto -s_{12}\,d_1$): it helps by cancelling
noise it shares with the other variable. Part 4 shows exactly this.

This is a **closed-form** solution: compute means, variances and one covariance, plug in, done. There is no
search, no starting value and no iteration — like the least-squares formulas for a regression line, and unlike
logistic regression or the SVM, which have no formula and are found by a numerical optimizer that improves a guess
step by step. scikit-learn evaluates the same formula with a numerically careful routine (it matters when there
are many, highly correlated variables); the answer is the same.

**From weights to classifier.** The cut-off goes halfway between the two projected means, moved toward the
smaller group if the groups are unequal in size ($n_0$, $n_1$ are the group sizes):

$$b = -\frac{\bar z_0 + \bar z_1}{2} + \ln\frac{n_1}{n_0}$$

With equal group sizes the last term is 0, and the rule "score $z + b > 0$" just asks whether $z$ is above the
midpoint of $\bar z_0$ and $\bar z_1$.

**The assumption.** Standard LDA assumes each group is roughly normal and that both groups have the «same»
variances and covariance — clouds of the same shape, size and tilt, differing only in where they are centered.
That *shared covariance* assumption is why one $s_1^2$, one $s_2^2$ and one $s_{12}$ are averaged over the groups,
and why the boundary is a straight line. If the groups have clearly different shapes, the best boundary is curved
and LDA is only an approximation.
""")

# --------------------------------------------------------------------------- 3
md(t, r"""
---
## 3. Four scenarios: distance between means and spread within groups

`simulate` draws two groups of 150 points. The group means sit `distance` apart on the $x_1$ axis. Both groups
have the same covariance (LDA's assumption holds by construction): standard deviation `spread` for each variable
and correlation 0.5 between them.

| | Means close (distance 1.5) | Means far apart (distance 6) |
|---|---|---|
| **Large within-group spread** (SD 2) | large spread, close means | large spread, far means |
| **Small within-group spread** (SD 0.5) | small spread, close means | small spread, far means |
""")

code(t, r"""
RHO = 0.5        # correlation between x1 and x2 inside each group, the same in every scenario

def simulate(distance, spread, n=150, seed=0):
    # two groups of n points; means `distance` apart on the x1 axis; one shared covariance matrix
    rng = np.random.default_rng(seed)
    cov = spread**2 * np.array([[1, RHO], [RHO, 1]])
    mu0 = np.array([-distance / 2, 0])
    mu1 = np.array([distance / 2, 0])
    X = np.vstack([rng.multivariate_normal(mu0, cov, n), rng.multivariate_normal(mu1, cov, n)])
    return pd.DataFrame({"x1": X[:, 0], "x2": X[:, 1], "group": np.repeat([0, 1], n)})

SPREADS = {"Large spread": 2.0, "Small spread": 0.5}            # rows of the figure
DISTANCES = {"means close": 1.5, "means far apart": 6.0}        # columns of the figure

scenarios = {}
seed = 5544
for spread_name, spread in SPREADS.items():
    for distance_name, distance in DISTANCES.items():
        scenarios[(spread_name, distance_name)] = simulate(distance, spread, seed=seed)
        seed += 1

scenarios[("Large spread", "means far apart")].groupby("group")[["x1", "x2"]].agg(["mean", "std"]).round(2)
""")

code(t, r"""
def scatter_groups(ax, data, size=14):
    # the two groups, with each group's mean marked by a large black-edged symbol
    for g in [0, 1]:
        d = data[data["group"] == g]
        ax.scatter(d["x1"], d["x2"], s=size, alpha=0.45, color=COLORS[g], marker=MARKERS[g], label=f"group {g}")
        ax.scatter(d["x1"].mean(), d["x2"].mean(), s=170, color=COLORS[g], marker=MARKERS[g],
                   edgecolor="black", linewidth=2, zorder=5)

fig, axes = plt.subplots(2, 2, figsize=(9.5, 9.5), sharex=True, sharey=True)
for i, (spread_name, spread) in enumerate(SPREADS.items()):
    for j, (distance_name, distance) in enumerate(DISTANCES.items()):
        ax = axes[i, j]
        scatter_groups(ax, scenarios[(spread_name, distance_name)])
        ax.set_title(f"{spread_name}, {distance_name}\ndistance {distance}, spread {spread}, ratio {distance / spread:g}")
        ax.set_xlim(-9, 9); ax.set_ylim(-9, 9); ax.set_aspect("equal"); ax.grid(alpha=0.25)
        if i == 1: ax.set_xlabel("x1")
        if j == 0: ax.set_ylabel("x2")
axes[0, 0].legend(loc="upper left", title="large symbol = group mean")
fig.suptitle("Four scenarios on identical axes: distance between group means × within-group spread", fontsize=13)
fig.tight_layout()
plt.show()
""")

md(t, r"""
**Read the figure by rows and by columns.** Moving right (same spread, means farther apart) the groups overlap
less. Moving down (same means, smaller spread) the groups also overlap less. So what matters is neither number
alone but the **ratio**

$$\frac{\text{distance between the group means}}{\text{within-group spread}}$$

— the number of standard deviations between the two centers. It is the same quantity LDA's $J(w)$ measures (gap
over within-group variation), and it has no units: measure $x_1$ and $x_2$ in different units and both the distance
and the spread change by the same factor.

The table below computes the ratio from the simulated data and, as a check on "how separable", the test accuracy
of an LDA fitted to each scenario's training rows.
""")

code(t, r"""
def split(data):
    # stratified 75 / 25 split, the same for every model in this notebook
    return train_test_split(data[["x1", "x2"]], data["group"], test_size=0.25, random_state=5544, stratify=data["group"])

rows = []
for (spread_name, distance_name), data in scenarios.items():
    X_train, X_test, y_train, y_test = split(data)
    means = X_train.groupby(y_train).mean()
    distance = np.linalg.norm(means.loc[1] - means.loc[0])            # distance between the two group means
    spread = np.sqrt(X_train.groupby(y_train).var().mean().mean())    # pooled within-group standard deviation
    model = LinearDiscriminantAnalysis().fit(X_train, y_train)        # fitted on the training rows only
    rows.append({"scenario": f"{spread_name}, {distance_name}", "distance between means": distance,
                 "within-group spread": spread, "ratio": distance / spread,
                 "LDA test accuracy": accuracy_score(y_test, model.predict(X_test))})
pd.DataFrame(rows).set_index("scenario").round(2)
""")

md(t, r"""
**What the table says.**

- *Large spread, close means* has the smallest ratio and is the hardest: the test accuracy is not far above the
  0.50 a coin would get.
- *Small spread, far means* has the largest ratio and is the easiest: the groups do not touch.
- *Large spread, far means* and *small spread, close means* were built with the **same ratio** ($6/2 = 1.5/0.5 = 3$)
  and are about equally separable. One picture is the other one zoomed in by a factor of four. "Far apart" does not
  make the first easy and "close" does not make the second hard. Neither is automatically easier: with other
  numbers either one could win, and the ratio — not the panel's label — decides which.

(Here both score 0.95 on their 75 test points. With another seed the two would differ by a test point or two, in either direction.)
""")

# --------------------------------------------------------------------------- 4
md(t, r"""
---
## 4. LDA in pictures and in Python

One scenario from here on: **large spread, far means**. The groups overlap a little, so there is something to get
wrong.

The syntax is the usual recipe — create, `.fit` on the training rows, `.predict` on the test rows.
""")

code(t, r"""
data = scenarios[("Large spread", "means far apart")]
X_train, X_test, y_train, y_test = split(data)

lda = «LinearDiscriminantAnalysis»()
lda.«fit»(X_train, y_train)

w_lda = lda.coef_[0]            # the weights (w1, w2)
b_lda = lda.intercept_[0]       # the intercept b
print("weights  :", w_lda.round(3))
print("intercept:", b_lda.round(3))
""")

md(t, r"""
**The same numbers from the formula in Part 2.** Differences in means, within-group variances and one
within-group covariance — all from the training rows.
""")

code(t, r"""
g0 = X_train[y_train == 0]                       # training rows of group 0
g1 = X_train[y_train == 1]                       # training rows of group 1
n0, n1 = len(g0), len(g1)
mu0, mu1 = g0.mean().to_numpy(), g1.mean().to_numpy()            # each group's mean point (mean x1, mean x2)

d1 = g1["x1"].mean() - g0["x1"].mean()           # difference in means of x1
d2 = g1["x2"].mean() - g0["x2"].mean()           # difference in means of x2

within = ((n0 - 1) * g0.cov() + (n1 - 1) * g1.cov()) / (n0 + n1 - 2)   # within-group variances and covariance, averaged over the groups
v1, v2, c12 = within.loc["x1", "x1"], within.loc["x2", "x2"], within.loc["x1", "x2"]

w1 = (v2 * «d1» - c12 * d2) / (v1 * v2 - c12**2)
w2 = (v1 * «d2» - c12 * d1) / (v1 * v2 - c12**2)

z0 = w1 * mu0[0] + w2 * mu0[1]                   # projected mean of group 0
z1 = w1 * mu1[0] + w2 * mu1[1]                   # projected mean of group 1
b_hand = -(z0 + z1) / 2 + np.log(n1 / n0)

print(f"differences in means: d1 = {d1:.3f}, d2 = {d2:.3f}")
print(f"within-group variances: {v1:.3f} (x1), {v2:.3f} (x2);  within-group covariance: {c12:.3f}")
print("weights by hand  :", np.round([w1, w2], 3), "  scikit-learn:", w_lda.round(3))
print("intercept by hand:", round(b_hand, 3), "            scikit-learn:", b_lda.round(3))
""")

md(t, r"""
The groups differ on $x_1$ and hardly at all on $x_2$ ($d_2 \approx 0$), yet $w_2$ is clearly negative. That is the
covariance correction: inside each group $x_1$ and $x_2$ rise together (correlation 0.5), so the clouds are long
from lower-left to upper-right, and subtracting some $x_2$ cancels part of the noise in $x_1$. In the picture, the
direction tilts away from the long axis of the clouds, toward the direction in which they are narrow.

**Projection direction and decision boundary are two different lines.**

| | projection direction | decision boundary |
|---|---|---|
| what it is | the axis the points are projected **onto**; it points along $w = (w_1, w_2)$ | the line that **separates** the predictions; all points with score 0 |
| equation | points $m + t\,w$ for any number $t$ | $w_1x_1 + w_2x_2 + b = 0$ |
| relation to $w$ | «parallel» to $w$ | «perpendicular» to $w$ |
| what you read from it | each point's score (its position along the axis) | which side a point is on |
""")

code(t, r"""
def boundary_x2(x1, w, b):
    # the boundary w1*x1 + w2*x2 + b = 0, solved for x2
    return -(w[0] * x1 + b) / w[1]

train = X_train.assign(group=y_train)
grid = np.array([-9, 9])
middle = (mu0 + mu1) / 2                       # a point to draw the projection axis through
unit = w_lda / np.linalg.norm(w_lda)           # w rescaled to length 1

fig, (left, right) = plt.subplots(1, 2, figsize=(13, 6))

scatter_groups(left, train)
left.plot(grid, boundary_x2(grid, w_lda, b_lda), color="black", linewidth=2, label="decision boundary (score = 0)")
left.plot(middle[0] + grid * unit[0], middle[1] + grid * unit[1], color="purple", linestyle="--", linewidth=2,
          label="projection direction (along w)")
for k in range(0, len(train), 12):             # a few points and where they land on the projection axis
    p = train[["x1", "x2"]].to_numpy()[k]
    foot = middle + ((p - middle) @ unit) * unit
    left.plot([p[0], foot[0]], [p[1], foot[1]], color="gray", linewidth=0.8)
left.set_xlim(-9, 9); left.set_ylim(-9, 9); left.set_aspect("equal"); left.grid(alpha=0.25)
left.set_xlabel("x1"); left.set_ylabel("x2"); left.legend(loc="upper left", fontsize=9)
left.set_title("Training data: every point drops straight onto the dashed axis\n(gray lines); the boundary crosses that axis at a right angle")

scores = lda.decision_function(X_train)        # w1*x1 + w2*x2 + b for every training row
bins = np.linspace(scores.min(), scores.max(), 31)
for g in [0, 1]:
    right.hist(scores[y_train == g], bins=bins, alpha=0.6, color=COLORS[g], label=f"group {g}")
right.axvline(0, color="black", linewidth=2, label="score = 0 (the boundary)")
right.set_xlabel("LDA score  w1·x1 + w2·x2 + b   (position along the dashed axis)"); right.set_ylabel("training rows")
right.legend(); right.set_title("The same data in one dimension:\nprojected group means far apart, each group bunched")
fig.tight_layout()
plt.show()
""")

md(t, r"""
The left panel is the data in two dimensions; the right panel is what LDA "sees" after projecting. The dashed
purple axis was chosen so that the two histograms on the right overlap as little as possible. The solid black
boundary is the single point "score = 0" on the right, drawn as a line on the left.

**Predict and evaluate** on the test rows, which played no part in the means, the covariance or the weights.
""")

code(t, r"""
pred_lda = lda.«predict»(X_test)
print("test accuracy:", round(accuracy_score(y_test, pred_lda), 3))
print(pd.DataFrame(confusion_matrix(y_test, pred_lda), index=["actual 0", "actual 1"], columns=["predicted 0", "predicted 1"]))

first = X_test.head(4).copy()
first["score"] = lda.decision_function(X_test.head(4))
first["P(group 1)"] = lda.predict_proba(X_test.head(4))[:, 1]
first["prediction"] = pred_lda[:4]
first["actual"] = y_test.head(4).to_numpy()
first.round(3)
""")

md(t, r"""
**Interpreting the result.**

- The accuracy is the share of the 75 test points on the correct side of the black line; the confusion matrix shows
  the few that fall in the overlap.
- The **sign** of the score is the prediction; the **size** is the confidence. LDA turns the score into a
  probability with $P(\text{group 1}) = 1/(1 + e^{-s})$, so score 0 means 50 %.
- The weights: $w_1 > 0$ says larger $x_1$ moves a point toward group 1. $w_2 < 0$ says that *for a given* $x_1$, a
  larger $x_2$ moves it toward group 0 — even though the two groups have the same average $x_2$.
- LDA needs no feature scaling: change the units of a variable and the weights change to compensate, leaving the
  predictions the same.
""")

# --------------------------------------------------------------------------- 5
md(t, r"""
---
## 5. Linear support vector machines

**What is shared.** A linear SVM predicts with the same score, $s(x) = w_1x_1 + w_2x_2 + b$, and the same rule:
the sign of the score. Its boundary is also a straight line.

**What differs: the objective.**

| | LDA | linear SVM |
|---|---|---|
| chooses $w, b$ to | maximize the gap between projected means relative to within-group variation | make the **margin** around the boundary as wide as possible |
| uses | every point, through two means and a covariance matrix | only the points near the boundary (the **support vectors**) |
| assumes | normal groups with a shared covariance | nothing about the shape of the groups |
| solved by | a formula | a numerical optimizer |

**The margin.** For the SVM, code the groups as $y_i = -1$ and $y_i = +1$. Besides the boundary $s(x) = 0$, draw
the two parallel lines $s(x) = -1$ and $s(x) = +1$. The band between them is the margin, and its width is

$$\text{margin width} = \frac{2}{\lVert w \rVert}$$

so a **small** $\lVert w \rVert$ means a **wide** margin.

**The soft-margin optimization problem.**

$$\min_{w,\,b,\,\xi}\;\; \tfrac12\lVert w \rVert^2 \;+\; C\sum_{i=1}^{n}\xi_i
\qquad\text{subject to}\qquad y_i\,(w_1x_{i1} + w_2x_{i2} + b) \;\ge\; 1 - \xi_i,\quad \xi_i \ge 0$$

| term | meaning |
|---|---|
| $\tfrac12\lVert w \rVert^2$ | small when the margin is «wide» |
| $y_i\,(w_1x_{i1} + w_2x_{i2} + b) \ge 1$ | point $i$ is on its own side **and** outside the margin |
| $\xi_i$ ("slack") | how far point $i$ falls short of that: 0 if it is outside the margin, between 0 and 1 if inside the margin but correctly classified, above 1 if «misclassified» |
| $\sum \xi_i$ | the total amount of margin violation |
| $C$ | the price of one unit of violation |

Without the slack ($\xi_i = 0$ for all $i$: the *hard* margin) there is no solution unless a line separates the
groups perfectly. The slack makes the SVM usable when groups overlap.

**The role of $C$.** It sets the trade between the two terms.

- **Large $C$**: violations are expensive → few are tolerated → a **narrow** margin that follows the training data
  closely.
- **Small $C$**: violations are cheap → a **wide** margin with many points inside it → a boundary that depends on
  more points and changes less from sample to sample.

$C$ is a tuning parameter, chosen by cross-validation like $k$ in KNN or $\alpha$ in ridge (in the opposite
direction: small $C$ is *more* regularization).

**Support vectors** are the training points on or inside the margin (plus any misclassified ones). They alone
determine $w$ and $b$: delete any other point and the boundary does not move.

**Scaling.** The margin is a distance, so a variable measured in large units would dominate it. Standardize first,
inside a pipeline, so the scaler's means and standard deviations come from the training rows only.
""")

code(t, r"""
svm = make_pipeline(«StandardScaler»(), SVC(kernel=«"linear"», C=1))
svm.fit(X_train, y_train)                    # the scaler is fitted on X_train only, then the SVM on the scaled X_train

pred_svm = svm.predict(X_test)               # X_test is scaled with the TRAINING means and SDs, then classified
print("test accuracy:", round(accuracy_score(y_test, pred_svm), 3))
print(pd.DataFrame(confusion_matrix(y_test, pred_svm), index=["actual 0", "actual 1"], columns=["predicted 0", "predicted 1"]))

svc = svm.named_steps["svc"]
print("\nweights (scaled units):", svc.coef_[0].round(3), "  intercept:", svc.intercept_[0].round(3))
print("support vectors per group:", svc.n_support_, " out of", len(X_train), "training rows")
""")

code(t, r"""
def plot_svm(ax, C):
    # fit a scaled linear SVM with this C; draw boundary, margins and support vectors in standardized units
    model = make_pipeline(StandardScaler(), SVC(kernel="linear", C=C)).fit(X_train, y_train)
    svc = model.named_steps["svc"]
    Z = model.named_steps["standardscaler"].transform(X_train)        # the training data as the SVM sees it
    w, b = svc.coef_[0], svc.intercept_[0]
    for g in [0, 1]:
        ax.scatter(Z[y_train == g, 0], Z[y_train == g, 1], s=16, alpha=0.6, color=COLORS[g], marker=MARKERS[g], label=f"group {g}")
    ax.scatter(svc.support_vectors_[:, 0], svc.support_vectors_[:, 1], s=90, facecolors="none", edgecolors="black",
               linewidths=1.1, label="support vector")
    grid = np.array([-3.5, 3.5])
    ax.plot(grid, boundary_x2(grid, w, b), color="black", linewidth=2, label="decision boundary (score = 0)")
    ax.plot(grid, boundary_x2(grid, w, b - 1), color="black", linestyle="--", linewidth=1, label="margins (score = ±1)")
    ax.plot(grid, boundary_x2(grid, w, b + 1), color="black", linestyle="--", linewidth=1)
    ax.set_xlim(-3.5, 3.5); ax.set_ylim(-3.5, 3.5); ax.set_aspect("equal"); ax.grid(alpha=0.25)
    ax.set_xlabel("x1 (standardized)"); ax.set_ylabel("x2 (standardized)")
    ax.set_title(f"C = {C}: margin width {2 / np.linalg.norm(w):.2f}, {len(svc.support_vectors_)} support vectors")

fig, axes = plt.subplots(1, 2, figsize=(13, 6.3))
plot_svm(axes[0], C=0.01)
plot_svm(axes[1], C=100)
axes[0].legend(loc="lower right", fontsize=9)
fig.suptitle("Linear SVM on the training data: boundary, margins and support vectors for a small and a large C", fontsize=13)
fig.tight_layout()
plt.show()
""")

md(t, r"""
**Reading the figure.** The solid line is the boundary; the dashed lines are the margins; circled points are
support vectors. With $C = 0.01$ the margin is wide and many points sit inside it. With $C = 100$ the margin
is narrow and far fewer points are circled. In both panels every uncircled point could be deleted without moving
any of the three lines. Because these groups overlap, some points are on the wrong side of the boundary for any
$C$: that is what the slack $\xi_i$ pays for.

**Two boundaries, one picture.** To compare with LDA, or to answer a question in the original units, convert the
SVM's weights back from standardized units. With $z_j = (x_j - m_j)/s_j$:

$$w_j^{\text{original}} = \frac{w_j^{\text{scaled}}}{s_j},\qquad
b^{\text{original}} = b^{\text{scaled}} - \sum_j \frac{w_j^{\text{scaled}}\, m_j}{s_j}$$
""")

code(t, r"""
scaler = svm.named_steps["standardscaler"]
w_svm = svc.coef_[0] / scaler.scale_                                           # weights in the original units
b_svm = svc.intercept_[0] - (svc.coef_[0] * scaler.mean_ / scaler.scale_).sum()

fig, ax = plt.subplots(figsize=(6.8, 6.8))
scatter_groups(ax, X_test.assign(group=y_test), size=28)
grid = np.array([-9, 9])
ax.plot(grid, boundary_x2(grid, w_lda, b_lda), color="black", linewidth=2, label="LDA boundary")
ax.plot(grid, boundary_x2(grid, w_svm, b_svm), color="green", linewidth=2, linestyle="--", label="linear SVM boundary (C = 1)")
ax.set_xlim(-9, 9); ax.set_ylim(-9, 9); ax.set_aspect("equal"); ax.grid(alpha=0.25)
ax.set_xlabel("x1"); ax.set_ylabel("x2"); ax.legend(loc="upper left")
ax.set_title("Test data with both boundaries (original units)")
plt.show()

# Reading a boundary: for an observation with x1 = 1, how large can x2 be before the prediction changes?
print("at x1 = 1 the LDA boundary is at x2 =", round(boundary_x2(1, w_lda, b_lda), 2))
print("at x1 = 1 the SVM boundary is at x2 =", round(boundary_x2(1, w_svm, b_svm), 2))
print("test accuracy   LDA:", round(accuracy_score(y_test, pred_lda), 3), "  SVM:", round(accuracy_score(y_test, pred_svm), 3))
""")

md(t, r"""
Two different objectives, nearly the same line. That is expected here: the data were simulated to satisfy LDA's
assumption, so LDA's formula is close to the best possible line, and the SVM finds almost the same one from the
points near the boundary. They drift apart when the assumption fails — for example with outliers far from the
boundary, which move LDA's means and covariance but are not support vectors.

The last three lines are the pattern for any "how large would $x_2$ need to be?" question: set the score to 0,
fix the other variable, solve. Whether the prediction switches to group 1 **above** or **below** that value depends
on the sign of $w_2$ — check it.
""")

# --------------------------------------------------------------------------- 6
md(t, r"""
---
## 6. Conceptual questions

One or two sentences each. No calculations are needed.
""")

md(t, r"""
**Q1.** In the 2 × 2 figure, which panel is the easiest to separate with a straight line and which is the hardest?
What do you look at to decide?
""")
answer(t, r"""
Easiest: small spread, far means; hardest: large spread, close means. Look at how much the two clouds overlap,
which is the distance between the means measured in within-group standard deviations.
""")

md(t, r"""
**Q2.** A classmate says "large spread with far means must be easier than small spread with close means, because
the means are farther apart." Respond.
""")
answer(t, r"""
Not necessarily: separation depends on distance relative to spread, and here both panels have the same ratio (3),
so they are equally separable. With other numbers either could be the easier one.
""")

md(t, r"""
**Q3.** Both variables are converted from meters to centimeters, so every distance and every spread is multiplied
by 100. Does the problem become easier, harder, or neither?
""")
answer(t, r"""
Neither. The distance between the means and the within-group spread grow by the same factor, so their ratio — and
the overlap between the groups — is unchanged.
""")

md(t, r"""
**Q4.** In LDA's criterion $J$, what does the numerator reward and what does the denominator penalize?
""")
answer(t, r"""
The numerator rewards directions along which the projected group means are far apart; the denominator penalizes
directions along which the points within a group are spread out.
""")

md(t, r"""
**Q5.** What is the difference between LDA's projection direction and its decision boundary?
""")
answer(t, r"""
The projection direction is the axis (along $w$) onto which points are projected to get their scores; the decision
boundary is the line of points with score 0 that separates the two predictions. They are perpendicular.
""")

md(t, r"""
**Q6.** In Part 4 the arrow from one group mean to the other was nearly horizontal, yet LDA's direction was tilted.
Why?
""")
answer(t, r"""
Within each group $x_1$ and $x_2$ are correlated, so the clouds are elongated. LDA tilts away from the long axis of
the clouds to reduce within-group variation along the projection, even at the cost of a slightly smaller gap
between the projected means.
""")

md(t, r"""
**Q7.** A training point lies far from the SVM's boundary, on the correct side. It is deleted and the SVM is
refitted. What happens to the boundary? Would the LDA boundary react the same way?
""")
answer(t, r"""
The SVM boundary does not move, because that point is not a support vector. The LDA boundary moves a little,
because every point contributes to the group means and the covariance.
""")

md(t, r"""
**Q8.** You raise $C$ from 0.01 to 100. What happens to the margin and to the number of support vectors? And why
is `StandardScaler` in the SVM's pipeline, fitted on the training rows only?
""")
answer(t, r"""
The margin narrows and there are fewer support vectors, because violations have become expensive. The margin is a
distance, so the variables must be on comparable scales; fitting the scaler on the training rows keeps information
about the test rows out of the model.
""")

md(t, r"""
---
## The lines to keep

| | |
|---|---|
| **Linear score** | $s(x) = w_1x_1 + w_2x_2 + b$; predict group 1 if $s > 0$; boundary $x_2 = -(w_1x_1 + b)/w_2$ |
| **Separation** | distance between group means **relative to** within-group spread |
| **LDA objective** | with $z = w_1x_1 + w_2x_2$, maximize $J = (\bar z_1 - \bar z_0)^2 / s_z^2$; solved by a formula (uncorrelated case: $w_j = d_j / s_j^2$); assumes a shared covariance |
| **LDA code** | `lda = LinearDiscriminantAnalysis().fit(X_train, y_train)`; `lda.coef_[0]`, `lda.intercept_[0]`, `lda.decision_function(X)`, `lda.predict(X)` |
| **SVM objective** | minimize $\tfrac12\lVert w\rVert^2 + C\sum\xi_i$; margin width $2/\lVert w\rVert$; large $C$ → narrow margin, small $C$ → wide margin |
| **SVM code** | `svm = make_pipeline(StandardScaler(), SVC(kernel="linear", C=1)).fit(X_train, y_train)`; `svm.named_steps["svc"].support_vectors_`, `.coef_`, `.intercept_` (scaled units) |
| **Direction vs boundary** | points are projected onto the direction $w$; the boundary is perpendicular to it |

Course site: [%s](%s).
""" % (SITE, SITE))


# ============================================================================ #
#  Build
# ============================================================================ #

BLANK = re.compile(r"«(.*?)»", re.S)
METADATA = {
    "colab": {"provenance": []},
    "kernelspec": {"display_name": "Python 3 (ipykernel)", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "pygments_lexer": "ipython3"},
}


def notebook(cell_list: list[dict]) -> dict:
    out = []
    for i, c in enumerate(cell_list):
        c = copy.deepcopy(c)
        c["id"] = f"cell-{i:03d}"
        out.append(c)
    return {"cells": out, "metadata": copy.deepcopy(METADATA), "nbformat": 4, "nbformat_minor": 5}


def solution_cells(cells: list[dict]) -> list[dict]:
    out = []
    for c in cells:
        c = copy.deepcopy(c)
        if c["cell_type"] == "code":
            c["source"] = BLANK.sub(lambda m: m.group(1), c["source"])
        elif c["cell_type"] == "markdown":
            c["source"] = BLANK.sub(lambda m: f"**{m.group(1)}**", c["source"])
        out.append(c)
    return out


def student_cells(cells: list[dict], student_title: str) -> list[dict]:
    out = []
    for c in cells:
        c = copy.deepcopy(c)
        if c["cell_type"] == "code":
            c["source"] = BLANK.sub("____", c["source"])
        elif c["source"].startswith("**Instructor note.**"):
            continue
        elif c["source"].startswith("**Answer:**"):
            c["source"] = "**Your answer:** *(one or two sentences — replace this line)*"
        elif c["cell_type"] == "markdown":
            c["source"] = BLANK.sub("`____`", c["source"])
        out.append(c)
    out[0]["source"] = student_title
    return out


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


TOPICS = [
    (t, WEEK / "GSB5544_Topic_12_3_Linear_Classifiers_LDA_and_SVM",
     "# GSB 5544 — Topic 12.3: Linear Classifiers — LDA and Support Vector Machines  \n"
     "*Two classifiers that draw a straight line between two groups. They share one formula for the line and differ "
     "only in how they choose it. This notebook puts the equation, the picture and the scikit-learn code side by "
     "side. Fill each `____` blank in the prose and code as you work, then answer the eight conceptual questions "
     "at the end in a sentence or two each.*"),
]


def main() -> None:
    WEEK.mkdir(parents=True, exist_ok=True)
    for cells, stem, student_title in TOPICS:
        student = stem.with_name(stem.name + "-empty.ipynb")
        solution = stem.with_name(stem.name + "-solution.ipynb")
        save(student, notebook(student_cells(cells, student_title)))
        save(solution, notebook(solution_cells(cells)))
        print(f"wrote {student.relative_to(ROOT)} and {solution.relative_to(ROOT)} ({len(cells)} cells)")
        if "--no-exec" not in sys.argv:
            execute(solution)


if __name__ == "__main__":
    main()
