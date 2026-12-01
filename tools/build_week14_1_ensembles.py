#!/usr/bin/env python3
r"""Generate the Week 14, part 1 notebooks (bagging and boosting): topic, practice activity, lab, lab answer key.

Usage:  python3 tools/build_week14_1_ensembles.py            # write everything and execute the three solution notebooks
        python3 tools/build_week14_1_ensembles.py --no-exec  # write without executing

Level: the course textbook (ds-ml-with-python.github.io/Course-Textbook) stops at multiclass classification and says
random forests are beyond its scope, so this week is written at the level of its Chapter 15 (decision trees): light
mathematics, scikit-learn pipelines, cross-validation, a practice activity of five short questions.

Data (all already used in the course, read live):
  Topic 14.1  Titanic passengers and crew (PA 11.1)        classification: survived
  PA 14.1     Ames housing (Topic 9.x / 10.x, PA 10.1)     regression: SalePrice
  Lab 14.1    heart-attack data (PA 12.2 and the classification lab)   classification: output

Files written to assignments/practice_activities/week_14/:
  GSB5544_Topic_14_1_Bagging_and_Boosting-empty.ipynb / -solution.ipynb
  GSB5544_PA_14_1_Ensembles_for_House_Prices.ipynb / -solution.ipynb
  GSB5544_Lab_14_1_Ensembles_for_Heart_Attack_Risk.ipynb
  instructor/GSB5544_Lab_14_1_Ensembles_for_Heart_Attack_Risk-answer_key.ipynb     (instructor/ is gitignored)
The rubric and the quiz are written by the per-quiz scripts (tools/build_quiz_14_1.py, build_quiz_14_2.py, build_quiz_15_1.py).
"""

from __future__ import annotations

import sys

from nb_common import ROOT, SITE, answer, code, execute, md, note, save, solution, student, work

WEEK = ROOT / "assignments" / "practice_activities" / "week_14"

# ============================================================================================================== #
#  TOPIC 14.1
# ============================================================================================================== #
t: list = []

md(t, r"""
# GSB 5544 — Topic 14.1: Bagging and Boosting — Many Trees Instead of One — SOLUTION
*A single decision tree is easy to read and easy to overfit. This notebook builds two fixes, both of which replace
one tree by many: **bagging** (and its refinement, the random forest) averages many deep trees; **boosting** adds
up many small ones.*

**Definition key:** bold completions in the prose match the `____` blanks in the student notebook.
""")

note(t, r"""
Run of show (about 50 minutes): Part 1 (8 min) is the motivation; show the two trees disagreeing before naming
any method. Parts 2–3 (15 min): draw one bootstrap sample at the board, then let the loop build the bagged model
by hand so `BaggingClassifier` holds no mystery. Part 4 (8 min). Part 5 (12 min): the update rule on the board with
the three-number example, then the learning-rate figure. Parts 6–7 (7 min). The course textbook does not cover
these methods (its trees chapter says random forests are beyond its scope), so this notebook is the reading.
PA 14.1 repeats the workflow for a regression problem (Ames); Lab 14.1 for the heart-attack data.
""")

md(t, r"""
## The plan

| | | tools |
|---|---|---|
| **1. One tree and its problem** | a deep tree memorizes; change the data a little and the tree changes a lot | `DecisionTreeClassifier` |
| **2. The bootstrap** | a new data set of the same size, drawn from the old one with replacement | `rng.choice(..., replace=True)` |
| **3. Bagging** | fit one tree per bootstrap sample and average them | a loop, then `BaggingClassifier` |
| **4. Random forests** | bagging, plus a random subset of features at every split | `RandomForestClassifier`, `max_features` |
| **5. Boosting** | small trees fitted one after another, each correcting the last | `GradientBoostingClassifier`, `learning_rate` |
| **6. Side by side** | one table of cross-validated scores | `cross_val_score` |
| **7. Which variables matter** | feature importances | `feature_importances_` |
| **8. Review questions** | | |

**Data:** the Titanic passengers and crew from PA 11.1. Target: `survived` (1 = yes). Features: `age`, `gender`,
`class` (three passenger classes and four kinds of crew), `fare` and `embarked`. Crew have no fare recorded; they
paid none, so it is set to 0.

**Convention.** Every score is 5-fold cross-validated accuracy on the same folds, with the one-hot encoding inside
the pipeline so it is refitted on each set of training folds.
""")

code(t, r"""
import numpy as np
import pandas as pd
from plotnine import *
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import BaggingClassifier, RandomForestClassifier, GradientBoostingClassifier
from sklearn.compose import make_column_transformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_score, GridSearchCV, train_test_split

titanic = pd.read_csv("https://raw.githubusercontent.com/kevindavisross/data301/main/data/titanic.csv")
titanic = titanic.dropna(subset=["age"])
titanic["fare"] = titanic["fare"].fillna(0)            # crew paid no fare

features = ["age", "gender", "class", "fare", "embarked"]
X = titanic[features]
y = titanic["survived"]

encode = make_column_transformer((OneHotEncoder(handle_unknown="ignore"), ["gender", "class", "embarked"]),
                                 remainder="passthrough")                 # numbers pass through: trees need no scaling
folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=5544)

def cv_accuracy(model):
    # 5-fold cross-validated accuracy of encode -> model
    return cross_val_score(make_pipeline(encode, model), X, y, cv=folds, scoring="accuracy").mean()

print(len(titanic), "people;", round(y.mean(), 3), "survived")
X.head()
""")

# ------------------------------------------------------------------------------------------------------------ 1
md(t, r"""
---
## 1. One tree and its problem

A decision tree grown without limits keeps splitting until its leaves are pure. On the rows it was trained on
it is nearly perfect. On new rows it is not: it has learned the «noise» in the training data along with the
pattern. In the language of Week 9, a deep tree has low bias and high «variance».
""")

code(t, r"""
deep_tree = make_pipeline(encode, DecisionTreeClassifier(random_state=1))
deep_tree.fit(X, y)
print("accuracy on the rows it was trained on:", round(deep_tree.score(X, y), 3))
print("cross-validated accuracy              :", round(cv_accuracy(DecisionTreeClassifier(random_state=1)), 3))
print("always predicting 'did not survive'   :", round(1 - y.mean(), 3))
""")

md(t, r"""
**High variance, seen directly.** Hold out a quarter of the people. Draw two slightly different versions of the
training data, fit a deep tree to each, and ask both trees about the same held-out people.
""")

code(t, r"""
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=5544, stratify=y)
rng = np.random.default_rng(5544)

def bootstrap_tree():
    # one deep tree fitted to one bootstrap sample of the training rows (Part 2 explains the sample)
    rows = rng.choice(len(X_train), size=len(X_train), replace=True)
    return make_pipeline(encode, DecisionTreeClassifier()).fit(X_train.iloc[rows], y_train.iloc[rows])

tree_a, tree_b = bootstrap_tree(), bootstrap_tree()
disagree = (tree_a.predict(X_test) != tree_b.predict(X_test)).mean()
print("test accuracy, tree A:", round(tree_a.score(X_test, y_test), 3), "  tree B:", round(tree_b.score(X_test, y_test), 3))
print("share of held-out people on whom the two trees disagree:", round(disagree, 3))
""")

md(t, r"""
Two trees built from nearly the same data give different answers for a noticeable share of people. Neither is
"the" tree. That instability is the problem, and it suggests the fix: do not trust one tree — ask many and
combine their answers.
""")

# ------------------------------------------------------------------------------------------------------------ 2
md(t, r"""
---
## 2. The bootstrap

We have one training set, but we want many. A **bootstrap sample** is a new data set of the «same size» as the
original, made by drawing rows from the original **with** «replacement». Some rows appear two or three times;
others are left out.

How many are left out? Each draw misses a given row with probability $1 - \frac1n$, so the chance a row is never
drawn in $n$ draws is

$$\left(1 - \frac1n\right)^n \approx 0.368 \quad\text{for large } n.$$

About 63 % of the rows appear in a bootstrap sample and about 37 % do not. The left-out rows are called
**out-of-bag**.
""")

code(t, r"""
small = rng.choice(10, size=10, replace=«True»)          # ten row numbers drawn from 0..9, with replacement
print("a bootstrap sample of rows 0-9:", np.sort(small), "->", len(np.unique(small)), "different rows")

n = len(X_train)
rows = rng.choice(n, size=n, replace=True)
print(f"training set of {n}: share of rows that appear in one bootstrap sample = {len(np.unique(rows)) / n:.3f}")
""")

# ------------------------------------------------------------------------------------------------------------ 3
md(t, r"""
---
## 3. Bagging = **b**ootstrap **agg**regat**ing**

1. Draw $B$ bootstrap samples of the training data.
2. Fit a deep tree to each one.
3. Combine: for a new person, each tree gives a probability of survival; the bagged prediction is their
   «average»

$$\hat p_{\text{bag}}(x) = \frac{1}{B}\sum_{b=1}^{B}\hat p_b(x),$$

and the predicted class is 1 when that average is above 0.5. (For regression, average the predicted numbers.)

**Why averaging helps.** If $B$ predictions each have variance $\sigma^2$ and were independent, their average
would have variance $\sigma^2 / B$. The trees are not independent — they are built from overlapping data — so the
gain is smaller than that, but the direction is the same: averaging keeps the low bias of deep trees and reduces
their variance.

By hand first, with 100 trees:
""")

code(t, r"""
trees = [bootstrap_tree() for b in range(100)]

each_tree = np.array([tree.predict_proba(X_test)[:, 1] for tree in trees])     # 100 rows (trees) x held-out people
p_bag = each_tree.«mean»(axis=0)                                                # average over the trees
pred_bag = (p_bag > 0.5).astype(int)

single = [(tree.predict(X_test) == y_test).mean() for tree in trees]
print("test accuracy of the individual trees: average", round(np.mean(single), 3),
      " lowest", round(min(single), 3), " highest", round(max(single), 3))
print("test accuracy of their average       :", round((pred_bag == y_test).mean(), 3))
""")

md(t, r"""
The average of the trees is better than the typical tree, and close to (or above) the best of them. No single
tree had to be good.

**The same thing in scikit-learn.** `BaggingClassifier` does the sampling, the fitting and the averaging.
""")

code(t, r"""
bagging = «BaggingClassifier»(DecisionTreeClassifier(), n_estimators=«100», random_state=1)
print("cross-validated accuracy, one deep tree :", round(cv_accuracy(DecisionTreeClassifier(random_state=1)), 3))
print("cross-validated accuracy, 100 bagged trees:", round(cv_accuracy(bagging), 3))
""")

# ------------------------------------------------------------------------------------------------------------ 4
md(t, r"""
---
## 4. Random forests

Bagged trees are similar to each other: if one feature is very strong (here, `gender`), almost every tree splits
on it first. Averaging similar trees removes less variance.

A **random forest** is bagging with one change: at every split, the tree may only choose among a «random subset»
of the features (`max_features` of them). Different trees are forced to use different features, so they are less
alike, and their average is more stable.

| parameter | meaning | typical values |
|---|---|---|
| `n_estimators` | number of trees $B$ | 100–500; more is never worse, only slower |
| `max_features` | features considered at each split | `"sqrt"` (the default for classification), a number, or `None` = all = bagging |
| `min_samples_leaf` | smallest allowed leaf | 1 (deep trees, the default) up to 5 or 10 |
""")

code(t, r"""
forest = «RandomForestClassifier»(n_estimators=200, random_state=1)
print("cross-validated accuracy, random forest (defaults):", round(cv_accuracy(forest), 3))

grid = GridSearchCV(make_pipeline(encode, RandomForestClassifier(n_estimators=200, random_state=1)),
                    {"randomforestclassifier__max_features": ["sqrt", 6, None],
                     "randomforestclassifier__min_samples_leaf": [1, 3, 5, 10]},
                    cv=folds, scoring="accuracy")
grid.fit(X, y)
print("best settings:", grid.best_params_, " accuracy:", round(grid.best_score_, 3))

results = pd.DataFrame(grid.cv_results_)
results.pivot(index="param_randomforestclassifier__min_samples_leaf",
              columns="param_randomforestclassifier__max_features", values="mean_test_score").round(3)
""")

md(t, r"""
Two things to read from the table (the column labelled `NaN` is `max_features=None`). Larger leaves help
here: with `min_samples_leaf=1` the fully grown trees were still overfitting. And `max_features=None` (every
feature at every split) is bagging; on this small set of features, restricting them does about as well, with
differences only in the third decimal place. On data with many features the restriction usually matters more
(PA 14.1 shows a clearer case).

**A free estimate of test accuracy.** Each tree never saw its out-of-bag rows (about 37 % of the data). Predicting
every row using only the trees that did not see it gives the **out-of-bag (OOB) score**, an honest estimate
without cross-validation.
""")

code(t, r"""
best_forest = make_pipeline(encode, RandomForestClassifier(n_estimators=200, oob_score=True, random_state=1,
                                                           max_features=grid.best_params_["randomforestclassifier__max_features"],
                                                           min_samples_leaf=grid.best_params_["randomforestclassifier__min_samples_leaf"]))
best_forest.fit(X, y)
print("out-of-bag accuracy:", round(best_forest.named_steps["randomforestclassifier"].oob_score_, 3),
      "  (cross-validated:", round(grid.best_score_, 3), ")")
""")

# ------------------------------------------------------------------------------------------------------------ 5
md(t, r"""
---
## 5. Boosting

Bagging builds its trees **independently** and averages them. Boosting builds its trees **one after another**,
and each new tree is fitted to what the trees so far still get «wrong».

For a numerical target the recipe is short:

1. Start with a constant prediction, $F_0(x) = \bar y$.
2. Compute the **residuals**, $r_i = y_i - F_{m-1}(x_i)$: what is still unexplained.
3. Fit a **small** tree $h_m$ to the residuals.
4. Add a fraction of it to the model:

$$F_m(x) = F_{m-1}(x) + \lambda\, h_m(x)$$

5. Repeat steps 2–4 for $m = 1, \dots, M$.

| piece | meaning |
|---|---|
| $F_{m-1}(x)$ | the prediction after $m - 1$ trees |
| $h_m(x)$ | the new small tree's prediction of the residual |
| $\lambda$ | the **learning rate** (`learning_rate`), between 0 and 1: how much of each correction to accept |
| $M$ | the number of trees (`n_estimators`) |

**A three-number example.** A house sold for 300 (thousand dollars). The model so far predicts 250, so the residual
is 50. The next tree predicts a residual of 40 for this house. With $\lambda = 0.1$ the new prediction is
$250 + 0.1 \times 40 = 254$: a small step in the right direction. Many small steps add up.

For classification the idea is the same, with the residual replaced by "how far the predicted probability is from
the actual 0 or 1".

**Bagging and boosting compared.**

| | bagging / random forest | boosting |
|---|---|---|
| trees are built | independently (in any order) | «sequentially», each depending on the ones before |
| each tree is | deep: low bias, high variance | small (depth 1–3): high bias, low variance |
| combining them reduces | variance | bias |
| more trees | never hurts | can eventually «overfit» |
| key tuning parameters | `max_features`, `min_samples_leaf` | `learning_rate`, `n_estimators`, `max_depth` |
""")

code(t, r"""
boosting = «GradientBoostingClassifier»(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=1)   # the defaults, written out
print("cross-validated accuracy, gradient boosting:", round(cv_accuracy(boosting), 3))
""")

md(t, r"""
**The learning rate and the number of trees work together.** A small learning rate needs more trees but is more
forgiving; a large one learns fast and then overfits.
""")

code(t, r"""
curve = pd.DataFrame([{"trees": m, "learning rate": str(rate),
                       "accuracy": cv_accuracy(GradientBoostingClassifier(n_estimators=m, learning_rate=rate, random_state=1))}
                      for rate in [0.1, 1.0] for m in [5, 10, 25, 50, 100, 200, 400]])

(ggplot(curve, aes(x="trees", y="accuracy", color="learning rate", shape="learning rate"))
 + geom_line(size=1) + geom_point(size=3)
 + scale_x_log10(breaks=[5, 10, 25, 50, 100, 200, 400])
 + scale_color_manual(values={"0.1": "#2a78d6", "1.0": "#eb6834"})
 + labs(title="Gradient boosting on the Titanic data", subtitle="5-fold cross-validated accuracy",
        x="number of trees (log scale)", y="accuracy", color="learning rate", shape="learning rate")
 + theme_minimal() + theme(figure_size=(8, 4.2)))
""")

md(t, r"""
With a learning rate of 0.1, accuracy rises and then levels off. With a learning rate of 1.0 (accept every
correction in full), the model is at its best after a few dozen trees and gets worse as more are added: it has
started fitting noise. In practice: pick a small learning rate and choose the number of trees by cross-validation.
""")

# ------------------------------------------------------------------------------------------------------------ 6
md(t, r"""
---
## 6. Side by side
""")

code(t, r"""
candidates = {
    "one deep tree": DecisionTreeClassifier(random_state=1),
    "one small tree (depth 3)": DecisionTreeClassifier(max_depth=3, random_state=1),
    "bagging, 100 trees": BaggingClassifier(DecisionTreeClassifier(), n_estimators=100, random_state=1),
    "random forest, defaults": RandomForestClassifier(n_estimators=200, random_state=1),
    "random forest, tuned": grid.best_estimator_.named_steps["randomforestclassifier"],
    "gradient boosting, defaults": GradientBoostingClassifier(random_state=1),
}
comparison = pd.DataFrame({"cross-validated accuracy": {name: cv_accuracy(model) for name, model in candidates.items()}})
comparison.round(3)
""")

md(t, r"""
**Reading the table.** The deep tree is the weakest. Bagging the same deep trees recovers a couple of points; the
tuned forest and boosting do a little better again. Notice the small tree: one depth-3 tree is competitive with the
ensembles on this data set and can be drawn on a slide. Ensembles usually win on accuracy and always lose on
readability. Whether the difference is worth it depends on what the model is for.
""")

# ------------------------------------------------------------------------------------------------------------ 7
md(t, r"""
---
## 7. Which variables matter?

Nobody can read 200 trees. An ensemble reports instead a **feature importance** for each column: how much, in
total over all trees, splits on that column reduced the impurity. The importances add up to 1.
""")

code(t, r"""
rf = grid.best_estimator_.named_steps["randomforestclassifier"]
names = grid.best_estimator_.named_steps["columntransformer"].get_feature_names_out()
importance = (pd.DataFrame({"feature": names, "importance": rf.«feature_importances_»})
                .assign(feature=lambda d: d["feature"].str.replace("onehotencoder__|remainder__", "", regex=True))
                .sort_values("importance", ascending=False))

(ggplot(importance.head(8), aes(x="reorder(feature, importance)", y="importance"))
 + geom_col(fill="#2a78d6") + coord_flip()
 + labs(title="Random forest: the eight most important columns", x="", y="importance (all columns sum to 1)")
 + theme_minimal() + theme(figure_size=(7, 3.6)))
""")

md(t, r"""
Gender dominates: its two dummy columns together hold about 40 % of the importance. Age and fare follow, then
class: "women and children first", and first class before third. Two cautions. An importance says a column was **useful for predicting**, not which direction it works in and not that
it causes anything. And a variable split into several dummy columns (`class`) has its importance spread across
them.
""")

# ------------------------------------------------------------------------------------------------------------ 8
md(t, r"""
---
## 8. Review questions
""")

md(t, r"""
**Q1.** Five bagged trees give these probabilities of survival for one passenger: 0.9, 0.2, 0.7, 0.6, 0.4. What is
the bagged probability, and what class is predicted?
""")
answer(t, r"""
The average, $(0.9 + 0.2 + 0.7 + 0.6 + 0.4)/5 = 0.56$. It is above 0.5, so the prediction is "survived".
""")

md(t, r"""**Q2.** What is a bootstrap sample, and roughly what share of the original rows does one contain?""")
answer(t, r"""
A sample of the same size as the training data, drawn from it with replacement. About 63 % of the original rows
appear at least once; the other 37 % are out-of-bag.
""")

md(t, r"""**Q3.** What is the one difference between bagged trees and a random forest, and why does it help?""")
answer(t, r"""
A random forest lets each split choose only among a random subset of the features. The trees become less alike,
and an average of less-alike trees has lower variance.
""")

md(t, r"""**Q4.** How does boosting build its trees differently from bagging?""")
answer(t, r"""
Bagging fits deep trees independently on bootstrap samples and averages them. Boosting fits small trees one after
another, each to the errors left by the previous ones, and adds them up.
""")

md(t, r"""
**Q5.** A boosted model predicts 180 for a house that sold for 220. The next tree predicts a residual of 30 for
it, and the learning rate is 0.2. What is the new prediction?
""")
answer(t, r"""
$180 + 0.2 \times 30 = 186$.
""")

md(t, r"""**Q6.** You double the number of trees in a random forest, and then in a boosted model. What can go wrong in each case?""")
answer(t, r"""
In the forest, nothing except a longer wait: the score levels off. In the boosted model, the extra trees can
start fitting noise and the cross-validated score can fall, especially with a large learning rate.
""")

md(t, r"""
---
## The lines to keep

| | |
|---|---|
| **Bootstrap** | same size, drawn with replacement; about 63 % of rows in, 37 % out-of-bag |
| **Bagging** | `BaggingClassifier(DecisionTreeClassifier(), n_estimators=100)`; average of deep trees; reduces variance |
| **Random forest** | `RandomForestClassifier(n_estimators=200, max_features="sqrt", min_samples_leaf=1)`; bagging + random features at each split; `oob_score=True` → `.oob_score_` |
| **Boosting** | `GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=3)`; $F_m = F_{m-1} + \lambda h_m$; small trees fitted to the errors, in sequence |
| **Regression versions** | `BaggingRegressor`, `RandomForestRegressor`, `GradientBoostingRegressor` |
| **Tuning** | `GridSearchCV(make_pipeline(encode, model), {"<step>__<parameter>": [...]}, cv=folds)` |
| **Importance** | `model.feature_importances_` with `get_feature_names_out()`; useful for prediction, not direction or cause |

Course site: [SITE_URL](SITE_URL).
""".replace("SITE_URL", SITE))

TOPIC_TITLE = (
    "# GSB 5544 — Topic 14.1: Bagging and Boosting — Many Trees Instead of One  \n"
    "*A single decision tree is easy to read and easy to overfit. This notebook builds two fixes, both of which "
    "replace one tree by many: **bagging** (and its refinement, the random forest) averages many deep trees; "
    "**boosting** adds up many small ones. Fill each `____` blank in the prose and code as you work, then answer "
    "the six review questions.*")

# ============================================================================================================== #
#  PA 14.1 — Ames
# ============================================================================================================== #
pa: list = []

md(pa, r"""
# Practice Activity 14.1: Ensembles for House Prices — INSTRUCTOR SOLUTION
""")

note(pa, r"""
Each question is answered with complete, executed code and a short written answer. Everything uses the same five
folds (`KFold(5, shuffle=True, random_state=5544)`) and the same 13 numeric features, so every RMSE in the notebook
is comparable. Students' numbers will differ slightly if they choose other folds or seeds; the ordering (one tree
worst, linear regression next, ensembles clearly best) should not. Expect 25–30 minutes.
""")

md(pa, r"""
## The data

We return to the Ames housing data from Weeks 9 and 10: 2,930 homes sold in Ames, Iowa. The goal is again to
predict `SalePrice`. In Week 10 your best penalized regression had a cross-validated RMSE in the low \$30,000s
with numeric features like these. Can many trees do better?

Use the 13 numeric features and the folds defined below for every question, and report the **cross-validated
RMSE** in dollars.
""")

code(pa, r"""
import numpy as np
import pandas as pd
from plotnine import *
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import BaggingRegressor, RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import KFold, cross_val_score, GridSearchCV

ames = pd.read_csv("https://raw.githubusercontent.com/kevindavisross/data301/main/data/AmesHousing.txt", sep="\t")

features = ["Gr Liv Area", "Overall Qual", "Year Built", "Total Bsmt SF", "Garage Cars", "Lot Area", "Full Bath",
            "Bedroom AbvGr", "1st Flr SF", "TotRms AbvGrd", "Garage Area", "Year Remod/Add", "Fireplaces"]
X = ames[features].fillna(0)          # three homes have no basement or garage recorded
y = ames["SalePrice"]
folds = KFold(n_splits=5, shuffle=True, random_state=5544)

def cv_rmse(model):
    # 5-fold cross-validated RMSE, in dollars
    return -cross_val_score(model, X, y, cv=folds, scoring="neg_root_mean_squared_error").mean()

print("linear regression:", round(cv_rmse(LinearRegression())))
""")

md(pa, r"""
## 1. One tree

Fit a `DecisionTreeRegressor` with its default settings, and another with `min_samples_leaf=10`. Report the
cross-validated RMSE of each. Which is better, and how do they compare with linear regression?
""")
work(pa, r"""
tree_default = cv_rmse(DecisionTreeRegressor(random_state=1))
tree_leaf10 = cv_rmse(DecisionTreeRegressor(min_samples_leaf=10, random_state=1))
print("tree, default settings :", round(tree_default))
print("tree, min_samples_leaf=10:", round(tree_leaf10))
""")
answer(pa, r"""
The fully grown tree is the worst model so far, worse than linear regression: it has memorized the training homes.
Requiring at least 10 homes per leaf lowers the RMSE by several thousand dollars, to about the level of linear
regression. A single tree, even a tuned one, is not an improvement on the Week 10 models.
""")

md(pa, r"""
## 2. Bagging

Fit a `BaggingRegressor` of 100 default decision trees. Report its cross-validated RMSE. By how much does bagging
improve on the single default tree?
""")
work(pa, r"""
bag = cv_rmse(BaggingRegressor(DecisionTreeRegressor(), n_estimators=100, random_state=1))
print("bagging, 100 trees:", round(bag), "  improvement over one default tree:", round(tree_default - bag))
""")
answer(pa, r"""
Averaging 100 deep trees cuts the RMSE by roughly \$10,000 compared with one deep tree, and puts it well below
linear regression. The trees are the same kind as in Question 1; only the averaging is new. That is the variance
reduction from bagging.
""")

md(pa, r"""
## 3. Random forest

Fit a `RandomForestRegressor` with 100 trees, and use `GridSearchCV` to choose `max_features` from
`[1/3, 0.5, 1.0]` (the share of features considered at each split). Which value is best? What does
`max_features=1.0` correspond to?
""")
work(pa, r"""
grid_rf = GridSearchCV(RandomForestRegressor(n_estimators=100, random_state=1),
                       {"max_features": [1/3, 0.5, 1.0]}, cv=folds, scoring="neg_root_mean_squared_error")
grid_rf.fit(X, y)
rf_table = pd.DataFrame({"max_features": [round(v, 2) for v in grid_rf.cv_results_["param_max_features"]],
                         "CV RMSE": (-grid_rf.cv_results_["mean_test_score"]).round()})
print(rf_table.to_string(index=False))
print("best:", grid_rf.best_params_)
""")
answer(pa, r"""
Considering a third (or half) of the features at each split gives a lower RMSE than considering all of them.
`max_features=1.0` lets every split see every feature, which is bagging, so its RMSE matches Question 2 closely.
Restricting the features makes the trees less alike, and their average more stable.
""")

md(pa, r"""
## 4. Boosting

Fit a `GradientBoostingRegressor`. Use `GridSearchCV` to choose `learning_rate` from `[0.05, 0.1]` and
`n_estimators` from `[100, 300]`. Report the best combination and its RMSE.
""")
work(pa, r"""
grid_gb = GridSearchCV(GradientBoostingRegressor(random_state=1),
                       {"learning_rate": [0.05, 0.1], "n_estimators": [100, 300]},
                       cv=folds, scoring="neg_root_mean_squared_error")
grid_gb.fit(X, y)
gb_table = pd.DataFrame(grid_gb.cv_results_)[["param_learning_rate", "param_n_estimators", "mean_test_score"]]
gb_table["CV RMSE"] = (-gb_table.pop("mean_test_score")).round()
print(gb_table.to_string(index=False))
print("best:", grid_gb.best_params_)
""")
answer(pa, r"""
All four combinations are within about \$1,100 of each other, and three of the four beat the random forest.
The smaller learning rate needs the larger number of trees to catch up: with a learning rate of 0.05, 100 trees is
the weakest setting (slightly worse than the forest) and 300 trees is the best.
""")

md(pa, r"""
## 5. Compare, and look inside

Make one table of the cross-validated RMSE of: linear regression, the better single tree, bagging, the best random
forest, and the best boosted model. Then plot the feature importances of the best random forest. Which three
features matter most? In one or two sentences, what would you tell a colleague who asks whether ensembles are
worth using here?
""")
work(pa, r"""
summary = pd.DataFrame({"CV RMSE ($)": {
    "linear regression": cv_rmse(LinearRegression()),
    "one tree (min_samples_leaf=10)": tree_leaf10,
    "bagging, 100 trees": bag,
    "random forest, tuned": -grid_rf.best_score_,
    "gradient boosting, tuned": -grid_gb.best_score_,
}}).round()
summary
""")
work(pa, r"""
importance = (pd.DataFrame({"feature": features, "importance": grid_rf.best_estimator_.feature_importances_})
                .sort_values("importance", ascending=False))
(ggplot(importance, aes(x="reorder(feature, importance)", y="importance"))
 + geom_col(fill="#2a78d6") + coord_flip()
 + labs(title="Random forest for Ames sale prices: feature importance", x="", y="importance (sums to 1)")
 + theme_minimal() + theme(figure_size=(7, 4.2)))
""")
answer(pa, r"""
Overall quality is by far the most important feature, followed by above-ground living area and garage capacity
(year built is close behind, then the other size measures). Ensembles are worth it here if the goal is accurate
prices: the forest and the boosted model cut the typical error by roughly \$8,000–10,000 compared with linear
regression or a single tree, using the same 13 features. What is given up is a model that can be written down:
there are no coefficients to quote, only importances.
""")

PA_TITLE = "# Practice Activity 14.1: Ensembles for House Prices"

# ============================================================================================================== #
#  LAB 14 — heart attack risk
# ============================================================================================================== #
lab: list = []

md(lab, r"""
# Lab 14.1: Ensembles for Heart Attack Risk — ANSWER KEY
""")

note(lab, r"""
This key shows one complete, defensible path through the lab; it is not the only one. Students may choose a
different metric, grid or seed, and their numbers will differ by a few points. Grade the reasoning and the process
with the rubric at the end (also in `GSB5544_Lab_14_1_rubric.md`). The headline to expect: the ensembles clearly
beat a single tree, and none of them clearly beats logistic regression on 273 patients. A submission that reports
this honestly should score higher than one that declares the fanciest model the winner.
""")

md(lab, r"""
## Data and Context

In an earlier lab you used medical data to predict the likelihood of a person experiencing an exercise-induced
heart attack, with k-nearest neighbors, logistic regression and a decision tree. The hospital now asks whether
**ensembles of trees** would do better.

The dataset is the same: clinical data from patients who entered the hospital complaining of chest pain
("angina") during exercise.

* `age` : age of the patient
* `sex` : sex of the patient
* `cp` : chest pain type (0 = asymptomatic, 1 = typical angina, 2 = atypical angina, 3 = non-anginal pain)
* `trtbps` : resting blood pressure (in mm Hg)
* `chol` : cholesterol in mg/dl
* `restecg` : resting electrocardiographic results (0 = normal, 1 = ST-T wave abnormality, 2 = probable or definite left ventricular hypertrophy)
* `thalach` : maximum heart rate achieved during exercise
* `output` : the doctor's diagnosis (0 = not at risk of heart attack, 1 = at risk of heart attack)

Begin by reading in the dataset and briefly summarizing it. Treat `cp` and `restecg` as categorical.
""")

code(lab, r"""
import numpy as np
import pandas as pd
from plotnine import *

ha = pd.read_csv("https://www.dropbox.com/s/aohbr6yb9ifmc8w/heart_attack.csv?dl=1")
ha.head()
""")

work(lab, r"""
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import BaggingClassifier, RandomForestClassifier, GradientBoostingClassifier
from sklearn.compose import make_column_transformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold, GridSearchCV, cross_val_predict
from sklearn.metrics import confusion_matrix, roc_auc_score

print(ha.shape, " missing values:", int(ha.isna().sum().sum()))
print("share at risk:", round(ha["output"].mean(), 3))
print(ha.groupby("output")[["age", "trtbps", "chol", "thalach"]].mean().round(1))
print(pd.crosstab(ha["cp"], ha["output"]))

X = ha.drop(columns="output")
y = ha["output"]
encode = make_column_transformer((OneHotEncoder(handle_unknown="ignore"), ["cp", "restecg"]), remainder="passthrough")
folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=5544)
""")
answer(lab, r"""
273 patients, no missing values, 53 % at risk, so the classes are balanced. At-risk patients reach a higher maximum
heart rate and are slightly younger. Chest-pain type is strongly related to the diagnosis: most asymptomatic
patients (`cp` = 0) are not at risk, most of the others are. `cp` and `restecg` are codes, not amounts, so they are
one-hot encoded; trees need no scaling.
""")

md(lab, r"""
## Part 1: Baselines

Fit a "best" **decision tree** and a **logistic regression**, as in the earlier lab, so the ensembles have
something to beat. State the metric you will use to choose models throughout this lab, and why. Use
cross-validation.
""")
work(lab, r"""
METRIC = "roc_auc"

def tune(model, grid):
    # grid search over a pipeline: encode -> model; returns the fitted search
    search = GridSearchCV(make_pipeline(encode, model), grid, cv=folds, scoring=METRIC)
    return search.fit(X, y)

best = {}
best["decision tree"] = tune(DecisionTreeClassifier(random_state=1),
                             {"decisiontreeclassifier__max_depth": [1, 2, 3, 4, 5, None],
                              "decisiontreeclassifier__min_samples_leaf": [1, 5, 10, 20]})
best["logistic regression"] = GridSearchCV(
    make_pipeline(encode, StandardScaler(), LogisticRegression(max_iter=1000)),
    {"logisticregression__C": [0.01, 0.1, 1, 10]}, cv=folds, scoring=METRIC).fit(X, y)

for name in best:
    print(f"{name:20s} CV ROC-AUC {best[name].best_score_:.3f}   {best[name].best_params_}")
""")
answer(lab, r"""
**Metric: ROC-AUC.** The hospital has not yet said which error matters more, so the models are chosen by how well
they *rank* patients by risk, which does not depend on a threshold. The classes are balanced, so accuracy would
also be defensible; recall or precision alone would not be, until a scenario says which error is costly.
A small tree (shallow, with large leaves) is chosen over a deep one, and logistic regression is clearly ahead of it.
""")

md(lab, r"""
## Part 2: Ensembles

Fit a "best" model for each of the following methods:

* bagged decision trees
* random forest
* gradient boosting

For each one, tune at least one relevant parameter with cross-validation. You do not need to show every model you
tried, but describe your process: which parameters you tuned, over which values, and what was chosen.
""")
work(lab, r"""
best["bagged trees"] = tune(BaggingClassifier(DecisionTreeClassifier(), n_estimators=200, random_state=1),
                            {"baggingclassifier__estimator__min_samples_leaf": [1, 5, 10, 20]})
best["random forest"] = tune(RandomForestClassifier(n_estimators=200, random_state=1),
                             {"randomforestclassifier__max_features": [2, "sqrt", None],
                              "randomforestclassifier__min_samples_leaf": [1, 5, 10, 20]})
best["gradient boosting"] = tune(GradientBoostingClassifier(random_state=1),
                                 {"gradientboostingclassifier__learning_rate": [0.01, 0.05, 0.1],
                                  "gradientboostingclassifier__n_estimators": [50, 100, 200],
                                  "gradientboostingclassifier__max_depth": [1, 2, 3]})

for name in ["bagged trees", "random forest", "gradient boosting"]:
    params = {k.split("__", 1)[1]: v for k, v in best[name].best_params_.items()}
    print(f"{name:18s} CV ROC-AUC {best[name].best_score_:.3f}   {params}")
""")
answer(lab, r"""
**Process.** Every ensemble uses the same pipeline (one-hot encoding, then the model) and the same five folds.
Bagging: 200 trees, tuning the minimum leaf size of the trees. Random forest: 200 trees, tuning the number of
features tried at each split and the minimum leaf size. Gradient boosting: tuning the learning rate, the number of
trees and the depth of each tree (27 combinations). In all three, the search prefers *restrained* trees — larger
leaves for bagging and the forest, shallow trees with a small learning rate for boosting. With only 273 patients,
fully grown trees overfit even after averaging.
""")

md(lab, r"""
## Part 3: Test Metrics

For each of your five "best" models (two baselines, three ensembles), estimate each of the following test
metrics for class 1 (at risk), using cross-validation:

* Recall (or sensitivity, or true positive rate)
* Precision
* Specificity (or true negative rate)

Present them in one table, together with the metric you used for model selection.
""")
work(lab, r"""
rows = {}
for name, search in best.items():
    prob = cross_val_predict(search.best_estimator_, X, y, cv=folds, method="predict_proba")[:, 1]   # each patient predicted by a model that did not see them
    tn, fp, fn, tp = confusion_matrix(y, (prob >= 0.5).astype(int)).ravel()
    rows[name] = {"ROC-AUC": roc_auc_score(y, prob), "accuracy": (tp + tn) / len(y), "recall": tp / (tp + fn),
                  "precision": tp / (tp + fp), "specificity": tn / (tn + fp), "missed at-risk (FN)": fn, "false alarms (FP)": fp}
metrics = pd.DataFrame(rows).T
metrics.round(3)
""")
answer(lab, r"""
`cross_val_predict` gives every patient a prediction from a model fitted without them, so these are estimates of
test performance. Recall = TP/(TP + FN): of the at-risk patients, the share flagged. Precision = TP/(TP + FP): of
the flagged patients, the share truly at risk. Specificity = TN/(TN + FP): of the patients not at risk, the share
correctly cleared. The three ensembles are close to each other and two to four points better than the single
tree on ROC-AUC; logistic regression is level with the best of them, and has the highest recall. Differences of a point or two between models are
within the noise of 273 patients.
""")

md(lab, r"""
## Part 4: What drives the predictions?

Using your best random forest, report the feature importances. Which measurements matter most? Compare with what
the logistic regression (or your earlier lab) said.
""")
work(lab, r"""
forest = best["random forest"].best_estimator_
names = [n.replace("onehotencoder__", "").replace("remainder__", "") for n in forest.named_steps["columntransformer"].get_feature_names_out()]
importance = pd.DataFrame({"feature": names, "importance": forest.named_steps["randomforestclassifier"].feature_importances_})
importance["variable"] = importance["feature"].str.replace(r"_\d$", "", regex=True)       # cp_0 ... cp_3 -> cp
by_variable = importance.groupby("variable")["importance"].sum().sort_values(ascending=False)
print(by_variable.round(3))

(ggplot(importance, aes(x="reorder(feature, importance)", y="importance"))
 + geom_col(fill="#2a78d6") + coord_flip()
 + labs(title="Random forest: feature importance", x="", y="importance (sums to 1)")
 + theme_minimal() + theme(figure_size=(7, 4)))
""")
answer(lab, r"""
Chest-pain type (above all, whether the patient is asymptomatic, `cp_0`) and maximum heart rate carry most of the
importance, followed by age and sex; blood pressure, cholesterol and the ECG result matter little. This agrees
with the logistic regression, where chest-pain type and `thalach` have the largest effects. Importances say which
measurements the forest *used*, not the direction of the relationship and not what causes heart attacks.
""")

md(lab, r"""
## Discussion

Suppose you have been hired by the hospital. Each question below gives a possible reason the hospital is
interested in these models. For each one, discuss:

* which metric(s) you would use for model selection, and why;
* which of your final models you would recommend, and why;
* what score the hospital should expect for your chosen metric(s) when the model is used on future patients.

### Question 1
A patient who is sent home as "low risk" and then has a heart attack is the worst possible outcome. A false alarm
costs one extra night of monitoring.
""")
answer(lab, r"""
**Metric: recall** for the at-risk class (equivalently, few false negatives), with precision watched so the
hospital knows the price in false alarms. **Model:** the one with the highest cross-validated recall in the Part 3
table, which in this key is logistic regression (0.81, 28 at-risk patients missed out of 146); its
threshold should then be lowered below 0.5, which raises recall further at the cost of precision; that trade is worth
making here. **Expect:** recall of about 0.8 at the default threshold (the value in the table for the chosen
model), higher after lowering the threshold. No model on these seven measurements reaches a recall near 1 without
flagging most patients.
""")

md(lab, r"""
### Question 2
The hospital can offer a follow-up stress test to only 50 of every 273 patients, and wants those tests to go to the
patients most likely to be at risk.
""")
answer(lab, r"""
**Metric: ROC-AUC** (how well the model ranks patients), and precision among the top-ranked patients. The decision
is "who are the 50 highest-risk patients", so the ranking matters and the 0.5 threshold does not. **Model:** the one
with the highest cross-validated ROC-AUC; in this key that is logistic regression, with the boosted model and the
forest within a point or two. **Expect:** ROC-AUC of about 0.85: a randomly chosen at-risk patient is ranked above
a randomly chosen not-at-risk patient about 85 % of the time.
""")

md(lab, r"""
### Question 3
Cardiologists want to understand the model and be able to explain to a patient why they were flagged.
""")
answer(lab, r"""
**Metric:** still ROC-AUC or accuracy, but interpretability is now a requirement and not a tie-breaker.
**Model:** logistic regression (one coefficient per measurement, with a direction) or the small decision tree
(a short list of yes/no questions). An ensemble of 200 trees can only offer feature importances, which do not say
why *this* patient was flagged. Here nothing is lost by choosing the interpretable model: logistic regression
predicts as well as the ensembles. **Expect:** ROC-AUC of about 0.86 for logistic regression; about 0.81 for the
single tree, which is the price of the simplest explanation.
""")

md(lab, r"""
### Question 4
The hospital's analytics team asks whether it is worth replacing the logistic regression they already use with
gradient boosting.
""")
answer(lab, r"""
**Metric:** ROC-AUC (and accuracy) compared on the same folds. **Recommendation: no, not on this evidence.**
The tuned boosted model and logistic regression are within about one point of each other, which is smaller than the
fold-to-fold variation with 273 patients, and boosting costs more to tune, to explain and to maintain. Ensembles
earn their keep when there are many observations and non-linear patterns or interactions that a linear model
misses (as in the Ames prices in PA 14.1); here there is no sign of that. **Expect:** about the same score either
way, ROC-AUC near 0.85. Worth revisiting if the hospital collects several thousand patients or more measurements.
""")

md(lab, r"""
---
## Rubric (20 points)

| Criterion | Full credit | Points |
|---|---|---|
| **Data preparation and summary** | Data read and briefly summarized (size, class balance, at least one relationship with `output`); `cp` and `restecg` treated as categorical inside a pipeline | 2 |
| **Baselines** | A tuned decision tree and a logistic regression, cross-validated; a selection metric named and justified | 3 |
| **Bagged trees** | Fitted in a pipeline, at least one parameter tuned by cross-validation, process described | 2 |
| **Random forest** | Fitted in a pipeline, at least one parameter tuned (for example `max_features` or `min_samples_leaf`), process described | 2 |
| **Gradient boosting** | Fitted in a pipeline, at least one parameter tuned (for example `learning_rate`, `n_estimators` or `max_depth`), process described | 2 |
| **Test metrics** | Recall, precision and specificity for class 1 for every final model, estimated with cross-validation (not on training rows), in one table, read correctly | 3 |
| **Feature importance** | Importances reported from the forest and interpreted, with a comparison to the logistic regression or the earlier lab; not read as causal | 1 |
| **Discussion** | Four questions, 1 point each: metric matches the scenario, a model is recommended for a stated reason, and an expected score is given from the student's own table | 4 |
| **Communication** | Notebook runs top to bottom; written answers are in sentences; only relevant output is shown | 1 |

**Partial credit.** Half the points of a row when the work is present but one required element is missing (for
example, a model fitted but not tuned, or metrics computed on the training data). Do not deduct for numbers that
differ from this key; do deduct for conclusions the student's own numbers do not support (for example,
recommending boosting as "clearly best" when it is tied with logistic regression).
""")

LAB_TITLE = "# Lab 14.1: Ensembles for Heart Attack Risk"


def lab_student(cells: list) -> list:
    # the rubric is the last cell of the key; students get a short "what to submit" note instead
    out = [c for c in cells if not c["source"].startswith("---\n## Rubric")]
    md(out, r"""
---
## What to submit

Your completed notebook, rendered to HTML or PDF, with all code run. Written answers should be in complete
sentences. You will be graded on your process and reasoning as much as on your final numbers: say what you tried,
what you chose, and why.
""")
    return out


def main() -> None:
    run = "--no-exec" not in sys.argv
    stem = WEEK / "GSB5544_Topic_14_1_Bagging_and_Boosting"
    save(stem.with_name(stem.name + "-empty.ipynb"), student(t, TOPIC_TITLE, "**Your answer:** *(one or two sentences — replace this line)*"))
    save(stem.with_name(stem.name + "-solution.ipynb"), solution(t))

    stem_pa = WEEK / "GSB5544_PA_14_1_Ensembles_for_House_Prices"
    save(stem_pa.with_suffix(".ipynb"), student(pa, PA_TITLE))
    save(stem_pa.with_name(stem_pa.name + "-solution.ipynb"), solution(pa))

    stem_lab = WEEK / "GSB5544_Lab_14_1_Ensembles_for_Heart_Attack_Risk"
    save(stem_lab.with_suffix(".ipynb"), student(lab_student(lab), LAB_TITLE, "*Write your answer here.*"))
    key = WEEK / "instructor" / (stem_lab.name + "-answer_key.ipynb")
    save(key, solution(lab))

    if run:
        execute(stem.with_name(stem.name + "-solution.ipynb"))
        execute(stem_pa.with_name(stem_pa.name + "-solution.ipynb"))
        execute(key)


if __name__ == "__main__":
    main()
