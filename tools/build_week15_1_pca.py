#!/usr/bin/env python3
r"""Generate the Week 15, part 1 notebooks (principal component analysis): topic, practice activity, lab, lab answer key.

Usage:  python3 tools/build_week15_1_pca.py            # write everything and execute the three solution notebooks
        python3 tools/build_week15_1_pca.py --no-exec  # write without executing

Level: the course textbook (ds-ml-with-python.github.io/Course-Textbook) has no PCA chapter, so this week is written
at the level of its modeling chapters: no matrix notation (a component is "a weighted sum of standardized
variables"), scikit-learn pipelines, cross-validation, a practice activity of six short questions.

Data (all already used in the course, read live):
  Topic 15.1  Olympic men's all-around gymnastics (Topic 3.2, distances)   six event scores
  PA 15.1     Palmer penguins (Topic 11.1)                                  four body measurements, species
  Lab 15.1    Ames housing (Weeks 9, 10 and PA 14.1)                        36 numeric features, SalePrice

Files written to assignments/practice_activities/week_15/:
  GSB5544_Topic_15_1_Principal_Component_Analysis-empty.ipynb / -solution.ipynb
  GSB5544_PA_15_1_PCA_for_Penguins.ipynb / -solution.ipynb
  GSB5544_Lab_15_1_Summarizing_Houses_with_Principal_Components.ipynb
  instructor/GSB5544_Lab_15_1_Summarizing_Houses_with_Principal_Components-answer_key.ipynb   (instructor/ is gitignored)
The rubric and the quiz are written by the per-quiz scripts (tools/build_quiz_14_1.py, build_quiz_14_2.py, build_quiz_15_1.py).
"""

from __future__ import annotations

import sys

from nb_common import ROOT, SITE, answer, code, execute, md, note, save, solution, student, work

WEEK = ROOT / "assignments" / "practice_activities" / "week_15"

# ============================================================================================================== #
#  TOPIC 15.1
# ============================================================================================================== #
t: list = []

md(t, r"""
# GSB 5544 — Topic 15.1: Principal Component Analysis — Fewer Columns, Most of the Information — SOLUTION
*Six columns that all measure nearly the same thing are hard to plot and awkward to model. Principal component
analysis (PCA) replaces them with a few new columns, each a weighted sum of the old ones, chosen so that the first
few keep as much of the variation as possible.*

**Definition key:** bold completions in the prose match the `____` blanks in the student notebook.
""")

note(t, r"""
Run of show (about 50 minutes): Part 1 (5 min) — ask "if you had to rank these gymnasts with one number, what
would you compute?" before any PCA. Part 2 (12 min) is the whole idea in two variables: sum and difference. Parts
3–5 (20 min) are the three outputs students must be able to read: variance explained, loadings, scores. Part 6
(5 min), Part 7 (8 min). There is no matrix notation anywhere, on purpose; "a weighted sum of standardized
variables" is all a component needs to be at this level. The course textbook has no PCA chapter, so this notebook
is the reading. PA 15.1 repeats the workflow on the penguins (where standardizing matters a great deal); Lab 15.1 on
the Ames numeric features.
""")

md(t, r"""
## The plan

| | | tools |
|---|---|---|
| **1. Too many similar columns** | six event scores, all correlated | `.corr()` |
| **2. The idea in two variables** | a sum and a difference; variance $1 + r$ and $1 - r$ | arithmetic, `StandardScaler` |
| **3. PCA on all six** | how much of the variation each component keeps | `PCA`, `explained_variance_ratio_` |
| **4. Loadings** | the weights: what each component *means* | `components_` |
| **5. Scores** | each gymnast's value on the new columns | `.transform` |
| **6. Why standardize first** | units decide the answer otherwise | `make_pipeline(StandardScaler(), PCA())` |
| **7. How many components, and PCA before a model** | a tuning parameter like any other | `PCA(n_components=k)` in a pipeline |
| **8. Review questions** | | |

**Data:** the men's all-around gymnastics results from four Olympic Games (2008–2020), used in Topic 3.2 to
measure distances between gymnasts. Each row is one gymnast's performance in the qualification round or the final,
with a score on each of six events. `Points` is the total.

PCA is **unsupervised**: there is no target. It looks only at the explanatory variables.
""")

code(t, r"""
import numpy as np
import pandas as pd
from plotnine import *
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline

events = ["Floor Exercise", "Horse Vault", "Parallel Bars", "Horizontal Bar", "Rings", "Pommelled Horse"]

gym = pd.read_csv("https://raw.githubusercontent.com/mshsu/probasets/refs/heads/main/data/OlympicAllAround.csv")
gym = gym.dropna(subset=events)                     # gymnasts who did not compete on every event
gym = gym[(gym[events] > 5).all(axis=1)]            # drop the few performances with an abandoned routine (score under 5)
gym = gym.reset_index(drop=True)

print(len(gym), "performances")
gym[["Gymnast", "NOC", "Year", "Round", "Points"] + events].head()
""")

# ------------------------------------------------------------------------------------------------------------ 1
md(t, r"""
---
## 1. Too many similar columns
""")

code(t, r"""
gym[events].corr().round(2)
""")

md(t, r"""
Every pair of events is positively correlated: a gymnast who scores well on one event tends to score well on the
others. The six columns are, to a large extent, six measurements of one thing. That is **redundancy**, and it is
what PCA exploits. If the columns were unrelated to each other, there would be nothing to compress.
""")

# ------------------------------------------------------------------------------------------------------------ 2
md(t, r"""
---
## 2. The idea in two variables

Take two events and standardize them: $z = (x - \text{mean})/\text{SD}$, so each has mean 0 and variance 1. Call
their correlation $r$.

A **principal component** is a new variable made as a «weighted sum» of the standardized ones:

$$\text{PC} = a_1z_1 + a_2z_2, \qquad a_1^2 + a_2^2 = 1.$$

The weights $a_1, a_2$ are called **loadings**. The condition $a_1^2 + a_2^2 = 1$ fixes their overall size, so that
a component cannot gain variance just by using bigger weights.

PCA chooses the weights so that the **first** component has the «largest» possible variance. With two standardized
variables that are positively correlated, the answer is always the same two components:

$$\text{PC1} = \frac{z_1 + z_2}{\sqrt 2}\ \ (\text{a sum}), \qquad\qquad \text{PC2} = \frac{z_2 - z_1}{\sqrt 2}\ \ (\text{a difference}).$$

| | meaning | variance |
|---|---|---|
| PC1 | "good at both" — overall level | $1 + r$ |
| PC2 | "better at one than the other" — the contrast | $1 - r$ |

The two variances add up to 2, the total variance of the two standardized variables: nothing is lost, the
variation is only **re-divided**. PC1's share is $(1 + r)/2$. The more correlated the two variables, the more of
the variation the sum carries and the less is left for the difference. And PC1 and PC2 are uncorrelated with each
other: the new columns do not repeat each other's information.
""")

code(t, r"""
pair = ["Floor Exercise", "Horse Vault"]
Z = pd.DataFrame(StandardScaler().fit_transform(gym[pair]), columns=["z1", "z2"])
r = Z["z1"].corr(Z["z2"])

Z["PC1"] = (Z["z1"] «+» Z["z2"]) / np.sqrt(2)          # the sum
Z["PC2"] = (Z["z2"] «-» Z["z1"]) / np.sqrt(2)          # the difference

print(f"correlation r = {r:.3f}")
print(f"variance of PC1 = {Z['PC1'].var(ddof=0):.3f}   (1 + r = {1 + r:.3f})")
print(f"variance of PC2 = {Z['PC2'].var(ddof=0):.3f}   (1 - r = {1 - r:.3f})")
print(f"share of the variation in PC1 = {(1 + r) / 2:.3f}")
print(f"correlation between PC1 and PC2 = {Z['PC1'].corr(Z['PC2']):.3f}")
""")

code(t, r"""
(ggplot(Z, aes(x="z1", y="z2"))
 + geom_point(alpha=0.5, color="#52514e")
 + geom_abline(slope=1, intercept=0, color="#2a78d6", size=1.2)
 + geom_abline(slope=-1, intercept=0, color="#eb6834", size=1.2, linetype="dashed")
 + annotate("text", x=2.2, y=2.7, label="PC1: the sum", color="#2a78d6", ha="right", size=11)
 + annotate("text", x=-2.2, y=2.7, label="PC2: the difference", color="#eb6834", ha="left", size=11)
 + coord_fixed(xlim=(-3.2, 3.2), ylim=(-3.2, 3.2))
 + labs(title="Two standardized scores, two principal components",
        x="Floor Exercise (standardized)", y="Horse Vault (standardized)")
 + theme_minimal() + theme(figure_size=(5.6, 5.6)))
""")

md(t, r"""
In the picture, PC1 is the direction along which the cloud is longest and PC2 the direction across it. Each
gymnast's PC1 value is their position along the solid line; their PC2 value is how far they sit to one side of it.
""")

# ------------------------------------------------------------------------------------------------------------ 3
md(t, r"""
---
## 3. PCA on all six events

With six variables the recipe is the same, repeated:

1. Standardize every variable.
2. **PC1** = the weighted sum with the largest variance (weights' squares add to 1).
3. **PC2** = the weighted sum with the largest variance among those «uncorrelated» with PC1.
4. Continue. Six variables give six components, with variances in decreasing order.

The six variances add up to 6 (one for each standardized variable). The **proportion of variance explained** by a
component is its variance divided by that total:

$$\text{PVE}_k = \frac{\text{variance of PC}_k}{\text{number of variables}}.$$

In scikit-learn, standardizing and PCA go in one pipeline.
""")

code(t, r"""
scale_then_pca = make_pipeline(«StandardScaler»(), «PCA»())
scale_then_pca.fit(gym[events])
pca = scale_then_pca.named_steps["pca"]

labels = [f"PC{k}" for k in range(1, 7)]
variance = pd.DataFrame({"variance": pca.explained_variance_,
                         "proportion explained": pca.«explained_variance_ratio_»}, index=labels)
variance["cumulative"] = variance["proportion explained"].cumsum()
variance.round(3)
""")

code(t, r"""
(ggplot(variance.reset_index(names="component"), aes(x="component", y="proportion explained", group=1))
 + geom_col(fill="#2a78d6") + geom_line(aes(y="cumulative"), color="#52514e") + geom_point(aes(y="cumulative"), color="#52514e", size=3)
 + scale_y_continuous(labels=lambda v: [f"{100 * x:.0f}%" for x in v], limits=(0, 1.02))
 + labs(title="Scree plot: variance explained by each component", subtitle="Bars: each component. Line: cumulative.",
        x="", y="share of total variance")
 + theme_minimal() + theme(figure_size=(7, 4)))
""")

md(t, r"""
The first component alone holds well over half of the variation in the six scores. The others are each small and
roughly equal. A plot of the proportions in order is called a **scree plot**; the place where it stops dropping
steeply (the "elbow") suggests how many components are worth keeping — here, after the first.
""")

# ------------------------------------------------------------------------------------------------------------ 4
md(t, r"""
---
## 4. Loadings: what does each component mean?

`pca.components_` holds the weights. Each **column** below is one component; each **row** says how much that event
contributes to it.
""")

code(t, r"""
loadings = pd.DataFrame(pca.«components_».T, index=events, columns=labels)
print("sum of squared loadings in each component:", (loadings**2).sum().round(3).tolist())
loadings.iloc[:, :3].round(2)
""")

md(t, r"""
**Reading the table.**

- **PC1**: all six loadings are positive and about equal (close to 0.4). PC1 is, up to a constant, the «average» of
  the six standardized scores: **overall ability**.
- **PC2**: positive on vault and floor, negative on parallel bars and pommel horse. PC2 is a **contrast**: gymnasts
  whose strength is the power events (running and jumping) against those whose strength is the swing-and-support
  events. It says nothing about how good the gymnast is overall; PC1 already took that.
- From PC3 on, each component mostly isolates one event and explains little.

Two cautions. The **sign** of a component is arbitrary: multiplying every loading in a column by −1 gives an
equally valid component, so "high PC2" may mean the opposite in another software or data set. And naming a
component is an interpretation by the analyst, not an output of the method.
""")

# ------------------------------------------------------------------------------------------------------------ 5
md(t, r"""
---
## 5. Scores: each gymnast on the new columns

A gymnast's **score** on a component is the weighted sum itself: their six standardized event scores multiplied by
the loadings and added up. `.transform` computes all of them.
""")

code(t, r"""
scores = pd.DataFrame(scale_then_pca.«transform»(gym[events]), columns=labels)
gym_pc = pd.concat([gym[["Gymnast", "NOC", "Year", "Round", "Points"] + events], scores[["PC1", "PC2"]]], axis=1)

# by hand for the first gymnast: standardize, multiply by the PC1 loadings, add
z_first = (gym[events].iloc[0] - gym[events].mean()) / gym[events].std(ddof=0)
print("first gymnast's PC1 score by hand:", round((z_first * loadings["PC1"]).sum(), 3), "  from .transform:", round(scores["PC1"].iloc[0], 3))
print("correlation between PC1 and total Points:", round(gym_pc["PC1"].corr(gym_pc["Points"]), 3))
""")

code(t, r"""
ends = pd.concat([gym_pc.nsmallest(2, "PC2"), gym_pc.nlargest(2, "PC2"), gym_pc.nlargest(1, "PC1")])

(ggplot(gym_pc, aes(x="PC1", y="PC2"))
 + geom_hline(yintercept=0, color="#c3c2b7") + geom_vline(xintercept=0, color="#c3c2b7")
 + geom_point(aes(color="Round"), alpha=0.7, size=2)
 + geom_text(ends, aes(label="Gymnast"), size=8, nudge_y=0.22)
 + scale_color_manual(values={"Final": "#eb6834", "Qualification": "#2a78d6"})
 + labs(title="Six event scores in two dimensions",
        x="PC1: overall ability", y="PC2: vault and floor (up) vs parallel bars and pommel horse (down)")
 + theme_minimal() + theme(figure_size=(8, 5), legend_position="top"))
""")

code(t, r"""
ends[["Gymnast", "Year", "Points"] + events + ["PC1", "PC2"]].round(2)
""")

md(t, r"""
PC1 is almost perfectly correlated with the official total: PCA has rediscovered "add up the events" from the
correlations alone. The gymnasts at the top of the plot have a high vault or floor score and a comparatively low
score on parallel bars or pommel horse; those at the bottom, the reverse. The best all-around performance in the
data (far right) sits near 0 on PC2: strong everywhere, with no particular lean. Qualification and final
performances overlap completely, so the round is not something these two components pick up.

Six columns have become two, and a plot that was impossible in six dimensions is now one picture.
""")

# ------------------------------------------------------------------------------------------------------------ 6
md(t, r"""
---
## 6. Why standardize first?

PCA looks for variance, and variance depends on **units**. A variable recorded in large numbers has a large
variance and will dominate the first component for that reason alone. The six events here are all scored on the
same scale, so to see the problem, suppose one event had been recorded out of 170 points instead of 17:
""")

code(t, r"""
rescaled = gym[events].copy()
rescaled["Rings"] = rescaled["Rings"] * 10              # the same information, in different units

unscaled = PCA().fit(rescaled)                          # no StandardScaler
print("PC1's share of the variance, without standardizing:", round(unscaled.explained_variance_ratio_[0], 3))
print(pd.Series(unscaled.components_[0], index=events).round(2).to_string())
""")

md(t, r"""
Without standardizing, PC1 is simply the rings score: nothing about gymnastics changed, only the units.
Standardize unless every variable is already in the same units **and** you want variables with more spread to count
for more. Putting `StandardScaler()` before `PCA()` in a pipeline also means the means and standard deviations are
learned from the training data only.
""")

# ------------------------------------------------------------------------------------------------------------ 7
md(t, r"""
---
## 7. How many components? And PCA before a model

**For describing data,** common choices are: keep enough components to reach a cumulative proportion of about
80–90 %; or stop at the elbow of the scree plot; or keep two because two can be plotted. There is no single correct
number.

**For prediction,** the number of components is a «tuning parameter», chosen by cross-validation like $k$ in KNN
or $\alpha$ in ridge. PCA becomes a step in the pipeline, between the scaler and the model:

`make_pipeline(StandardScaler(), PCA(n_components=k), model)`

Because the step is inside the pipeline, the components are recomputed from the training folds each time and the
held-out fold is never used to build them.

A small example: predict a gymnast's total `Points` from the event scores, using a linear regression on the first
$k$ components.
""")

code(t, r"""
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, GridSearchCV

pipeline = make_pipeline(StandardScaler(), PCA(), LinearRegression())
search = GridSearchCV(pipeline, {"pca__«n_components»": [1, 2, 3, 4, 5, 6]}, scoring="neg_root_mean_squared_error",
                      cv=KFold(n_splits=5, shuffle=True, random_state=5544))
search.fit(gym[events], gym["Points"])

print("standard deviation of Points:", round(gym["Points"].std(), 2))
pd.DataFrame({"components kept": [1, 2, 3, 4, 5, 6], "CV RMSE (points)": (-search.cv_results_["mean_test_score"]).round(3)})
""")

md(t, r"""
One component already predicts the total to within a small fraction of a point, against a standard deviation of
several points: PC1 really is "overall ability". Each further component removes a little more error, and with all
six the error is zero, because six components contain exactly the same information as the six events (and the total
is their sum). Keeping every component is the same as not doing PCA.

This example is unusually kind to PCA, because the target is built from the same six columns. In general PCA
helps a model only by discarding low-variance directions that are mostly noise, and it is not guaranteed to help:
PCA never looks at the target, so a direction with little variance can still be the one that predicts it. PA 15.1
has an example of exactly that.
""")

# ------------------------------------------------------------------------------------------------------------ 8
md(t, r"""
---
## 8. Review questions
""")

md(t, r"""**Q1.** Two standardized variables have correlation 0.6. What are the variances of their two principal components, and what share of the variation does PC1 hold?""")
answer(t, r"""
$1 + r = 1.6$ and $1 - r = 0.4$. PC1 holds $1.6/2 = 80\,\%$.
""")

md(t, r"""**Q2.** A PCA of five standardized variables has proportions of variance explained 0.50, 0.25, 0.15, 0.07, 0.03. How many components are needed to keep at least 85 % of the variation?""")
answer(t, r"""
Three: the cumulative proportions are 0.50, 0.75, 0.90, and 0.90 is the first to reach 0.85.
""")

md(t, r"""**Q3.** A gymnast's standardized scores on two events are 1.0 and −0.5, and a component's loadings on them are 0.6 and 0.8. What is the gymnast's score on that component?""")
answer(t, r"""
$0.6 \times 1.0 + 0.8 \times (-0.5) = 0.2$.
""")

md(t, r"""**Q4.** All the loadings of PC1 are positive and about equal. One loading of PC2 is large and positive, another large and negative, and the rest are near 0. Describe the two components in words.""")
answer(t, r"""
PC1 is an overall level (roughly the average of the standardized variables). PC2 is a contrast between the two
variables with large loadings: high for cases that are high on the first and low on the second.
""")

md(t, r"""**Q5.** Why standardize before PCA, and where in a modeling workflow should PCA be fitted?""")
answer(t, r"""
PCA maximizes variance, which depends on units; without standardizing, the variable with the largest numbers
dominates. PCA belongs inside the pipeline (scaler, then PCA, then the model), so it is fitted on training data
only.
""")

md(t, r"""**Q6.** PCA is called *unsupervised*. What does that mean, and what is one consequence when PCA is used before a regression?""")
answer(t, r"""
It uses only the explanatory variables and never sees the target. The components that hold the most variance are
therefore not guaranteed to be the ones that predict the target best, so PCA can help, do nothing or hurt; cross-
validation decides.
""")

md(t, r"""
---
## The lines to keep

| | |
|---|---|
| **Component** | a weighted sum of standardized variables; the weights (loadings) have squares adding to 1 |
| **Order** | PC1 has the largest variance; each later one has the largest variance while uncorrelated with the earlier ones |
| **Two variables** | PC1 = sum, variance $1 + r$; PC2 = difference, variance $1 - r$ |
| **Fit** | `scale_then_pca = make_pipeline(StandardScaler(), PCA()).fit(X)`; `pca = scale_then_pca.named_steps["pca"]` |
| **Variance explained** | `pca.explained_variance_ratio_`, `.cumsum()`; scree plot |
| **Loadings** | `pd.DataFrame(pca.components_.T, index=columns)`; sign is arbitrary |
| **Scores** | `scale_then_pca.transform(X)` |
| **Before a model** | `make_pipeline(StandardScaler(), PCA(n_components=k), model)`; tune `pca__n_components` with `GridSearchCV` |

Course site: [SITE_URL](SITE_URL).
""".replace("SITE_URL", SITE))

TOPIC_TITLE = (
    "# GSB 5544 — Topic 15.1: Principal Component Analysis — Fewer Columns, Most of the Information  \n"
    "*Six columns that all measure nearly the same thing are hard to plot and awkward to model. Principal component "
    "analysis (PCA) replaces them with a few new columns, each a weighted sum of the old ones, chosen so that the "
    "first few keep as much of the variation as possible. Fill each `____` blank in the prose and code as you work, "
    "then answer the six review questions.*")

# ============================================================================================================== #
#  PA 15.1 — penguins
# ============================================================================================================== #
pa: list = []

md(pa, r"""
# Practice Activity 15.1: PCA for Penguins — INSTRUCTOR SOLUTION
""")

note(pa, r"""
Each question is answered with complete, executed code and a short written answer. PCA has no random element, so
students' numbers for Questions 1–5 should match these exactly (signs of loadings and scores may be flipped;
that is not an error). Question 6 depends on the folds. Expect 25–30 minutes. The point of Question 2 is the
shock of seeing one variable take 99.99 % of the variance.
""")

md(pa, r"""
## The data

The Palmer penguins from Topic 11.1: 342 penguins of three species with four body measurements — bill length and
bill depth (mm), flipper length (mm) and body mass (g). In this activity the four measurements are the variables;
`species` is used only to color a plot and, in the last question, as a target.
""")

code(pa, r"""
try:
    import palmerpenguins
except ImportError:                       # Colab does not have it; one-time install
    import subprocess, sys
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "palmerpenguins"], check=True)
    import palmerpenguins

import numpy as np
import pandas as pd
from plotnine import *
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline

measurements = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]
penguins = palmerpenguins.load_penguins().dropna(subset=measurements).reset_index(drop=True)
print(len(penguins), "penguins")
penguins[["species"] + measurements].head()
""")

md(pa, r"""
## 1. Are the measurements redundant?

Compute the correlation matrix and the standard deviation of the four measurements. Which pair is most strongly
correlated? Which measurement has by far the largest standard deviation, and why?
""")
work(pa, r"""
print(penguins[measurements].corr().round(2))
print()
print(penguins[measurements].std().round(1))
""")
answer(pa, r"""
Flipper length and body mass are the most strongly correlated (0.87): bigger penguins have longer flippers. Body
mass has a standard deviation of about 800, against 2 to 14 for the others, only because it is recorded in grams
while the others are in millimeters.
""")

md(pa, r"""
## 2. PCA without standardizing

Fit `PCA()` directly to the four measurements (no scaling). Report the proportion of variance explained by each
component and the loadings of PC1. What has gone wrong?
""")
work(pa, r"""
raw = PCA().fit(penguins[measurements])
print("proportion of variance:", raw.explained_variance_ratio_.round(4))
print("PC1 loadings:")
print(pd.Series(raw.components_[0], index=measurements).round(3))
""")
answer(pa, r"""
PC1 "explains" 99.99 % of the variance and its loading is 1.0 on body mass and about 0 on everything else: PC1 is
body mass. PCA has not found structure; it has found the variable with the largest numbers. Measuring mass in
kilograms would give a completely different answer, which is the sign that the analysis is about units and not
about penguins.
""")

md(pa, r"""
## 3. PCA after standardizing

Now fit a pipeline of `StandardScaler()` and `PCA()`. Report the proportion of variance explained and the
cumulative proportion. How many components are needed to keep at least 85 % of the variation?
""")
work(pa, r"""
scale_then_pca = make_pipeline(StandardScaler(), PCA()).fit(penguins[measurements])
pca = scale_then_pca.named_steps["pca"]
labels = ["PC1", "PC2", "PC3", "PC4"]
variance = pd.DataFrame({"proportion explained": pca.explained_variance_ratio_}, index=labels)
variance["cumulative"] = variance["proportion explained"].cumsum()
variance.round(3)
""")
answer(pa, r"""
PC1 holds about 69 % and PC2 about 19 %, so two components keep about 88 % of the variation in the four
measurements: two are enough to pass 85 %.
""")

md(pa, r"""
## 4. Loadings

Make a table of the loadings of PC1 and PC2. Give each component a short name and justify it from the loadings.
""")
work(pa, r"""
loadings = pd.DataFrame(pca.components_.T, index=measurements, columns=labels)
loadings[["PC1", "PC2"]].round(2)
""")
answer(pa, r"""
**PC1: body size, with a twist.** Flipper length, body mass and bill length load positively (about 0.5 to 0.6):
bigger penguins score higher. Bill depth loads *negatively* (about −0.4), because the largest species has the
shallowest bill. **PC2: bill size.** Bill length and especially bill depth load strongly (0.6 and 0.8), flipper
length and body mass hardly at all: PC2 separates penguins with long, deep bills from the rest, at a given body
size. (If your signs are all reversed, the interpretation is the same with "high" and "low" swapped.)
""")

md(pa, r"""
## 5. Scores

Compute every penguin's scores on PC1 and PC2 and make a scatterplot of PC2 against PC1, colored by species.
Which species does PC1 separate from the other two? What does PC2 add?
""")
work(pa, r"""
scores = pd.DataFrame(scale_then_pca.transform(penguins[measurements]), columns=labels)
plot_data = pd.concat([penguins[["species"]], scores[["PC1", "PC2"]]], axis=1)

(ggplot(plot_data, aes(x="PC1", y="PC2", color="species", shape="species"))
 + geom_point(alpha=0.75, size=2.2)
 + scale_color_manual(values={"Adelie": "#2a78d6", "Chinstrap": "#eb6834", "Gentoo": "#1baf7a"})
 + labs(title="342 penguins on their first two principal components",
        x="PC1 (69% of the variation): body size", y="PC2 (19%): bill size")
 + theme_minimal() + theme(figure_size=(7.5, 4.8)))
""")
answer(pa, r"""
PC1 separates the Gentoo penguins (large bodies, long flippers, shallow bills; far right) from the Adelie and
Chinstrap, which overlap on PC1. PC2 then pulls most Chinstraps (longer, deeper bills for their size) above most
Adelies, though those two still overlap. PCA never saw the species labels; the groups show up because species is
the main source of variation in these measurements.
""")

md(pa, r"""
## 6. PCA before a model

Predict `species` with a 5-nearest-neighbors classifier on the first $k$ principal components, for $k$ = 1, 2, 3,
4. Use a pipeline (scaler, PCA, KNN) and `GridSearchCV` with 5-fold cross-validation. How many components would you
keep? Did reducing the number of columns help?
""")
work(pa, r"""
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import StratifiedKFold, GridSearchCV

search = GridSearchCV(make_pipeline(StandardScaler(), PCA(), KNeighborsClassifier(n_neighbors=5)),
                      {"pca__n_components": [1, 2, 3, 4]}, scoring="accuracy",
                      cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=5544))
search.fit(penguins[measurements], penguins["species"])
pd.DataFrame({"components kept": [1, 2, 3, 4], "CV accuracy": search.cv_results_["mean_test_score"].round(3)})
""")
answer(pa, r"""
Three components: accuracy is about 0.88 with one or two components and about 0.98 with three or four. The third
component explains only about 9 % of the variance, yet it is what separates Adelie from Chinstrap. Reducing from
four columns to three costs nothing; reducing to two costs ten points of accuracy. The lesson: a component with
little variance can still matter for prediction, because PCA chooses components without looking at the target.
With only four measurements there is little to gain from PCA here; its use was the picture in Question 5.
""")

PA_TITLE = "# Practice Activity 15.1: PCA for Penguins"

# ============================================================================================================== #
#  LAB 15 — Ames
# ============================================================================================================== #
lab: list = []

md(lab, r"""
# Lab 15.1: Summarizing Houses with Principal Components — ANSWER KEY
""")

note(lab, r"""
One complete, defensible path through the lab. PCA itself has no random element, so Parts 1–3 should match this key
closely (signs of loadings may be flipped, and students who drop rows with missing values instead of imputing will
differ slightly). Part 4 depends on folds and grids. Grade with the rubric at the end (also in
`GSB5544_Lab_15_1_rubric.md`). The headline to expect: PC1 is a clear "size, quality and newness" index, but
principal components regression does not beat regression on the original variables. A submission that says so
plainly should score higher than one that claims PCA improved the predictions.
""")

md(lab, r"""
## Data and Context

You have worked with the Ames housing data since Week 9: 2,930 homes sold in Ames, Iowa, with about 80 recorded
characteristics and the sale price. Many of the numeric characteristics measure overlapping things — living area,
first-floor area, basement area, number of rooms, garage area, garage capacity.

A real-estate analytics firm has asked you two questions:

1. Can the numeric characteristics of a home be summarized by a small number of indexes?
2. Do those indexes predict `SalePrice` as well as the original characteristics?

Use the **36 numeric explanatory variables** selected below (every numeric column except the two identifiers and
the sale price). Some have missing values; decide how to handle them and say what you did.
""")

code(lab, r"""
import numpy as np
import pandas as pd
from plotnine import *

ames = pd.read_csv("https://raw.githubusercontent.com/kevindavisross/data301/main/data/AmesHousing.txt", sep="\t")

X = ames.select_dtypes("number").drop(columns=["Order", "PID", "SalePrice"])
y = ames["SalePrice"]
print(X.shape)
""")

md(lab, r"""
## Part 1: Explore

Briefly summarize the 36 variables. How many values are missing, and in which columns? Which pairs of variables
are most strongly correlated? Explain why this data set is a reasonable candidate for PCA.
""")
work(lab, r"""
missing = X.isna().sum()
print("missing values:", int(missing.sum()), "in", int((missing > 0).sum()), "columns")
print(missing[missing > 0].sort_values(ascending=False).head(4).to_string())

corr = X.corr()
pairs = (corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1)).stack().dropna()      # each pair once
             .rename("correlation").sort_values(key=abs, ascending=False))
print("\nmost strongly correlated pairs:")
print(pairs.head(8).round(2).to_string())
print("\npairs with |correlation| above 0.5:", int((pairs.abs() > 0.5).sum()), "of", len(pairs))
""")
answer(lab, r"""
There are a few hundred missing values, almost all in `Lot Frontage` and `Garage Yr Blt` (homes with no recorded
frontage or no garage); they are replaced by the column median inside the pipeline, so no homes are dropped and the
medians come from training data only. Several pairs are close to duplicates: garage capacity and garage area,
living area and number of rooms, basement area and first-floor area, year built and garage year built. In all, 28
pairs have a correlation above 0.5 in absolute value. The variables are also in very different units (square feet, years, counts,
dollars), so they must be standardized. Redundant, differently-scaled numeric variables are exactly the case PCA is
for.
""")

md(lab, r"""
## Part 2: Principal components

Run a PCA on the standardized variables. Report the proportion of variance explained by the first ten components
and the cumulative proportion, and make a scree plot. How many components are needed to keep 80 % of the variation?
90 %? Is there a clear elbow?
""")
work(lab, r"""
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline

prepare_then_pca = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), PCA()).fit(X)
pca = prepare_then_pca.named_steps["pca"]
labels = [f"PC{k}" for k in range(1, X.shape[1] + 1)]

variance = pd.DataFrame({"component": range(1, X.shape[1] + 1), "proportion explained": pca.explained_variance_ratio_})
variance["cumulative"] = variance["proportion explained"].cumsum()
print(variance.head(10).round(3).to_string(index=False))
for target in (0.80, 0.90):
    print(f"components needed for {target:.0%}:", int((variance["cumulative"] >= target).idxmax()) + 1)
""")
work(lab, r"""
(ggplot(variance, aes(x="component", y="proportion explained"))
 + geom_col(fill="#2a78d6") + geom_line(aes(y="cumulative"), color="#52514e") + geom_point(aes(y="cumulative"), color="#52514e", size=1.5)
 + geom_hline(yintercept=[0.8, 0.9], linetype="dotted")
 + scale_y_continuous(labels=lambda v: [f"{100 * x:.0f}%" for x in v])
 + labs(title="Ames numeric variables: scree plot", subtitle="Bars: each component. Line: cumulative. Dotted: 80% and 90%.",
        x="principal component", y="share of total variance")
 + theme_minimal() + theme(figure_size=(8, 4)))
""")
answer(lab, r"""
PC1 holds about 20 % of the variation and PC2 about 9 %; after that each component holds 3–7 %. There is an elbow
after the first component (and a smaller one after the second), but the tail is long: it takes 18 components
to reach 80 % and 23 to reach 90 %. So the 36 variables cannot be reduced to two or three indexes without
losing most of the variation. One strong shared dimension exists; much of the rest is specific to individual
variables (pool area, porch areas, month sold).
""")

md(lab, r"""
## Part 3: Interpret

Report the largest loadings (in absolute value) of PC1 and of PC2 and give each component a name. Then compute the
homes' scores, plot PC2 against PC1 colored by `Overall Qual`, and report the correlation between PC1 and
`SalePrice`.
""")
work(lab, r"""
loadings = pd.DataFrame(pca.components_.T, index=X.columns, columns=labels)
for pc in ["PC1", "PC2"]:
    print(pc, "largest loadings:")
    print(loadings[pc].sort_values(key=abs, ascending=False).head(8).round(2).to_string(), "\n")

scores = pd.DataFrame(prepare_then_pca.transform(X), columns=labels)
print("correlation of PC1 with SalePrice:", round(scores["PC1"].corr(y), 3))
print("correlation of PC2 with SalePrice:", round(scores["PC2"].corr(y), 3))
""")
work(lab, r"""
plot_data = scores[["PC1", "PC2"]].assign(quality=ames["Overall Qual"])
(ggplot(plot_data, aes(x="PC1", y="PC2", color="quality"))
 + geom_point(alpha=0.5, size=1.3)
 + scale_color_gradient(low="#cde2fb", high="#0d366b")
 + labs(title="2,930 Ames homes on their first two principal components", color="Overall Qual",
        x="PC1: size, quality and newness", y="PC2: second floor and bedrooms vs finished basement")
 + theme_minimal() + theme(figure_size=(8, 5)))
""")
answer(lab, r"""
**PC1: size, quality and newness.** Its largest loadings are all positive and similar (about 0.25–0.30): living
area, overall quality, garage capacity and area, basement and first-floor area, full baths, year built. A home
scores high on PC1 by being large, well finished and recent all at once. PC1 has a correlation of about 0.87 with
sale price even though the price was never used, and overall quality rises steadily from left to right in the
plot. **PC2: where the space is.** Positive on second-floor area, bedrooms and total rooms; negative on finished
basement area and basement bathrooms. It contrasts two-storey homes with many bedrooms against one-storey homes
with a finished basement. It is nearly unrelated to price. (Signs may be reversed in a student's output.)
""")

md(lab, r"""
## Part 4: Do the components predict price?

Fit a **principal components regression**: a pipeline that imputes, standardizes, keeps the first $k$ components
and then fits a linear regression. Choose $k$ by cross-validation. Compare the cross-validated RMSE of your best
principal components regression with (a) linear regression on all 36 standardized variables and (b) ridge
regression with a tuned penalty.
""")
work(lab, r"""
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import KFold, GridSearchCV, cross_val_score

folds = KFold(n_splits=5, shuffle=True, random_state=5544)
RMSE = "neg_root_mean_squared_error"

pcr = GridSearchCV(make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), PCA(), LinearRegression()),
                   {"pca__n_components": [1, 2, 5, 10, 15, 20, 25, 30, 36]}, cv=folds, scoring=RMSE).fit(X, y)
pcr_table = pd.DataFrame({"components kept": pcr.cv_results_["param_pca__n_components"],
                          "CV RMSE ($)": (-pcr.cv_results_["mean_test_score"]).round()})
print(pcr_table.to_string(index=False))

linear = -cross_val_score(make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LinearRegression()),
                          X, y, cv=folds, scoring=RMSE).mean()
ridge = GridSearchCV(make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge()),
                     {"ridge__alpha": [0.1, 1, 10, 100, 1000]}, cv=folds, scoring=RMSE).fit(X, y)

print(f"\nbest principal components regression: k = {pcr.best_params_['pca__n_components']}, RMSE {-pcr.best_score_:,.0f}")
print(f"linear regression, all 36 variables : RMSE {linear:,.0f}")
print(f"ridge regression (alpha = {ridge.best_params_['ridge__alpha']})      : RMSE {-ridge.best_score_:,.0f}")
""")
answer(lab, r"""
The RMSE falls slowly as components are added and is lowest when all (or nearly all) of them are kept. With every
component, principal components regression **is** linear regression on the 36 variables, so the two RMSEs are the
same; ridge is about \$100 better than both, which is nothing. Keeping fewer components always costs accuracy here: one component
already gets within about \$5,000 of the full model (PC1 is a good price index), but the low-variance components
still carry information about price, and PCA cannot know that because it never sees the price. PCA simplified the
description of the homes; it did not improve the predictions.
""")

md(lab, r"""
## Discussion

For each scenario, say what you would recommend and why, using your results.

### Question 1
A realtor wants a single "home index" to sort listings on a web page from modest to impressive. She asks whether
PC1 can be used, and how to explain it to clients.
""")
answer(lab, r"""
Yes, PC1 is a reasonable index: every important loading has the same sign, it rises with size, quality and newness
together, and it has a correlation of about 0.87 with price. Explain it as "a weighted average of how big, how
well finished and how new the home is, compared with other Ames homes" and show the top loadings. Cautions: it holds
only about 20 % of the variation in the 36 variables, so two homes with the same index can be very different; its
sign and scale are arbitrary (rescale it to 0–100); and it must be recomputed, or at least re-standardized, if it
is applied to another market.
""")

md(lab, r"""
### Question 2
The firm's pricing team wants the most accurate predictions of sale price from these 36 variables, and asks whether
they should use principal components.
""")
answer(lab, r"""
No. Judge by cross-validated RMSE: principal components regression is never better than regression on the original
variables and is worse whenever components are dropped; ridge does as well with less machinery. Expect an RMSE of
about \$34,000 from any of the three at their best. If the team wants better predictions, the gains are elsewhere:
the categorical variables left out of this lab, or the tree ensembles from Week 14, which reached about \$26,000
with only 13 features.
""")

md(lab, r"""
### Question 3
A county assessor must be able to tell a homeowner how each characteristic of their home affects its assessed
value. Should the assessment model be built on principal components?
""")
answer(lab, r"""
No. A coefficient on a component describes the effect of a blend of 36 variables, and "your PC2 is high" is not an
explanation a homeowner can check or contest. The assessor needs a model on the original variables (a linear or
penalized regression with a manageable number of them), where each coefficient refers to one characteristic.
Interpretability is the requirement here, and PCA trades it away without improving accuracy.
""")

md(lab, r"""
### Question 4
A colleague standardized the whole data set and ran PCA on all 2,930 homes first, saved the component scores, and
only then cross-validated a regression on the scores. What, if anything, is wrong?
""")
answer(lab, r"""
The means, standard deviations and loadings were computed using the homes that later serve as validation folds, so
information from the held-out homes leaked into the features. The cross-validated error is then slightly
optimistic and does not describe what would happen with new homes. The scaler and the PCA belong inside the
pipeline, so that they are refitted on the training folds each time. In this case the damage is probably small
(PCA does not use the price, and there are many homes), but the procedure is wrong, and with fewer rows or a
supervised step it can matter a great deal.
""")

md(lab, r"""
---
## Rubric (20 points)

| Criterion | Full credit | Points |
|---|---|---|
| **Exploration** | Missing values counted and handled with a stated method; the most correlated pairs identified; a reason given why PCA suits these variables (redundant, different units) | 3 |
| **PCA and variance explained** | Variables standardized before PCA (in a pipeline); proportion and cumulative proportion reported; scree plot; number of components for 80 % and 90 % stated and the elbow discussed | 4 |
| **Interpretation** | Largest loadings of PC1 and PC2 reported; each component named with a justification from its loadings; score plot made and read; correlation of PC1 with price reported | 4 |
| **Principal components regression** | Imputer, scaler, PCA and regression in one pipeline; number of components chosen by cross-validation; compared with linear and ridge regression on the same folds; conclusion matches the student's numbers | 4 |
| **Discussion** | Four questions, 1 point each: a clear recommendation supported by the student's own results | 4 |
| **Communication** | Notebook runs top to bottom; written answers are in sentences; only relevant output is shown | 1 |

**Partial credit.** Half the points of a row when the work is present but one required element is missing (for
example, PCA without standardizing, or components chosen without cross-validation). Do not deduct for loadings
whose signs are reversed, or for numbers that differ slightly because rows with missing values were dropped. Do
deduct for PCA fitted outside the pipeline before cross-validation, and for claiming that PCA improved the
predictions when the student's own table shows it did not.
""")

LAB_TITLE = "# Lab 15.1: Summarizing Houses with Principal Components"


def lab_student(cells: list) -> list:
    out = [c for c in cells if not c["source"].startswith("---\n## Rubric")]
    md(out, r"""
---
## What to submit

Your completed notebook, rendered to HTML or PDF, with all code run. Written answers should be in complete
sentences. You will be graded on your process and reasoning as much as on your final numbers: say what you did,
what you found, and what you would recommend.
""")
    return out


def main() -> None:
    run = "--no-exec" not in sys.argv
    stem = WEEK / "GSB5544_Topic_15_1_Principal_Component_Analysis"
    save(stem.with_name(stem.name + "-empty.ipynb"), student(t, TOPIC_TITLE, "**Your answer:** *(one or two sentences — replace this line)*"))
    save(stem.with_name(stem.name + "-solution.ipynb"), solution(t))

    stem_pa = WEEK / "GSB5544_PA_15_1_PCA_for_Penguins"
    save(stem_pa.with_suffix(".ipynb"), student(pa, PA_TITLE))
    save(stem_pa.with_name(stem_pa.name + "-solution.ipynb"), solution(pa))

    stem_lab = WEEK / "GSB5544_Lab_15_1_Summarizing_Houses_with_Principal_Components"
    save(stem_lab.with_suffix(".ipynb"), student(lab_student(lab), LAB_TITLE, "*Write your answer here.*"))
    key = WEEK / "instructor" / (stem_lab.name + "-answer_key.ipynb")
    save(key, solution(lab))

    if run:
        execute(stem.with_name(stem.name + "-solution.ipynb"))
        execute(stem_pa.with_name(stem_pa.name + "-solution.ipynb"))
        execute(key)


if __name__ == "__main__":
    main()
