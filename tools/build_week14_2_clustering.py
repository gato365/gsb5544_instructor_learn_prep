#!/usr/bin/env python3
r"""Generate the Week 14, part 2 notebooks (clustering): topic, practice activity, lab, lab answer key.

Usage:  python3 tools/build_week14_2_clustering.py            # write everything and execute the three solution notebooks
        python3 tools/build_week14_2_clustering.py --no-exec  # write without executing

Level: the course textbook (ds-ml-with-python.github.io/Course-Textbook) has no clustering chapter, so this is
written at the level of its modeling chapters, like Topic 14.1: light mathematics (distances and means only),
scikit-learn pipelines, a practice activity of five short questions.

Data (all already used in the course, read live):
  Topic 14.2  Palmer penguins (Topic 11.1)                    two, then four, body measurements; species as a check
  PA 14.2     Kobe Bryant's regular-season games (course Data folder)   six box-score statistics per game
  Lab 14.2    Ames housing (Weeks 3, 9, 10, PA 14.1)           eight characteristics of each home

Files written to assignments/practice_activities/week_14/:
  GSB5544_Topic_14_2_Clustering-empty.ipynb / -solution.ipynb
  GSB5544_PA_14_2_Clustering_Kobe_Bryant_Games.ipynb / -solution.ipynb
  GSB5544_Lab_14_2_Segmenting_the_Housing_Market.ipynb
  instructor/GSB5544_Lab_14_2_Segmenting_the_Housing_Market-answer_key.ipynb     (instructor/ is gitignored)
The rubric and the quiz are written by the per-quiz scripts (tools/build_quiz_14_1.py, build_quiz_14_2.py, build_quiz_15_1.py).
"""

from __future__ import annotations

import sys

from nb_common import ROOT, SITE, answer, code, execute, md, note, save, solution, student, work

WEEK = ROOT / "assignments" / "practice_activities" / "week_14"

PENGUIN_IMPORT = r"""
try:
    import palmerpenguins
except ImportError:                       # Colab does not have it; one-time install
    import subprocess, sys
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "palmerpenguins"], check=True)
    import palmerpenguins
"""

# ============================================================================================================== #
#  TOPIC 14.2
# ============================================================================================================== #
t: list = []

md(t, r"""
# GSB 5544 — Topic 14.2: Clustering — Finding Groups Without a Target — SOLUTION
*Every model since Week 8 predicted a target. Clustering has none. It asks a different question: do the rows fall
into groups of similar rows, and if so, which rows go together? This notebook covers the two standard methods,
**k-means** and **hierarchical clustering**.*

**Definition key:** bold completions in the prose match the `____` blanks in the student notebook.
""")

note(t, r"""
Run of show (about 50 minutes): Part 1 (5 min) — show the unlabeled scatterplot and ask how many groups students
see before anything is computed. Part 2 (15 min) is the algorithm by hand: two steps, repeated; have students
predict what happens to the total within-cluster distance at each step. Parts 3–5 (15 min): scikit-learn, choosing
k, standardizing. Part 6 (5 min) is the reveal against species. Part 7 (10 min): hierarchical clustering and the
dendrogram. The mathematics is distances and means only (Topic 3.2). The course textbook has no clustering chapter,
so this notebook is the reading. PA 14.2 repeats the workflow on Kobe Bryant's games; Lab 14.2 on the Ames homes.
""")

md(t, r"""
## The plan

| | | tools |
|---|---|---|
| **1. No target** | supervised vs unsupervised; what "similar" means | a scatterplot, distances (Topic 3.2) |
| **2. K-means by hand** | assign each point to its nearest center; move each center to the mean of its points; repeat | a loop with `numpy` |
| **3. K-means in scikit-learn** | the same algorithm with several random starts | `KMeans`, `labels_`, `cluster_centers_`, `inertia_` |
| **4. How many clusters?** | the elbow plot and the silhouette score | `inertia_`, `silhouette_score` |
| **5. Standardize first** | distances depend on units | `make_pipeline(StandardScaler(), KMeans(...))` |
| **6. Did it find something real?** | compare the clusters with species, which the method never saw | `pd.crosstab` |
| **7. Hierarchical clustering** | merge the two closest clusters, again and again; the dendrogram | `AgglomerativeClustering`, `scipy` `linkage`, `dendrogram` |
| **8. Review questions** | | |

**Data:** the Palmer penguins from Topic 11.1 (342 birds, four body measurements). The species is known, but the
clustering methods are **not shown it**. It is kept aside to check, at the end, whether the groups they find mean
anything. In a real clustering problem there is no such answer key.
""")

code(t, PENGUIN_IMPORT + r"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from plotnine import *
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.pipeline import make_pipeline
from sklearn.metrics import silhouette_score

measurements = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]
penguins = palmerpenguins.load_penguins().dropna(subset=measurements).reset_index(drop=True)
two = ["bill_length_mm", "flipper_length_mm"]            # two measurements first, so everything can be drawn
print(len(penguins), "penguins")
""")

# ------------------------------------------------------------------------------------------------------------ 1
md(t, r"""
---
## 1. No target

| | supervised (Weeks 8–14.1) | unsupervised (today) |
|---|---|---|
| the data have | explanatory variables **and** a target | explanatory variables only |
| the goal | predict the target | find structure: groups of «similar» rows |
| we can check the answer by | comparing predictions with the truth (RMSE, accuracy) | nothing as direct: there is no truth to compare with |

**Clustering** puts the rows into groups (clusters) so that rows in the same cluster are close together and rows in
different clusters are far apart. "Close" means a small **distance**, exactly as in Topic 3.2:

$$d(a, b) = \sqrt{(a_1 - b_1)^2 + (a_2 - b_2)^2}$$

for two rows $a$ and $b$ measured on two (standardized) variables.

Here are the penguins on two measurements, with no labels. How many groups do you see?
""")

code(t, r"""
(ggplot(penguins, aes(x="bill_length_mm", y="flipper_length_mm"))
 + geom_point(color="#52514e", alpha=0.6)
 + labs(title="342 penguins, no labels", x="bill length (mm)", y="flipper length (mm)")
 + theme_minimal() + theme(figure_size=(6.5, 4.5)))
""")

# ------------------------------------------------------------------------------------------------------------ 2
md(t, r"""
---
## 2. K-means by hand

Choose the number of clusters, $k$. K-means describes each cluster by its **center** (also called its centroid):
the point whose coordinates are the «means» of the cluster's rows. The algorithm:

0. **Start** with $k$ centers, for example $k$ rows chosen at random.
1. **Assign**: put every row in the cluster of its «nearest» center.
2. **Update**: move each center to the mean of the rows now assigned to it.
3. Repeat steps 1 and 2 until the assignments stop changing.

**What it is trying to make small.** For each row, take its distance to the center of its own cluster, square it,
and add them all up:

$$W = \sum_{\text{rows } i} \big(\text{distance from row } i \text{ to its cluster's center}\big)^2$$

This is the **within-cluster sum of squares**, which scikit-learn calls `inertia_`. Tight clusters give a small
$W$. Both steps can only lower $W$ (or leave it unchanged): step 1 moves each row to a center that is at least as
close, and step 2 moves each center to the point that minimizes the squared distances to its rows, which is their
mean. So $W$ goes down at every step until nothing changes.

With $k = 3$, on the two standardized measurements:
""")

code(t, r"""
Z = StandardScaler().fit_transform(penguins[two])            # standardized: Part 5 explains why
rng = np.random.default_rng(5544)
centers = Z[rng.choice(len(Z), size=3, replace=False)]       # step 0: three penguins chosen at random

history = []
previous = None
for step in range(1, 51):
    # step 1 (assign): distance from every penguin to every center, then the nearest
    distances = np.sqrt(((Z[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2))     # 342 rows x 3 centers
    cluster = distances.«argmin»(axis=1)
    W = (distances.min(axis=1) ** 2).sum()
    history.append({"step": step, "W (within-cluster sum of squares)": round(W, 1),
                    "cluster sizes": np.bincount(cluster, minlength=3).tolist()})
    if previous is not None and (cluster == previous).all():
        break                                             # no penguin changed cluster: stop
    previous = cluster
    # step 2 (update): each center moves to the mean of its penguins
    centers = np.array([Z[cluster == j].«mean»(axis=0) for j in range(3)])

pd.DataFrame(history).set_index("step")
""")

md(t, r"""
$W$ falls quickly, then more slowly, then stops: in the last row no penguin changed cluster, and the algorithm has
**converged**. Nothing in the loop is more advanced than a distance and a mean.
""")

code(t, r"""
by_hand = penguins[two].assign(cluster=[f"cluster {c}" for c in cluster])
centers_mm = pd.DataFrame(centers * penguins[two].std(ddof=0).to_numpy() + penguins[two].mean().to_numpy(), columns=two)   # back to millimeters

(ggplot(by_hand, aes(x="bill_length_mm", y="flipper_length_mm"))
 + geom_point(aes(color="cluster", shape="cluster"), alpha=0.7)
 + geom_point(data=centers_mm, shape="X", size=6, color="black")
 + scale_color_manual(values=["#2a78d6", "#eb6834", "#1baf7a"])
 + labs(title="K-means by hand, k = 3", subtitle="Black crosses: the three cluster centers",
        x="bill length (mm)", y="flipper length (mm)", color="", shape="")
 + theme_minimal() + theme(figure_size=(6.8, 4.5)))
""")

# ------------------------------------------------------------------------------------------------------------ 3
md(t, r"""
---
## 3. K-means in scikit-learn

`KMeans` runs the same loop. Two arguments matter:

| argument | meaning |
|---|---|
| `n_clusters` | $k$, the number of clusters. **You** choose it; the algorithm does not. |
| `n_init` | how many different random starts to try. K-means can stop at a poor solution from an unlucky start, so it is run several times and the run with the smallest $W$ is kept. |
| `random_state` | fixes the random starts, so the result is reproducible |

There is no `y` in `.fit`. The cluster numbers (0, 1, 2) are arbitrary names: run it again with another seed and
the same groups may come back numbered differently.
""")

code(t, r"""
kmeans = make_pipeline(StandardScaler(), «KMeans»(n_clusters=«3», n_init=10, random_state=5544))
kmeans.fit(penguins[two])                                   # no target

model = kmeans.named_steps["kmeans"]
penguins["cluster"] = model.«labels_»                        # the cluster of each penguin
print("W (inertia):", round(model.inertia_, 1), "  — the by-hand run, from one random start, ended at", history[-1]["W (within-cluster sum of squares)"])
print("cluster sizes:", penguins["cluster"].value_counts().sort_index().to_dict())
print("\ncluster means, in the original units:")
penguins.groupby("cluster")[two].mean().round(1)
""")

md(t, r"""
If the two values of $W$ agree, the single by-hand start happened to reach the same solution as the best of
scikit-learn's ten; if the by-hand value is larger, it stopped at a poorer one, which is what `n_init` protects
against.

**Describing clusters.** A cluster is described by the means of its rows, in the original units: one group of
penguins has short bills and short flippers, one has long bills and short flippers, one has long flippers. Naming
the groups is the analyst's job; the algorithm only numbers them.
""")

# ------------------------------------------------------------------------------------------------------------ 4
md(t, r"""
---
## 4. How many clusters?

$W$ cannot choose $k$ by itself, because more clusters always fit more tightly: $W$ falls every time $k$ goes up,
and reaches 0 when every row is its own cluster. Two aids:

**The elbow plot.** Plot $W$ against $k$ and look for the point where adding another cluster stops helping much.

**The silhouette score.** For one row, let $a$ be its average distance to the other rows in its **own** cluster and
$b$ its average distance to the rows in the **nearest other** cluster. Its silhouette is

$$s = \frac{b - a}{\max(a, b)}$$

| value of $s$ | meaning |
|---|---|
| near 1 | much closer to its own cluster than to any other: well placed |
| near 0 | on the border between two clusters |
| negative | closer to another cluster than to its own |

The **silhouette score** of a clustering is the average of $s$ over all rows. «Higher» is better, and unlike $W$ it
does not automatically improve as $k$ grows.
""")

code(t, r"""
rows = []
for k in range(1, 9):
    km = KMeans(n_clusters=k, n_init=10, random_state=5544).fit(Z)
    rows.append({"k": k, "W": km.inertia_, "silhouette": silhouette_score(Z, km.labels_) if k > 1 else np.nan})
choose_k = pd.DataFrame(rows)
print(choose_k.round(3).to_string(index=False))

(ggplot(choose_k, aes(x="k", y="W"))
 + geom_line(color="#2a78d6", size=1) + geom_point(color="#2a78d6", size=3)
 + scale_x_continuous(breaks=range(1, 9))
 + labs(title="Elbow plot: within-cluster sum of squares against k", x="number of clusters k", y="W")
 + theme_minimal() + theme(figure_size=(6.5, 3.8)))
""")

md(t, r"""
$W$ drops sharply from one cluster to two and again to three, and only gently after that: the elbow is at 2 or 3.
The silhouette score is highest at $k = 2$ and nearly as high at $k = 3$. The two aids rarely give one clean
answer, and neither is a test. They narrow the choice; the final decision also asks whether the clusters can be
described and used. Here two clusters (roughly: long flippers or not) and three clusters are both defensible.
""")

# ------------------------------------------------------------------------------------------------------------ 5
md(t, r"""
---
## 5. Standardize first

K-means is built on distances, and distances depend on **units**. Body mass is in grams (differences in the
hundreds); bill length is in millimeters (differences of a few). Without standardizing, the distance between two
penguins is, in effect, the difference in their body mass and nothing else.
""")

code(t, r"""
pair = ["bill_length_mm", "body_mass_g"]
raw = KMeans(n_clusters=3, n_init=10, random_state=5544).fit(penguins[pair])                       # no scaling
scaled = make_pipeline(StandardScaler(), KMeans(n_clusters=3, n_init=10, random_state=5544)).fit(penguins[pair])

print("not standardized — cluster means:")
print(penguins.groupby(raw.labels_)[pair].mean().round(1).to_string())
print("\nstandardized — cluster means:")
print(penguins.groupby(scaled.named_steps["kmeans"].labels_)[pair].mean().round(1).to_string())
""")

md(t, r"""
Without standardizing, the three clusters are bands of body mass: light, medium and heavy penguins. Their bill
lengths differ only because heavier penguins tend to have longer bills; bill length itself had no say. After
standardizing, both variables shape the clusters, and a group appears that the first version could not find:
penguins with long bills but light bodies. Put `StandardScaler()` in a pipeline before `KMeans` unless all variables are already in the same units
and you want the more spread-out ones to count for more.
""")

# ------------------------------------------------------------------------------------------------------------ 6
md(t, r"""
---
## 6. Did it find something real?

The algorithm was never shown `species`. Cross-tabulating its clusters against the species shows whether the
groups it found from two measurements correspond to anything biological.
""")

code(t, r"""
print(pd.crosstab(penguins["species"], penguins["cluster"]))

all_four = make_pipeline(StandardScaler(), KMeans(n_clusters=3, n_init=10, random_state=5544)).fit(penguins[measurements])
print("\nwith all four measurements:")
print(pd.crosstab(penguins["species"], all_four.named_steps["kmeans"].labels_, colnames=["cluster"]))
""")

md(t, r"""
From bill length and flipper length alone, each cluster is almost entirely one species: only 15 of the 342
penguins sit in the "wrong" one. The cluster numbers do not match the alphabetical order of the species, and need
not: they are names, not predictions.

Adding the other two measurements does **not** help. Gentoo are still found exactly, but Adelie and Chinstrap now
blur together. K-means treats every variable as equally important, and two of the four (body mass, bill depth) do
not distinguish those two species. More variables are not automatically better: a variable unrelated to the
grouping you care about adds noise to every distance.

Remember that this check is a luxury. Usually there is no known grouping, and a clustering is judged by whether its
groups are distinct, stable and useful.
""")

# ------------------------------------------------------------------------------------------------------------ 7
md(t, r"""
---
## 7. Hierarchical clustering

K-means needs $k$ in advance. **Hierarchical (agglomerative) clustering** does not. It builds every clustering,
from $n$ clusters down to 1:

1. Start with every row as its own cluster.
2. Find the two «closest» clusters and merge them.
3. Repeat step 2 until one cluster remains.

With $n$ rows there are $n - 1$ merges. The record of the merges is drawn as a tree, the **dendrogram**: the height
at which two branches join is the distance between the clusters merged there. Cutting the tree at a chosen height
gives a clustering; cutting lower gives more clusters.

**Distance between two clusters** (the **linkage**) has to be defined, because a cluster has many points:

| linkage | distance between clusters A and B | tends to give |
|---|---|---|
| `"single"` | between their two closest points | long, chained clusters |
| `"complete"` | between their two farthest points | compact clusters |
| `"average"` | the average over all pairs (one point in A, one in B) | in between |
| `"ward"` | the increase in $W$ that merging them would cause | compact clusters of similar size; closest in spirit to k-means |

A dendrogram of 342 penguins is unreadable, so here is one for a random 30.
""")

code(t, r"""
from scipy.cluster.hierarchy import linkage, dendrogram

sample = penguins.sample(30, random_state=5544)
Z_sample = StandardScaler().fit_transform(sample[two])
merges = linkage(Z_sample, method="ward")               # the 29 merges, in order

fig, ax = plt.subplots(figsize=(11, 4.2))
dendrogram(merges, labels=sample["species"].str[:3].to_list(), leaf_font_size=9, color_threshold=0,
           above_threshold_color="#52514e", ax=ax)
ax.axhline(3, color="#eb6834", linestyle="--")
ax.set_ylabel("height (distance at which clusters merge)")
ax.set_title("Dendrogram of 30 penguins (Ward linkage). Leaves are labeled with the species, which was not used.")
plt.show()
""")

md(t, r"""
**Reading the dendrogram.** Each leaf at the bottom is one penguin. Moving up, branches join as clusters merge. The
last merges, at the top, join very different groups, which is why those vertical lines are long. A horizontal cut
(the dashed line) crosses the tree in three places: three clusters. Long vertical gaps with no merges suggest a
natural number of clusters.

In scikit-learn, `AgglomerativeClustering` returns the clusters for a chosen number.
""")

code(t, r"""
hier = «AgglomerativeClustering»(n_clusters=3, linkage=«"ward"»)
penguins["hier_cluster"] = hier.fit_predict(Z)             # Z = the two standardized measurements, all 342 penguins

print(pd.crosstab(penguins["species"], penguins["hier_cluster"]))
print("\nk-means cluster (rows) against hierarchical cluster (columns):")
print(pd.crosstab(penguins["cluster"], penguins["hier_cluster"]))
""")

md(t, r"""
Here the two methods agree on all but a handful of penguins, the ones near the borders. They will not always
agree this closely: they are different definitions of "group", and neither is the correct one.

| | k-means | hierarchical |
|---|---|---|
| number of clusters | chosen before fitting | chosen after, by cutting the tree |
| result | one clustering | a whole tree of nested clusterings |
| randomness | random starts (use `n_init`, `random_state`) | none |
| large data sets | fast | slow: compares every pair of rows |
| new rows | `.predict` assigns the nearest center | no `.predict` |
| choices to make | $k$ | linkage, and where to cut |
""")

# ------------------------------------------------------------------------------------------------------------ 8
md(t, r"""
---
## 8. Review questions
""")

md(t, r"""**Q1.** A point is at (1, 2). The cluster centers are A = (0, 0), B = (4, 2) and C = (1, 6). Which cluster is the point assigned to?""")
answer(t, r"""
A. The distances are $\sqrt{1 + 4} \approx 2.24$ to A, $3$ to B and $4$ to C.
""")

md(t, r"""**Q2.** A cluster contains the points (1, 2), (3, 2) and (5, 8). Where does k-means move its center?""")
answer(t, r"""
To the mean of each coordinate: $\big((1 + 3 + 5)/3,\ (2 + 2 + 8)/3\big) = (3, 4)$.
""")

md(t, r"""**Q3.** Why can the within-cluster sum of squares $W$ not be used directly to choose $k$?""")
answer(t, r"""
$W$ always decreases when $k$ increases, down to 0 when every row is its own cluster, so "smallest $W$" always
says "more clusters". The elbow plot looks instead for where the decrease slows.
""")

md(t, r"""**Q4.** A row has an average distance of 2 to the rows in its own cluster and 5 to the rows in the nearest other cluster. What is its silhouette, and what does the value say?""")
answer(t, r"""
$(5 - 2)/\max(2, 5) = 0.6$: the row is clearly closer to its own cluster than to any other.
""")

md(t, r"""**Q5.** Income is recorded in dollars and age in years. What happens if k-means is run without standardizing, and why?""")
answer(t, r"""
The clusters are determined almost entirely by income, because its differences (thousands) swamp the differences in
age (tens) in every distance.
""")

md(t, r"""**Q6.** Give two differences between k-means and hierarchical clustering.""")
answer(t, r"""
K-means needs $k$ before fitting and gives one clustering; hierarchical clustering builds a tree and the number of
clusters is chosen afterwards by cutting it. K-means depends on random starts and is fast on large data;
hierarchical clustering has no randomness but must compare every pair of rows.
""")

md(t, r"""
---
## The lines to keep

| | |
|---|---|
| **K-means** | assign each row to the nearest center; move each center to the mean of its rows; repeat |
| **What it minimizes** | $W$ = sum of squared distances from each row to its cluster's center (`inertia_`) |
| **Fit** | `kmeans = make_pipeline(StandardScaler(), KMeans(n_clusters=3, n_init=10, random_state=5544)).fit(X)` (no `y`) |
| **Results** | `kmeans.named_steps["kmeans"].labels_`, `.cluster_centers_` (standardized units), `.inertia_`; describe clusters with `df.groupby(labels)[columns].mean()` |
| **Choosing k** | elbow plot of `inertia_` against k; `silhouette_score(Z, labels)`, higher is better; then: can the clusters be described and used? |
| **Standardize** | distances depend on units |
| **Hierarchical** | `AgglomerativeClustering(n_clusters=3, linkage="ward").fit_predict(Z)`; tree: `dendrogram(linkage(Z, method="ward"))` from `scipy.cluster.hierarchy` |
| **Caution** | cluster numbers are arbitrary; there is no "accuracy"; different methods give different, equally valid groupings |

Course site: [SITE_URL](SITE_URL).
""".replace("SITE_URL", SITE))

TOPIC_TITLE = (
    "# GSB 5544 — Topic 14.2: Clustering — Finding Groups Without a Target  \n"
    "*Every model since Week 8 predicted a target. Clustering has none. It asks a different question: do the rows "
    "fall into groups of similar rows, and if so, which rows go together? This notebook covers the two standard "
    "methods, **k-means** and **hierarchical clustering**. Fill each `____` blank in the prose and code as you work, "
    "then answer the six review questions.*")

# ============================================================================================================== #
#  PA 14.2 — Kobe Bryant's games
# ============================================================================================================== #
pa: list = []

md(pa, r"""
# Practice Activity 14.2: Clustering Kobe Bryant's Games — INSTRUCTOR SOLUTION
""")

note(pa, r"""
Each question is answered with complete, executed code and a short written answer. With `n_init=10` and
`random_state=5544` students' clusters should match these, though the cluster **numbers** may differ: match
clusters by their means, not by their number. The names given to the clusters are one reasonable reading; accept
any name a student can justify from the cluster means. Expect 25–30 minutes.
""")

md(pa, r"""
## The data

The course data set of Kobe Bryant's regular-season games: one row per game, with his box-score statistics. No
one has labeled these games by "type". Can clustering find kinds of games?

Use these six statistics for every question: `minutes`, `points`, `rebounds`, `assists`, `steals`, `turnovers`.
""")

code(pa, r"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from plotnine import *
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.pipeline import make_pipeline
from sklearn.metrics import silhouette_score

kobe = pd.read_csv("https://raw.githubusercontent.com/gato365/gsb5544_instructor_learn_prep/main/assignments/Data/kobe_bryant_games.csv")
stats = ["minutes", "points", "rebounds", "assists", "steals", "turnovers"]
print(len(kobe), "games,", kobe["season_label"].nunique(), "seasons")
kobe[["season_label", "date", "outcome"] + stats].head()
""")

md(pa, r"""
## 1. Before clustering

Report the mean and standard deviation of the six statistics. Should they be standardized before k-means? Explain
in one or two sentences.
""")
work(pa, r"""
kobe[stats].agg(["mean", "std"]).round(2)
""")
answer(pa, r"""
Yes. Points and minutes vary by about 10 from game to game, steals and turnovers by about 1 to 2. Without
standardizing, the distance between two games would be almost entirely the difference in points and minutes, and
the other four statistics would have no influence on the clusters.
""")

md(pa, r"""
## 2. K-means with four clusters

Fit a k-means model with `n_clusters=4` (use `n_init=10` and a `random_state`) in a pipeline with a
`StandardScaler`. Report the number of games in each cluster and the mean of each statistic by cluster, in the
original units. Give each cluster a short name.
""")
work(pa, r"""
kmeans = make_pipeline(StandardScaler(), KMeans(n_clusters=4, n_init=10, random_state=5544)).fit(kobe[stats])
kobe["cluster"] = kmeans.named_steps["kmeans"].labels_

profile = kobe.groupby("cluster")[stats].mean().round(1)
profile.insert(0, "games", kobe["cluster"].value_counts().sort_index())
profile
""")
answer(pa, r"""
Reading the rows of the table (cluster numbers may differ in your run):

- **Limited-role games**: about 18 minutes and 9 points, low on everything. The smallest cluster.
- **Scoring nights with active defense**: about 31 points in about 40 minutes, and more than three steals a game
  (the other clusters average about one).
- **All-around games**: the most minutes, rebounds and assists — and also the most turnovers.
- **Ordinary games**: the largest cluster; about 25 points and 36 minutes, a little below his usual on the rest.

The names come from comparing each cluster's means with the others; the algorithm supplies only the numbers 0–3.
""")

md(pa, r"""
## 3. How many clusters?

Compute the within-cluster sum of squares (`inertia_`) and the silhouette score for k = 2, …, 8, and make an elbow
plot. Is four a good choice? What would you choose?
""")
work(pa, r"""
Z = StandardScaler().fit_transform(kobe[stats])
rows = []
for k in range(2, 9):
    km = KMeans(n_clusters=k, n_init=10, random_state=5544).fit(Z)
    rows.append({"k": k, "W": km.inertia_, "silhouette": silhouette_score(Z, km.labels_)})
choose_k = pd.DataFrame(rows)
print(choose_k.round(3).to_string(index=False))

(ggplot(choose_k, aes(x="k", y="W"))
 + geom_line(color="#2a78d6", size=1) + geom_point(color="#2a78d6", size=3)
 + scale_x_continuous(breaks=range(2, 9))
 + labs(title="Kobe Bryant's games: elbow plot", x="number of clusters k", y="within-cluster sum of squares W")
 + theme_minimal() + theme(figure_size=(6.5, 3.8)))
""")
answer(pa, r"""
There is no sharp elbow: $W$ falls smoothly, and the silhouette scores are low (around 0.2) and highest at
$k = 2$. These games do not fall into well-separated groups; they form one cloud that k-means is slicing into
regions. Two clusters (limited-role games against the rest) is the best supported statistically. Four is still a
reasonable choice if the purpose is description, because the four groups in Question 2 can each be named. Either
answer is acceptable if it is argued from the table.
""")

md(pa, r"""
## 4. Do the clusters relate to anything else?

The clustering used six statistics only. For each of your four clusters, report the share of games the Lakers
**won** (`outcome` is `"W"`) and the average **season number** (`season`). What do you learn?
""")
work(pa, r"""
kobe.groupby("cluster").agg(games=("outcome", "size"),
                            win_share=("outcome", lambda s: (s == "W").mean()),
                            mean_season=("season", "mean")).round(2)
""")
answer(pa, r"""
The limited-role cluster comes from his first seasons (average season number about 2 to 3, against about 9 for the
other clusters): k-means has rediscovered "early in his career, coming off the bench" without being told the date.
The win shares differ too: the all-around games, with the most minutes and turnovers, have the lowest share of
wins, and the scoring nights the highest among the full-role clusters. A plausible reading is that he played the
most minutes and handled the ball most in close or difficult games. That is a description of an association, not
a cause.
""")

md(pa, r"""
## 5. Hierarchical clustering of seasons

Compute the **average** of the six statistics for each season (`season_label`), standardize them, and draw a
dendrogram of the seasons using Ward linkage. Then cut it into three clusters. Which seasons are grouped together?
""")
work(pa, r"""
from scipy.cluster.hierarchy import linkage, dendrogram

seasons = kobe.groupby("season_label")[stats].mean()
Z_seasons = StandardScaler().fit_transform(seasons)

fig, ax = plt.subplots(figsize=(10, 4))
dendrogram(linkage(Z_seasons, method="ward"), labels=seasons.index.to_list(), leaf_rotation=60, leaf_font_size=10,
           color_threshold=0, above_threshold_color="#52514e", ax=ax)
ax.set_ylabel("height"); ax.set_title("Kobe Bryant's seasons, clustered on six per-game averages (Ward linkage)")
plt.show()

seasons["cluster"] = AgglomerativeClustering(n_clusters=3, linkage="ward").fit_predict(Z_seasons)
for c, group in seasons.groupby("cluster"):
    print(f"cluster {c}: {', '.join(group.index)}")
seasons.groupby("cluster")[stats].mean().round(1)
""")
answer(pa, r"""
The first two seasons (1996–97 and 1997–98), when he played 15 to 26 minutes a game, form their own cluster and
are the last to join the rest of the tree: they are the most different from everything else. The remaining
seasons split into the highest-usage seasons (about 30 points and 41 minutes a game) and the others. With only a
handful of rows the dendrogram can be read in full, which is where hierarchical clustering is most useful.
""")

PA_TITLE = "# Practice Activity 14.2: Clustering Kobe Bryant's Games"

# ============================================================================================================== #
#  LAB 14.2 — Ames market segments
# ============================================================================================================== #
lab: list = []

md(lab, r"""
# Lab 14.2: Segmenting the Housing Market — ANSWER KEY
""")

note(lab, r"""
One complete, defensible path through the lab. There is no single correct number of clusters here, and the lab
says so: grade whether the choice of k is argued from the elbow plot, the silhouette scores and the usefulness of
the segments, and whether the segments are described from their means. Cluster numbers are arbitrary and will not
match this key. Grade with the rubric at the end (also in `GSB5544_Lab_14_2_rubric.md`). A submission that reports
a low silhouette score honestly and still makes a reasoned, usable choice should score higher than one that claims
the data "contain exactly k clusters".
""")

md(lab, r"""
## Data and Context

A real-estate agency in Ames, Iowa wants to organize its marketing around a small number of **types of home**,
instead of treating every listing separately. You have the Ames housing data used throughout the course (2,930
homes). Nobody has labeled the homes by type: this is a clustering problem.

Use these eight characteristics:

* `Gr Liv Area` : above-ground living area (square feet)
* `Total Bsmt SF` : basement area (square feet)
* `Garage Area` : garage area (square feet)
* `Lot Area` : lot size (square feet)
* `Overall Qual` : overall material and finish quality (1–10)
* `Year Built` : year of construction
* `Bedroom AbvGr` : bedrooms above ground
* `Full Bath` : full bathrooms above ground

`SalePrice` and `Neighborhood` are **not** used to form the clusters. They are kept aside to describe the clusters
afterwards.
""")

code(lab, r"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from plotnine import *

ames = pd.read_csv("https://dlsun.github.io/pods/data/AmesHousing.txt", sep="\t")
features = ["Gr Liv Area", "Total Bsmt SF", "Garage Area", "Lot Area", "Overall Qual", "Year Built", "Bedroom AbvGr", "Full Bath"]
ames[features + ["SalePrice", "Neighborhood"]].head()
""")

md(lab, r"""
## Part 1: Prepare

Summarize the eight characteristics. Handle any missing values and say how. Explain why the characteristics must be
standardized before clustering.
""")
work(lab, r"""
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.pipeline import make_pipeline
from sklearn.metrics import silhouette_score

print("missing values:", ames[features].isna().sum()[lambda s: s > 0].to_dict())
X = ames[features].fillna(0)                 # the missing basement and garage areas belong to homes without one
print(X.agg(["mean", "std", "min", "max"]).round(1).T)
Z = StandardScaler().fit_transform(X)
""")
answer(lab, r"""
Two values are missing, a basement area and a garage area, for homes that have no basement or garage recorded; they
are set to 0. The characteristics are in very different units: lot area has a standard deviation in the thousands
of square feet, quality and bathrooms less than 2. K-means and hierarchical clustering are built on distances, so
without standardizing the clusters would be determined by lot area alone. After standardizing, a difference of one
standard deviation counts the same for every characteristic.
""")

md(lab, r"""
## Part 2: K-means, and how many clusters

Fit k-means for k = 2, …, 8. Report the within-cluster sum of squares and the silhouette score for each, with an
elbow plot. Choose a number of clusters and justify it. There is no single right answer; your reasoning is what is
graded.
""")
work(lab, r"""
rows = []
for k in range(2, 9):
    km = KMeans(n_clusters=k, n_init=10, random_state=5544).fit(Z)
    rows.append({"k": k, "W": km.inertia_, "silhouette": silhouette_score(Z, km.labels_),
                 "smallest cluster": int(np.bincount(km.labels_).min())})
choose_k = pd.DataFrame(rows)
print(choose_k.round(3).to_string(index=False))

(ggplot(choose_k, aes(x="k", y="W"))
 + geom_line(color="#2a78d6", size=1) + geom_point(color="#2a78d6", size=3)
 + scale_x_continuous(breaks=range(2, 9))
 + labs(title="Ames homes: elbow plot", x="number of clusters k", y="within-cluster sum of squares W")
 + theme_minimal() + theme(figure_size=(6.5, 3.8)))
""")
answer(lab, r"""
**Choice: k = 4.** The elbow plot bends gradually, with no sharp corner, and the silhouette scores are modest
(roughly 0.2 to 0.3) for every k: homes do not fall into cleanly separated types, which is what one would expect of
a housing market. The silhouette is highest at k = 2, but two segments ("older and smaller" against "newer and
larger") are too coarse for marketing. From k = 5 on, one cluster holds only four unusual homes, which is not a
segment anyone can market to. Among the remaining choices, four has a slightly higher silhouette than three, its
smallest segment still has 400 homes, and, as Part 3 shows, each segment has a distinct description. Three would
also be defensible with the same kind of argument.
""")

md(lab, r"""
## Part 3: Describe the segments

For your chosen k, report the size of each cluster and the mean of each characteristic, in the original units. Then
add the mean `SalePrice` and the most common `Neighborhood` of each cluster (neither was used for clustering). Give
each segment a name a marketing team could use.
""")
work(lab, r"""
K = 4
kmeans = make_pipeline(StandardScaler(), KMeans(n_clusters=K, n_init=10, random_state=5544)).fit(X)
ames["segment"] = kmeans.named_steps["kmeans"].labels_

profile = X.groupby(ames["segment"]).mean().round(0)
profile.insert(0, "homes", ames["segment"].value_counts().sort_index())
profile["mean SalePrice"] = ames.groupby("segment")["SalePrice"].mean().round(-2)
profile["most common neighborhood"] = ames.groupby("segment")["Neighborhood"].agg(lambda s: s.value_counts().index[0])
profile.T
""")
work(lab, r"""
(ggplot(ames.assign(segment=ames["segment"].astype(str)), aes(x="Year Built", y="Gr Liv Area", color="segment"))
 + geom_point(alpha=0.45, size=1.2)
 + scale_color_manual(values=["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#6250d6", "#008300", "#e34948"][:K])
 + labs(title="The segments on two of the eight characteristics", x="year built", y="above-ground living area (sq ft)")
 + theme_minimal() + theme(figure_size=(8, 4.6)))
""")
answer(lab, r"""
See the profile table for the names used below; segment numbers are arbitrary and will differ between runs.

The segments separate mainly on **age**, **size** and **quality**. Reading each column of the table against the
others:

- **Modest mid-century homes** (the largest segment, about 1,200 homes): built around 1954 on average, the
  smallest living area (about 1,100 sq ft), one full bath, the lowest quality and price (about \$127,000).
- **Older, larger homes** (about 400): the oldest (around 1943), but with more living area (about 1,840 sq ft) and
  the most bedrooms; about \$159,000.
- **Newer mid-size homes** (about 890): built around 1996, about 1,540 sq ft, above-average quality; about
  \$199,000.
- **Large premium homes** (about 430): also recent, but with the largest living area (about 2,180 sq ft), basement,
  garage and lot, the highest quality and by far the highest price (about \$316,000).

`SalePrice` was not used, yet the segments are ordered clearly by price: the eight characteristics carry most of
what the market pays for. The most common neighborhoods differ between segments as well, which gives the agency a
geographic handle on each one.
""")

md(lab, r"""
## Part 4: A second opinion

Run a hierarchical clustering (Ward linkage) with the same number of clusters. Cross-tabulate it against your
k-means segments. Then draw a dendrogram for a random sample of 40 homes. How far do the two methods agree, and
what does that tell you?
""")
work(lab, r"""
from scipy.cluster.hierarchy import linkage, dendrogram

ames["hier"] = AgglomerativeClustering(n_clusters=K, linkage="ward").fit_predict(Z)
table = pd.crosstab(ames["segment"], ames["hier"], rownames=["k-means segment"], colnames=["hierarchical cluster"])
print(table)
agree = table.max(axis=1).sum() / len(ames)          # share of homes in the hierarchical cluster that best matches their segment
print(f"\nshare of homes on which the two methods agree (best matching): {agree:.2f}")

sample = ames.sample(40, random_state=5544)
fig, ax = plt.subplots(figsize=(11, 4))
dendrogram(linkage(StandardScaler().fit(X).transform(sample[features].fillna(0)), method="ward"),
           labels=sample["Year Built"].to_list(), leaf_font_size=8, color_threshold=0, above_threshold_color="#52514e", ax=ax)
ax.set_ylabel("height"); ax.set_title("Dendrogram of 40 homes (Ward linkage). Leaves are labeled with the year built.")
plt.show()
""")
answer(lab, r"""
The two methods agree on the premium segment and on the modest mid-century segment almost home for home. They
differ on the rest: the hierarchical solution spends one of its four clusters on just four unusual properties, and
puts most of the "older, larger" and "newer mid-size" k-means segments into a single cluster. (The agreement figure
of about 0.89 counts each home as agreeing if it is in the hierarchical cluster that best matches its segment, so
it is generous: two segments share one match.) This is consistent with the low silhouette scores in Part 2: the
segments are regions of one continuous cloud, with soft borders, and where to draw a border is partly a matter of
method. In the dendrogram, homes of similar age tend to share branches, confirming
that age is one of the main things the distances pick up. The practical conclusion is that the segments are a
useful summary, not a discovery of natural kinds, and a home near a border could reasonably be marketed either
way.
""")

md(lab, r"""
## Discussion

For each scenario, say what you would recommend and why, using your results.

### Question 1
The marketing director asks: "So how many types of home are there in Ames, really?"
""")
answer(lab, r"""
There is no "really". The silhouette scores are low for every k, so the data do not contain a fixed number of
separate types; homes vary continuously in size, age and quality. The honest answer is that k is a **choice**: I
recommend four because four segments are each large, each describable in a sentence, and few enough to build
campaigns around. If the agency could only run two campaigns I would give them two segments, and that would be
equally valid.
""")

md(lab, r"""
### Question 2
An analyst suggests adding `SalePrice` to the clustering variables, "since price is what we care about most".
Should you?
""")
answer(lab, r"""
It depends on the purpose, and usually no. If the segments are meant to describe **kinds of home** that can then be
compared on price, price must stay out: otherwise the statement "the premium segment sells for more" is true by
construction. Leaving it out is also what lets a new listing be assigned to a segment before it has sold. If the
purpose is segments of **the market** (price tiers), including it is legitimate, but it should be standardized
like everything else, and it will pull the clusters toward price bands. Either way, one extra variable changes the
clusters, because every variable has an equal say in the distances.
""")

md(lab, r"""
### Question 3
A new listing arrives. How would you decide which segment it belongs to? Could you do the same with your
hierarchical clustering?
""")
answer(lab, r"""
With k-means, call `.predict` on the fitted pipeline: the new home is standardized with the **original** means and
standard deviations and assigned to the segment whose center is nearest. Nothing is refitted, so existing homes
keep their segments. Hierarchical clustering has no `.predict`: the tree is a record of merges among the original
homes. One would have to re-run it with the new home included (and existing assignments could change), or assign
the home to the cluster with the nearest mean, which is the k-means rule. For a segmentation that must keep
absorbing new listings, k-means is the practical choice.
""")

md(lab, r"""
### Question 4
A colleague re-runs your k-means code with a different `random_state` and reports that "the clusters changed, so
the analysis is unreliable". How do you respond, and what would you check?
""")
answer(lab, r"""
Two different things can change. The cluster **numbers** are arbitrary, so segment 0 may come back as segment 2
with the same homes in it: that is not a change. To check, cross-tabulate the two runs; if each row has one
dominant cell, the segments are the same. A real change in **membership** can happen from an unlucky random start,
which is why `n_init=10` runs the algorithm ten times and keeps the best. If the memberships still differ
noticeably between seeds, that is worth reporting: it means the borders between segments are soft (as the
silhouette scores already suggested), and homes near a border should not be treated as firmly belonging to one
segment.
""")

md(lab, r"""
---
## Rubric (20 points)

| Criterion | Full credit | Points |
|---|---|---|
| **Preparation** | The eight characteristics summarized; missing values handled with a stated method; variables standardized, with the reason (distances depend on units) | 3 |
| **Choosing k** | K-means fitted for a range of k with `n_init` and a `random_state`; within-cluster sum of squares and silhouette score reported; elbow plot; a number of clusters chosen and justified from this evidence and from usefulness, without claiming it is the one correct answer | 4 |
| **Describing the segments** | Cluster sizes and means in the original units; `SalePrice` and `Neighborhood` brought in afterwards, not used for clustering; each segment named with a justification from its means | 4 |
| **Hierarchical clustering** | Fitted with the same number of clusters; cross-tabulated against k-means; a dendrogram of a sample; agreement and disagreement interpreted | 4 |
| **Discussion** | Four questions, 1 point each: a clear recommendation supported by the student's own results | 4 |
| **Communication** | Notebook runs top to bottom; written answers are in sentences; only relevant output is shown | 1 |

**Partial credit.** Half the points of a row when the work is present but one required element is missing (for
example, clustering without standardizing, or a k chosen with no justification). Do not deduct for a different
choice of k, for cluster numbers that differ from this key, or for different segment names. Do deduct for using
`SalePrice` to form the clusters and then presenting price differences as a finding, and for describing the
clusters as natural or correct groups when the student's own silhouette scores are low.
""")

LAB_TITLE = "# Lab 14.2: Segmenting the Housing Market"


def lab_student(cells: list) -> list:
    out = [c for c in cells if not c["source"].startswith("---\n## Rubric")]
    md(out, r"""
---
## What to submit

Your completed notebook, rendered to HTML or PDF, with all code run. Written answers should be in complete
sentences. Clustering has no single correct answer, so you will be graded on your process and reasoning: say what
you chose, what evidence you looked at, and why.
""")
    return out


def main() -> None:
    run = "--no-exec" not in sys.argv
    stem = WEEK / "GSB5544_Topic_14_2_Clustering"
    save(stem.with_name(stem.name + "-empty.ipynb"), student(t, TOPIC_TITLE, "**Your answer:** *(one or two sentences — replace this line)*"))
    save(stem.with_name(stem.name + "-solution.ipynb"), solution(t))

    stem_pa = WEEK / "GSB5544_PA_14_2_Clustering_Kobe_Bryant_Games"
    save(stem_pa.with_suffix(".ipynb"), student(pa, PA_TITLE))
    save(stem_pa.with_name(stem_pa.name + "-solution.ipynb"), solution(pa))

    stem_lab = WEEK / "GSB5544_Lab_14_2_Segmenting_the_Housing_Market"
    save(stem_lab.with_suffix(".ipynb"), student(lab_student(lab), LAB_TITLE, "*Write your answer here.*"))
    key = WEEK / "instructor" / (stem_lab.name + "-answer_key.ipynb")
    save(key, solution(lab))

    if run:
        execute(stem.with_name(stem.name + "-solution.ipynb"))
        execute(stem_pa.with_name(stem_pa.name + "-solution.ipynb"))
        execute(key)


if __name__ == "__main__":
    main()
