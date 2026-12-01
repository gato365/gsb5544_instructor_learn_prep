# Week 14 — Bagging and Boosting (14.1) and Clustering (14.2)

Written at the level of the course textbook's decision-tree chapter (the textbook itself stops at multiclass
classification and says random forests are beyond its scope): light mathematics, scikit-learn pipelines,
cross-validation. Every data set has been used earlier in the course.

## What to post on Canvas

**14.1 — Bagging and boosting**

| Canvas item | File | Notes |
|---|---|---|
| Topic (lecture notebook) | `GSB5544_Topic_14_1_Bagging_and_Boosting-empty.ipynb` | Titanic. 17 `____` blanks, six review questions. Post `-solution.ipynb` after class. |
| Practice activity | `GSB5544_PA_14_1_Ensembles_for_House_Prices.ipynb` | Ames. Five questions, 25–30 minutes. `-solution.ipynb` is the key. |
| Lab (assignment) | `GSB5544_Lab_14_1_Ensembles_for_Heart_Attack_Risk.ipynb` | Heart-attack data; sequel to the classification lab. 20 points. |
| Lab rubric | `instructor/GSB5544_Lab_14_1_rubric.md` | Seven criteria plus discussion; type into a Canvas rubric. |
| Lab answer key | `instructor/GSB5544_Lab_14_1_Ensembles_for_Heart_Attack_Risk-answer_key.ipynb` | Executed; do not post. |
| Quiz 14-1 | `instructor/GSB5544_Quiz_14_1.md` | 10 questions, 10 points (1 each), same layout as Quiz 11-1 (one fill-in-the-blank, four multiple choice, five numeric). |

**14.2 — Clustering**

| Canvas item | File | Notes |
|---|---|---|
| Topic (lecture notebook) | `GSB5544_Topic_14_2_Clustering-empty.ipynb` | Penguins. 13 `____` blanks, six review questions. Post `-solution.ipynb` after class. |
| Practice activity | `GSB5544_PA_14_2_Clustering_Kobe_Bryant_Games.ipynb` | Kobe Bryant's games. Five questions, 25–30 minutes. `-solution.ipynb` is the key. |
| Lab (assignment) | `GSB5544_Lab_14_2_Segmenting_the_Housing_Market.ipynb` | Ames, eight characteristics. 20 points. |
| Lab rubric | `instructor/GSB5544_Lab_14_2_rubric.md` | Five criteria plus communication; type into a Canvas rubric. |
| Lab answer key | `instructor/GSB5544_Lab_14_2_Segmenting_the_Housing_Market-answer_key.ipynb` | Executed; do not post. |
| Quiz 14-2 | `instructor/GSB5544_Quiz_14_2.md` | 10 questions, 10 points (1 each): one fill-in-the-blank, four multiple choice, five numeric. |

`instructor/` is listed in `.gitignore`, so the lab key, rubric and quiz key stay out of the public repository.

## Contents

| | Data | What it covers | Built by |
|---|---|---|---|
| **Topic 14.1** | Titanic (PA 11.1): `survived` from age, gender, class, fare, embarked | one deep tree overfits and is unstable; the bootstrap; bagging by hand and with `BaggingClassifier`; random forests (`max_features`, `min_samples_leaf`, out-of-bag score); boosting ($F_m = F_{m-1} + \lambda h_m$, learning rate vs number of trees); a comparison table; feature importances | `tools/build_week14_1_ensembles.py` |
| **PA 14.1** | Ames housing (Weeks 9–10): `SalePrice` from 13 numeric features | one tree; `BaggingRegressor`; `RandomForestRegressor` with `max_features` tuned; `GradientBoostingRegressor` with learning rate and trees tuned; comparison and importances | same |
| **Lab 14.1** | heart-attack data (PA 12.2, classification lab): `output` | baselines (tree, logistic); best bagged trees, random forest, gradient boosting; recall / precision / specificity; feature importance; four hospital scenarios | same |
| **Topic 14.2** | Palmer penguins (Topic 11.1): bill length and flipper length, then all four measurements | supervised vs unsupervised; k-means by hand (assign, update, repeat) and the within-cluster sum of squares; `KMeans` with `n_init`; elbow plot and silhouette score; standardizing; clusters against species; hierarchical clustering, linkage, the dendrogram, `AgglomerativeClustering` | `tools/build_week14_2_clustering.py` |
| **PA 14.2** | Kobe Bryant's regular-season games (course Data folder): six box-score statistics | why standardize; four k-means clusters named from their means; choosing k; clusters against wins and season; hierarchical clustering of season averages | same |
| **Lab 14.2** | Ames housing: eight characteristics; `SalePrice` and `Neighborhood` held back | preparation; choosing k; describing and naming segments; hierarchical clustering as a second opinion; four agency scenarios | same |
| **Quizzes 14-1 and 14-2, rubrics** | | | `tools/build_quiz_14_1.py`, `tools/build_quiz_14_2.py` |

## Headline numbers

**Topic 14.1** (2,205 people, 32.2 % survived; 5-fold CV accuracy, `random_state=5544`). One deep tree 0.758 (0.920 on
its own training rows; baseline 0.678); two bootstrap trees disagree on 16.7 % of held-out people; 100 hand-bagged
trees: individual test accuracy 0.745 on average, their average 0.790; `BaggingClassifier` 0.781; random forest
0.780 by default, 0.808 tuned (`max_features="sqrt"`, `min_samples_leaf=5`; out-of-bag 0.812); gradient boosting
0.807; one depth-3 tree 0.800. Learning rate 1.0 peaks near 25 trees (0.801) and falls to 0.772 by 400.

**PA 14.1** (CV RMSE). Linear regression \$35,330; default tree \$38,199; tree with `min_samples_leaf=10` \$34,396;
bagging \$27,766; random forest \$26,524 (`max_features=1/3`; 1.0 gives \$27,574); gradient boosting \$25,533
(learning rate 0.05, 300 trees). Top importances: Overall Qual, Gr Liv Area, Garage Cars, Year Built.

**Lab 14.1** (273 patients, 53.5 % at risk; CV ROC-AUC from the grid search). Tree 0.818 (depth 4, leaf 10); logistic
0.863; bagged trees 0.844; random forest 0.844; gradient boosting 0.854 (learning rate 0.05, depth 2, 50 trees).
From out-of-fold predictions, recall / precision / specificity: logistic 0.808 / 0.787 / 0.748; boosting
0.760 / 0.782 / 0.756; forest 0.753 / 0.733 / 0.685; bagging 0.747 / 0.784 / 0.764; tree 0.781 / 0.770 / 0.732.
Importance by variable: cp 0.43, thalach 0.24, age 0.13, sex 0.10. The ensembles beat the single tree; none beats
logistic regression.

**Topic 14.2** (342 penguins, bill length and flipper length standardized, k = 3). K-means by hand converges in 14
steps, W from 437.7 to 157.8, the same as `KMeans` with ten starts. Cluster means (bill, flipper): 38.7 / 189.6,
47.6 / 217.0, 49.0 / 195.7. W and silhouette: k = 2 247.0 / 0.543; k = 3 157.8 / 0.522; k = 4 118.8 / 0.507.
Against species: 15 of 342 penguins in the "wrong" cluster with two measurements; with all four, 24 Adelie join the
Chinstrap cluster. Ward hierarchical clustering differs from k-means on 5 penguins.

**PA 14.2** (1,103 games, 15 seasons, six statistics standardized). Four clusters: limited role (133 games, 18.4
minutes, 9.1 points, average season 2.6); scoring nights with active defense (259; 30.9 points, 3.3 steals);
all-around (293; 41.6 minutes, 8.0 rebounds, 6.7 assists, 4.4 turnovers); ordinary (418; 24.7 points). Silhouette
0.223 at k = 2 and 0.16–0.18 for k = 3 to 8. Win share 0.73 / 0.73 / 0.61 / 0.64 in that order. Seasons: 1996–97
and 1997–98 form their own cluster.

**Lab 14.2** (2,930 homes, eight characteristics; two missing values set to 0). Silhouette 0.307 (k = 2), 0.246
(3), 0.251 (4), 0.254 (5); from k = 5 the smallest cluster has 4 homes. Key uses k = 4: modest mid-century (1,210
homes, built 1954, 1,117 sq ft, \$126,600); older, larger (400; 1943; 1,840 sq ft; \$159,300); newer mid-size
(889; 1996; 1,536 sq ft; \$198,800); large premium (431; 1998; 2,183 sq ft; \$315,900). Ward hierarchical with
four clusters: best-match agreement 0.89, one cluster of four homes.

## Rebuild

```bash
python3 tools/build_week14_1_ensembles.py     # all six notebooks; executes the three solutions (reads the data live; a few minutes)
python3 tools/build_week14_2_clustering.py    # the six clustering notebooks; executes the three solutions
python3 tools/build_quiz_14_1.py            # Quiz 14-1 .md and the Lab 14.1 rubric (add --post to create the New Quiz in Canvas)
python3 tools/build_quiz_14_2.py            # Quiz 14-2 .md and the Lab 14.2 rubric
python3 tools/build_site.py                 # rebuild docs/index.html
```

Edit the generators, not the `.ipynb` files.
