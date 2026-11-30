# Week 14 — Bagging and Boosting

Written at the level of the course textbook's decision-tree chapter (the textbook itself stops at multiclass
classification and says random forests are beyond its scope): light mathematics, scikit-learn pipelines,
cross-validation. Every data set has been used earlier in the course.

## What to post on Canvas

| Canvas item | File | Notes |
|---|---|---|
| Topic (lecture notebook) | `GSB5544_Topic_14_1_Bagging_and_Boosting-empty.ipynb` | Titanic. 17 `____` blanks, six review questions. Post `-solution.ipynb` after class. |
| Practice activity | `GSB5544_PA_14_1_Ensembles_for_House_Prices.ipynb` | Ames. Five questions, 25–30 minutes. `-solution.ipynb` is the key. |
| Lab (assignment) | `GSB5544_Lab_14_Ensembles_for_Heart_Attack_Risk.ipynb` | Heart-attack data; sequel to the classification lab. 20 points. |
| Lab rubric | `instructor/GSB5544_Lab_14_rubric.md` | Seven criteria plus discussion; type into a Canvas rubric. |
| Lab answer key | `instructor/GSB5544_Lab_14_Ensembles_for_Heart_Attack_Risk-answer_key.ipynb` | Executed; do not post. |
| Quiz 14-1 | `instructor/GSB5544_Quiz_14_1.md` | 10 questions, 10 points (1 each), same layout as Quiz 11-1 (one fill-in-the-blank, four multiple choice, five numeric). |

`instructor/` is listed in `.gitignore`, so the lab key, rubric and quiz key stay out of the public repository.

## Contents

| | Data | What it covers | Built by |
|---|---|---|---|
| **Topic 14.1** | Titanic (PA 11.1): `survived` from age, gender, class, fare, embarked | one deep tree overfits and is unstable; the bootstrap; bagging by hand and with `BaggingClassifier`; random forests (`max_features`, `min_samples_leaf`, out-of-bag score); boosting ($F_m = F_{m-1} + \lambda h_m$, learning rate vs number of trees); a comparison table; feature importances | `tools/build_week14_ensembles.py` |
| **PA 14.1** | Ames housing (Weeks 9–10): `SalePrice` from 13 numeric features | one tree; `BaggingRegressor`; `RandomForestRegressor` with `max_features` tuned; `GradientBoostingRegressor` with learning rate and trees tuned; comparison and importances | same |
| **Lab 14** | heart-attack data (PA 12.2, classification lab): `output` | baselines (tree, logistic); best bagged trees, random forest, gradient boosting; recall / precision / specificity; feature importance; four hospital scenarios | same |
| **Quiz 14-1, rubric** | | | `tools/build_week14_15_canvas.py` |

## Headline numbers

**Topic 14.1** (2,205 people, 32.2 % survived; 5-fold CV accuracy, `random_state=5544`). One deep tree 0.758 (0.920 on
its own training rows; baseline 0.678); two bootstrap trees disagree on 16.7 % of held-out people; 100 hand-bagged
trees: individual test accuracy 0.745 on average, their average 0.790; `BaggingClassifier` 0.781; random forest
0.780 by default, 0.808 tuned (`max_features="sqrt"`, `min_samples_leaf=5`; out-of-bag 0.812); gradient boosting
0.807; one depth-3 tree 0.800. Learning rate 1.0 peaks near 25 trees (0.801) and falls to 0.772 by 400.

**PA 14.1** (CV RMSE). Linear regression \$35,330; default tree \$38,199; tree with `min_samples_leaf=10` \$34,396;
bagging \$27,766; random forest \$26,524 (`max_features=1/3`; 1.0 gives \$27,574); gradient boosting \$25,533
(learning rate 0.05, 300 trees). Top importances: Overall Qual, Gr Liv Area, Garage Cars, Year Built.

**Lab 14** (273 patients, 53.5 % at risk; CV ROC-AUC from the grid search). Tree 0.818 (depth 4, leaf 10); logistic
0.863; bagged trees 0.844; random forest 0.844; gradient boosting 0.854 (learning rate 0.05, depth 2, 50 trees).
From out-of-fold predictions, recall / precision / specificity: logistic 0.808 / 0.787 / 0.748; boosting
0.760 / 0.782 / 0.756; forest 0.753 / 0.733 / 0.685; bagging 0.747 / 0.784 / 0.764; tree 0.781 / 0.770 / 0.732.
Importance by variable: cp 0.43, thalach 0.24, age 0.13, sex 0.10. The ensembles beat the single tree; none beats
logistic regression.

## Rebuild

```bash
python3 tools/build_week14_ensembles.py     # all six notebooks; executes the three solutions (reads the data live; a few minutes)
python3 tools/build_week14_15_canvas.py     # quiz .md and rubric .md for Weeks 14 and 15 (posts nothing)
python3 tools/build_site.py                 # rebuild docs/index.html
```

Edit the generators, not the `.ipynb` files.
