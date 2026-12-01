# Week 15 — Principal Component Analysis

The course textbook has no PCA chapter, so this week is written at the level of its modeling chapters: no matrix
notation (a component is "a weighted sum of standardized variables"), scikit-learn pipelines, cross-validation.
Every data set has been used earlier in the course.

## What to post on Canvas

| Canvas item | File | Notes |
|---|---|---|
| Topic (lecture notebook) | `GSB5544_Topic_15_1_Principal_Component_Analysis-empty.ipynb` | Olympic gymnastics. 14 `____` blanks, six review questions. Post `-solution.ipynb` after class. |
| Practice activity | `GSB5544_PA_15_1_PCA_for_Penguins.ipynb` | Penguins. Six questions, 25–30 minutes. `-solution.ipynb` is the key. |
| Lab (assignment) | `GSB5544_Lab_15_1_Summarizing_Houses_with_Principal_Components.ipynb` | Ames, 36 numeric variables. 20 points. |
| Lab rubric | `instructor/GSB5544_Lab_15_1_rubric.md` | Five criteria plus communication; type into a Canvas rubric. |
| Lab answer key | `instructor/GSB5544_Lab_15_1_Summarizing_Houses_with_Principal_Components-answer_key.ipynb` | Executed; do not post. |
| Quiz 15-1 | `instructor/GSB5544_Quiz_15_1.md` | 8 questions, 8 points, same layout as Quiz 11-1 (one fill-in-the-blank, three multiple choice, four numeric). |

`instructor/` is listed in `.gitignore`, so the lab key, rubric and quiz key stay out of the public repository.

## Contents

| | Data | What it covers | Built by |
|---|---|---|---|
| **Topic 15.1** | men's all-around gymnastics, 2008–2020 (Topic 3.2): six event scores | correlated columns; the idea in two variables (sum and difference, variances $1 + r$ and $1 - r$); `PCA` in a pipeline; variance explained and the scree plot; loadings; scores; why standardize; choosing the number of components; PCA as a pipeline step | `tools/build_week15_1_pca.py` |
| **PA 15.1** | Palmer penguins (Topic 11.1): four measurements | correlations and units; PCA without standardizing; with standardizing; loadings; score plot by species; scaler → PCA → KNN with the number of components tuned | same |
| **Lab 15.1** | Ames housing: 36 numeric variables, `SalePrice` | exploration; variance explained; interpreting PC1 and PC2; principal components regression against linear and ridge; four scenarios | same |
| **Quiz 15-1, rubric** | | | `tools/build_quiz_15_1.py` |

## Headline numbers

**Topic 15.1** (287 performances with all six events and no score under 5). Floor and vault: r = 0.538, so PC1
variance 1.538 (76.9 %) and PC2 0.462. All six: proportions 0.574, 0.121, 0.095, 0.087, 0.074, 0.049. PC1 loadings
0.37–0.44 on every event (correlation with total `Points` 0.999); PC2: vault 0.62, floor 0.35 against parallel bars
−0.52, pommel horse −0.46. Rings × 10 without standardizing: PC1 takes 96.1 % with loading 0.99 on rings.
Predicting `Points` from k components: CV RMSE 0.165, 0.153, 0.113, 0.098, 0.051, 0.000 (SD of `Points` 4.21).

**PA 15.1** (342 penguins). Flipper–mass correlation 0.87; SDs 5.5, 2.0, 14.1, 802. Unstandardized PC1 = body mass,
99.99 %. Standardized: 0.688, 0.193, 0.091, 0.027 (88.2 % in two). PC1 loadings 0.46, −0.40, 0.58, 0.55; PC2 0.60,
0.80, 0.00, 0.08. 5-NN accuracy with 1 / 2 / 3 / 4 components: 0.883 / 0.883 / 0.985 / 0.985.

**Lab 15.1** (2,930 homes, 36 variables, 682 missing values in 11 columns, median-imputed). 28 pairs with
|r| > 0.5; highest Garage Cars–Garage Area 0.89. PC1 20.0 %, PC2 8.9 %; 18 components for 80 %, 23 for 90 %. PC1
correlation with `SalePrice` 0.873, PC2 −0.081. Principal components regression, CV RMSE: \$38,794 (1 component),
\$36,174 (10), \$35,894 (20), \$34,077 (36) = linear regression; ridge \$33,971 (alpha 100).

## Rebuild

```bash
python3 tools/build_week15_1_pca.py           # all six notebooks; executes the three solutions (reads the data live; a few minutes)
python3 tools/build_quiz_15_1.py            # Quiz 15-1 .md and the Lab 15.1 rubric (add --post to create the New Quiz in Canvas)
python3 tools/build_site.py                 # rebuild docs/index.html
```

Edit the generators, not the `.ipynb` files.
