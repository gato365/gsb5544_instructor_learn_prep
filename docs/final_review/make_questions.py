#!/usr/bin/env python3
"""Question banks for the final-exam review quiz board and the student practice page.

    python3 make_questions.py      # writes questions_standard.json/.js and questions_challenge.json/.js

Two sets of 42 questions (6 categories x 7 point values): STANDARD (the easier game) and CHALLENGE (the harder
game). Every question asks for one thing and has: category, points, question, answer, alternatives, explanation,
objective, review_topic (the line of the Final Exam Information list it prepares for) and key.
`key` is what the practice page uses to grade a typed answer: a list of groups, and an answer is accepted when it
contains at least one term from EVERY group. A term matches at the start of a word ("regress" matches
"regression"); a term ending in $ must be the whole word ("with$" does not match "without"); numbers and single
letters must stand alone. The script checks that every official answer passes its own key.
Sources used to set the level: the Final Exam Information page and its practice problems, the Fall 2025 in-class
final, and the course topics for Weeks 8-15. Questions are original; none is copied from an exam.
"""
import json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CATEGORIES = ["Regression & Penalties", "KNN & Decision Trees", "Classifiers", "Scores & Validation",
              "Ensemble Methods", "Clustering & Unsupervised"]

def q(cat, pts, question, answer, alternatives, explanation, objective, review_topic, key=None):
    return dict(id=f"c{cat + 1}-{pts}", category=CATEGORIES[cat], points=pts, question=question, answer=answer,
                alternatives=alternatives, explanation=explanation, objective=objective, review_topic=review_topic,
                all_team=False, key=key)

TABLE = "<table><tr><th>{}</th></tr>{}</table>"
def table(head, rows):
    return TABLE.format("</th><th>".join(head), "".join("<tr><td>" + "</td><td>".join(map(str, r)) + "</td></tr>" for r in rows))

STANDARD = [
    # ------------------------------------------------------------------ Regression & Penalties
    q(0, 100, "A model predicts a home's <b>sale price in dollars</b>. Is this regression or classification?",
      "Regression: the target is a number.",
      ["Regression, because price is quantitative"],
      "Regression predicts a number; classification predicts a category.",
      "Distinguish regression from classification", "What is the difference between regression and classification?"),
    q(0, 200, "A fitted model is <code>price = 50,000 + 120 × sqft</code>. What does the <b>120</b> mean?",
      "Each additional square foot adds $120 to the predicted price.",
      ["$120 more per square foot", "The slope: price goes up $120 for each extra sq ft"],
      "A coefficient is the change in the prediction for a one-unit increase in that feature (holding any other features fixed).",
      "Interpret coefficients in a parametric model", "How do you interpret coefficients in parametric models?"),
    q(0, 300, "What is the <b>purpose</b> of adding a penalty (ridge or LASSO) to a linear regression?",
      "To shrink the coefficients so the model overfits less.",
      ["Regularization", "To prevent overfitting", "To make the model less flexible"],
      "The penalty makes large coefficients costly, so the model cannot chase noise in the training data as easily.",
      "Explain the purpose of a penalty", "What is the purpose of using a penalty?"),
    q(0, 400, "Which penalty can set a coefficient to <b>exactly zero</b>, removing that variable from the model: ridge or LASSO?",
      "LASSO.",
      ["LASSO (the L1 penalty)"],
      "Both shrink coefficients. Ridge keeps every variable; LASSO can drop some, so it also selects variables.",
      "Compare LASSO and ridge", "What is the main practical difference between LASSO and ridge penalty?"),
    q(0, 500, "Why should features be <b>standardized</b> before fitting a ridge or LASSO regression?",
      "The penalty depends on the size of the coefficients, and that depends on each feature's units. Standardizing puts all features on the same scale so they are penalized fairly.",
      ["So the penalty treats every variable equally", "Because coefficients depend on units"],
      "A feature measured in small units needs a large coefficient and would be penalized more for no real reason.",
      "Explain why predictors are standardized", "What are some reasons for standardizing predictors?"),
    q(0, 600, "As the penalty in a ridge regression gets <b>larger</b>, what happens to the coefficients?",
      "They shrink toward zero.",
      ["They get smaller", "They move closer to 0"],
      "A larger penalty means a simpler, less flexible model. The size of the penalty is chosen by cross-validation.",
      "Describe the effect of the penalty size", "What is tuning?"),
    q(0, 700, "A LASSO regression is fitted with an <b>enormous</b> penalty, so every coefficient becomes zero. The average of the target in the training data is 3.1. What does the model predict for a new observation?",
      "3.1, the mean of the target, for every observation.",
      ["The mean", "3.1 for everyone"],
      "With all slopes at zero only the intercept is left, and the best constant prediction is the average.",
      "Reason about the effect of the penalty size", "What is the purpose of using a penalty?"),

    # ------------------------------------------------------------------ KNN & Decision Trees
    q(1, 100, "A <b>3-nearest-neighbors regression</b> finds neighbors with prices $400k, $500k and $600k. What does it predict?",
      "$500k, the average of the three neighbors.",
      ["500,000", "500"],
      "KNN regression averages the neighbors' values. KNN classification takes a majority vote.",
      "Explain how KNN predicts", "For each of the methods we have seen, what's the basic idea behind how it works?"),
    q(1, 200, "Is k-nearest neighbors a <b>parametric</b> or a <b>non-parametric</b> model?",
      "Non-parametric.",
      ["Non-parametric: no equation or coefficients"],
      "Parametric models (linear, logistic regression) assume a formula and estimate its coefficients. KNN and decision trees predict from the data directly.",
      "Distinguish parametric from non-parametric models", "What is a parametric versus a non-parametric model?"),
    q(1, 300, "Why should features be <b>standardized</b> before using KNN?",
      "KNN uses distances, and a feature with large numbers (like square feet) would dominate the distance.",
      ["So every feature counts equally in the distance", "Distances depend on units"],
      "After standardizing, a difference of one standard deviation counts the same for every feature.",
      "Explain why predictors are standardized", "What are some reasons for standardizing predictors?"),
    q(1, 400, "In a <b>regression tree</b>, what value is predicted for an observation that lands in a leaf?",
      "The average of the training observations in that leaf.",
      ["The mean of the leaf", "The leaf's average target value"],
      "For a classification tree it is the most common class in the leaf.",
      "Explain how a decision tree predicts", "For each of the methods we have seen, what's the basic idea behind how it works?"),
    q(1, 500, "In KNN, which is more likely to <b>overfit</b>: k = 1 or k = 50?",
      "k = 1.",
      ["k = 1, the most flexible"],
      "With k = 1 the model copies its single nearest training point, noise included. Large k averages over many points and is smoother.",
      "Relate a tuning parameter to flexibility", "What is overfitting versus underfitting?"),
    q(1, 600, "Name <b>one</b> setting that stops a decision tree from growing too large.",
      "Any one of: maximum depth, minimum samples per leaf, minimum samples to split, maximum number of leaves.",
      ["max_depth", "min_samples_leaf", "min_samples_split", "max_leaf_nodes", "ccp_alpha"],
      "Without a limit, a tree keeps splitting until it has memorized the training data.",
      "Identify the main parameters of a decision tree", "What are the main parameters of the different models?"),
    q(1, 700, "A KNN model is fitted <b>without scaling</b> on square feet and bedrooms. Which <b>two homes</b> are the nearest neighbors of a 1,500 sq ft, 3-bedroom home?"
      + table(["home", "sqft", "bedrooms"], [["A", "1,600", 2], ["B", "1,700", 5], ["C", "2,500", 3]]),
      "A and B. Without scaling, the distance is almost entirely the difference in square feet.",
      ["A and B"],
      "A is about 100 sq ft away, B about 200, C about 1,000. C matches on bedrooms, but bedrooms barely affect the distance.",
      "Trace a KNN prediction", "What are some reasons for standardizing predictors?"),

    # ------------------------------------------------------------------ Classifiers
    q(2, 100, "A model predicts whether a loan will <b>default (yes or no)</b>. Is this regression or classification?",
      "Classification: the target is a category.",
      ["Classification", "Binary classification"],
      "Two categories make it binary classification.",
      "Distinguish regression from classification", "What is the difference between regression and classification?"),
    q(2, 200, "Before it predicts a class, what does a <b>logistic regression</b> estimate for each observation?",
      "A probability (of belonging to the target class).",
      ["The probability of class 1", "A number between 0 and 1"],
      "The class comes from comparing that probability with a threshold, usually 0.5.",
      "Describe the output of logistic regression", "For each of the methods we have seen, what's the basic idea behind how it works?"),
    q(2, 300, "A classifier estimates P(default) = <b>0.30</b> for a borrower. With the usual threshold of 0.5, which class is predicted?",
      "No default, because 0.30 is below 0.5.",
      ["Not default", "The negative class"],
      "Predict the target class only when its probability is above the threshold.",
      "Apply a classification threshold", "What are some error scores used for classification?"),
    q(2, 400, "What <b>shape</b> is the decision boundary of a linear classifier?",
      "A straight line (a flat plane when there are more than two features).",
      ["A line", "Linear", "A hyperplane"],
      "Logistic regression, LDA and the support vector classifier are all linear classifiers.",
      "Define a linear classifier", "What is a linear classifier?"),
    q(2, 500, "A target has <b>4 classes</b>, and you use <b>one-vs-rest</b> with a binary classifier. How many models are fitted?",
      "4: one for each class against all the others.",
      ["Four"],
      "The predicted class is the one whose model gives the highest score. (One-vs-one would fit a model for every pair: 6.)",
      "Adapt binary classifiers to multiclass problems", "How can you adapt binary classification methods to multiclass problems?"),
    q(2, 600, "What does a <b>support vector machine</b> have that a support vector classifier does not?",
      "A kernel, which lets the boundary be curved (non-linear).",
      ["A kernel", "Non-linear boundaries"],
      "A support vector classifier draws a straight boundary with the widest margin.",
      "Distinguish SVC from SVM", "What is the difference between a support vector classifier and a support vector machine?"),
    q(2, 700, "One class sits in a blob at the center of a plot, and the other class forms a <b>ring</b> around it. Which would classify better: <b>LDA</b> or <b>KNN</b>?",
      "KNN. No straight line can separate a blob from a ring around it, and LDA can only draw a straight line.",
      ["KNN"],
      "Ask what shape of boundary a method can draw, and compare it with the shape the data need.",
      "Choose a classifier from the shape of the data", "What is a linear classifier?"),

    # ------------------------------------------------------------------ Scores & Validation
    q(3, 100, "A model is evaluated on data it has <b>never seen</b>. Is that the training error or the test error?",
      "The test error.",
      ["Test error", "Out-of-sample error"],
      "Training error is measured on the data used to fit the model and is always optimistic.",
      "Distinguish train error from test error", "What is train error versus test error?"),
    q(3, 200, "A model has a very low training error and a much higher test error. Is it <b>overfitting</b> or <b>underfitting</b>?",
      "Overfitting.",
      ["Overfit"],
      "It has learned the noise in the training data. An underfit model does badly on both.",
      "Recognize overfitting", "What is overfitting versus underfitting?"),
    q(3, 300, "In <b>5-fold</b> cross-validation, how many times is the model fitted?",
      "5 times: each fold is held out once while the model is fitted on the other four.",
      ["Five"],
      "The five test scores are averaged into one estimate of test error.",
      "Explain how cross-validation works", "What is the purpose of cross-validation and how does it work?"),
    q(3, 400, "A model flags <b>40</b> transactions as fraud, and <b>30</b> of those really are fraud. What is its <b>precision</b>?",
      "30 / 40 = 0.75.",
      ["0.75", "75%", "3/4"],
      "Precision = of the cases the model flagged, the share that were right.",
      "Compute precision", "What are some error scores used for classification?"),
    q(3, 500, "For a medical screening test, a <b>missed case is far worse than a false alarm</b>. Should you focus on precision or recall?",
      "Recall.",
      ["Recall", "Sensitivity", "True positive rate"],
      "Recall is the share of actual cases the model catches, so high recall means few missed cases.",
      "Match a metric to the cost of errors", "What are some error scores used for classification?"),
    q(3, 600, "10 of 100 patients have a disease. A model has <b>90% accuracy</b>. Why is that not impressive?",
      "Predicting \"no disease\" for everyone also gets 90%, and it finds none of the sick patients.",
      ["The baseline is already 90%", "Always guessing the majority class gets 90%"],
      "With unbalanced classes, compare accuracy with the majority-class baseline and look at recall and precision.",
      "Evaluate accuracy against a baseline", "What are some error scores used for classification?"),
    q(3, 700, "An analyst tries three penalty values and picks the one with the best accuracy <b>on the same data used to fit the models</b>. What should have been used instead?",
      "Cross-validation (accuracy on data the model did not see).",
      ["Cross-validated accuracy", "A validation or test set", "GridSearchCV"],
      "Training accuracy always favors the most flexible model. Tuning must be judged on held-out data.",
      "Explain how tuning should be done", "What is tuning?"),

    # ------------------------------------------------------------------ Ensemble Methods
    q(4, 100, "What is an <b>ensemble</b> model?",
      "A model that combines the predictions of several models.",
      ["A combination of models", "Many models voting or averaged"],
      "The combination is usually more accurate and more stable than any one member.",
      "Define an ensemble", "What is an ensemble model?"),
    q(4, 200, "Three regression models predict $200k, $230k and $260k for a house. What does a <b>voting regressor</b> predict?",
      "$230k, the average.",
      ["230,000", "230"],
      "In regression, voting means averaging the predictions.",
      "Explain voting in regression", "How does voting work in regression? In classification?"),
    q(4, 300, "Three classifiers predict <b>A, B, A</b> for an observation. What does a <b>voting classifier</b> predict?",
      "A, the majority.",
      ["A"],
      "In classification, voting means taking the most common prediction.",
      "Explain voting in classification", "How does voting work in regression? In classification?"),
    q(4, 400, "A <b>random forest</b> is an ensemble of which kind of model?",
      "Decision trees.",
      ["Trees"],
      "Each tree is fitted to a different bootstrap sample, and their predictions are averaged (or voted).",
      "Describe a random forest", "For each of the methods we have seen, what's the basic idea behind how it works?"),
    q(4, 500, "A <b>bootstrap sample</b> is drawn from the training data. Is it drawn with or without replacement?",
      "With replacement, so some rows appear more than once and some not at all.",
      ["With replacement"],
      "It has the same number of rows as the training data. Bagging fits one tree to each bootstrap sample.",
      "Describe bagging", "What is an ensemble model?"),
    q(4, 600, "In <b>boosting</b>, what is each new tree fitted to?",
      "The errors (residuals) left by the trees before it.",
      ["The residuals", "The mistakes of the previous trees"],
      "Boosting builds small trees one after another. Bagging builds its trees independently and averages them.",
      "Compare bagging and boosting", "For each of the methods we have seen, what's the basic idea behind how it works?"),
    q(4, 700, "Three classifiers give P(yes) = <b>0.9, 0.4, 0.4</b>. <b>Soft voting</b> averages the probabilities. What class does it predict?",
      "Yes: the average is about 0.57, which is above 0.5.",
      ["Yes"],
      "(0.9 + 0.4 + 0.4) / 3 ≈ 0.57. Hard voting would say no, because two of the three models are below 0.5.",
      "Explain soft voting", "How does voting work in regression? In classification?"),

    # ------------------------------------------------------------------ Clustering & Unsupervised
    q(5, 100, "Does <b>unsupervised</b> learning have a target variable?",
      "No. It looks for structure, such as groups, in the features alone.",
      ["No target", "No labels"],
      "Regression and classification are supervised: they predict a target.",
      "Distinguish supervised from unsupervised learning", "What is supervised versus unsupervised learning?"),
    q(5, 200, "In <b>k-means</b>, what does the <b>k</b> stand for?",
      "The number of clusters.",
      ["How many clusters", "The number of groups / centers"],
      "You choose k before running the algorithm.",
      "Describe how k-means works", "What are some basic clustering methods and how do they work?"),
    q(5, 300, "K-means has just assigned every point to its nearest center. What does it do to each <b>center</b> next?",
      "Moves it to the mean of the points assigned to it.",
      ["Recomputes it as the average of its points", "Updates the centroid"],
      "Assign, then update, and repeat until no point changes cluster.",
      "Describe how k-means works", "What are some basic clustering methods and how do they work?"),
    q(5, 400, "A cluster contains the points (2, 0), (4, 2) and (6, 4). Where is its <b>center</b>?",
      "(4, 2): the mean of each coordinate.",
      ["4, 2", "x = 4, y = 2"],
      "(2 + 4 + 6) / 3 = 4 and (0 + 2 + 4) / 3 = 2.",
      "Carry out the k-means update step", "What are some basic clustering methods and how do they work?"),
    q(5, 500, "In an <b>elbow plot</b> for k-means, which k do you look for?",
      "The k at the bend: after it, adding another cluster improves the fit only a little.",
      ["The elbow", "Where the curve flattens"],
      "The within-cluster sum of squares always decreases as k grows, so the smallest value cannot be used.",
      "Explain how the number of clusters is chosen", "What are some basic clustering methods and how do they work?"),
    q(5, 600, "In <b>hierarchical clustering</b>, how do you get a set of clusters from the dendrogram?",
      "Cut the tree at a chosen height.",
      ["Cut the dendrogram", "Draw a horizontal line across it"],
      "The method merges the two closest clusters again and again; cutting lower gives more clusters.",
      "Describe hierarchical clustering", "What are some basic clustering methods and how do they work?"),
    q(5, 700, "A retailer has each customer's spending and number of visits, and wants to sort customers into groups. <b>Nobody has labeled the customers.</b> What kind of method is needed?",
      "Clustering (unsupervised learning), for example k-means.",
      ["Clustering", "K-means", "Unsupervised learning"],
      "There is no target to predict, so it cannot be regression or classification.",
      "Choose the type of method for a business problem", "What are the main ideas and goals of machine learning?"),
]


# Grading keys for the STANDARD set (the CHALLENGE questions carry theirs inline).
STANDARD_KEYS = {
    "c1-100": [["regress"]], "c1-200": [["120"], ["square", "sq", "foot", "feet", "sqft"]],
    "c1-300": [["overfit", "shrink", "regulariz", "variance", "flexib", "simpler", "smaller"]], "c1-400": [["lasso"]],
    "c1-500": [["scale", "unit", "equal", "fair", "same"]], "c1-600": [["shrink", "small", "zero", "0", "decrease", "closer", "toward"]],
    "c1-700": [["3.1", "mean", "average"]],
    "c2-100": [["500000", "500"]], "c2-200": [["non"]], "c2-300": [["distance", "dominat", "scale", "unit"]], "c2-400": [["average", "mean"]],
    "c2-500": [["1", "one$"]], "c2-600": [["depth", "leaf", "leaves", "split", "ccp", "prun"]], "c2-700": [["a"], ["b"]],
    "c3-100": [["classif"]], "c3-200": [["probab"]], "c3-300": [["no$", "negative", "won't", "below", "not default", "non-default", "will not"]],
    "c3-400": [["line", "straight", "plane"]], "c3-500": [["4", "four"]], "c3-600": [["kernel", "non-linear", "nonlinear", "curve"]],
    "c3-700": [["knn", "nearest", "k-nearest"]],
    "c4-100": [["test"]], "c4-200": [["overfit"]], "c4-300": [["5", "five"]], "c4-400": [["0.75", ".75", "75", "3/4"]],
    "c4-500": [["recall", "sensitivity"]], "c4-600": [["baseline", "everyone", "always", "majority", "all$", "imbalanc", "unbalanc", "no disease"]],
    "c4-700": [["cross", "validation", "held", "test", "unseen", "cv"]],
    "c5-100": [["combin", "several", "multiple", "many", "more than one"]], "c5-200": [["230000", "230"]], "c5-300": [["a"]], "c5-400": [["tree"]],
    "c5-500": [["with$"]], "c5-600": [["error", "residual", "mistake", "wrong"]], "c5-700": [["yes"]],
    "c6-100": [["no$", "without", "none", "not have", "does not", "doesn't"]], "c6-200": [["number", "how many", "count"], ["cluster", "group", "center", "centroid"]],
    "c6-300": [["mean", "average", "centroid", "middle"]], "c6-400": [["4"], ["2"]], "c6-500": [["elbow", "bend", "flatten", "level", "kink", "slow"]],
    "c6-600": [["cut", "line", "height", "slice"]], "c6-700": [["cluster", "k-means", "kmeans", "unsupervised"]],
}

CONFUSION = table(["", "predicted Y", "predicted N", "total"], [["actual Y", 80, 20, 100], ["actual N", 10, 40, 50]])

CHALLENGE = [
    # ------------------------------------------------------------------ Regression & Penalties
    q(0, 100, "A fitted model is <code>price = 50,000 + 120 × sqft + 8,000 × bedrooms</code>. What price does it predict for a 1,000 sq ft home with 2 bedrooms?",
      "$186,000.", ["186,000", "186k"], "50,000 + 120 × 1,000 + 8,000 × 2 = 50,000 + 120,000 + 16,000.",
      "Use a fitted linear model to predict", "What are the components of a predictive model?", [["186000", "186"]]),
    q(0, 200, "A categorical feature <code>style</code> has 5 categories. After one-hot encoding (dummifying) with every category kept, how many columns represent it?",
      "5, one column for each category.", ["Five"], "Each column is 1 if the home has that style and 0 otherwise.",
      "Describe dummy variables", "What are the components of a predictive model?", [["5", "five"]]),
    q(0, 300, "On standardized features, a LASSO regression returns coefficients: sqft 0.6, bedrooms 0.0, age −0.2. Which feature did LASSO <b>drop</b> from the model?",
      "Bedrooms: its coefficient is exactly zero.", ["Bedrooms"], "A zero coefficient means the feature has no effect on the prediction. Ridge would have left a small non-zero value.",
      "Read LASSO output", "What is the main practical difference between LASSO and ridge penalty?", [["bed"]]),
    q(0, 400, "As the penalty in a ridge regression increases, does the <b>training error</b> go up or down?",
      "Up: the model is less free to fit the training data.", ["It increases"], "The hope is that the test error goes down, at least at first. Cross-validation finds the best penalty.",
      "Relate the penalty to training error", "What is the purpose of using a penalty?", [["up", "increas", "higher", "larger", "worse", "rise"]]),
    q(0, 500, "A model is trained on <code>pd.get_dummies(train)</code>, where <code>style</code> has 5 categories. Two new homes, with only 2 different styles, are prepared with <code>pd.get_dummies(new)</code>. What goes wrong when you call <code>predict</code>?",
      "The new data has fewer dummy columns than the training data, so the columns do not match what the model was fitted on.",
      ["The columns do not line up", "Missing dummy columns"], "Fix: put a OneHotEncoder in a pipeline, so the encoding is learned from the training data and reused.",
      "Explain why preprocessing must be learned from training data", "What are some reasons for using a pipeline?", [["column", "dummy", "dummies", "feature", "categor", "match", "mismatch"]]),
    q(0, 600, "The coefficient on <code>sqft</code> is 150 in a model with no other features, and 120 once <code>bedrooms</code> is added. Why did it change?",
      "Square footage and bedrooms are correlated. The 120 is the effect of square footage holding bedrooms fixed; the 150 also absorbed the effect of having more bedrooms.",
      ["The features are related", "Holding bedrooms constant"], "A coefficient in a multiple regression is always interpreted with the other features held constant.",
      "Interpret coefficients in a multiple regression", "How do you interpret coefficients in parametric models?", [["correlat", "related", "holding", "fixed", "constant", "controll", "account", "overlap", "collinear"]]),
    q(0, 700, "A LASSO regression with an enormous penalty has every coefficient at zero. The target has mean 3.1 and standard deviation 0.5 in the training data. About what is the model's <b>training RMSE</b>?",
      "About 0.5, the standard deviation of the target.", ["0.5"], "The model predicts the mean for everyone, and the typical distance from the mean is the standard deviation.",
      "Reason about the effect of the penalty size", "What are some error scores used for regression?", [["0.5", ".5", "standard deviation", "sd"]]),

    # ------------------------------------------------------------------ KNN & Decision Trees
    q(1, 100, "A 5-nearest-neighbors <b>classifier</b> finds neighbors with classes A, A, B, A, B. What does it predict?",
      "A: three of the five neighbors.", ["A"], "KNN classification takes a majority vote; the predicted probability of A is 3/5.",
      "Explain how KNN predicts", "For each of the methods we have seen, what's the basic idea behind how it works?", [["a"]]),
    q(1, 200, "What is the <b>training error</b> of a KNN model with k = 1?",
      "Zero: every training point is its own nearest neighbor.", ["0", "None"], "This is why training error cannot be used to choose k.",
      "Relate flexibility to training error", "What is train error versus test error?", [["0", "zero", "none", "no error"]]),
    q(1, 300, "A regression tree has <b>4 leaves</b>. How many different values can it predict?",
      "4: one value (the leaf's average) for each leaf.", ["Four"], "A tree's predictions come in steps, one per leaf.",
      "Explain how a decision tree predicts", "For each of the methods we have seen, what's the basic idea behind how it works?", [["4", "four"]]),
    q(1, 400, "Does a decision tree need its features to be <b>standardized</b>?",
      "No. A split only asks whether a feature is above or below a cut-off, and rescaling does not change the order of the values.",
      ["No"], "KNN, penalized regression, support vector models and k-means do need it, because they use distances or coefficient sizes.",
      "Explain when standardizing matters", "What are some reasons for standardizing predictors?", [["no$", "doesn't", "does not", "unnecessary", "not need"]]),
    q(1, 500, "A <b>2-nearest-neighbors regression</b> is fitted <b>without scaling</b> on square feet and bedrooms. What price does it predict for a 1,500 sq ft, 3-bedroom home?"
      + table(["home", "sqft", "bedrooms", "price"], [["A", "1,600", 2, "$450k"], ["B", "1,700", 5, "$650k"], ["C", "2,500", 3, "$700k"]]),
      "$550k: the average of A and B, the two nearest in square feet.", ["550,000", "550"], "Without scaling, the distance is almost entirely the difference in square feet, so C is never a neighbor.",
      "Trace a KNN prediction", "What are some reasons for standardizing predictors?", [["550000", "550"]]),
    q(1, 600, "In KNN <b>regression</b>, what does the model predict when k equals the number of training observations?",
      "The mean of the target in the training data, for every observation.", ["The overall average"], "Every training point is a neighbor, so every prediction is the same average: the most extreme underfitting.",
      "Relate a tuning parameter to flexibility", "What is overfitting versus underfitting?", [["mean", "average"]]),
    q(1, 700, "A fully grown decision tree and a tree limited to depth 2 are fitted to the same data. Which has the <b>lower training error</b>?",
      "The fully grown tree (its training error can reach zero).", ["The deep tree", "Fully grown"], "It is also the one more likely to overfit: lower training error does not mean lower test error.",
      "Relate flexibility to training error", "What is overfitting versus underfitting?", [["full", "deep", "grown", "large", "unlimited", "first"]]),

    # ------------------------------------------------------------------ Classifiers
    q(2, 100, "A classifier estimates P(default) = 0.30. If the threshold is lowered to <b>0.25</b>, which class is predicted?",
      "Default, because 0.30 is above 0.25.", ["Default", "The positive class"], "The probability did not change; only the rule for turning it into a class did.",
      "Apply a classification threshold", "What are some error scores used for classification?", [["default", "positive", "yes"]]),
    q(2, 200, "Name one classifier that handles <b>more than two classes</b> naturally, without one-vs-rest or one-vs-one.",
      "KNN, a decision tree, or LDA.", ["KNN", "Decision tree", "LDA", "Random forest"], "Support vector classifiers are inherently binary and need one-vs-rest or one-vs-one.",
      "Identify which models are inherently binary", "Which classification models are inherently binary?", [["knn", "nearest", "tree", "lda", "discriminant", "forest"]]),
    q(2, 300, "A target has <b>4 classes</b>, and you use <b>one-vs-one</b> with a binary classifier. How many models are fitted?",
      "6: one for every pair of classes.", ["Six"], "4 × 3 / 2 = 6 pairs. One-vs-rest would fit 4.",
      "Adapt binary classifiers to multiclass problems", "How can you adapt binary classification methods to multiclass problems?", [["6", "six"]]),
    q(2, 400, "A linear classifier predicts the positive class when <code>2·x₁ − x₂ − 1 &gt; 0</code>. Which class does it predict for the point x₁ = 3, x₂ = 1?",
      "Positive: the score is 2(3) − 1 − 1 = 4, which is above 0.", ["Positive", "Class 1"], "The sign of the score gives the class; its size says how far the point is from the boundary.",
      "Use a linear decision rule", "What is a linear classifier?", [["positive", "1", "yes", "above"]]),
    q(2, 500, "One point on a model's ROC curve is (0.4, 0.8). What does the <b>0.8</b> tell you?",
      "The true positive rate (recall): at that threshold the model catches 80% of the actual positives.", ["Recall is 0.8", "TPR = 0.8"],
      "The 0.4 is the false positive rate: 40% of the actual negatives are wrongly flagged at the same threshold.",
      "Interpret a point on the ROC curve", "What are some error scores used for classification?", [["true positive", "recall", "sensitivity", "tpr", "actual positive"]]),
    q(2, 600, "If you <b>lower</b> the classification threshold, does recall go up or down?",
      "Up (or it stays the same): more observations are predicted positive, so more of the actual positives are caught.", ["It increases"],
      "Precision usually goes down at the same time, because more of the predicted positives are false alarms.",
      "Relate the threshold to recall", "What are some error scores used for classification?", [["up", "increas", "higher", "rise"]]),
    q(2, 700, "In a support vector classifier, a <b>small</b> value of C tolerates more margin violations. Does that make the margin wider or narrower?",
      "Wider.", ["A wider margin"], "Small C: wide margin, many support vectors, a more stable boundary. Large C: narrow margin that follows the training data closely.",
      "Identify the main parameter of a support vector classifier", "What are the main parameters of the different models?", [["wide", "large", "bigger"]]),

    # ------------------------------------------------------------------ Scores & Validation
    q(3, 100, "Use this confusion matrix for a test set of 150. What is the <b>accuracy</b>?" + CONFUSION,
      "120 / 150 = 0.80.", ["0.8", "80%"], "Correct predictions (80 + 40) divided by all predictions.",
      "Compute accuracy", "What are some error scores used for classification?", [["0.8", ".8", "0.80", "80", "120/150", "4/5"]]),
    q(3, 200, "Use this confusion matrix. What is the <b>recall</b> for class Y?" + CONFUSION,
      "80 / 100 = 0.80.", ["0.8", "80%"], "Of the 100 actual Y, the model found 80.",
      "Compute recall", "What are some error scores used for classification?", [["0.8", ".8", "0.80", "80", "80/100", "4/5"]]),
    q(3, 300, "Use this confusion matrix. What is the <b>precision</b> for class Y?" + CONFUSION,
      "80 / 90 ≈ 0.89.", ["0.889", "89%", "8/9"], "Of the 90 predicted Y (80 + 10), 80 really were Y.",
      "Compute precision", "What are some error scores used for classification?", [["0.89", ".89", "0.889", ".889", "89", "88.9", "80/90", "8/9"]]),
    q(3, 400, "Use this confusion matrix. What is the <b>recall for class N</b> (the specificity)?" + CONFUSION,
      "40 / 50 = 0.80.", ["0.8", "80%"], "Of the 50 actual N, the model correctly identified 40.",
      "Compute specificity", "What are some error scores used for classification?", [["0.8", ".8", "0.80", "80", "40/50", "4/5"]]),
    q(3, 500, "A data set has 200 rows. In <b>5-fold</b> cross-validation, how many rows are in each test fold?",
      "40.", ["Forty"], "200 / 5. Each time, the model is fitted on the other 160 rows.",
      "Explain how cross-validation works", "What is the purpose of cross-validation and how does it work?", [["40", "forty"]]),
    q(3, 600, "An analyst standardizes the whole data set first, then runs cross-validation. Information from the held-out rows was used in the scaling. What is this problem called?",
      "Data leakage.", ["Leakage", "Information leaking from the test data"], "Fix: put the scaler in a pipeline, so it is refitted on the training folds each time.",
      "Explain why preprocessing belongs in a pipeline", "What are some reasons for using a pipeline?", [["leak"]]),
    q(3, 700, "Use this confusion matrix. What is the <b>macro-averaged precision</b>?" + CONFUSION,
      "About 0.78: the average of the precision for Y (80/90 ≈ 0.889) and the precision for N (40/60 ≈ 0.667).", ["0.778", "78%"],
      "Macro averaging gives every class equal weight, however many observations it has.",
      "Compute a macro average", "What are some error scores used for classification?", [["0.78", ".78", "0.778", ".778", "78", "77.8", "7/9"]]),

    # ------------------------------------------------------------------ Ensemble Methods
    q(4, 100, "Four regression models predict 210, 240, 270 and 300 (thousand dollars). What does a <b>voting regressor</b> predict?",
      "255 (thousand dollars), the average.", ["255,000"], "(210 + 240 + 270 + 300) / 4.",
      "Explain voting in regression", "How does voting work in regression? In classification?", [["255000", "255"]]),
    q(4, 200, "Five classifiers predict A, B, B, C, B. What does a <b>hard voting</b> classifier predict?",
      "B, the most common prediction.", ["B"], "Hard voting counts class predictions; three of the five say B.",
      "Explain voting in classification", "How does voting work in regression? In classification?", [["b"]]),
    q(4, 300, "About what share of the training rows are <b>left out</b> of a bootstrap sample?",
      "About 37% (roughly a third).", ["37%", "About one third", "0.37"], "About 63% of rows appear at least once. The left-out rows are called out-of-bag.",
      "Describe the bootstrap", "What is an ensemble model?", [["37", "36", "0.37", ".37", "third", "1/3", "33", "0.368"]]),
    q(4, 400, "What does a <b>random forest</b> do at each split that plain bagged trees do not?",
      "It considers only a random subset of the features.", ["Random features at each split", "max_features"], "This makes the trees less alike, so averaging them reduces variance more.",
      "Distinguish random forests from bagging", "For each of the methods we have seen, what's the basic idea behind how it works?", [["feature", "predictor", "variable", "column"]]),
    q(4, 500, "Three classifiers give P(yes) = 0.9, 0.4, 0.4. What does <b>hard voting</b> predict?",
      "No: two of the three models predict no (their probabilities are below 0.5).", ["No"], "Soft voting would predict yes, because the average probability is about 0.57.",
      "Compare hard and soft voting", "How does voting work in regression? In classification?", [["no$"]]),
    q(4, 600, "A boosted model predicts 200 for a house. The next tree predicts a residual of 50, and the learning rate is 0.1. What is the <b>new prediction</b>?",
      "205.", ["205"], "200 + 0.1 × 50. Each tree adds only a fraction of its correction.",
      "Carry out one boosting step", "For each of the methods we have seen, what's the basic idea behind how it works?", [["205"]]),
    q(4, 700, "Which can start to <b>overfit</b> when too many trees are added: a random forest or a boosted model?",
      "The boosted model.", ["Boosting", "Gradient boosting"], "Extra trees in a random forest only stabilize the average. Extra boosted trees keep fitting what is left, eventually noise.",
      "Compare bagging and boosting", "What is overfitting versus underfitting?", [["boost"]]),

    # ------------------------------------------------------------------ Clustering & Unsupervised
    q(5, 100, "What is the within-cluster sum of squares when <b>every observation is its own cluster</b>?",
      "Zero.", ["0"], "Every point sits exactly on its own center. This is why the smallest value cannot be used to choose k.",
      "Explain how the number of clusters is chosen", "What are some basic clustering methods and how do they work?", [["0", "zero"]]),
    q(5, 200, "A point is at (1, 1). The cluster centers are A = (0, 0), B = (4, 1) and C = (1, 5). Which cluster does k-means assign it to?",
      "A: it is the nearest center.", ["A"], "Distances: about 1.4 to A, 3 to B and 4 to C.",
      "Carry out the k-means assignment step", "What are some basic clustering methods and how do they work?", [["a"]]),
    q(5, 300, "A cluster has three observations with values 1, 3 and 5 on one variable, and its center is 3. What is its <b>within-cluster sum of squares</b>?",
      "8.", ["Eight"], "(1 − 3)² + (3 − 3)² + (5 − 3)² = 4 + 0 + 4.",
      "Compute the within-cluster sum of squares", "What are some basic clustering methods and how do they work?", [["8", "eight"]]),
    q(5, 400, "With 12 observations, how many <b>merges</b> does hierarchical clustering make before everything is in one cluster?",
      "11.", ["Eleven"], "It starts with 12 clusters, and each merge reduces the number by one.",
      "Describe hierarchical clustering", "What are some basic clustering methods and how do they work?", [["11", "eleven"]]),
    q(5, 500, "Customers are described by income (in dollars) and age (in years). If k-means is run <b>without standardizing</b>, which variable decides the clusters?",
      "Income: its differences are in the thousands and swamp the differences in age.", ["Income"], "K-means uses distances, and distances depend on units.",
      "Explain why predictors are standardized", "What are some reasons for standardizing predictors?", [["income"]]),
    q(5, 600, "An observation's average distance to its own cluster is 2, and to the nearest other cluster is 5. What is its <b>silhouette</b> value?",
      "0.6.", ["0.6", "3/5"], "(5 − 2) / max(2, 5) = 3 / 5. Values near 1 mean the observation is well placed.",
      "Compute a silhouette value", "What are some basic clustering methods and how do they work?", [["0.6", ".6", "3/5", "60"]]),
    q(5, 700, "A colleague reports that their k-means clustering has \"95% accuracy\". Why does that not make sense?",
      "Clustering has no target: there are no true labels to compare the clusters with, so accuracy cannot be computed.",
      ["No correct answers exist", "It is unsupervised"], "Clusterings are judged by how tight and separated the groups are (inertia, silhouette) and by whether they are useful.",
      "Distinguish supervised from unsupervised learning", "What is supervised versus unsupervised learning?", [["label", "target", "unsupervised", "truth", "true", "correct answer", "nothing to compare"]]),
]

TIEBREAKERS = {
    "standard": dict(id="tiebreaker", category="Tiebreaker", points=0,
        question="<code>GridSearchCV</code> tries <b>6</b> values of k using <b>10-fold</b> cross-validation. How many times is a model fitted during the search?",
        answer="60: each of the 6 settings is fitted once per fold.", alternatives=["60", "61 counting the final refit"],
        explanation="Number of settings × number of folds. One more fit at the end refits the best setting on all the data.",
        objective="Explain how grid search with cross-validation works", review_topic="What is tuning?", all_team=True, key=[["60", "61"]]),
    "challenge": dict(id="tiebreaker", category="Tiebreaker", points=0,
        question="A random forest is fitted to data with <b>25</b> features using <code>max_features=\"sqrt\"</code>. How many features is each split allowed to choose from?",
        answer="5, the square root of 25.", alternatives=["5"], explanation="Each split considers a fresh random subset of that size.",
        objective="Identify the main parameters of a random forest", review_topic="What are the main parameters of the different models?", all_team=True, key=[["5", "five"]]),
}
TITLES = {"standard": "Machine Learning Final Exam Review", "challenge": "Machine Learning Final Exam Review: Challenge Round"}


def matches(key, text):
    """The practice page's grading rule, repeated here to test the keys (keep the two in step)."""
    import re
    t = text.lower().replace(",", "")
    def hit(term):
        whole = term.endswith("$"); term = term.rstrip("$").lower(); e = re.escape(term)
        if re.fullmatch(r"[\d./]+", term): return re.search(r"(?<![\d.])" + e + r"(?![\d])", t) is not None
        if whole or len(term) == 1: return re.search(r"(?<![a-z0-9])" + e + r"(?![a-z0-9])", t) is not None
        return re.search(r"(?<![a-z0-9])" + e, t) is not None
    return all(any(hit(term) for term in group) for group in key)


def main():
    bad = []
    for name, questions in (("standard", STANDARD), ("challenge", CHALLENGE)):
        for x in questions:
            if name == "standard": x["key"] = STANDARD_KEYS[x["id"]]
            assert x["key"], x["id"]
            if not matches(x["key"], x["answer"]): bad.append((name, x["id"], x["answer"][:50]))
        ids = [x["id"] for x in questions]
        assert len(questions) == 42 and len(set(ids)) == 42, name
        bank = dict(set=name, title=TITLES[name], categories=CATEGORIES, point_values=[100, 200, 300, 400, 500, 600, 700],
                    questions=questions, tiebreaker=TIEBREAKERS[name])
        (HERE / f"questions_{name}.json").write_text(json.dumps(bank, indent=2, ensure_ascii=False) + "\n")
        (HERE / f"questions_{name}.js").write_text(
            "// Generated by make_questions.py. Do not edit by hand.\n"
            "window.QUESTION_BANKS = window.QUESTION_BANKS || {};\n"
            f"window.QUESTION_BANKS.{name} = " + json.dumps(bank, ensure_ascii=False) + ";\n"
            f"window.QUESTION_BANK = window.QUESTION_BANKS.{name};\n")
        print(f"wrote questions_{name}.json and .js: {len(questions)} questions")
    assert not bad, f"official answers that fail their own key: {bad}"

if __name__ == "__main__":
    main()
