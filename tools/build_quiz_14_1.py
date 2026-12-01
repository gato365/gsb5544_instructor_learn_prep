#!/usr/bin/env python3
r"""Quiz 14-1 (bagging, random forests and boosting) and the rubric for Lab 14.1.

    python3 tools/build_quiz_14_1.py                   # write the quiz and rubric files (sends nothing to Canvas)
    python3 tools/build_quiz_14_1.py --post --dry-run  # show exactly what would be sent to Canvas
    python3 tools/build_quiz_14_1.py --post            # create the quiz in Canvas as an unpublished New Quiz

10 questions, 1 point each (10 points). Question kinds: "blanks" (fill in the blank, one dropdown per [b#] marker;
the first option listed is the correct one), "mc" (the first choice is the correct one; Canvas shuffles them),
"numeric" (answer and accepted margin). Shared code, the .env format and the output files are described in
tools/canvas_quiz_common.py. The rubric is copied from the lab answer key written by tools/build_week14_1_ensembles.py.
"""

from canvas_quiz_common import main

QUIZ = dict(
    id="14-1",
    title="Quiz 14-1",
    description="<p>Bagging, random forests and boosting. Ten questions, one point each.</p>",
    lab="GSB5544_Lab_14_1_Ensembles_for_Heart_Attack_Risk",
    questions=[{'kind': 'blanks',
  'text': 'Bagging fits each tree to a [b1] of the training data and combines the trees by [b2]. Boosting fits its '
          'trees [b3], and each new tree concentrates on [b4].',
  'blanks': {'b1': ['bootstrap sample', 'random subset of the columns', 'separate test set'],
             'b2': ['averaging their predictions', 'keeping only the best tree', 'multiplying their predictions'],
             'b3': ['one after another', 'independently, in any order', 'on separate test sets'],
             'b4': ['the errors of the trees before it',
                    'a new bootstrap sample',
                    'the observations that are easiest to predict']}},
 {'kind': 'mc',
  'text': 'A training set has 100 rows. What is a bootstrap sample of it?',
  'choices': ['100 rows drawn at random with replacement, so some rows appear more than once and some not at all',
              '100 rows drawn at random without replacement, so every row appears exactly once',
              'A random 63 of the 100 rows, each appearing once',
              'The 100 rows sorted by the target variable']},
 {'kind': 'numeric',
  'text': 'Five bagged classification trees give these predicted probabilities that a passenger survived: '
          '<strong>0.8, 0.3, 0.6, 0.9, 0.4</strong>. What is the bagged predicted probability that the passenger '
          'survived?',
  'answer': 0.6,
  'margin': 0.005},
 {'kind': 'mc',
  'text': 'Five bagged classification trees give these predicted probabilities that a passenger survived: '
          '<strong>0.8, 0.3, 0.6, 0.9, 0.4</strong>. Using a threshold of 0.5, what class does the bagged model '
          'predict?',
  'choices': ['Survived', 'Did not survive']},
 {'kind': 'numeric',
  'text': 'Three bagged regression trees predict sale prices of <strong>210, 240 and 270</strong> thousand dollars '
          'for the same house. What is the bagged prediction, in thousands of dollars?',
  'answer': 240,
  'margin': 0.5},
 {'kind': 'numeric',
  'text': 'A random forest is fitted to data with <strong>16</strong> features, using '
          '<code>max_features="sqrt"</code>. How many features is each split allowed to choose from?',
  'answer': 4,
  'margin': 0},
 {'kind': 'numeric',
  'text': 'A boosted model currently predicts <strong>200</strong> (thousand dollars) for a house. The next tree '
          'predicts a residual of <strong>50</strong> for that house, and the learning rate is '
          "<strong>0.1</strong>. What is the model's new prediction for the house, in thousands of dollars?",
  'answer': 205,
  'margin': 0.05},
 {'kind': 'mc',
  'text': 'Which statement about the number of trees is correct?',
  'choices': ['Adding more trees to a random forest does not cause overfitting; adding too many trees to a boosted '
              'model can',
              'Adding more trees to a boosted model does not cause overfitting; adding too many trees to a random '
              'forest can',
              'Adding more trees causes overfitting in both a random forest and a boosted model',
              'The number of trees affects only how long the model takes to fit, never its predictions']},
 {'kind': 'mc',
  'text': 'What is the one difference between a random forest and bagged decision trees?',
  'choices': ['At each split, a random forest may only choose among a random subset of the features',
              'A random forest fits its trees one after another, each to the errors of the last',
              'A random forest uses the whole training set for every tree instead of bootstrap samples',
              'A random forest uses small trees of depth 1 to 3 instead of deep trees']},
 {'kind': 'numeric',
  'text': 'In boosting, each new tree is fitted to the residuals. A house sold for <strong>300</strong> (thousand '
          'dollars) and the model so far predicts <strong>260</strong>. What is the residual for this house, in '
          'thousands of dollars?',
  'answer': 40,
  'margin': 0.05}],
)

if __name__ == "__main__":
    main(QUIZ)
