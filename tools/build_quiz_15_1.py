#!/usr/bin/env python3
r"""Quiz 15-1 (principal component analysis) and the rubric for Lab 15.1.

    python3 tools/build_quiz_15_1.py                   # write the quiz and rubric files (sends nothing to Canvas)
    python3 tools/build_quiz_15_1.py --post --dry-run  # show exactly what would be sent to Canvas
    python3 tools/build_quiz_15_1.py --post            # create the quiz in Canvas as an unpublished New Quiz

8 questions, 1 point each (8 points). Question kinds: "blanks" (fill in the blank, one dropdown per [b#] marker;
the first option listed is the correct one), "mc" (the first choice is the correct one; Canvas shuffles them),
"numeric" (answer and accepted margin). Shared code, the .env format and the output files are described in
tools/canvas_quiz_common.py. The rubric is copied from the lab answer key written by tools/build_week15_1_pca.py.
"""

from canvas_quiz_common import main

QUIZ = dict(
    id="15-1",
    title="Quiz 15-1",
    description="<p>Principal component analysis. Eight questions, one point each.</p>",
    lab="GSB5544_Lab_15_1_Summarizing_Houses_with_Principal_Components",
    questions=[{'kind': 'blanks',
  'text': 'PCA is an [b1] method: it uses [b2]. Each principal component is a [b3] of the standardized variables, '
          'and the first component is the one with the [b4].',
  'blanks': {'b1': ['unsupervised', 'supervised', 'classification'],
             'b2': ['only the explanatory variables',
                    'only the target variable',
                    'the explanatory variables and the target'],
             'b3': ['weighted sum', 'random sample', 'product'],
             'b4': ['largest variance', 'smallest variance', 'highest correlation with the target']}},
 {'kind': 'numeric',
  'text': 'A PCA of four standardized variables gives these proportions of variance explained: <strong>0.55, 0.25, '
          '0.12, 0.08</strong>. What proportion of the variance do the first two components explain together? '
          '(Enter a decimal, e.g., 0.6 instead of 60%)',
  'answer': 0.8,
  'margin': 0.005},
 {'kind': 'numeric',
  'text': 'A PCA of four standardized variables gives these proportions of variance explained: <strong>0.55, 0.25, '
          '0.12, 0.08</strong>. How many components are needed to explain at least 90% of the variance?',
  'answer': 3,
  'margin': 0},
 {'kind': 'numeric',
  'text': "A gymnast's standardized scores on two events are <strong>2</strong> and <strong>&minus;1</strong>. A "
          'principal component has loadings <strong>0.6</strong> and <strong>0.8</strong> on those two events. '
          "What is the gymnast's score on that component?",
  'answer': 0.4,
  'margin': 0.005},
 {'kind': 'numeric',
  'text': 'Two standardized variables have a correlation of <strong>0.5</strong>. What is the variance of their '
          'first principal component?',
  'answer': 1.5,
  'margin': 0.005},
 {'kind': 'mc',
  'text': 'Body mass is recorded in grams (standard deviation about 800) and bill depth in millimeters (standard '
          'deviation about 2). What happens if PCA is run on these variables <em>without</em> standardizing them?',
  'choices': ['The first component is essentially body mass, because it has by far the largest variance',
              'The first component is essentially bill depth, because it has the smallest variance',
              'Nothing changes; PCA gives the same components in any units',
              'PCA cannot be computed on variables with different units']},
 {'kind': 'mc',
  'text': 'In a PCA of six gymnastics event scores, the first component has six loadings that are all positive and '
          'about equal. What does a high score on this component mean?',
  'choices': ['The gymnast scored well across all six events (high overall ability)',
              'The gymnast is much better at one event than at the other five',
              "The gymnast's six scores are very different from each other",
              'The gymnast competed in the final']},
 {'kind': 'mc',
  'text': 'You want to use the first few principal components as inputs to a regression and estimate its test '
          'error by cross-validation. Where should the PCA be done?',
  'choices': ['Inside the pipeline, after the scaler and before the model, so it is refitted on the training folds '
              'each time',
              'Once on the whole data set before cross-validating, so every fold uses the same components',
              'On the target variable instead of the explanatory variables',
              'On the test fold only']}],
)

if __name__ == "__main__":
    main(QUIZ)
