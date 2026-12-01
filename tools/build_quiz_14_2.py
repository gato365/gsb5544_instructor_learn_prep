#!/usr/bin/env python3
r"""Quiz 14-2 (clustering) and the rubric for Lab 14.2.

    python3 tools/build_quiz_14_2.py                   # write the quiz and rubric files (sends nothing to Canvas)
    python3 tools/build_quiz_14_2.py --post --dry-run  # show exactly what would be sent to Canvas
    python3 tools/build_quiz_14_2.py --post            # create the quiz in Canvas as an unpublished New Quiz

10 questions, 1 point each (10 points). Question kinds: "blanks" (fill in the blank, one dropdown per [b#] marker;
the first option listed is the correct one), "mc" (the first choice is the correct one; Canvas shuffles them),
"numeric" (answer and accepted margin). Shared code, the .env format and the output files are described in
tools/canvas_quiz_common.py. The rubric is copied from the lab answer key written by tools/build_week14_2_clustering.py.
"""

from canvas_quiz_common import main

QUIZ = dict(
    id="14-2",
    title="Quiz 14-2",
    description="<p>Clustering: k-means and hierarchical clustering. Ten questions, one point each.</p>",
    lab="GSB5544_Lab_14_2_Segmenting_the_Housing_Market",
    questions=[{'kind': 'blanks',
  'text': 'Clustering is an [b1] method: the data have [b2]. K-means assigns each observation to the [b3], then '
          'moves each center to the [b4], and repeats until nothing changes.',
  'blanks': {'b1': ['unsupervised', 'supervised', 'regression'],
             'b2': ['no target variable', 'a categorical target variable', 'a quantitative target variable'],
             'b3': ['nearest cluster center', 'farthest cluster center', 'largest cluster'],
             'b4': ['mean of the observations assigned to it', 'observation farthest from it', 'origin (0, 0)']}},
 {'kind': 'numeric',
  'text': 'What is the (Euclidean) distance between the point <strong>(3, 4)</strong> and a cluster center at '
          '<strong>(0, 0)</strong>?',
  'answer': 5,
  'margin': 0.01},
 {'kind': 'mc',
  'text': 'A point is at <strong>(1, 1)</strong>. The three cluster centers are A = (0, 0), B = (4, 1) and C = (1, '
          '5). In the assignment step of k-means, which cluster is the point assigned to?',
  'choices': ['A', 'B', 'C']},
 {'kind': 'numeric',
  'text': 'A cluster contains three observations whose values on a single variable are <strong>2, 4 and '
          "9</strong>. In the update step, where does k-means move this cluster's center?",
  'answer': 5,
  'margin': 0.01},
 {'kind': 'numeric',
  'text': 'A cluster contains three observations with values <strong>1, 3 and 5</strong> on a single variable, and '
          "its center is at <strong>3</strong>. What is this cluster's within-cluster sum of squares?",
  'answer': 8,
  'margin': 0.01},
 {'kind': 'mc',
  'text': 'What happens to the within-cluster sum of squares (inertia) as the number of clusters k increases?',
  'choices': ['It always decreases, so the smallest value cannot be used directly to choose k',
              'It always increases, so the largest value identifies the best k',
              'It decreases until the correct k and then increases',
              'It does not depend on k']},
 {'kind': 'mc',
  'text': 'In an elbow plot of the within-cluster sum of squares against k, which k does the plot suggest?',
  'choices': ['The k after which adding another cluster reduces the sum of squares only a little',
              'The largest k on the plot',
              'The k at which the sum of squares is exactly zero',
              'The k at which the sum of squares is largest']},
 {'kind': 'numeric',
  'text': "An observation's average distance to the other observations in its own cluster is <strong>2</strong>, "
          'and its average distance to the observations in the nearest other cluster is <strong>5</strong>. What '
          'is its silhouette value? (Enter a decimal, e.g., 0.25)',
  'answer': 0.6,
  'margin': 0.005},
 {'kind': 'mc',
  'text': 'Income is recorded in dollars and age in years. Why should these variables be standardized before '
          'running k-means?',
  'choices': ['Distances would otherwise be dominated by income, the variable with the largest numbers',
              'K-means cannot be computed on variables with different units',
              'Standardizing guarantees that the clusters are the same size',
              'Standardizing tells k-means how many clusters to use']},
 {'kind': 'numeric',
  'text': 'Hierarchical (agglomerative) clustering starts with every observation as its own cluster and merges the '
          'two closest clusters at each step. With <strong>12</strong> observations, how many merges does it take '
          'to end with a single cluster?',
  'answer': 11,
  'margin': 0}],
)

if __name__ == "__main__":
    main(QUIZ)
