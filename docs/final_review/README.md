# Final exam review: quiz board and practice page

Plain HTML, CSS and JavaScript, served by GitHub Pages from this folder. No login is needed for any page.

| Page | Link |
|---|---|
| Game, standard questions | https://gato365.github.io/gsb5544_instructor_learn_prep/final_review/index.html |
| Game, challenge (harder) questions | https://gato365.github.io/gsb5544_instructor_learn_prep/final_review/index.html?set=challenge |
| Answer key, standard | https://gato365.github.io/gsb5544_instructor_learn_prep/final_review/answers.html |
| Answer key, challenge | https://gato365.github.io/gsb5544_instructor_learn_prep/final_review/answers.html?set=challenge |
| Student practice (both sets) | https://gato365.github.io/gsb5544_instructor_learn_prep/final_review/practice.html |

Everything here is public, including the answers. The practice page shows every solution by design.

## Running the game

1. Open a game link on the projector computer.
2. Click **Open answer window**. A second window opens that follows the game and shows the answer, acceptable
   alternatives and explanation for the question on screen; keep it on your own screen. Allow pop-ups if asked.
3. Set teams, time limit and board size, then **Start game**.

The game saves itself in the browser after every click (**Resume saved game** after a reload). The two question sets
keep separate saved games. Controls: space starts and pauses the timer, R reveals the answer; Correct, Wrong (then
an optional steal), Half credit, Pass; Undo, Skip turn, manual score changes, End game; results with a tiebreaker
and prize announcement; a learning summary with accuracy by category and JSON / CSV export.

## Practice page

Students choose a set (standard, challenge or both) and a category, type an answer and press Check. The page
looks for the key idea or number, marks the answer, and shows the solution and explanation. Because typed answers
are matched by key terms, the mark can be wrong either way, so each card has "I had it right" / "I missed it".
Progress and a score by category are kept in the student's own browser only; nothing is sent anywhere.

## Files

| File | |
|---|---|
| `index.html` | the game (`?set=challenge` for the harder set) |
| `answers.html` | the answer window and printable key (`?set=challenge`) |
| `practice.html` | the student practice page |
| `questions_standard.json` / `.js`, `questions_challenge.json` / `.js` | the two banks: 6 categories × 7 values and a tiebreaker each |
| `make_questions.py` | the source of both banks and their grading keys; run `python3 make_questions.py` after editing it |

Every question asks for one thing. Each has `category`, `points`, `question`, `answer`, `alternatives`,
`explanation`, `objective`, `review_topic` and `key` (the terms the practice page looks for; the script checks that
each official answer passes its own key).
