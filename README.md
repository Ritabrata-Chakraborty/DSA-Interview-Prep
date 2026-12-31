# DSA Interview Prep

A Python study notebook for coding interviews, with a page that plays each solution one line at a time.

- **91 problems, 15 topics:** 56 LeetCode Medium problems plus 35 extensions, mostly Hard.
- **Each problem has** a practice cell, a reference solution, complexity notes and tests.
- **Some have two solutions**, such as DFS and union-find for Number of Islands.

## Use it

**Notebook:** open `DSA_Interview_Prep.ipynb`, run **Setup**, then try a practice cell before you expand its
solution. Practice cells hold my own attempts, and some are unfinished.

**Visualizer:** open the [live page](https://ritabrata-chakraborty.github.io/DSA-Interview-Prep/). It shows
the code, data structures and variables at every step. `visualizer/index.html` also works offline.

After changing a solution, rebuild the page. Pushing to `main` publishes it:

```bash
python3 visualizer/build_visualizer.py
```

Only the Python standard library is needed, plus Jupyter for the notebook.

Problems are paraphrased from [LeetCode](https://leetcode.com). Most are in the [NeetCode 150](https://neetcode.io/practice/practice/neetcode150).
