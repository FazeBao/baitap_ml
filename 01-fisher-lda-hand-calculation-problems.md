# Fisher Linear Discriminant Analysis (LDA)

## Progressive Hand-Calculation Problem Set · HCMUT · Dimensionality Reduction

**Course:** CO3117 — Machine Learning · Ho Chi Minh City University of Technology (HCMUT - VNU-HCM)  
**Instructor:** Nguyễn An Khương ([nakhuong@hcmut.edu.vn](mailto:nakhuong@hcmut.edu.vn)) · ORCID: [0000-0002-9910-6387](https://orcid.org/0000-0002-9910-6387)  
**Navigation:** [In-Class Problem Sets Index](README.md) · [Deck 10 Study Guide](../slides-en/DECK-10-DIM-REDUCTION-STUDY-GUIDE.md)

This sequence of ten linked exercises takes students from raw labeled data to the optimal Fisher projection direction, then extends the reasoning from two classes to multiple classes. The inputs are deliberately small and numerically clean, but every exercise requires mathematical interpretation rather than mechanical substitution.

**Design principle**  
Small data, clean arithmetic, and complete conceptual coverage: students must explain why an objective function is needed, why the line joining the class means is not necessarily Fisher-optimal, and why $C$ classes yield at most $C - 1$ independent discriminant directions.

## 1. Problem-set overview

- **Number of exercises:** 10
- **Estimated time:** 100–120 minutes
- **Data:** 2D toy data, 2–3 classes

**Content coverage matrix**

- Exercise 1 — Input, output, $N, D, C, M$, and the API (Slides 3–7)
- Exercise 2 — Class means and geometric projection (Slide 9)
- Exercise 3 — $S_B$, $S_W$, and scatter matrices (Slides 9–12)
- Exercise 4 — Fisher criterion and direction selection (Slide 13)
- Exercise 5 — Generalized eigenproblem and $\mathbf{w}^*$ (Slides 15–17)
- Exercise 6 — Normalization and data transformation (Slides 5, 7, 17)
- Exercise 7 — Derivation and invertibility (Slides 15–17, 26)
- Exercise 8 — Multiclass scatter and $S_T = S_W + S_B$ (Slides 19–24, 28–32)
- Exercise 9 — Eigenvectors, trace, and selection of $M$ (Slides 24–27, 33)
- Exercise 10 — Algorithm validation and limitations (Slides 25–27, 33)

Exercises 1–7 use one shared two-class dataset. Exercises 8–9 use a symmetric three-class dataset to keep the arithmetic compact. Exercise 10 tests independent algorithmic judgment.

---

## 2. Student problem set

### PART A — BINARY LDA · 65 MINUTES

#### Shared data for Exercises 1–7

| Point | $x_1$ | $x_2$ | Class |
| :---: | :---: | :---: | :---: |
| $A$ | $0$ | $0$ | $1$ |
| $B$ | $4$ | $0$ | $1$ |
| $C$ | $2$ | $1$ | $1$ |
| $D$ | $2$ | $-1$ | $1$ |
| $E$ | $2$ | $2$ | $2$ |
| $F$ | $6$ | $2$ | $2$ |
| $G$ | $4$ | $3$ | $2$ |
| $H$ | $4$ | $1$ | $2$ |

The eight points lie in a two-dimensional space. The Fisher-optimal direction is intentionally not shown so that students must derive it.

**Convention**  
Every sample $\mathbf{x}$ is a column vector; every row of the data matrix $X$ is $\mathbf{x}^\top$. Scatter matrices are computed as sums of outer products, without division by $N_k$ or $N_k - 1$, following the convention used in the slides.

---

#### Exercise 1 — Understand the problem before calculating
5 minutes · Slides 3–7 · Recognition and interpretation

a. Write the matrix $X$ and the label vector $\mathbf{t}$.  
b. Determine $N$, $D$, and $C$. If LDA is used for dimensionality reduction, what is the largest possible $M$?  
c. Consider the code snippet below.

```python
lda = LinearDiscriminantAnalysis(n_components=1)
Z = lda.fit(X, t).transform(X)
```

Determine the shape of `Z` and explain the role of the labels `t` when the projection direction is learned.  
d. Explain why `n_components=2` cannot be requested for this two-class dataset.

---

#### Exercise 2 — Class means and linear projection
7 minutes · Slide 9 · Basic calculation

a. Compute the two class-mean vectors $\mathbf{m}_1$ and $\mathbf{m}_2$.  
b. Compute $\mathbf{d} = \mathbf{m}_2 - \mathbf{m}_1$.  
c. Consider the candidate directions $\mathbf{w}_a = [1, 0]^\top$ and $\mathbf{w}_b = [0, 1]^\top$. Compute the squared projected mean separation

$$d_{12}(\mathbf{w}) = \left(\mathbf{w}^\top(\mathbf{m}_2 - \mathbf{m}_1)\right)^2.$$

d. Can the result in part (c) alone establish the Fisher-optimal direction? Explain.

---

#### Exercise 3 — Within-class and between-class scatter
12 minutes · Slides 9–12 · Matrix calculation

a. Compute $S_W^{(1)} = \sum_{\mathbf{x} \in C_1} (\mathbf{x} - \mathbf{m}_1)(\mathbf{x} - \mathbf{m}_1)^\top$.  
b. Compute $S_W^{(2)}$ in the same way.  
c. Compute $S_W = S_W^{(1)} + S_W^{(2)}$.  
d. Compute $S_B = (\mathbf{m}_2 - \mathbf{m}_1)(\mathbf{m}_2 - \mathbf{m}_1)^\top$.  
e. Determine $\text{rank}(S_B)$ and check whether $S_W$ is invertible.

**Requirement**  
Show at least one complete outer-product calculation rather than only the final matrix.

---

#### Exercise 4 — Fisher criterion: which direction is better?
10 minutes · Slide 13 · Quantitative comparison

Using the $S_W$ and $S_B$ obtained above, compute $J(\mathbf{w}) = \frac{\mathbf{w}^\top S_B \mathbf{w}}{\mathbf{w}^\top S_W \mathbf{w}}$ for $\mathbf{w}_1 = [1, 0]^\top$, $\mathbf{w}_2 = [0, 1]^\top$, $\mathbf{w}_3 = [1, 1]^\top$, and $\mathbf{w}_4 = [1, -1]^\top$.

a. Create a table containing $\mathbf{w}^\top S_B \mathbf{w}$, $\mathbf{w}^\top S_W \mathbf{w}$, and $J(\mathbf{w})$.  
b. Rank the four directions by the Fisher criterion.  
c. Explain why a direction with a large distance between projected class means can still have poor discriminative quality.  
d. Prove $J(\alpha \mathbf{w}) = J(\mathbf{w})$ for every $\alpha \neq 0$.

---

#### Exercise 5 — Find the optimal projection direction $\mathbf{w}^*$
12 minutes · Slides 15–17 · Optimization

a. Compute $S_W^{-1}$.  
b. Apply $\mathbf{w}^* \propto S_W^{-1}(\mathbf{m}_2 - \mathbf{m}_1)$.  
c. Normalize $\mathbf{w}^*$ to a unit vector.  
d. Compute $J(\mathbf{w}^*)$ and compare it with the best candidate from Exercise 4.  
e. Verify $S_B \mathbf{w}^* = \lambda S_W \mathbf{w}^*$ and determine $\lambda$.

---

#### Exercise 6 — Transform the data and interpret the geometry
10 minutes · Slides 5, 7, and 17 · Application

Use the direction $\mathbf{w}^*$ from Exercise 5.

a. Compute the unnormalized projections $y = \mathbf{w}^\top \mathbf{x}$ for all eight points, where $\mathbf{w}$ is parallel to $\mathbf{w}^*$, has the smallest integer components, and has a positive first component.  
b. Compute the mean of the projected values in each class.  
c. For $\mathbf{p} = (3, 1)^\top$, compute $\mathbf{w}^\top \mathbf{p}$.  
d. Use the midpoint between the projected class means as a threshold. To which class is $\mathbf{p}$ assigned? Does $\mathbf{p}$ lie exactly on the decision boundary?  
e. If $\mathbf{w}$ is replaced by the unit vector $\mathbf{w}^*$, does the classification conclusion change?

---

#### Exercise 7 — From optimization to the generalized eigenproblem
9 minutes · Slides 15–17 and 26 · Reasoning

a. Let $f(\mathbf{w}) = \mathbf{w}^\top S_B \mathbf{w}$ and $g(\mathbf{w}) = \mathbf{w}^\top S_W \mathbf{w}$. Use the quotient rule to write $\nabla_{\mathbf{w}} J(\mathbf{w})$.  
b. From $\nabla_{\mathbf{w}} J(\mathbf{w}) = \mathbf{0}$, derive $S_B \mathbf{w} = \lambda S_W \mathbf{w}$.  
c. For $S_W = \begin{bmatrix} 2 & 0 \\ 0 & 0 \end{bmatrix}$ and $S_B = \begin{bmatrix} 1 & 0 \\ 0 & 1 \end{bmatrix}$, can $S_W^{-1} S_B$ be used directly? Why or why not?  
d. Suppose a dataset contains many observations, but every observation within each class is identical. Must $S_W$ be invertible?

---

### PART B — MULTICLASS LDA · 50 MINUTES

#### Shared data for Exercises 8–9

Consider $C = 3$ classes in $\mathbb{R}^2$. The class centers are $\mathbf{c}_1 = [0, 0]^\top$, $\mathbf{c}_2 = [3, 0]^\top$, and $\mathbf{c}_3 = [0, 3]^\top$. Each class contains four samples given by

$$\mathbf{c}_k + [1, 0]^\top, \quad \mathbf{c}_k + [-1, 0]^\top, \quad \mathbf{c}_k + [0, 1]^\top, \quad \mathbf{c}_k + [0, -1]^\top.$$

There are twelve points in total, but symmetry reduces the arithmetic substantially. All three classes have the same within-class scatter pattern.

---

#### Exercise 8 — Multiclass scatter matrices
20 minutes · Slides 19–24 and 28–32 · Synthesis

a. Determine $N$, $D$, $C$, and $N_1, N_2, N_3$.  
b. Compute $\mathbf{m}_1, \mathbf{m}_2, \mathbf{m}_3$, and the overall mean $\mathbf{m}$.  
c. Compute $S_W^{(k)}$ for each class, then $S_W = \sum_{k=1}^{3} S_W^{(k)}$.  
d. Apply $S_B = \sum_{k=1}^{3} N_k (\mathbf{m}_k - \mathbf{m})(\mathbf{m}_k - \mathbf{m})^\top$.  
e. Compute $S_T = S_W + S_B$ directly.  
f. Prove $\sum_{k=1}^{C} \sum_{\mathbf{x} \in C_k} (\mathbf{x} - \mathbf{m}_k)(\mathbf{m}_k - \mathbf{m})^\top = \mathbf{0}$. Hence explain why $S_T = \sum_{n=1}^{N} (\mathbf{x}_n - \mathbf{m})(\mathbf{x}_n - \mathbf{m})^\top = S_W + S_B$.

---

#### Exercise 9 — Eigenvectors, trace, and dimension selection
20 minutes · Slides 24–27 and 33 · Analysis

a. Compute $A = S_W^{-1} S_B$.  
b. Find every eigenvalue and eigenvector of $A$. Sort the eigenvalues in descending order.  
c. Normalize the eigenvectors to unit vectors $\mathbf{w}_1$ and $\mathbf{w}_2$, then form $W = [\mathbf{w}_1, \mathbf{w}_2]$.  
d. Compute $J(\mathbf{w}_1)$ and $J(\mathbf{w}_2)$.  
e. Compute $\text{tr}(W^\top S_B W)$, $\text{tr}(W^\top S_W W)$, and their ratio.  
f. If $M = 1$, which direction should be selected? If $M = 2$, write $\mathbf{z} = W^\top (\mathbf{x} - \mathbf{m})$.  
g. Compute the one-dimensional coordinates of the three class centers after projection onto $\mathbf{w}_1$.  
h. Use the linear relationship among $\mathbf{m}_k - \mathbf{m}$ to explain why $M \le C - 1$.

---

#### Exercise 10 — Validate an LDA algorithm
10 minutes · Slides 25–27 and 33 · Critical reasoning

a. For $A = S_W^{-1} S_B$ in Exercise 5, must $A$ be symmetric?  
b. If $A = U \Sigma V^\top$ is a singular value decomposition (SVD), can the columns of $V$ always be used as Fisher-optimal directions? Test the claim using Exercise 5.  
c. Let $N = 4$ and $D = 2$. Class 1 contains two copies of $(1, 0)^\top$; class 2 contains two copies of $(0, 1)^\top$. Is $N \ge D$ sufficient to guarantee that $S_W$ is invertible?  
d. If the two largest multiclass eigenvalues differ, can their eigenvectors both satisfy $S_B \mathbf{w} = \lambda S_W \mathbf{w}$ with the same $\lambda$?  
e. State one method for handling singular $S_W$.

---

## 3. Self-study and hand-calculation guide

- **Stage 1 — Discover the Fisher criterion (Exercises 1–4, 34 minutes):** Compute each scatter component and compare candidate directions before generalizing to the optimal projection.
- **Stage 2 — Derive the optimal direction (Exercises 5–7, 31 minutes):** Compute $\mathbf{w}^*$, project the data, verify the generalized eigenproblem, and check invertibility conditions.
- **Stage 3 — Extend and validate (Exercises 8–10, 50 minutes):** Extend to three classes, work with trace and eigenvalues, select dimensionality, and test algorithmic assumptions.

**Hand-calculation policy**  
A basic four-function calculator with a square-root function is permitted. Python, NumPy, MATLAB, and eigenproblem libraries are not used. Show all intermediate transformations rather than only final answers.
