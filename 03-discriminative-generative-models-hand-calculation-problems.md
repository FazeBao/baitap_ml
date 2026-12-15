# Discriminative vs. Generative Models: Logistic Regression, Maximum Entropy, and Linear-Chain CRFs

## Progressive Hand-Calculation Problem Set · HCMUT · Discriminative Models

**Course:** CO3117 — Machine Learning · Ho Chi Minh City University of Technology (HCMUT - VNU-HCM)  
**Instructor:** Nguyễn An Khương ([nakhuong@hcmut.edu.vn](mailto:nakhuong@hcmut.edu.vn)) · ORCID: [0000-0002-9910-6387](https://orcid.org/0000-0002-9910-6387)  
**Navigation:** [In-Class Problem Sets Index](README.md) · [Deck 11 Study Guide](../slides-en/DECK-11-DISCRIMINATIVE-MODELS-STUDY-GUIDE.md)

This sequence of ten linked exercises takes students from the foundational distinction between generative joint distributions $p(y, x)$ and discriminative conditional distributions $p(y \mid x)$, through feature-based linear classifiers, Naive Bayes in exponential form, empirical versus model feature expectations, and the Lagrangian derivation of Maximum Entropy, to hand-tracing a Linear-Chain Conditional Random Field (CRF) and comparing global versus local normalization. The inputs and numbers are deliberately small, exact, and integer- or clean-fraction-friendly, requiring mathematical derivation and structural interpretation rather than mechanical substitution.

**Design principle**  
Small data, exact arithmetic, and complete conceptual coverage: students must see why overlapping features fit naturally into log-linear discriminative models, why solving the Maximum Entropy consistency constraint yields the exact same parameter vector as maximizing conditional log-likelihood, why global normalization in a Linear-Chain CRF differs fundamentally from local normalization, and how sample size governs the trade-off between generative and discriminative classifiers.

## 1. Problem-set overview

- **Number of exercises:** 10
- **Estimated time:** 110–120 minutes
- **Data:** $2 \times 2$ discrete joint table, 4-token NLP tagging dataset, 2-token sequence labeling problem
- **Slide deck alignment:** `DGModels.pdf` (Slides 1–19) & [`DECK-11-DISCRIMINATIVE-MODELS-STUDY-GUIDE.md`](../slides-en/DECK-11-DISCRIMINATIVE-MODELS-STUDY-GUIDE.md)

**Content coverage matrix**

- Exercise 1 — Generative Joint vs. Discriminative Conditional Distributions and Model Taxonomy (Slides 3, 17, 19)
- Exercise 2 — Feature-Based Linear Classifiers and Overlapping NLP Indicator Features (Slides 4–6)
- Exercise 3 — Naive Bayes Expressed as an Exponential (Log-Linear) Model (Slides 5, 10)
- Exercise 4 — Empirical Expectation, Model Expectation, and the Consistency Constraint (Slides 7–8)
- Exercise 5 — Logistic Regression Posteriors, Closed-Form Consistency, and Conditional MLE (Slides 9, 11)
- Exercise 6 — Conditional Entropy Calculation and the Principle of Maximum Entropy (Slide 12)
- Exercise 7 — Lagrangian Derivation of the Maximum Entropy Softmax Distribution (Slides 13–15)
- Exercise 8 — Hand-Tracing a Linear-Chain CRF on a Two-Token Sequence (Slides 18–19)
- Exercise 9 — Partition Function Complexity, Forward Matrix Pass, and Global vs. Local Normalization (Slides 18–19)
- Exercise 10 — Critical Model Diagnostics, Slide Notation Checks, and Model Selection (Slides 3, 10–11, 14, 17–19)

Exercises 1–3 build the discriminative versus generative foundation and feature-function view. Exercises 4–7 connect feature expectations, Logistic Regression, and Maximum Entropy optimization. Exercises 8–10 extend the log-linear framework to structured sequences via Linear-Chain CRFs and test critical algorithmic judgment.

---

## 2. Student problem set

### PART A — GENERATIVE VS. DISCRIMINATIVE & FEATURE-BASED LINEAR CLASSIFIERS · 35 MINUTES

#### Exercise 1 — Generative joint vs. discriminative conditional distributions
10 minutes · Slides 3, 17, and 19 · Probability & taxonomy

Consider a discrete classification task with binary class label $y \in \{0, 1\}$ and discrete observation $x \in \{a, b\}$. Suppose the true joint distribution $p(y, x)$ is given by the following table.

| Label $y$ | $x = a$ | $x = b$ |
| :---: | :---: | :---: |
| $y = 0$ | $0.30$ | $0.20$ |
| $y = 1$ | $0.10$ | $0.40$ |

a. Verify that the table defines a valid joint probability distribution. Compute the class prior $p(y)$ for $y \in \{0, 1\}$ and the observation marginal $p(x)$ for $x \in \{a, b\}$.  
b. Compute the class-conditional likelihoods $p(x \mid y)$ for all four $(x, y)$ pairs as exact fractions.  
c. Compute the discriminative conditional probabilities $p(y \mid x)$ for all four $(y, x)$ pairs as exact fractions, and determine the Bayes-optimal predicted class $\hat{y}(x) = \arg\max_{y \in \{0, 1\}} p(y \mid x)$ for $x = a$ and $x = b$.  
d. Explain why a generative model (which learns $p(y, x) = p(y) p(x \mid y)$) can synthesize new pairs $(y, x)$, whereas a discriminative model (which learns only $p(y \mid x)$) cannot.  
e. Place the four model families from Slides 17 and 19 — **Naive Bayes**, **Logistic Regression**, **Hidden Markov Models (HMMs)**, and **Linear-Chain CRFs** — into a $2 \times 2$ matrix with rows `(Generative, Discriminative)` and columns `(Single-Label, Sequence)`.

---

#### Shared data for Exercises 2 and 4
Consider an NLP token classification dataset of $D = 4$ observed `(token, class)` pairs with class set $\mathcal{C} = \{\text{NUM}, \text{ID}\}$ (inspired by Slide 6).

| Index $i$ | Token $x_i$ | True Class $y_i$ |
| :---: | :---: | :---: |
| $1$ | `"2026"` | `NUM` |
| $2$ | `"99"` | `NUM` |
| $3$ | `"2026a"` | `ID` |
| $4$ | `"may"` | `ID` |

Define three binary indicator feature functions $f_m(c, x) \in \{0, 1\}$ using the indicator notation $\mathbf{1}(\cdot)$ as follows

$$f_1(c, x) = \mathbf{1}(c = \text{NUM} \land x \text{ contains only digits}),$$

$$f_2(c, x) = \mathbf{1}(c = \text{NUM} \land x \text{ contains at least one digit}),$$

$$f_3(c, x) = \mathbf{1}(c = \text{ID} \land x \text{ contains at least one letter}).$$

---

#### Exercise 2 — Feature-based linear classifiers and overlapping features
10 minutes · Slides 4–6 · Feature evaluation & linear scoring

a. Construct a table showing the values of $f_1(c, x_i)$, $f_2(c, x_i)$, and $f_3(c, x_i)$ for every token $x_i$ ($i = 1, \dots, 4$) and both candidate classes $c \in \{\text{NUM}, \text{ID}\}$.  
b. Using the feature-based linear classifier from Slide 4 with parameter vector $\boldsymbol{\lambda} = (\lambda_1, \lambda_2, \lambda_3) = (2, 1, 2)$, compute the linear score

$$s(c, x) = \sum_{m=1}^{3} \lambda_m f_m(c, x).$$

Determine the predicted label $\hat{y}(x) = \arg\max_{c \in \mathcal{C}} s(c, x)$ for all four training tokens and for a new unseen token $x_5 = \text{"10b"}$.  
c. Notice that whenever $f_1(\text{NUM}, x) = 1$, we automatically have $f_2(\text{NUM}, x) = 1$. Explain why overlapping, strongly dependent features like $f_1$ and $f_2$ are handled naturally by a discriminative linear classifier, whereas treating them as conditionally independent inputs in Naive Bayes degrades probability calibration.

---

#### Exercise 3 — Naive Bayes as an exponential (log-linear) model
15 minutes · Slides 5 and 10 · Algebraic reformulation

Consider a binary classification problem with $y \in \{0, 1\}$ and two binary observations $\mathbf{x} = (x_1, x_2) \in \{0, 1\}^2$. A Bernoulli Naive Bayes classifier has class priors $p(y = 1) = \frac{1}{3}$ and $p(y = 0) = \frac{2}{3}$, and class-conditional probabilities

$$p(x_1 = 1 \mid y = 1) = \frac{3}{4}, \quad p(x_2 = 1 \mid y = 1) = \frac{1}{2},$$

$$p(x_1 = 1 \mid y = 0) = \frac{1}{4}, \quad p(x_2 = 1 \mid y = 0) = \frac{1}{2}.$$

a. For the test observation $\mathbf{x} = (1, 0)$, compute the unnormalized joint probabilities $p(y) \prod_{m=1}^{2} p(x_m \mid y)$ for $y = 1$ and $y = 0$ as exact fractions. Compute the posterior $p(y = 1 \mid \mathbf{x})$ and state the predicted class.  
b. Starting from the Naive Bayes decision rule on Slide 10, rewrite the unnormalized score in exponential form

$$p(y) \prod_{m=1}^{2} p(x_m \mid y) = \exp\left(\log p(y) + \sum_{m=1}^{2} \log p(x_m \mid y)\right).$$

Explicitly define the indicator features $f_m(y, \mathbf{x})$ and weights $\lambda_m$ so that the exponent takes the linear form $\sum_k \lambda_k f_k(y, \mathbf{x})$.  
c. Derive the exact log-odds $\ln \frac{p(y = 1 \mid \mathbf{x})}{p(y = 0 \mid \mathbf{x})}$ as a linear function $w_0 + w_1 x_1 + w_2 x_2$. Compute exact expressions for $w_0$, $w_1$, and $w_2$ in terms of natural logarithms, and verify your formula at $\mathbf{x} = (1, 0)$ against part (a).  
d. Slide 10 concludes that a Naive Bayes classifier is an exponential model. Explain in 2–3 sentences why Logistic Regression shares the same linear log-odds functional form yet can achieve lower asymptotic classification error than Naive Bayes.

---

### PART B — LOGISTIC REGRESSION & MAXIMUM ENTROPY DERIVATION · 45 MINUTES

#### Exercise 4 — Empirical expectation, model expectation, and consistency
10 minutes · Slides 7–8 · Feature expectations

Return to the $D = 4$ NLP dataset and indicator features $f_1, f_2, f_3$ from Exercise 2.

a. Using the Slide 7 definition, compute the empirical expectation of each feature

$$\tilde{E}(f_m) = \frac{1}{D} \sum_{i=1}^{D} f_m(y_i, x_i).$$

b. Suppose the model parameters are initialized at $\lambda_1 = \lambda_2 = \lambda_3 = 0$, which yields the uniform conditional distribution $p_0(c \mid x_i) = \frac{1}{2}$ for every token $x_i$ and class $c \in \{\text{NUM}, \text{ID}\}$. Using Slide 8, compute the model expectation of each feature under $p_0$ given by

$$E_{p_0}(f_m) \approx \frac{1}{D} \sum_{i=1}^{D} \sum_{c \in \mathcal{C}} p_0(c \mid x_i) f_m(c, x_i).$$

c. Compute the residual $\Delta_m = \tilde{E}(f_m) - E_{p_0}(f_m)$ for $m = 1, 2, 3$. Which features violate the consistency constraint $E(f_m) = \tilde{E}(f_m)$? For each weight $\lambda_m$, state whether the first gradient ascent update should increase or decrease $\lambda_m$.

---

#### Exercise 5 — Logistic regression posteriors and exact parameter solution
12 minutes · Slides 9 and 11 · Closed-form MLE & consistency

Consider a two-class log-linear model ($y \in \{0, 1\}$) with a single feature $f_1(y, x) = \mathbf{1}(y = 1 \land x = 1)$ and parameter $\lambda_1 \in \mathbb{R}$. We observe $D = 4$ training examples at $x = 1$, consisting of three positive labels ($y = 1$) and one negative label ($y = 0$).

a. Using Slide 9 (with $f_1(0, x) = 0$), write $p(y = 1 \mid x = 1)$ and $p(y = 0 \mid x = 1)$ as functions of $\lambda_1$, confirming the two-class formulas on Slide 11.  
b. Compute the empirical expectation $\tilde{E}(f_1)$ and write the model expectation $E(f_1)$ as a function of $\lambda_1$.  
c. Solve the consistency constraint $E(f_1) = \tilde{E}(f_1)$ analytically for $\lambda_1^*$. Express $\lambda_1^*$ both as an exact natural logarithm and rounded to 4 decimal places.  
d. Write the conditional log-likelihood $\ell(\lambda_1) = \sum_{i=1}^{4} \ln p(y_i \mid x_i)$ as a function of $\lambda_1$. Differentiate $\ell(\lambda_1)$ with respect to $\lambda_1$, set $\frac{d\ell}{d\lambda_1} = 0$, and show that this first-order optimality condition is algebraically identical to the consistency constraint $E(f_1) = \tilde{E}(f_1)$. Evaluate $\ell(\lambda_1^*)$ to 4 decimal places.

---

#### Exercise 6 — Conditional entropy and the principle of maximum entropy
10 minutes · Slide 12 · Information theory & intuition

Consider a single fixed observation $x$ with three possible class labels $\mathcal{Y} = \{A, B, C\}$. Examine three candidate conditional distributions $p(y \mid x)$

- $p_1 = (1, 0, 0)$ (deterministic prediction),
- $p_2 = \left(\frac{1}{2}, \frac{1}{4}, \frac{1}{4}\right)$ (partially concentrated),
- $p_3 = \left(\frac{1}{3}, \frac{1}{3}, \frac{1}{3}\right)$ (uniform).

a. Compute the conditional Shannon entropy in bits for each candidate distribution using

$$H(Y \mid X = x) = -\sum_{y \in \mathcal{Y}} p(y \mid x) \log_2 p(y \mid x),$$

with the standard convention $0 \log_2 0 = 0$ and $\log_2 3 \approx 1.5850$.  
b. Now impose the empirical constraint $p(A \mid x) = \frac{1}{2}$. Among all valid probability distributions $(p(A \mid x), p(B \mid x), p(C \mid x))$ satisfying $p(A \mid x) = \frac{1}{2}$ and $p(A \mid x) + p(B \mid x) + p(C \mid x) = 1$, determine the unique distribution $p^*$ that maximizes $H(Y \mid X = x)$ and verify your answer by differentiating $H$ with respect to $q = p(B \mid x)$.  
c. Explain in 2 sentences how your result in part (b) illustrates the Principle of Maximum Entropy on Slide 12.

---

#### Exercise 7 — Lagrangian derivation of the maximum entropy model
13 minutes · Slides 13–15 · Constrained optimization

On Slides 13–15, the Maximum Entropy model solves the constrained optimization problem

$$p^*(y \mid x) = \arg\max_{p(y \mid x) \in \mathcal{P}} \left( -\sum_{x \in \mathcal{X}} \sum_{y \in \mathcal{Y}} \tilde{p}(x) p(y \mid x) \ln p(y \mid x) \right),$$

subject to the feature consistency constraints $E(f_m) = \tilde{E}(f_m)$ for $m = 1, \dots, M$ and the normalization constraints $\sum_{y \in \mathcal{Y}} p(y \mid x) = 1$ for every $x \in \mathcal{X}$.

a. Write the complete Lagrangian $L(p, \boldsymbol{\lambda}, \boldsymbol{\mu})$, introducing one Lagrange multiplier $\lambda_m$ for each feature constraint $m \in \{1, \dots, M\}$ and one multiplier $\mu(x)$ for each input $x \in \mathcal{X}$.  
b. Compute the partial derivative of each of the three terms in $L$ with respect to $p(y \mid x)$ for a fixed pair $(y, x)$ with $\tilde{p}(x) > 0$.  
c. Set $\frac{\partial L}{\partial p(y \mid x)} = 0$ and solve for $p(y \mid x)$ to obtain

$$p(y \mid x) = \exp\left(\sum_{m=1}^{M} \lambda_m f_m(y, x)\right) \exp\left(\frac{\mu(x)}{\tilde{p}(x)} - 1\right).$$

d. Enforce $\sum_{y' \in \mathcal{Y}} p(y' \mid x) = 1$ to eliminate $\mu(x)$ and recover the closed-form softmax distribution on Slide 15

$$p(y \mid x) = \frac{\exp\left(\sum_{m=1}^{M} \lambda_m f_m(y, x)\right)}{\sum_{y' \in \mathcal{Y}} \exp\left(\sum_{m=1}^{M} \lambda_m f_m(y', x)\right)}.$$

---

### PART C — LINEAR-CHAIN CONDITIONAL RANDOM FIELDS & DIAGNOSTICS · 35 MINUTES

#### Shared data for Exercises 8 and 9
Consider a two-token sequence $\mathbf{x} = (x_1, x_2) = (\text{"Apple"}, \text{"inc"})$ of length $T = 2$, with binary label set $\mathcal{Y} = \{E, O\}$ (`E` = Entity, `O` = Other) and fixed boundary state $y_0 = \text{START}$. A Linear-Chain CRF uses three binary features $f_m(y_t, y_{t-1}, x_t)$ with weights chosen as exact natural logarithms so that exponentiated scores remain clean integers

- $f_1(y_t, y_{t-1}, x_t) = \mathbf{1}(y_t = E \land x_t \text{ starts with an uppercase letter})$, with $\lambda_1 = \ln 2$,
- $f_2(y_t, y_{t-1}, x_t) = \mathbf{1}(y_t = E \land y_{t-1} = E)$, with $\lambda_2 = \ln 3$,
- $f_3(y_t, y_{t-1}, x_t) = \mathbf{1}(y_t = O \land x_t \text{ starts with a lowercase letter})$, with $\lambda_3 = \ln 2$.

Following Slide 18, the conditional probability of a label sequence $\mathbf{y} = (y_1, y_2)$ given $\mathbf{x}$ is

$$p(\mathbf{y} \mid \mathbf{x}) = \frac{\prod_{t=1}^{2} \exp\left(\sum_{m=1}^{3} \lambda_m f_m(y_t, y_{t-1}, x_t)\right)}{\sum_{\mathbf{y}' \in \mathcal{Y}^2} \prod_{t=1}^{2} \exp\left(\sum_{m=1}^{3} \lambda_m f_m(y'_t, y'_{t-1}, x_t)\right)}.$$

---

#### Exercise 8 — Hand-tracing a linear-chain CRF on a two-token sequence
12 minutes · Slides 18–19 · Exact sequence inference

a. For each of the $|\mathcal{Y}|^T = 4$ possible label sequences $(E, E)$, $(E, O)$, $(O, E)$, and $(O, O)$, compute the local factor $\psi_1(y_1, \text{START}, x_1)$ at $t = 1$, the local factor $\psi_2(y_2, y_1, x_2)$ at $t = 2$, and the unnormalized sequence potential $\Psi(\mathbf{y}, \mathbf{x}) = \psi_1 \cdot \psi_2$. Organize your work in a table.  
b. Compute the global partition function $Z(\mathbf{x}) = \sum_{\mathbf{y}'} \Psi(\mathbf{y}', \mathbf{x})$ and the exact conditional probability $p(\mathbf{y} \mid \mathbf{x})$ for all four sequences as exact fractions. Verify that they sum to $1$.  
c. Identify the maximum a posteriori (MAP) label sequence $\mathbf{y}^* = \arg\max_{\mathbf{y}} p(\mathbf{y} \mid \mathbf{x})$. Explain why the CRF assigns label $E$ to `"inc"` even though `"inc"` starts with a lowercase letter.  
d. Compute the exact marginal posterior probability $p(y_2 = E \mid \mathbf{x})$ by summing over all sequences whose second label is $E$.

---

#### Exercise 9 — Partition function complexity, forward pass, and global vs. local normalization
13 minutes · Slides 18–19 · Dynamic programming & label bias

a. In Exercise 8, brute-force evaluation of $Z(\mathbf{x})$ required enumerating $2^2 = 4$ sequences. How many label sequences would brute-force enumeration require for a sentence of length $T = 20$ with $|\mathcal{Y}| = 10$ part-of-speech tags? Contrast the asymptotic time complexity of brute-force enumeration with the Forward-Backward dynamic programming algorithm.  
b. **Forward Matrix Pass:** Define the step-1 row vector $\boldsymbol{\alpha}_1 = [\psi_1(E, \text{START}, x_1),\; \psi_1(O, \text{START}, x_1)]$ and the step-2 transition matrix $M_2 \in \mathbb{R}^{2 \times 2}$ with entries $[M_2]_{u, v} = \psi_2(v, u, x_2)$ for $u, v \in \{E, O\}$. Compute $\boldsymbol{\alpha}_2^\top = \boldsymbol{\alpha}_1^\top M_2$ and verify that $Z(\mathbf{x}) = \alpha_2(E) + \alpha_2(O)$ matches Exercise 8(b).  
c. **Global vs. Local Normalization (CRF vs. MEMM):** Using the exact same local potentials $\psi_1$ and $\psi_2$ from Exercise 8, suppose a locally normalized model (Maximum Entropy Markov Model) normalizes at each time step individually

$$p_{\text{local}}(y_t \mid y_{t-1}, x_t) = \frac{\psi_t(y_t, y_{t-1}, x_t)}{\sum_{y' \in \{E, O\}} \psi_t(y', y_{t-1}, x_t)}.$$

Compute $p_{\text{local}}(\mathbf{y} \mid \mathbf{x}) = p_{\text{local}}(y_1 \mid \text{START}, x_1)\, p_{\text{local}}(y_2 \mid y_1, x_2)$ for all four sequences as exact fractions. Compare $p_{\text{local}}(E, E \mid \mathbf{x})$ with $p_{\text{CRF}}(E, E \mid \mathbf{x})$ and explain why global normalization assigns higher probability to $(E, E)$.

---

#### Exercise 10 — Critical model diagnostics and model selection
10 minutes · Slides 3, 10–11, 14, and 17–19 · Critical reasoning

a. **Slide 11 Notation Check:** Slide 11 writes the two-class logistic regression posterior as

$$p(y = 1 \mid x) = \frac{\exp \sum_{m=1..M} \lambda_m f_m(y, x)}{1 + \exp \sum_{m=1..M} \lambda_m f_m(y, x)}, \qquad p(y = 0 \mid x) = \frac{1}{1 + \exp \sum_{m=1..M} \lambda_m f_m(y, x)}.$$

Identify the subtle notational ambiguity in $f_m(y, x)$ on the right-hand side, and show explicitly how setting $y = 1$ in the numerator feature score and imposing the baseline convention $f_m(0, x) = 0$ derives Slide 11 cleanly from Slide 9.  
b. **Slide 14 Multiplier Check:** Slide 14 writes the normalization term in the Lagrangian with a single multiplier $\lambda_{M+1}\left(\sum_{y \in Y} p(y \mid x) - 1\right)$. Explain why a dataset with multiple distinct observations $x_1, \dots, x_K$ requires one separate multiplier $\mu(x)$ per observation $x$ (as in Exercise 7), and verify that the final softmax expression on Slide 15 remains unchanged.  
c. **Small-Sample vs. Large-Sample Trade-off (Ng & Jordan, 2001):** Suppose a classification task has $d = 500$ features. Compare the expected behavior of Naive Bayes versus unregularized Logistic Regression when $N = 25$ labeled samples are available, and again when $N = 50{,}000$ labeled samples are available.  
d. **Model Selection Matrix:** For each scenario below, select the most appropriate model from `{Naive Bayes, Logistic Regression, HMM, Linear-Chain CRF}` and justify your choice in one concise sentence.
   - (i) Synthesizing realistic sequences of acoustic feature frames from a probabilistic speech model.
   - (ii) Named Entity Recognition over news sentences using overlapping word, capitalization, prefix/suffix, and previous-label features.
   - (iii) Binary email spam classification with $50{,}000$ labeled messages and heavily correlated lexical indicator features.

---

## 3. Self-study and hand-calculation guide

- **Stage 1 — Generative vs. Discriminative & Linear Features (Exercises 1–3, 35 minutes):** Compute exact joint, marginal, and conditional probabilities, evaluate overlapping NLP indicator features by hand, and rewrite Bernoulli Naive Bayes in log-linear exponential form.
- **Stage 2 — Feature Expectations, Logistic Regression, and MaxEnt (Exercises 4–7, 45 minutes):** Compute empirical versus uniform model expectations, solve a closed-form 1-feature Logistic Regression problem, evaluate conditional entropies in bits, and complete the Lagrangian derivation of the softmax distribution.
- **Stage 3 — Linear-Chain CRFs and Algorithmic Diagnostics (Exercises 8–10, 40 minutes):** Trace a 2-token Linear-Chain CRF with exact integer potentials, verify $Z(\mathbf{x}) = 13$ via both enumeration and forward matrix multiplication, contrast global versus local normalization, and check slide notational conventions.

**Hand-calculation policy**  
A basic scientific calculator with natural logarithm ($\ln$), base-2 logarithm ($\log_2$), and exponential ($e^x$) functions is permitted. Programming tools (Python, NumPy, PyTorch, scikit-learn) are not used. Show all intermediate tables, fractions, and algebraic derivations.
