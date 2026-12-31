# Similarity Based Kaplan-Meier Estimator

**Author:** Isabel de C. Beneyto 

Code and results of the paper *Similarity-based Kaplan-Meier estimator*, by Isabel de Castro Beneyto, Anselmo R. Pitombeira-Neto and Leandro Chaves Rêgo.

## About the Paper

The Kaplan-Meier (KM) estimator gives the survival curve of a population, but it does not use covariates. The paper studies the similarity-based Kaplan-Meier (SBKM) estimator, a Kaplan-Meier estimator in which each observation is weighted by its similarity to the individual whose survival curve is being estimated. The similarity is a function of a weighted distance between covariate vectors, with one weight per covariate, and the weights are estimated from the data by maximum likelihood. The estimator handles quantitative, nominal and ordinal covariates.

The experiments use the German Credit data (CREDIT) and evaluate the estimator with the concordance index (CI) and the integrated Brier score (IBS). They cover the normalization of the weights, the choice between the mean and the median of the survival curve as estimated failure time, different distance measures, the stability of the estimated weights, a comparison with statistical and machine learning survival models, and the effect of the training sample size and of the censoring rate.

This repository contains the implementation of the estimator (`src/`), one script for each experiment (`experiments/`), the data (`data/raw`, `data/processed`) and the results reported in the paper (`data/results/exact`).

## Model 

Consider a data set with observations in the form $`(t_j, \delta_j, \textbf{x}_j)`$, where $`j=1,2,...,n`$. Here $`\textbf{x}_j = (x^1_j,...,x^m_j)^\intercal`$ is a vector of $`m`$ covariates associated with the $`j`$-th observation, $`\delta_j`$ is a binary variable that equals $`1`$ if a failure occurs in the $`j`$-th observation and $`0`$, if it is censored and $`t_j`$ represents the times of failure or censoring for the $`j`$-th observation, depending on whether $`\delta_j=1`$ or $`\delta_j=0`$, respectively, and we define $`t_0 = 0`$. Let $`t_{(i)}`$ be the $`i`$-th smallest positive value in the set $`\{\delta_1t_1, \delta_2t_2, \ldots, \delta_nt_n\}`$, where $`i \in \{1, 2, \ldots, n'\}`$ and $`n' \leq n`$. Let $`T`$ be the random variable representing the time to failure. Finally, let $`s_w(\textbf{x},\textbf{x}')`$ be a predefined empirical similarity function that measures how similar two covariate vectors $`\textbf{x}`$ and $`\textbf{x}'`$ are (with higher values indicating greater similarity). This function is controlled by the weight vector $`\textbf{w}`$, where each weight corresponds to a specific covariate.

For a given covariate vector $`\textbf{x} = (x^1,...,x^m)^\intercal`$, our aim is to estimate the conditional survival function $`S(t|\textbf{x}) = P(T > t|\textbf{x})`$. 
At this point, we propose using the similarity-based Kaplan-Meier (SBKM) estimator to estimate the conditional survival function. This estimator is defined as follows:

```math
\hat{S}(t|\textbf{x}) = \prod_{i=1}^{n'}
\left[1-\frac{\sum_{j=1}^{n} s_w(\textbf{x},\textbf{x}_j) \delta_j \mathbf{1}\{t_j=t_{(i)}\}}
{\sum_{j=1}^{n} s_w(\textbf{x},\textbf{x}_j) \mathbf{1}\{t_j \geq t_{(i)}\}}\right]^{\mathbf{1}\{t_{(i)} \leq t\}}.
```

It is important to note that in the special case where $s_w(\textbf{x},\textbf{x}_j) = 1$ for all $j$, we revert to the classical KM estimator, which estimates the survival curve without considering covariates.

In this work the similarity is a decreasing function of a weighted distance between covariate vectors,

```math
s_w(\textbf{x}_i,\textbf{x}_j) = e^{-d_w(\textbf{x}_i,\textbf{x}_j)} \quad \textrm{(EX)}
\qquad \textrm{or} \qquad
s_w(\textbf{x}_i,\textbf{x}_j) = \frac{1}{1+d_w(\textbf{x}_i,\textbf{x}_j)} \quad \textrm{(FR)},
```

where $d_w$ adds, for each covariate, a term multiplied by its weight $w_l$: the squared difference for quantitative covariates, a match/mismatch indicator for nominal covariates and the squared difference of the ranks, divided by the squared range, for ordinal covariates. The weights are estimated by maximizing the empirical likelihood

```math
L(w)=\prod_{k=1}^{n}\left[\hat{S}(t_k^-|\textbf{x}_k)-\hat{S}(t_k|\textbf{x}_k)\right]^{\delta_k}\left[\hat{S}(t_k|\textbf{x}_k)\right]^{1-\delta_k}
```

subject to $w_l \geq 0$ and $\sum_l w_l = c$. The constraint is needed because the likelihood increases without bound as the weights grow; $c = 100$ in most experiments.

A minimal example:

```python
import sys
sys.path.append('src')
from sbkm import SimilarityBasedKM

model = SimilarityBasedKM()
model.fit(X_train, time_train, event_train, feature_types=['numerical', 'numerical'], similarity_fn='EX')
model.weights                                   # estimated weights, one per covariate
model.predict_survival_curves(X_test.values)    # distinct training times and one survival curve per row
model.predict_mean_survival_time(X_test.values)
```

`X_train` is a data frame with one column per covariate, `time_train` and `event_train` are series with the observed times and the failure indicators, and `feature_types` gives the type of each column (`'numerical'`, `'nominal'` or `'ordinal'`).

## Code Requirements
To run this project, you need:

- **Python 3.10:** the pinned dependencies (numpy 1.25, scipy 1.11) have no wheels for Python 3.12 or newer.
- **Additional Libraries:** Dependencies are listed in the `requirements.txt` file.

## Setting Up the Environment

Using [uv](https://github.com/astral-sh/uv), which fetches the interpreter for you:

```bash
uv venv --python 3.10
uv pip install -r requirements.txt
```

If you already have a Python 3.10 interpreter on your `PATH`, the standard
library works just as well:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Both create the environment in `.venv`, which is where the experiment scripts expect it.

## Reproducing the Results

Every table and figure of the paper is produced by a script in `experiments/`. To run all of them, from the root of the repository:

```bash
cd experiments
./run_all.sh
```

This takes from 10 to 30 minutes, depending on the machine. The scripts read the split in `data/processed` and write to `data/results/exact/`:

- `tables.md` and `tables.tex`: the tables of the paper, in Markdown and in LaTeX;
- `figures/`: the figures of the paper, with the file names used in the paper;
- one folder per experiment, with the bootstrap rows of each configuration and a `summary.csv`.

All random steps use fixed seeds, so a new run gives the same numbers as the ones in this repository and in the [Results](#results) section below.

The scripts can also be run one at a time. `make_tables.py` and `make_figures.py` rebuild the tables and figures from whatever results are present:

```bash
cd experiments
../.venv/bin/python 02_weight_normalization.py
../.venv/bin/python make_tables.py
../.venv/bin/python make_figures.py
```

| Script | Results of the paper |
|---|---|
| `00_toy_example.py` | Numerical example of the Section that introduces the estimator: Tables `synth_data` and `norm`, Figure `km-sbkm` |
| `01_covariate_selection.py` | Stepwise forward selection of the covariates |
| `02_weight_normalization.py` | Table `pesos_norm`, Figure `norm-ex-fr` |
| `03_estimated_failure_time.py` | Table `ci_sd_t` |
| `04_distance_metric.py` | Tables `pesos_q`, `pesos_p`, `dmpxdep`, Figures `q-ex-fr`, `p-ex-fr` |
| `05_initial_guess.py` | Table `chuteinicial` |
| `06_train_bootstrap.py` (and `--n 250`) | Table `pesosci250`, Figures `credit-w1-w2`, `credit-train-valid-test`, `credit-train-valid-test-250` |
| `07_baseline_models.py` (and `--n 250`) | Tables `metricasmodelos`, `metricasmodelos250` |
| `08_sampling.py` | Table `namostras` |
| `10_censoring_rate.py` | Table `pesos_c`, Figure `credit-censoring-rate-matched` |

The names in the right column are the labels of the tables and figures in the LaTeX source of the paper. The split of the data is made by `notebooks/01.split_data.ipynb`, and its output is already in `data/processed`.

Some details:

- **Baseline models.** The hyperparameters are the ones selected by grid search on the validation set; `07_baseline_models.py --grid` runs the search again.
- **Censoring rate.** The training samples have censoring rates from 5% to 50%. The test set is resampled with the same censoring rate as the training sample, by drawing censored and uncensored observations separately. The script also evaluates each fit on the usual bootstrap of the test set (Figure `credit-censoring-rate`), and `--rates` changes the censoring rates.
- **Likelihood.** `--likelihood legacy`, accepted by every script, reproduces the results of an earlier version of this repository, in which the likelihood of a failure at $t_k$ used the survival at the last censored observation before $t_k$ instead of $\hat{S}(t_k^-|\textbf{x}_k)$. Its outputs go to `data/results/legacy/`. The results of the paper use the default, `--likelihood exact` (`SimilarityBasedKM.fit(..., legacy=False)`).

## Dataset: German Credit (CREDIT)

The German Credit dataset, originally provided by Professor Dr. Hans Hofmann from the University of Hamburg, is available in the [UCI Machine Learning Repository](https://doi.org/10.24432/C5NC77). This dataset contains personal and sociodemographic information of various borrowers, including the loan duration in months and the repayment status. 

| **Dataset** | **Sample size** | **Number of covariates** | **Censoring rate** |
|--------------|-----------------|--------------------------|--------------------|
| CREDIT       | 1000            | 17                       | 30.0%             |

Details of the dataset features are outlined in the table below. The **Type**
column follows the three-way split used by the distance function: quantitative
($m_1 = 6$), nominal categorical ($m_2 = 8$) and ordinal categorical
($m_3 = 3$), totalling the $m = 17$ covariates. `duration` and `full_repaid` are
the survival time and the failure indicator, not covariates, and are dropped
before fitting.

Nominal covariates contribute only a match/mismatch indicator to the distance,
whereas ordinal covariates are integer-coded and contribute a squared difference
normalised by the covariate range, which treats adjacent levels as equally
spaced.

| **Variable**              | **Type**       | **Description**                                                                 |
|----------------------------|----------------|---------------------------------------------------------------------------------|
| `duration`                | Time           | Duration in months                                                             |
| `full_repaid`             | Event          | Specifies whether the loan was fully repaid                                    |
| `amount`                  | Quantitative   | Loan amount                                                                    |
| `installment_rate`        | Quantitative   | Percentage of the loan amount charged by the lender to the borrower            |
| `present_residence`       | Quantitative   | Years at the current residence                                                 |
| `age`                     | Quantitative   | Borrower's age (in years)                                                      |
| `number_of_credits`       | Quantitative   | Number of existing credits with this bank                                      |
| `people_liable`           | Quantitative   | Number of dependents                                                           |
| `credit_history`          | Nominal        | Borrower's credit history                                                      |
| `purpose`                 | Nominal        | Reason for obtaining a loan                                                    |
| `personal_status`         | Nominal        | Gender and marital status                                                      |
| `property`                | Nominal        | Type of valuable assets owned by the borrower                                  |
| `job`                     | Nominal        | Employment status                                                              |
| `housing`                 | Nominal        | Borrower's housing situation                                                   |
| `telephone`               | Nominal        | Indicates whether the borrower has a telephone                                 |
| `foreign_worker`          | Nominal        | Indicates whether the borrower is a foreign worker                             |
| `checking_account_status` | Ordinal        | Status of the checking account                                                 |
| `savings_account_status`  | Ordinal        | Status of the savings account                                                  |
| `employment_years`        | Ordinal        | Years (in intervals) at the current job                                        |

The data was preprocessed (see `notebooks/01.split_data.ipynb`) to remove columns with NaN values and convert ordinal categorical features into numerical rankings. The dataset was randomly split into $`70\%`$ for training and $`30\%`$ for testing, with $`20\%`$ of the training data used for validation, which gives 560, 140 and 300 observations.

The raw data is in the `data/raw` folder, and the processed data, split into training, validation, and test sets, is in the `data/processed` folder.

The covariates used by the models are selected by stepwise forward selection (`experiments/01_covariate_selection.py`): starting from no covariates, each step adds the covariate that most increases the CI of the SBKM on the validation set, and the selection stops when the improvement is smaller than 0.01. Two covariates are selected, `amount` and `installment_rate`, and all experiments below use them, rescaled to $[0, 1]$ with the training set.

## Evaluation Metrics

Predictive models in survival analysis typically map the set of covariates $`\textbf{x}_i`$ to a risk score associated with a given individual experiencing the event $\eta_i \in \mathbb{R}$, as well as to their survival function $`S(t|\textbf{x}_i)`$. Specifically, we treat these risk scores as measures of the probability of an event occurring for a given individual.

### Concordance Index
The most commonly used evaluation metric for survival models is the concordance index (CI), also known as the *C-index*. The CI is defined as the proportion of all comparable pairs in which predictions and outcomes are concordant. Two samples $i$ and $j$ are comparable if the one with the shorter observed time experienced the event, i.e., $t_j>t_i$​ and $δ_i=1$, where $δ_i$​ is a binary event indicator. Assuming higher $\eta$ values imply shorter survival times, a pair is concordant if $\eta_i>\eta_j$​ and $t_i<t_j$​; otherwise, it is discordant.

Thus, the *C-index* can be expressed as the following probability, conditioned on the relative event order.
```math
CI = P(\eta_i > \eta_j | t_i < t_j)
```

For a perfectly discriminative model, selecting two random comparable subjects $(\eta_i,t_i)$ and $(\eta_j​,t_j​)$, the one with the higher $\eta$ will always have a shorter survival time. Therefore, the concordance index quantifies a model’s discriminative ability, indicating how reliably it ranks individuals by survival time.

This probability can be computed using the following formula:

```math
\hat{CI} = \frac{\sum_{i,j} \mathbf{1}\{t_i <  t_j\} \mathbf{1}\{\eta_i > \eta_j\} \delta_i}{\sum_{i,j} \mathbf{1}\{t_i <  t_j\} \delta_i},
```
where:
- $\eta_i$ is the risk score of individual $i$
- $\mathbf{1}\{t_i <  t_j\} =  1$ if $t_i <  t_j$ otherwise $0$
- $\mathbf{1}\{\eta_i > \eta_j\} =  1$ if $\eta_i > \eta_j$ otherwise $0$

Consequently, $\hat{CI}=1$ indicates the best possible model prediction, while $\hat{CI}=0.5$ corresponds to random guessing.

### Brier Score
Given a dataset with $n$ samples, each sample is represented as $(t_i, \delta_i, \textbf{x}_i)$ where the predicted survival function is $\hat{S}(t|\textbf{x}_i)$. In the absence of censoring, the Brier Score (BS) is computed as:

```math
    BS(t) = \frac{1}{n}  \sum_{i=1}^n  \left( \mathbf{1}\{t_i >  t\} - \hat{S}(t|\textbf{x}_i) \right)^2.
```

For right-censored data, inverse probability of censoring weighting (IPCW) is applied. The Kaplan-Meier estimate of the survival function for censoring times, $\hat{G}(t)$, is given by:

```math
    \hat{G}(t) = \prod_{i=1}^{n} \left(1-\frac{e_i}{g_i}\right)^{(1-\delta_i)\mathbf{1}\{t_i\leq  t\}},
```

where $e_i$​ is the number of censored cases at $t_i$​, and $g_i$ is the number of individuals at risk at $t_i$. Using IPCW, the censored Brier Score is computed as:

```math
    BS(t) = \frac{1}{n} \sum_{i=1}^n \left( \frac{\left(0 - \hat{S}(t|\textbf{x}_i)\right)^2 \mathbf{1}\{t_i \leq  t\} \delta_i}{\hat{G}(t_i)} + \frac{\left(1 - \hat{S}(t|\textbf{x}_i)\right)^2 \mathbf{1}\{t_i >  t\} }{\hat{G}(t)} \right)
```

To assess the overall predictive performance, the Integrated Brier Score (IBS) is computed as:

```math
    IBS = \int_{t_1}^{t_{max}} BS(t) d\omega(t), 
```

where $\omega(t) = t/t_{max}$​ is the weighting function. A lower score indicates better predictive accuracy.

The BS is often used to assess calibration since, if a model predicts a $`10\%`$ risk of an event occurring at a given time, the observed frequency in the data should match this percentage for a well-calibrated model. Additionally, the BS is also a measure of discrimination, as it evaluates whether a model can predict risk scores that correctly rank the order of events.

In the tables below, the CI and the IBS on the test set are reported as the mean and the 2.5th and 97.5th percentiles of 200 bootstrap resamples of the test set. The estimated failure time used as risk score in the CI is the mean of the predicted survival curve, unless stated otherwise.

## Results

All numbers below are in `data/results/exact/tables.md` and are produced by the scripts of the [Reproducing the Results](#reproducing-the-results) section. The SBKM uses the covariates `amount` (weight $w_1$) and `installment_rate` (weight $w_2$). Intervals are the 2.5th and 97.5th percentiles of the bootstrap distribution, and $\sigma(t_m)$ is the standard deviation of the estimated failure times of the individuals in the test set. The figures are in `data/results/exact/figures`.

### Weight Normalization

Estimated weights and variability of the estimated failure times for different values of the constraint $\sum_i w_i$ and the two similarity functions (`02_weight_normalization.py`). The CI and the IBS of each configuration are in Figure `norm-ex-fr`. The remaining experiments use $\sum_i w_i = 100$.

| $\sum_i w_i$ | $s_w$ | $w_1$ | $w_2$ | $\sigma(t_m)$ |
|---|---|---|---|---|
| 1 | EX | 0.72 | 0.28 | 0.38 (0.32, 0.44) |
| 1 | FR | 0.74 | 0.26 | 0.32 (0.28, 0.37) |
| 10 | EX | 6.87 | 3.13 | 2.94 (2.31, 3.61) |
| 10 | FR | 6.93 | 3.07 | 1.36 (1.19, 1.53) |
| 100 | EX | 74.74 | 25.26 | 7.60 (6.68, 8.47) |
| 100 | FR | 68.07 | 31.93 | 3.47 (3.09, 3.77) |
| 1000 | EX | 948.56 | 51.44 | 9.44 (8.31, 10.34) |
| 1000 | FR | 759.86 | 240.14 | 6.05 (5.53, 6.53) |

### Estimated Failure Time

CI on the test set when the estimated failure time is the mean ($t_m$) or the median ($t_{0.5}$) of the survival curve (`03_estimated_failure_time.py`).

| $\hat{t}$ | $s_w$ | Test CI | $\sigma(\hat{t})$ |
|---|---|---|---|
| mean | EX | 0.772 (0.738, 0.806) | 7.60 (6.68, 8.47) |
| median | EX | 0.763 (0.727, 0.797) | 8.15 (7.02, 9.35) |
| mean | FR | 0.774 (0.741, 0.806) | 3.47 (3.09, 3.77) |
| median | FR | 0.762 (0.727, 0.796) | 3.51 (3.16, 3.85) |

### Distance Metric

Alternative distances between quantitative covariates (`04_distance_metric.py`).

#### Weighted Euclidean Distance (WED)

```math
   d_w(\textbf{x}_i,\textbf{x}_j) = \left(\sum_{l=1}^m w_l(x_i^l - x_j^l)^2\right)^q.
```

| $q$ | $s_w$ | $w_1$ | $w_2$ | $\sigma(t_m)$ |
|---|---|---|---|---|
| 0.25 | EX | 57.25 | 42.75 | 1.68 (1.52, 1.81) |
| 0.25 | FR | 60.78 | 39.22 | 0.67 (0.63, 0.72) |
| 0.5 | EX | 67.19 | 32.81 | 4.95 (4.30, 5.60) |
| 0.5 | FR | 62.57 | 37.43 | 1.48 (1.35, 1.60) |
| 1.0 | EX | 74.74 | 25.26 | 7.60 (6.68, 8.47) |
| 1.0 | FR | 68.07 | 31.93 | 3.47 (3.09, 3.77) |
| 2.0 | EX | 83.02 | 16.98 | 8.26 (7.33, 9.15) |
| 2.0 | FR | 74.59 | 25.41 | 6.60 (5.77, 7.35) |
| 4.0 | EX | 87.18 | 12.82 | 8.43 (7.45, 9.33) |
| 4.0 | FR | 81.43 | 18.57 | 7.97 (7.03, 8.84) |

#### Weighted Minkowski Distance (WMD)

```math
   d_w(\textbf{x}_i,\textbf{x}_j) = \left(\sum_{l=1}^m w_l|x_i^l - x_j^l|^p\right)^{1/p}.
```

With the EX function and $p < 1$ the similarity between distant individuals becomes numerically zero and the estimator cannot be computed, so these cases are not reported.

| $p$ | $s_w$ | $w_1$ | $w_2$ | $\sigma(t_m)$ |
|---|---|---|---|---|
| 0.25 | FR | 88.79 | 11.21 | 6.83 (6.16, 7.61) |
| 0.5 | FR | 85.46 | 14.54 | 5.78 (5.24, 6.45) |
| 1.0 | EX | 88.55 | 11.45 | 9.82 (8.59, 10.80) |
| 1.0 | FR | 68.75 | 31.25 | 3.29 (3.06, 3.52) |
| 2.0 | EX | 67.19 | 32.81 | 4.95 (4.30, 5.60) |
| 2.0 | FR | 62.57 | 37.43 | 1.48 (1.35, 1.60) |
| 4.0 | EX | 60.36 | 39.64 | 1.51 (1.32, 1.69) |
| 4.0 | FR | 61.89 | 38.11 | 0.74 (0.67, 0.81) |

#### Performance for Each Distance

| $d_w$ | $p$ or $q$ | $s_w$ | Test CI | Test IBS |
|---|---|---|---|---|
| WED | 0.25 | EX | 0.755 (0.717, 0.785) | 0.160 (0.136, 0.187) |
| WED | 0.25 | FR | 0.712 (0.674, 0.747) | 0.170 (0.145, 0.199) |
| WED | 0.5 | EX | 0.771 (0.738, 0.803) | 0.136 (0.116, 0.159) |
| WED | 0.5 | FR | 0.748 (0.710, 0.780) | 0.162 (0.138, 0.189) |
| WED | 1.0 | EX | 0.772 (0.738, 0.806) | 0.125 (0.107, 0.146) |
| WED | 1.0 | FR | 0.774 (0.741, 0.806) | 0.144 (0.124, 0.170) |
| WED | 2.0 | EX | 0.772 (0.737, 0.806) | 0.124 (0.105, 0.146) |
| WED | 2.0 | FR | 0.771 (0.737, 0.805) | 0.128 (0.110, 0.149) |
| WED | 4.0 | EX | 0.771 (0.735, 0.806) | 0.125 (0.106, 0.147) |
| WED | 4.0 | FR | 0.772 (0.737, 0.806) | 0.125 (0.106, 0.147) |
| WMD | 0.25 | FR | 0.701 (0.658, 0.743) | 0.143 (0.122, 0.169) |
| WMD | 0.5 | FR | 0.717 (0.670, 0.759) | 0.138 (0.119, 0.165) |
| WMD | 1.0 | EX | 0.747 (0.705, 0.779) | 0.134 (0.112, 0.161) |
| WMD | 1.0 | FR | 0.743 (0.703, 0.778) | 0.146 (0.125, 0.172) |
| WMD | 2.0 | EX | 0.771 (0.738, 0.803) | 0.136 (0.116, 0.159) |
| WMD | 2.0 | FR | 0.748 (0.710, 0.780) | 0.162 (0.138, 0.189) |
| WMD | 4.0 | EX | 0.769 (0.736, 0.799) | 0.162 (0.138, 0.190) |
| WMD | 4.0 | FR | 0.748 (0.711, 0.779) | 0.169 (0.145, 0.198) |

### Invariance of Estimated Weights

Weights and metrics obtained from 200 random initial guesses of the optimizer (`05_initial_guess.py`). The intervals have zero width up to the precision shown: the solution does not depend on the initial guess.

| $s_w$ | $w_1$ | $w_2$ | Test CI | Test IBS |
|---|---|---|---|---|
| EX | 74.74 (74.74, 74.74) | 25.26 (25.26, 25.26) | 0.774 (0.774, 0.774) | 0.125 (0.125, 0.125) |
| FR | 68.07 (68.07, 68.07) | 31.93 (31.93, 31.93) | 0.776 (0.776, 0.776) | 0.145 (0.145, 0.145) |

Weights estimated on 200 bootstrap resamples of the training set ($n = 560$) and on 200 subsamples of size $n = 250$ drawn without replacement, with the EX function (`06_train_bootstrap.py`).

| $n$ | $w_1$ | $w_2$ |
|---|---|---|
| 250 | 73.42 (71.47, 75.30) | 26.58 (24.70, 28.53) |
| 560 | 74.02 (72.28, 75.87) | 25.98 (24.13, 27.72) |

### Baseline Models

Performance of the SBKM (EX function) and of the reference models, all fitted with the same two covariates and the same splits (`07_baseline_models.py`). KM is the Kaplan-Meier estimator, COX the Cox proportional-hazards model, EN-COX the elastic-net Cox model, WEIBULL the Weibull model, ST a survival tree, RSF a random survival forest and GB-COX the gradient-boosted Cox model.

| Model | Train CI | Train IBS | Validation CI | Validation IBS | Test CI | Test IBS |
|---|---|---|---|---|---|---|
| KM | - | - | - | - | 0.500 (0.500, 0.500) | 0.178 (0.153, 0.208) |
| SBKM | 0.770 | 0.111 | 0.778 | 0.121 | 0.772 (0.738, 0.806) | 0.125 (0.107, 0.146) |
| COX | 0.770 | 0.123 | 0.788 | 0.116 | 0.775 (0.738, 0.808) | 0.118 (0.102, 0.137) |
| EN-COX | 0.769 | 0.123 | 0.789 | 0.117 | 0.774 (0.739, 0.808) | 0.118 (0.102, 0.138) |
| WEIBULL | 0.770 | 0.121 | 0.789 | 0.113 | 0.775 (0.739, 0.809) | 0.116 (0.097, 0.137) |
| ST | 0.740 | 0.119 | 0.776 | 0.119 | 0.722 (0.688, 0.758) | 0.130 (0.110, 0.155) |
| RSF | 0.789 | 0.118 | 0.793 | 0.122 | 0.762 (0.724, 0.798) | 0.128 (0.110, 0.151) |
| GB-COX | 0.873 | 0.080 | 0.807 | 0.121 | 0.726 (0.681, 0.767) | 0.137 (0.113, 0.166) |

### Sampling

Performance of the SBKM when the weights are estimated on training subsamples of size $n$, with the validation and test sets unchanged (`08_sampling.py`).

| $n$ | Train CI | Train IBS | Validation CI | Validation IBS | Test CI | Test IBS |
|---|---|---|---|---|---|---|
| 25 | 0.888 | 0.034 | 0.647 | 0.257 | 0.606 (0.551, 0.657) | 0.244 (0.210, 0.275) |
| 50 | 0.784 | 0.115 | 0.648 | 0.172 | 0.644 (0.590, 0.691) | 0.171 (0.153, 0.190) |
| 100 | 0.810 | 0.107 | 0.752 | 0.137 | 0.751 (0.713, 0.786) | 0.127 (0.114, 0.142) |
| 250 | 0.756 | 0.108 | 0.776 | 0.128 | 0.762 (0.727, 0.794) | 0.121 (0.103, 0.142) |
| 560 | 0.770 | 0.111 | 0.778 | 0.121 | 0.772 (0.738, 0.806) | 0.125 (0.107, 0.146) |

All models fitted on the training subsample of size $n = 250$ (`07_baseline_models.py --n 250`).

| Model | Train CI | Train IBS | Validation CI | Validation IBS | Test CI | Test IBS |
|---|---|---|---|---|---|---|
| KM | - | - | - | - | 0.500 (0.500, 0.500) | 0.179 (0.157, 0.206) |
| SBKM | 0.756 | 0.108 | 0.776 | 0.128 | 0.762 (0.727, 0.794) | 0.121 (0.103, 0.142) |
| COX | 0.758 | 0.115 | 0.788 | 0.120 | 0.773 (0.738, 0.807) | 0.118 (0.104, 0.137) |
| EN-COX | 0.758 | 0.115 | 0.788 | 0.121 | 0.773 (0.737, 0.807) | 0.119 (0.104, 0.137) |
| WEIBULL | 0.758 | 0.112 | 0.789 | 0.118 | 0.773 (0.738, 0.808) | 0.117 (0.101, 0.137) |
| ST | 0.681 | 0.116 | 0.676 | 0.131 | 0.658 (0.612, 0.694) | 0.136 (0.115, 0.160) |
| RSF | 0.804 | 0.110 | 0.763 | 0.126 | 0.741 (0.704, 0.776) | 0.127 (0.113, 0.144) |
| GB-COX | 0.871 | 0.079 | 0.744 | 0.141 | 0.709 (0.668, 0.748) | 0.140 (0.118, 0.166) |

### Censoring Rate

Training samples of size $n = 250$ with censoring rates from 5% to 50%, built by sampling censored and uncensored observations separately (`10_censoring_rate.py`). Estimated weights and variability of the estimated failure times:

| Censoring rate | $w_1$ | $w_2$ | $\sigma(t_m)$ |
|---|---|---|---|
| 0.05 | 74.96 | 25.04 | 6.18 (5.15, 7.20) |
| 0.1 | 73.72 | 26.28 | 6.43 (5.35, 7.48) |
| 0.2 | 72.78 | 27.22 | 7.23 (6.10, 8.34) |
| 0.3 | 72.59 | 27.41 | 8.43 (7.25, 9.48) |
| 0.4 | 72.52 | 27.48 | 8.61 (7.60, 9.64) |
| 0.5 | 72.13 | 27.87 | 8.96 (8.00, 9.84) |

CI and IBS on the test set, resampled with the same censoring rate as the training sample:

| Censoring rate | CI | IBS |
|---|---|---|
| 0.05 | 0.796 (0.765, 0.824) | 0.092 (0.080, 0.115) |
| 0.1 | 0.788 (0.758, 0.812) | 0.097 (0.084, 0.112) |
| 0.2 | 0.764 (0.724, 0.796) | 0.118 (0.100, 0.141) |
| 0.3 | 0.752 (0.717, 0.783) | 0.140 (0.112, 0.170) |
| 0.4 | 0.759 (0.723, 0.795) | 0.168 (0.134, 0.204) |
| 0.5 | 0.740 (0.687, 0.778) | 0.205 (0.149, 0.266) |

![CI and IBS of the SBKM for training samples with different censoring rates](data/results/exact/figures/credit-censoring-rate-matched.png)
