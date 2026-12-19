# Re-implementation: Anomaly Detection with Score Functions Based on the Reconstruction Error of the Kernel PCA

From-scratch Python re-implementation of

> Chapel, L., & Friguet, C. (2014). Anomaly detection with score functions based on the reconstruction
> error of the kernel PCA. *ECML PKDD 2014*, LNCS 8724, pp. 227–241. https://doi.org/10.1007/978-3-662-44848-9_15

## Method (Sections 2–3, Algorithm 1)

| Paper | Code (`src/kpca_ad/detector.py`) |
|---|---|
| Gaussian kernel, γ = 1 / q-quantile of ‖x−y‖² (Table 1) | `kernels.rbf_kernel`, `kernels.gammas_from_quantiles` |
| Eq. (13) reconstruction error τ_S(η) = κ(η,η) − κ(S,η) K(S)⁻¹ κ(S,η)ᵀ | `reconstruction_errors` |
| Eq. (15) leave-one-out errors τ_S^{−k}(x_k) | `loo_reconstruction_errors` |
| Eq. (18) K(S∖{x_k})⁻¹ from K(S)⁻¹ via the Schur complement (vectorised, O(n³)) | `loo_reconstruction_errors` |
| Eq. (14) empirical null cdf G | `KPCAAnomalyDetector.null_cdf` |
| Eq. (17) p-value p̂(η) | `empirical_p_values` |
| Eq. (19) Tikhonov regularisation K + λI, λ = 0 → pseudo-inverse; optional truncated spectrum (Sect. 3.3) | `inverse_spectrum` |
| Algorithm 1 (train: all τ^{−k}; test: anomaly iff p̂(η) ≤ α) | `KPCAAnomalyDetector.fit / p_values / predict` |

```python
from kpca_ad import KPCAAnomalyDetector
det = KPCAAnomalyDetector(gamma_quantile=0.5, lam=1e-5).fit(X_nominal)
p = det.p_values(X_query)          # eq. (17)
is_anomaly = det.predict(X_query, alpha=0.05)
```

Baselines (`src/kpca_ad/baselines.py`): k-LPE (Zhao & Saligrama, 2009, implemented from scratch) and the
one-class SVM (scikit-learn `OneClassSVM`, ROC obtained by sweeping ν, with (0,0) and (1,1) added as in the paper).

## Experiments (Section 5)

| Command | Reproduces | Output in `results/` |
|---|---|---|
| `python src/main.py toy` | Fig. 1 (p-value distribution, banana) | `fig1_toy_pvalues.png` |
| `python src/main.py train-size --reps 100` | Fig. 2 + Table 3 | `fig2_train_size.png`, `table3_train_size.csv` |
| `python src/main.py benchmark --reps 100 --n-jobs -1` | Tables 4, 5, 6 + Fig. 3 | `tables_4_5_6.md`, `benchmark_grid.csv`, `fig3_auc_vs_gamma.png` |
| `python src/main.py all` | everything | |

Useful options: `--datasets banana usps`, `--reps 10` (quick run), `--no-ocsvm`, `--nu-step 0.05`, `--seed`.
The full benchmark (100 repetitions, full OC-SVM ν grid) takes roughly 1.5–2 h on 6 cores.

Protocol: for each repetition, n nominal points are drawn at random for training; all remaining nominal
points and all anomalies form the test set. Every parameter combination of Table 1 is evaluated
(γ: 13 quantiles; λ ∈ {10⁻²,…,10⁻⁸, 0}; k ∈ {2,…,12}; ν ∈ {0.01,…,1}); the combination with the best
AUC averaged over the repetitions is reported ("supervised setting"), with the type-I / type-II errors at
α ∈ {2%, 5%, 20%} for that combination.

### Data

Included in the repository under `data/raw/` (if a file is missing it is downloaded again: urllib, `curl` fallback). Nominal class is the class whose size
matches Table 2, every other class is an anomaly. Features are min-max scaled to [0, 1].

| Dataset | Source | Nominal / anomalies |
|---|---|---|
| Banana | IDA benchmark (CSV mirror) | 2924 / 2376 |
| Diabetes | libSVM `diabetes` | 500 / 268 |
| Thyroid | UCI `new-thyroid` (= IDA thyroid) | 150 / 65 |
| Mushroom | libSVM `mushrooms` | 3916 / 4208 |
| Sonar | libSVM `sonar_scale` | 111 / 97 |
| USPS | libSVM `usps` + `usps.t` | 1553 / 7745 |

## Implementation choices / deviations

* **Toy example parameters**: "median values of the indices" → γ = 1/median(‖x−y‖²), λ = 10⁻⁵ (λ grid has 8 values).
* **Fast grid search**: one eigen-decomposition of K per γ is shared by all λ. For λ > 0 the inverse is exact
  and eq. (18) simplifies to τ^{−k}(x_k) = 1/[(K+λI)⁻¹]_kk − λ; for λ = 0 eq. (18) is applied explicitly.
  `tests/test_detector.py` checks both against a brute-force leave-one-out computation.
* **USPS**: Table 2 calls the nominal class "digit 2" with 1553 samples; in the libSVM files the class with
  1553 samples is label 1 (digit 0), which is used here.
* **Scaling** and the exact **test-set composition** for real datasets are not specified in the paper
  (choices described above).
* **OC-SVM**: degenerate (γ, ν) pairs for which libsvm fails are skipped when building the ROC curve.

## Tests

```
python -m pytest tests
```
