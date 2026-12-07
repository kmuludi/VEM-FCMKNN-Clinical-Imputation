# SN-VEM-FCMKNN: Scale-Normalized Variational Entropy-Manifold FCM-KNN Imputation for Incomplete Clinical Records

Official open-source Python implementation and reproducible benchmark suite for the manuscript:
**"Scale-Normalized Variational Entropy-Manifold FCM-KNN Imputation for Incomplete Clinical Records"**
by **Kurnia Muludi** (Matana University) and **Ridho Sholehurrohman** (Lampung University).

## Key Features
- **Fold-Isolated Scale Normalization & Gower Metric**: Prevents cross-validation data leakage and supports mixed-type clinical records.
- **FCM-PDS Clustering**: Fuzzy C-Means with Partial Distance Strategy evaluated strictly over observed coordinates.
- **Variational Sample-Adaptive Entropy Weighting**: Closed-form adaptive balancing factor $\alpha_i = 1 - \exp(-\lambda \frac{|M_i|}{D - |M_i| + \epsilon})$ derived from variational entropic free-energy minimization (no grid-search over static weights).
- **Fuzzy Cluster Tangent Manifold Transport**: Pairwise-observed cluster covariance estimation ($\Sigma_c$) and local donor covariate adjustment.

## Repository Structure
- `src/hybrid_imputer.py`: Core `HybridFCMKNNImputer` class (scikit-learn compatible `fit` / `transform` API).
- `src/experiment.py`: Reproducible benchmark script comparing SN-VEM-FCMKNN against 7 baselines (Mean, Median, KNN, MICE BayesianRidge, MissForest ExtraTrees, Iterative SVD, and Denoising MLP Autoencoder) across a controlled synthetic multi-phenotype ICU cohort and 4 real clinical datasets, plus pure ablation, feature attribution stability, subgroup fairness, and vector figure generation.
- `data/`: Public UCI benchmark CSV files (`pima-indians-diabetes.csv`, `processed.cleveland.csv`).
- `results/`: Pre-computed benchmark CSV tables and vector PDF figures.

## Quick Start
```bash
pip install -r requirements.txt
python src/experiment.py
```

## License
Released under the [MIT License](LICENSE).
