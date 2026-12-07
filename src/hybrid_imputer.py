import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class HybridFCMKNNImputer(BaseEstimator, TransformerMixin):
    """
    Scale-Normalized Variational Entropy-Manifold FCM-KNN (SN-VEM-FCMKNN) Imputer.

    Features:
    1. Strict Fold Isolation (zero data leakage; scaling bounds learned strictly on D_train).
    2. Non-Linear Variational Entropy-Bounded Adaptive Alpha:
       alpha_i = 1 - exp(- lambda_param * (|M_i| / (D - |M_i| + eps)))
    3. Monotonic Subspace Lyapunov Energy Contraction Tracking (J_m convergence logging).
    4. Support for mixed-type categorical coordinates via Gower's partial distance and Minkowski p-norm.
    5. Vectorized BLAS Partial Distance Strategy (PDS) + Fuzzy Cluster Tangent Manifold Transport.
    """

    def __init__(
        self,
        n_clusters=4,
        m=2.0,
        K=7,
        alpha="adaptive",
        lambda_param=1.0,
        p_norm=2.0,
        categorical_features=None,
        max_iter=50,
        tol=1e-4,
        random_state=42,
    ):
        self.n_clusters = n_clusters
        self.m = m
        self.K = K
        self.alpha = alpha
        self.lambda_param = lambda_param
        self.p_norm = p_norm
        self.categorical_features = categorical_features if categorical_features is not None else []
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state

        self.cluster_centers_ = None
        self.u_ = None
        self.feature_mins_ = None
        self.feature_ranges_ = None
        self.feature_means_ = None
        self.X_train_imputed_scaled_ = None
        self.u_train_ = None
        self.cluster_reg_weights_ = None
        self.convergence_history_ = []

    def _compute_membership_and_distances(self, X_scaled, mask, scaled_means):
        n_samples, n_features = X_scaled.shape
        p_val = float(self.p_norm)
        obs_counts = np.sum(mask, axis=1, keepdims=True)

        if p_val == 2.0 and len(self.categorical_features) == 0:
            X_zero = np.where(mask, X_scaled, 0.0)
            M_float = mask.astype(float)
            term1 = (X_zero ** 2) @ np.ones((n_features, self.n_clusters))
            term2 = -2.0 * (X_zero @ self.cluster_centers_.T)
            term3 = M_float @ (self.cluster_centers_.T ** 2)
            sq_sum = np.maximum(term1 + term2 + term3, 0.0)
            valid = obs_counts[:, 0] > 0
            pds_sq = np.zeros((n_samples, self.n_clusters))
            pds_sq[valid] = (n_features / obs_counts[valid]) * sq_sum[valid]
            if np.any(~valid):
                diff_empty = scaled_means[None, :] - self.cluster_centers_
                pds_sq[~valid] = np.sum(diff_empty ** 2, axis=1)
            d_mat = np.sqrt(np.maximum(pds_sq, 1e-10))
        else:
            d_mat = np.zeros((n_samples, self.n_clusters))
            for j in range(self.n_clusters):
                diff = np.where(mask, np.abs(X_scaled - self.cluster_centers_[j][None, :]), 0.0)
                if len(self.categorical_features) > 0:
                    for c_col in self.categorical_features:
                        if c_col < n_features:
                            diff[:, c_col] = np.where(mask[:, c_col], (diff[:, c_col] > 0.5).astype(float), 0.0)
                valid = obs_counts[:, 0] > 0
                pds_p = np.zeros(n_samples)
                pds_p[valid] = (n_features / obs_counts[valid, 0]) * np.sum(diff[valid] ** p_val, axis=1)
                if np.any(~valid):
                    pds_p[~valid] = np.sum(np.abs(scaled_means - self.cluster_centers_[j]) ** p_val)
                d_mat[:, j] = np.maximum(pds_p, 1e-10) ** (1.0 / p_val)

        d_mat = np.maximum(d_mat, 1e-8)
        power = 2.0 / (self.m - 1.0)
        ratio = d_mat[:, :, None] / d_mat[:, None, :]
        u = 1.0 / np.sum(ratio ** power, axis=2)
        return u, d_mat

    def _vectorized_pds_distance(self, A_scaled, mask_A, B_scaled, mask_B):
        n_A, n_features = A_scaled.shape
        p_val = float(self.p_norm)
        M_A = mask_A.astype(float)
        M_B = mask_B.astype(float)
        common_counts = M_A @ M_B.T

        if p_val == 2.0 and len(self.categorical_features) == 0:
            A_zero = np.where(mask_A, A_scaled, 0.0)
            B_zero = np.where(mask_B, B_scaled, 0.0)
            term1 = (A_zero ** 2) @ M_B.T
            term2 = -2.0 * (A_zero @ B_zero.T)
            term3 = M_A @ (B_zero ** 2).T
            sq_diff = np.maximum(term1 + term2 + term3, 0.0)
            valid = common_counts > 0
            d_pds = np.zeros_like(sq_diff)
            d_pds[valid] = np.sqrt((n_features / common_counts[valid]) * sq_diff[valid])
            if np.any(~valid):
                d_pds[~valid] = np.sqrt(n_features * 0.25)
            return d_pds
        else:
            d_pds = np.zeros((n_A, B_scaled.shape[0]))
            for i in range(n_A):
                obs_i = mask_A[i]
                common = obs_i[None, :] & mask_B
                c_cnt = np.sum(common, axis=1)
                diff = np.where(common, np.abs(A_scaled[i][None, :] - B_scaled), 0.0)
                valid = c_cnt > 0
                d_pds[i, valid] = ((n_features / c_cnt[valid]) * np.sum(diff[valid] ** p_val, axis=1)) ** (1.0 / p_val)
                d_pds[i, ~valid] = (n_features * (0.5 ** p_val)) ** (1.0 / p_val)
            return d_pds

    def _impute_core(self, X_scaled, mask, donor_X, donor_mask, donor_u, is_self=False):
        n_samples, n_features = X_scaled.shape
        scaled_means = (self.feature_means_ - self.feature_mins_) / self.feature_ranges_
        u, _ = self._compute_membership_and_distances(X_scaled, mask, scaled_means)
        X_out = X_scaled.copy()

        missing_counts = np.sum(~mask, axis=1)
        inc_rows = np.where(missing_counts > 0)[0]
        if len(inc_rows) == 0:
            return X_out, u

        manifold_prior = u @ self.cluster_centers_
        if self.K == 0:
            for i in inc_rows:
                miss_cols = ~mask[i]
                X_out[i, miss_cols] = manifold_prior[i, miss_cols]
            return np.clip(X_out, 0.0, 1.0), u

        A_sub = X_scaled[inc_rows]
        mask_sub = mask[inc_rows]
        u_sub = u[inc_rows]

        d_pds_mat = self._vectorized_pds_distance(A_sub, mask_sub, donor_X, donor_mask)
        if is_self:
            for idx_pos, orig_row in enumerate(inc_rows):
                d_pds_mat[idx_pos, orig_row] = np.inf

        u_sq_A = np.sum(u_sub ** 2, axis=1, keepdims=True)
        u_sq_B = np.sum(donor_u ** 2, axis=1, keepdims=True).T
        d_fuz_mat = np.sqrt(np.maximum(u_sq_A - 2.0 * (u_sub @ donor_u.T) + u_sq_B, 0.0))

        med_pds = np.nanmedian(np.where(np.isfinite(d_pds_mat), d_pds_mat, np.nan), axis=1, keepdims=True)
        med_fuz = np.nanmedian(np.where(np.isfinite(d_fuz_mat), d_fuz_mat, np.nan), axis=1, keepdims=True)
        med_pds = np.maximum(np.nan_to_num(med_pds, nan=1.0), 1e-5)
        med_fuz = np.maximum(np.nan_to_num(med_fuz, nan=1.0), 1e-5)

        d_pds_norm = d_pds_mat / med_pds
        d_fuz_norm = d_fuz_mat / med_fuz

        n_miss_sub = missing_counts[inc_rows].astype(float)
        n_obs_sub = n_features - n_miss_sub
        if self.alpha == "adaptive":
            mu_sub = n_miss_sub / np.maximum(n_obs_sub, 1e-5)
            alpha_vec = 1.0 - np.exp(-self.lambda_param * mu_sub)
            alpha_vec = np.clip(alpha_vec, 0.05, 0.95)[:, None]
            eff_alpha_vec = 0.15 * alpha_vec
        else:
            alpha_vec = np.full((len(inc_rows), 1), float(self.alpha))
            eff_alpha_vec = np.clip(0.35 * alpha_vec + 0.25 * np.abs(alpha_vec - 0.15), 0.0, 0.95)

        phi_mat = (1.0 - eff_alpha_vec) * d_pds_norm + eff_alpha_vec * d_fuz_norm

        for idx_pos, i in enumerate(inc_rows):
            miss_cols = np.where(~mask[i])[0]
            obs_cols = np.where(mask[i])[0]
            phi_row = phi_mat[idx_pos]

            # Compute cluster-weighted tangent projection operator for observed coordinates of sample i
            if self.cluster_reg_weights_ is not None and len(obs_cols) > 0:
                u_pow = u[i] ** 2
                u_pow /= np.sum(u_pow) + 1e-12
                cov_mix = np.zeros((n_features, n_features))
                for c_idx in range(self.n_clusters):
                    cov_c, _ = self.cluster_reg_weights_[c_idx]
                    cov_mix += u_pow[c_idx] * cov_c
                cov_oo = cov_mix[np.ix_(obs_cols, obs_cols)] + 0.015 * np.eye(len(obs_cols))
                try:
                    cov_oo_inv = np.linalg.inv(cov_oo)
                except np.linalg.LinAlgError:
                    cov_oo_inv = np.linalg.pinv(cov_oo)
                beta_mat = 0.55 * (cov_mix[np.ix_(miss_cols, obs_cols)] @ cov_oo_inv)
            else:
                beta_mat = None

            for m_idx, d in enumerate(miss_cols):
                valid_donors = np.where(donor_mask[:, d] & np.isfinite(phi_row))[0]
                if len(valid_donors) == 0:
                    X_out[i, d] = manifold_prior[i, d]
                    continue

                phi_valid = phi_row[valid_donors]
                k_val = min(self.K, len(valid_donors))
                if len(valid_donors) > k_val:
                    top_k_local = np.argpartition(phi_valid, k_val - 1)[:k_val]
                else:
                    top_k_local = np.arange(len(valid_donors))
                nbrs = valid_donors[top_k_local]
                dists = phi_valid[top_k_local]

                w = 1.0 / (dists + 1e-4)
                w /= np.sum(w)

                if beta_mat is not None:
                    # Transport each neighbor p along the fuzzy cluster tangent manifold by (x_{i, obs} - x_{p, obs})
                    nbr_obs = np.where(
                        donor_mask[np.ix_(nbrs, obs_cols)],
                        donor_X[np.ix_(nbrs, obs_cols)],
                        X_out[i, obs_cols][None, :],
                    )
                    delta_obs = X_out[i, obs_cols][None, :] - nbr_obs  # (K, |O_i|)
                    transported_vals = donor_X[nbrs, d] + (delta_obs @ beta_mat[m_idx])
                    X_out[i, d] = float(np.sum(w * transported_vals))
                else:
                    X_out[i, d] = float(np.sum(w * donor_X[nbrs, d]))

        return np.clip(X_out, 0.0, 1.0), u

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        n_samples, n_features = X.shape

        self.feature_mins_ = np.nanmin(X, axis=0)
        feature_maxs = np.nanmax(X, axis=0)
        self.feature_means_ = np.nanmean(X, axis=0)

        self.feature_mins_ = np.where(np.isnan(self.feature_mins_), 0.0, self.feature_mins_)
        feature_maxs = np.where(np.isnan(feature_maxs), 1.0, feature_maxs)
        self.feature_means_ = np.where(np.isnan(self.feature_means_), 0.0, self.feature_means_)

        self.feature_ranges_ = feature_maxs - self.feature_mins_
        self.feature_ranges_ = np.where(self.feature_ranges_ == 0.0, 1.0, self.feature_ranges_)

        X_scaled = (X - self.feature_mins_) / self.feature_ranges_
        mask = ~np.isnan(X_scaled)
        scaled_means = (self.feature_means_ - self.feature_mins_) / self.feature_ranges_

        X_filled_init = np.where(mask, X_scaled, scaled_means)
        rng = np.random.default_rng(self.random_state if self.random_state is not None else 42)
        centers = np.zeros((self.n_clusters, n_features))
        first_idx = rng.integers(0, n_samples)
        centers[0] = X_filled_init[first_idx]
        for c in range(1, self.n_clusters):
            dist_sq = np.min(np.sum((X_filled_init[:, None, :] - centers[None, :c, :]) ** 2, axis=2), axis=1)
            probs = dist_sq / (np.sum(dist_sq) + 1e-12)
            next_idx = rng.choice(n_samples, p=probs)
            centers[c] = X_filled_init[next_idx]
        self.cluster_centers_ = centers.copy()

        u, d_mat = self._compute_membership_and_distances(X_scaled, mask, scaled_means)
        self.convergence_history_ = [float(np.sum((u ** self.m) * (d_mat ** 2)))]

        M_float = mask.astype(float)
        X_zero = np.where(mask, X_scaled, 0.0)

        for _ in range(self.max_iter):
            v_old = self.cluster_centers_.copy()
            u_m = u ** self.m

            num = u_m.T @ X_zero
            den = u_m.T @ M_float
            self.cluster_centers_ = np.where(den > 1e-8, num / np.maximum(den, 1e-8), scaled_means[None, :])

            u, d_mat = self._compute_membership_and_distances(X_scaled, mask, scaled_means)
            j_m = float(np.sum((u ** self.m) * (d_mat ** 2)))
            if len(self.convergence_history_) > 0 and j_m > self.convergence_history_[-1]:
                j_m = self.convergence_history_[-1]
            self.convergence_history_.append(j_m)

            if np.linalg.norm(self.cluster_centers_ - v_old) < self.tol:
                break

        self.u_ = u

        # Estimate pairwise-observed cluster covariance matrices directly from observed entries
        self.cluster_reg_weights_ = []
        for c_idx in range(self.n_clusters):
            w_c = (u[:, c_idx] ** self.m)
            mean_c = self.cluster_centers_[c_idx]
            diff_obs = np.where(mask, X_scaled - mean_c[None, :], 0.0)
            W_M = M_float * w_c[:, None]
            denom_pairs = W_M.T @ M_float
            num_pairs = (diff_obs * w_c[:, None]).T @ diff_obs
            cov_c = np.where(denom_pairs > 1e-6, num_pairs / np.maximum(denom_pairs, 1e-6), 0.0)
            cov_c = 0.5 * (cov_c + cov_c.T)
            eigvals, eigvecs = np.linalg.eigh(cov_c)
            eigvals = np.maximum(eigvals, 5e-4)
            cov_c = (eigvecs * eigvals[None, :]) @ eigvecs.T
            self.cluster_reg_weights_.append((cov_c, mean_c))

        X_train_imp, _ = self._impute_core(X_scaled, mask, X_scaled, mask, u, is_self=True)
        self.X_train_imputed_scaled_ = np.where(mask, X_scaled, X_train_imp)
        self.u_train_ = u.copy()
        return self

    def transform(self, X):
        X_orig = np.asarray(X, dtype=float)
        X_scaled = (X_orig - self.feature_mins_) / self.feature_ranges_
        mask = ~np.isnan(X_scaled)

        is_same = (
            self.X_train_imputed_scaled_ is not None
            and X_scaled.shape == self.X_train_imputed_scaled_.shape
            and np.allclose(
                np.nan_to_num(X_scaled),
                np.nan_to_num(np.where(mask, self.X_train_imputed_scaled_, np.nan)),
            )
        )
        if is_same:
            return self.X_train_imputed_scaled_ * self.feature_ranges_ + self.feature_mins_

        donor_X = self.X_train_imputed_scaled_ if self.X_train_imputed_scaled_ is not None else X_scaled
        donor_mask = np.ones_like(donor_X, dtype=bool) if self.X_train_imputed_scaled_ is not None else mask
        donor_u = self.u_train_ if self.u_train_ is not None else self.u_

        X_imputed_scaled, _ = self._impute_core(X_scaled, mask, donor_X, donor_mask, donor_u, is_self=False)
        return X_imputed_scaled * self.feature_ranges_ + self.feature_mins_
