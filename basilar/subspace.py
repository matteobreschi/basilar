import math
import numpy as np
from scipy.linalg import block_diag

from .basis import LegendreBasis, OrthonormalBasis


def _canonicalize_columns(W):
    """Enforce deterministic sign convention on orthonormal basis columns."""
    W = np.asarray(W, dtype=float).copy()
    if W.ndim == 1:
        W = W[:, np.newaxis]
    for k in range(W.shape[1]):
        idx_max = int(np.argmax(np.abs(W[:, k])))
        if W[idx_max, k] < 0.0:
            W[:, k] = -W[:, k]
    return W


def discover_active_subspace(
    u_samples,
    target_vals=None,
    rank=None,
    energy_threshold=0.95,
    method="auto",
    grad_func=None,
    func=None,
    surrogate=None,
    n_slices=10,
    k_neighbors=None,
    lmbda=1e-4,
    max_rank=16,
    n_grad_probes=None,
    fd_eps=1e-6,
):
    """
    Discover a low-dimensional linear active subspace W1 in R^{D x r} (W1^T W1 = I_r)
    for target log-likelihood values y = L(u) on [0, 1]^D.

    Supports both gradient-free and gradient-informed estimators:
      - 'sir_phd' (default for 'auto' when no grad_func/func/surrogate is supplied):
        Combines Sliced Inverse Regression (first-order / odd variation) with
        Principal Hessian Directions (second-order / symmetric quadratic ridges)
        using Marchenko-Pastur excess weighting and an O(M^2 D) QR projection
        when M < D. Zero extra target calls.
      - 'fd_grad': Direct finite-difference active subspace (Constantine) using
        `n_grad_probes` probe points from `u_samples` and scalar callable `func(u)`.
      - 'local_linear': Constantine's local linear regression gradient estimator
        over k-nearest neighbors (dual Woodbury formulation when k < D).
      - 'surrogate_grad': SVD of fitted surrogate gradients at u_samples.
      - 'exact_grad': SVD of user-provided `grad_func(u_samples)`.

    Returns:
        dict: {'W1', 'eigenvalues', 'rank', 'energy_captured', 'method'}.
    """
    U = np.asarray(u_samples, dtype=float)
    if U.ndim != 2:
        raise ValueError("u_samples must be a 2D array of shape (M, D).")
    M, D = U.shape
    if M < 2:
        raise ValueError("u_samples must contain at least 2 points.")

    m_lower = str(method).lower()
    if m_lower == "auto":
        if grad_func is not None:
            m_lower = "exact_grad"
        elif func is not None:
            m_lower = "fd_grad"
        elif surrogate is not None:
            m_lower = "surrogate_grad"
        else:
            m_lower = "sir_phd"

    if m_lower in ("sir_phd", "local_linear"):
        if target_vals is None:
            raise ValueError(f"target_vals must be provided when method='{m_lower}'.")
        y = np.asarray(target_vals, dtype=float).ravel()
        if len(y) != M:
            raise ValueError("target_vals length must match u_samples.")
    else:
        y = None if target_vals is None else np.asarray(target_vals, dtype=float).ravel()

    if m_lower == "exact_grad":
        if grad_func is None:
            raise ValueError("grad_func must be provided when method='exact_grad'.")
        G = np.asarray(grad_func(U), dtype=float)
        if G.ndim == 1:
            G = G[np.newaxis, :]
        _, s, vt = np.linalg.svd(G / np.sqrt(float(M)), full_matrices=False)
        eigvals = s ** 2
        V_all = vt.T

    elif m_lower == "fd_grad":
        if func is None:
            raise ValueError("func must be provided when method='fd_grad'.")
        n_probes = min(
            M,
            int(n_grad_probes)
            if n_grad_probes is not None
            else max(2 * (int(rank) if rank is not None else 4), 10),
        )
        n_probes = max(1, n_probes)
        probe_idx = np.linspace(0, M - 1, num=n_probes, dtype=int)
        eps = float(fd_eps)
        G = np.zeros((n_probes, D), dtype=float)
        for p_i, idx0 in enumerate(probe_idx):
            u0 = np.clip(U[idx0], eps, 1.0 - eps).copy()
            y0 = float(func(u0))
            for d in range(D):
                u_pert = u0.copy()
                u_pert[d] += eps
                G[p_i, d] = (float(func(u_pert)) - y0) / eps
        _, s, vt = np.linalg.svd(G / np.sqrt(float(n_probes)), full_matrices=False)
        eigvals = s ** 2
        V_all = vt.T

    elif m_lower == "surrogate_grad":
        if surrogate is None:
            raise ValueError("surrogate must be provided when method='surrogate_grad'.")
        G = np.asarray(surrogate.gradient(U), dtype=float)
        if G.ndim == 1:
            G = G[np.newaxis, :]
        _, s, vt = np.linalg.svd(G / np.sqrt(float(M)), full_matrices=False)
        eigvals = s ** 2
        V_all = vt.T

    elif m_lower == "local_linear":
        n_anchors = min(M, 256)
        anchor_idx = np.linspace(0, M - 1, num=n_anchors, dtype=int)
        k_nn = (
            int(k_neighbors)
            if k_neighbors is not None
            else min(M - 1, max(min(D + 2, M - 1), 20))
        )
        k_nn = max(2, min(k_nn, M - 1))

        G_hat = np.zeros((n_anchors, D), dtype=float)
        for a_i, idx0 in enumerate(anchor_idx):
            diffs = U - U[idx0]
            dists2 = np.sum(diffs * diffs, axis=1)
            nn_idx = np.argpartition(dists2, k_nn + 1)[: k_nn + 1]
            nn_idx = nn_idx[nn_idx != idx0][:k_nn]

            X_loc = U[nn_idx] - U[idx0]
            y_loc = y[nn_idx] - y[idx0]
            if k_nn >= D:
                A = X_loc.T @ X_loc + float(lmbda) * np.eye(D)
                G_hat[a_i] = np.linalg.solve(A, X_loc.T @ y_loc)
            else:
                K_mat = X_loc @ X_loc.T + float(lmbda) * np.eye(k_nn)
                dual_coef = np.linalg.solve(K_mat, y_loc)
                G_hat[a_i] = X_loc.T @ dual_coef

        _, s, vt = np.linalg.svd(G_hat / np.sqrt(float(n_anchors)), full_matrices=False)
        eigvals = s ** 2
        V_all = vt.T

    elif m_lower == "sir_phd":
        u_mean = np.mean(U, axis=0)
        X = U - u_mean
        y_std = float(np.std(y))
        if y_std <= 1e-15:
            V_all = np.eye(D, min(D, max_rank), dtype=float)
            eigvals = np.ones(V_all.shape[1], dtype=float)
        else:
            y_z = np.clip((y - np.mean(y)) / y_std, -5.0, 5.0)
            H = min(int(n_slices), max(2, M // 10))
            order_y = np.argsort(y, kind="mergesort")
            slices = np.array_split(order_y, H)

            B_rows = []
            for sl in slices:
                if len(sl) == 0:
                    continue
                sl_mean = np.mean(U[sl], axis=0) - u_mean
                B_rows.append(np.sqrt(float(len(sl)) / float(M)) * sl_mean)
            B_sir = np.vstack(B_rows) if B_rows else np.zeros((1, D), dtype=float)

            mp_sir = ((math.sqrt(max(len(slices) - 1, 1)) + math.sqrt(D)) ** 2) / float(M)
            mp_phd = 2.0 * math.sqrt(float(D) / float(M)) + float(D) / float(M)

            if M >= D and D <= 512:
                M_sir = 12.0 * (B_sir.T @ B_sir)
                M_phd = 12.0 * (((X.T * y_z) @ X) / float(M))
                M_phd2 = M_phd @ M_phd
                ev_sir = np.linalg.eigvalsh(M_sir)
                ev_phd_abs = np.abs(np.linalg.eigvalsh(M_phd))
                top_sir = max(float(ev_sir[-1]), 1e-15)
                top_phd = max(float(np.max(ev_phd_abs)), 1e-15)
                w_sir = max(0.0, top_sir / max(mp_sir, 1e-12) - 0.85)
                w_phd = max(0.0, top_phd / max(mp_phd, 1e-12) - 0.85)
                if w_sir + w_phd <= 1e-12:
                    w_sir, w_phd = 1.0, 1.0
                M_comb = w_sir * (M_sir / top_sir) + w_phd * (M_phd2 / (top_phd ** 2))
                evals_raw, evecs_raw = np.linalg.eigh(M_comb)
                idx_desc = np.argsort(evals_raw)[::-1]
                eigvals = np.maximum(evals_raw[idx_desc], 0.0)
                V_all = evecs_raw[:, idx_desc]
            else:
                # Project onto span of X in O(M^2 D) to avoid D x D matrices
                Q, R = np.linalg.qr(X.T, mode="reduced")  # Q: (D, p), R: (p, M)
                BQ = B_sir @ Q  # (H, p)
                S_sir = 12.0 * (BQ.T @ BQ)
                S_phd = 12.0 * (((R * y_z[np.newaxis, :]) @ R.T) / float(M))
                S_phd2 = S_phd @ S_phd
                ev_sir = np.linalg.eigvalsh(S_sir)
                ev_phd_abs = np.abs(np.linalg.eigvalsh(S_phd))
                top_sir = max(float(ev_sir[-1]), 1e-15)
                top_phd = max(float(np.max(ev_phd_abs)), 1e-15)
                w_sir = max(0.0, top_sir / max(mp_sir, 1e-12) - 0.85)
                w_phd = max(0.0, top_phd / max(mp_phd, 1e-12) - 0.85)
                if w_sir + w_phd <= 1e-12:
                    w_sir, w_phd = 1.0, 1.0
                S_comb = w_sir * (S_sir / top_sir) + w_phd * (S_phd2 / (top_phd ** 2))
                evals_raw, evecs_raw = np.linalg.eigh(S_comb)
                idx_desc = np.argsort(evals_raw)[::-1]
                eigvals = np.maximum(evals_raw[idx_desc], 0.0)
                V_all = Q @ evecs_raw[:, idx_desc]

    else:
        raise ValueError(
            f"Unknown subspace discovery method '{method}'. "
            "Choose from 'auto', 'sir_phd', 'fd_grad', 'local_linear', 'surrogate_grad', or 'exact_grad'."
        )

    max_avail = V_all.shape[1]
    if rank is not None:
        r = max(1, min(int(rank), max_avail, D))
    else:
        total_energy = float(np.sum(eigvals))
        if total_energy <= 1e-30:
            r = 1
        else:
            cum_energy = np.cumsum(eigvals) / total_energy
            above = np.flatnonzero(cum_energy >= float(energy_threshold))
            r_cand = int(above[0]) + 1 if len(above) > 0 else max_avail
            r = max(1, min(r_cand, int(max_rank), max_avail, D))

    W1 = _canonicalize_columns(V_all[:, :r])
    total_e = float(np.sum(eigvals))
    energy_captured = float(np.sum(eigvals[:r]) / total_e) if total_e > 1e-30 else 1.0

    return {
        "W1": W1,
        "eigenvalues": eigvals,
        "rank": r,
        "energy_captured": energy_captured,
        "method": m_lower,
    }


class ActiveSubspaceBasis(OrthonormalBasis):
    """
    Low-rank active-subspace basis on [0, 1]^N with optional O(N) additive residual:
        L_tilde(u) = sum_{j=0}^{J_sub-1} alpha_j Phi_j^{sub}(A(W1^T u))
                   + sum_{d=1}^N sum_{k=1}^{p_res} alpha_{d,k}^{res} phi_k(u_d),
    where W1 in R^{N x r} has orthonormal columns (W1^T W1 = I_r) and A(.) maps
    active coordinates to [0, 1]^r via 'probit' (CLT-conditioned, default) or
    'affine' (zonotope bounds) coordinate mapping.
    """

    _is_unit_constant_zero = False

    def __init__(
        self,
        dimension,
        projection_matrix,
        sub_basis=None,
        max_degree=3,
        sub_basis_cls=LegendreBasis,
        sub_index_type="hyperbolic_cross",
        sub_q_norm=0.7,
        coord_map="probit",
        center=None,
        scale=None,
        additive_residual=False,
        residual_degree=2,
        residual_basis_cls=None,
    ):
        self.dimension = int(dimension)
        if self.dimension <= 0:
            raise ValueError("Dimension must be positive.")

        W = np.asarray(projection_matrix, dtype=float)
        if W.ndim == 1:
            W = W[:, np.newaxis]
        if W.ndim != 2 or W.shape[0] != self.dimension:
            raise ValueError(
                f"projection_matrix must have shape ({self.dimension}, r), got {W.shape}."
            )
        Q, _ = np.linalg.qr(W, mode="reduced")
        self.W1 = _canonicalize_columns(Q)
        self.rank = self.W1.shape[1]

        cmap = str(coord_map).lower()
        if cmap not in ("probit", "affine"):
            raise ValueError("coord_map must be 'probit' or 'affine'.")
        self.coord_map = cmap

        self.center = (
            np.full(self.dimension, 0.5, dtype=float)
            if center is None
            else np.asarray(center, dtype=float).copy()
        )
        if self.center.shape != (self.dimension,):
            raise ValueError(f"center must have shape ({self.dimension},).")

        self.scale = (
            np.full(self.rank, 1.0 / np.sqrt(12.0), dtype=float)
            if scale is None
            else np.asarray(scale, dtype=float).copy()
        )
        if self.scale.shape != (self.rank,):
            raise ValueError(f"scale must have shape ({self.rank},).")

        self._update_zonotope_bounds()

        self.sub_basis_cls = sub_basis_cls
        self.sub_index_type = sub_index_type
        self.sub_q_norm = float(sub_q_norm)

        if sub_basis is not None:
            if sub_basis.dimension != self.rank:
                raise ValueError(
                    f"sub_basis.dimension ({sub_basis.dimension}) must match rank ({self.rank})."
                )
            self.sub_basis = sub_basis
        else:
            kwargs = {
                "dimension": self.rank,
                "max_degree": int(max_degree),
                "index_type": sub_index_type,
            }
            if sub_index_type == "hyperbolic_cross":
                kwargs["q_norm"] = float(sub_q_norm)
            self.sub_basis = sub_basis_cls(**kwargs)

        self.additive_residual = bool(additive_residual)
        self.residual_degree = int(residual_degree)
        self.residual_basis_cls = residual_basis_cls or sub_basis_cls

        if self.additive_residual and self.residual_degree > 0:
            self.residual_basis = self.residual_basis_cls(
                dimension=self.dimension,
                max_degree=self.residual_degree,
                index_type="additive",
            )
            self.J_res = self.dimension * self.residual_degree
        else:
            self.residual_basis = None
            self.J_res = 0

        self.J_sub = len(self.sub_basis.multi_indices)
        self.max_degree = int(self.sub_basis.max_degree)
        self.index_type = "active_subspace"
        self.q_norm = self.sub_q_norm
        self.anisotropy_weights = None
        self.max_interaction = None
        self.max_terms = None
        self.multi_indices = np.arange(self.J_sub + self.J_res)[:, np.newaxis]
        self._build_sparse_cache()

    def _update_zonotope_bounds(self):
        self._z_min = np.sum(np.minimum(self.W1, 0.0), axis=0)
        self._z_max = np.sum(np.maximum(self.W1, 0.0), axis=0)
        self._z_span = np.maximum(self._z_max - self._z_min, 1e-12)

    def update_subspace(self, projection_matrix, center=None, scale=None):
        """Update the projection matrix W1 (orthonormalized) and optional map parameters."""
        W = np.asarray(projection_matrix, dtype=float)
        if W.ndim == 1:
            W = W[:, np.newaxis]
        if W.shape != (self.dimension, self.rank):
            raise ValueError(
                f"Expected projection_matrix of shape ({self.dimension}, {self.rank}), got {W.shape}."
            )
        Q, _ = np.linalg.qr(W, mode="reduced")
        self.W1 = _canonicalize_columns(Q)
        if center is not None:
            self.center = np.asarray(center, dtype=float).copy()
        if scale is not None:
            self.scale = np.asarray(scale, dtype=float).copy()
        self._update_zonotope_bounds()

    def map_to_subspace(self, u):
        """
        Map u in [0, 1]^D to z_tilde in [0, 1]^r.
        Returns (z_tilde, dz_dz_raw) where d(z_tilde_k)/d(w_k^T u) = dz_dz_raw[..., k].
        """
        u_arr = np.asarray(u, dtype=float)
        single = u_arr.ndim == 1
        if single:
            u_arr = u_arr[np.newaxis, :]

        if self.coord_map == "probit":
            from scipy.stats import norm

            s = ((u_arr - self.center) @ self.W1) / self.scale
            cdf_raw = norm.cdf(s)
            clipped_mask = (cdf_raw < 1e-7) | (cdf_raw > 1.0 - 1e-7)
            z_tilde = np.clip(cdf_raw, 1e-7, 1.0 - 1e-7)
            dz_dz_raw = np.where(clipped_mask, 0.0, norm.pdf(s) / self.scale)
        else:
            z_raw = u_arr @ self.W1
            raw_scaled = (z_raw - self._z_min) / self._z_span
            clipped_mask = (raw_scaled < 0.0) | (raw_scaled > 1.0)
            z_tilde = np.clip(raw_scaled, 0.0, 1.0)
            dz_dz_raw = np.where(
                clipped_mask,
                0.0,
                np.broadcast_to(1.0 / self._z_span, z_tilde.shape),
            )

        if single:
            return z_tilde[0], dz_dz_raw[0]
        return z_tilde, dz_dz_raw

    def get_gram_matrix(self):
        """Return block-diagonal Gram matrix for subspace + optional additive residual."""
        G_sub = self.sub_basis.get_gram_matrix()
        if self.J_res == 0:
            return G_sub
        G_res = self.residual_basis.get_gram_matrix()[1:, 1:]
        return block_diag(G_sub, G_res)

    def evaluate(self, u, pool=None):
        u = np.asarray(u, dtype=float)
        single_point = u.ndim == 1
        if single_point:
            u = u[np.newaxis, :]

        if u.shape[1] != self.dimension:
            raise ValueError(
                f"Input dimension {u.shape[1]} must match basis dimension {self.dimension}."
            )

        z_tilde, _ = self.map_to_subspace(u)
        Phi_sub = self.sub_basis.evaluate(z_tilde, pool=pool)
        if self.J_res > 0:
            Phi_res = self.residual_basis.evaluate(u, pool=pool)[:, 1:]
            Phi = np.hstack([Phi_sub, Phi_res])
        else:
            Phi = Phi_sub

        return Phi[0] if single_point else Phi

    def contract_gradient(self, u, alpha, pool=None):
        """
        Compute contracted surrogate gradient (nabla_u Phi(u))^T alpha in
        O(M * (D * r + nnz(I_sub) + D * p_res)) without allocating (M, J, D).
        """
        u = np.asarray(u, dtype=float)
        alpha = np.asarray(alpha, dtype=float)
        single_point = u.ndim == 1
        if single_point:
            u = u[np.newaxis, :]

        if u.shape[1] != self.dimension:
            raise ValueError(
                f"Input dimension {u.shape[1]} must match basis dimension {self.dimension}."
            )

        z_tilde, dz_dz_raw = self.map_to_subspace(u)
        g_z = self.sub_basis.contract_gradient(z_tilde, alpha[: self.J_sub], pool=pool)
        grad_u = (g_z * dz_dz_raw) @ self.W1.T

        if self.J_res > 0:
            alpha_res_full = np.empty(1 + self.J_res, dtype=float)
            alpha_res_full[0] = 0.0
            alpha_res_full[1:] = alpha[self.J_sub :]
            grad_u = grad_u + self.residual_basis.contract_gradient(
                u, alpha_res_full, pool=pool
            )

        return grad_u[0] if single_point else grad_u

    def gradient(self, u, pool=None):
        u = np.asarray(u, dtype=float)
        single_point = u.ndim == 1
        if single_point:
            u = u[np.newaxis, :]

        M, N = u.shape
        if N != self.dimension:
            raise ValueError(
                f"Input dimension {N} must match basis dimension {self.dimension}."
            )

        z_tilde, dz_dz_raw = self.map_to_subspace(u)
        G_sub = self.sub_basis.gradient(z_tilde, pool=pool)  # (M, J_sub, r)
        Grad_sub = np.einsum("mjk,mk,dk->mjd", G_sub, dz_dz_raw, self.W1)

        if self.J_res > 0:
            Grad_res = self.residual_basis.gradient(u, pool=pool)[:, 1:, :]
            GradPhi = np.concatenate([Grad_sub, Grad_res], axis=1)
        else:
            GradPhi = Grad_sub

        return GradPhi[0] if single_point else GradPhi
