"""
Adaptation-phase helpers for BASILAR.

Contains zero-extra-evaluation multimodality diagnostics, bounded D-optimal
anchor-pool pruning, epistemic active anchor acquisition, diagonal/dense mass
matrix adaptation with shrinkage, NUTS tree-depth & mass-type resolution, and
bulk-restricted fit metrics (R^2_bulk, sigma_r).
"""

import math
import warnings
import numpy as np
from scipy.linalg import cho_factor, cho_solve


def assess_multimodality(self, samples=None, n_probe=512, barrier_points=17):
    """
    Estimate the level of multimodality of the frozen surrogate (with zero
    extra target evaluations) and calibrate a recommended DE-MC jump
    probability `recommended_de_prob` in [0.0, 0.35] for production sampling.

    Combines three scale-invariant signals:
      - Effective mode count K_eff = exp(-sum_k w_k log w_k)
      - Minimum inter-mode separation s_sep (Mahalanobis or normalized Euclidean)
      - Maximum surrogate barrier depth Delta L along straight segments between modes

    Returns:
        dict with keys: `is_multimodal`, `n_modes`, `k_eff`, `min_separation`,
        `barrier_depth`, `score`, `recommended_de_prob`, `modes`.
    """
    dim = self.dimension
    modes_u = []
    mode_log_w = []
    mode_scales = []

    # 1. Preferred: smooth surrogate multi-start Laplace modes (0 target evals)
    probe_samples = (
        samples
        if samples is not None
        else (self.history[-1]["samples"] if len(self.history) > 0 else None)
    )
    if hasattr(self.surrogate, "_build_laplace_mixture"):
        try:
            comps, _ = self.surrogate._build_laplace_mixture(
                n_probe=n_probe, extra_starts=probe_samples
            )
            for um, l_chol, _, _, log_zw in comps:
                modes_u.append(np.asarray(um, dtype=float))
                mode_log_w.append(float(log_zw))
                cov_diag_sum = float(np.sum(l_chol * l_chol))
                mode_scales.append(max(math.sqrt(max(cov_diag_sum, 1e-12)), 1e-3))
        except Exception:
            modes_u = []

    # 2. Fallback: greedy peak clustering on supplied or adaptation-pool samples
    if len(modes_u) == 0:
        if samples is None and len(self.history) > 0:
            samples = self.history[-1]["samples"]
        if samples is not None:
            u_arr = np.asarray(samples, dtype=float).reshape(-1, dim)
            if len(u_arr) > 0:
                y_arr = np.asarray(
                    self.surrogate.evaluate(u_arr), dtype=float
                ).ravel()
                order = np.argsort(y_arr)[::-1]
                merge_r = 0.12 * math.sqrt(dim)
                counts = []
                for idx in order:
                    cand = u_arr[idx]
                    matched = False
                    for k_i, um in enumerate(modes_u):
                        if float(np.linalg.norm(cand - um)) <= merge_r:
                            counts[k_i] += 1
                            matched = True
                            break
                    if not matched:
                        modes_u.append(cand.copy())
                        counts.append(1)
                    if len(modes_u) >= 6:
                        break
                total_c = float(sum(counts))
                mode_log_w = [math.log(max(c, 1) / total_c) for c in counts]
                mode_scales = [0.05 * math.sqrt(dim)] * len(modes_u)

    n_modes = len(modes_u)
    if n_modes <= 1:
        return {
            "is_multimodal": False,
            "n_modes": int(n_modes),
            "k_eff": 1.0,
            "min_separation": 0.0,
            "barrier_depth": 0.0,
            "score": 0.0,
            "recommended_de_prob": 0.0,
            "modes": [u.tolist() for u in modes_u],
        }

    # Effective mode count K_eff from normalized mode masses
    lw = np.asarray(mode_log_w, dtype=float)
    lw_norm = lw - float(np.max(lw))
    w = np.exp(lw_norm)
    w /= np.sum(w)
    entropy = -float(np.sum(w * np.log(np.maximum(w, 1e-15))))
    k_eff = float(math.exp(entropy))

    # Pairwise separation & surrogate barrier depth (zero target evaluations)
    ts = np.linspace(0.0, 1.0, max(5, int(barrier_points)))[1:-1]
    mode_vals = np.asarray(
        [float(self.surrogate.evaluate(u)) for u in modes_u], dtype=float
    )
    min_sep = float("inf")
    max_barrier = 0.0
    for i in range(n_modes):
        for j in range(i + 1, n_modes):
            dist = float(np.linalg.norm(modes_u[i] - modes_u[j]))
            scale_ij = math.sqrt(0.5 * (mode_scales[i] ** 2 + mode_scales[j] ** 2))
            min_sep = min(min_sep, dist / max(scale_ij, 1e-6))
            seg = (1.0 - ts[:, np.newaxis]) * modes_u[i][np.newaxis, :] + ts[
                :, np.newaxis
            ] * modes_u[j][np.newaxis, :]
            seg_vals = np.asarray(self.surrogate.evaluate(seg), dtype=float).ravel()
            valley = float(np.min(seg_vals))
            barrier_ij = max(0.0, min(mode_vals[i], mode_vals[j]) - valley)
            max_barrier = max(max_barrier, barrier_ij)

    if not math.isfinite(min_sep):
        min_sep = 0.0

    f_k = max(0.0, 1.0 - 1.0 / max(k_eff, 1.0))
    f_b = max_barrier / (max_barrier + 6.0) if max_barrier > 0.0 else 0.0
    f_sep = min_sep / (min_sep + 2.0) if min_sep > 0.0 else 0.0
    score = float(np.clip(f_k * max(f_b, 0.75 * f_sep), 0.0, 1.0))
    is_multi = bool(
        n_modes >= 2
        and (
            max_barrier >= 1.5
            or (max_barrier >= 1.0 and k_eff >= 1.4 and min_sep >= 1.5)
        )
    )
    rec_p_de = float(np.clip(0.20 + 0.20 * score, 0.20, 0.38)) if is_multi else 0.0

    return {
        "is_multimodal": is_multi,
        "n_modes": int(n_modes),
        "k_eff": k_eff,
        "min_separation": float(min_sep),
        "barrier_depth": float(max_barrier),
        "score": score,
        "recommended_de_prob": rec_p_de,
        "modes": [u.tolist() for u in modes_u],
    }

def _prune_uniform_pool(
    self,
    U_init,
    y_init,
    U_mcmc,
    max_size,
    strategy="hybrid",
    leverage_fraction=0.75,
    pool=None,
):
    """
    Bound the uniform anchor pool (U_init, y_init) to at most `max_size` points.

    Strategies:
        - 'unbounded': Keep all points without pruning.
        - 'fifo': Sliding window retaining the most recent `max_size` uniform points.
        - 'leverage': D-optimal combined-pool ridge leverage selection, keeping the
          `max_size` points with highest h_m = Phi_m^T (Phi_comb^T Phi_comb + lambda G)^{-1} Phi_m.
        - 'hybrid': Stratified informative selection reserving `leverage_fraction` of
          `max_size` for top combined-pool leverage points (global Gram conditioning)
          and the remaining slots for highest surrogate residuals |y_m - L_tilde(u_m)|.
    """
    M = len(U_init)
    if strategy == "unbounded" or M <= max_size:
        return U_init, y_init

    if strategy == "fifo":
        return U_init[-max_size:], y_init[-max_size:]

    use_basis_leverage = (
        hasattr(self.surrogate, "basis")
        and self.surrogate.basis is not None
        and not getattr(self.surrogate, "is_normalized_density", False)
    )

    if use_basis_leverage:
        Phi_u = self.surrogate.basis.evaluate(U_init, pool=pool)
        Phi_m = self.surrogate.basis.evaluate(U_mcmc, pool=pool)
        G = self.surrogate.basis.get_gram_matrix()

        A = np.matmul(Phi_u.T, Phi_u) + np.matmul(Phi_m.T, Phi_m) + self.lmbda * G
        try:
            c, lower = cho_factor(A, lower=True, check_finite=False)
            X = cho_solve((c, lower), Phi_u.T, check_finite=False)
        except np.linalg.LinAlgError:
            try:
                X = np.linalg.solve(A, Phi_u.T)
            except np.linalg.LinAlgError:
                X = np.matmul(np.linalg.pinv(A), Phi_u.T)

        h = np.sum(Phi_u * X.T, axis=1)
    else:
        # Maximin squared distance to MCMC walkers keeps uniform coverage outside modes
        h = np.empty(M, dtype=float)
        chunk_sz = max(1, min(M, 2_000_000 // max(1, len(U_mcmc))))
        for start in range(0, M, chunk_sz):
            end = min(M, start + chunk_sz)
            diff = U_init[start:end, np.newaxis, :] - U_mcmc[np.newaxis, :, :]
            h[start:end] = np.min(np.sum(diff * diff, axis=2), axis=1)

    if strategy == "leverage":
        idx = np.argpartition(h, -max_size)[-max_size:]
        return U_init[idx], y_init[idx]

    # strategy == "hybrid"
    n_lev = int(round(leverage_fraction * max_size))
    n_lev = min(max(n_lev, 0), max_size)
    n_res = max_size - n_lev

    if n_lev == max_size:
        idx = np.argpartition(h, -max_size)[-max_size:]
        return U_init[idx], y_init[idx]

    if n_lev == 0:
        pred_u = (
            np.matmul(Phi_u, self.surrogate.alpha)
            if use_basis_leverage
            else self.surrogate.evaluate(U_init, pool=pool)
        )
        res = np.abs(y_init - pred_u)
        idx = np.argpartition(res, -max_size)[-max_size:]
        return U_init[idx], y_init[idx]

    lev_idx = np.argpartition(h, -n_lev)[-n_lev:]
    mask = np.ones(M, dtype=bool)
    mask[lev_idx] = False
    rem_idx = np.where(mask)[0]

    pred_rem = (
        np.matmul(Phi_u[rem_idx], self.surrogate.alpha)
        if use_basis_leverage
        else self.surrogate.evaluate(U_init[rem_idx], pool=pool)
    )
    res_rem = np.abs(y_init[rem_idx] - pred_rem)
    top_res_local = np.argpartition(res_rem, -n_res)[-n_res:]
    idx = np.concatenate([lev_idx, rem_idx[top_res_local]])
    return U_init[idx], y_init[idx]

def _adapt_mass_diag(U, eta=0.05, min_var=1e-6, max_var=1.0):
    """
    Estimate diagonal HMC mass matrix M_diag ~ 1 / Var(u) with shrinkage
    toward the mean marginal variance and unit geometric-mean normalization
    so global step_size tuning remains scale-invariant.
    """
    U_arr = np.asarray(U, dtype=float)
    if U_arr.ndim != 2 or len(U_arr) < 2:
        return np.ones(U_arr.shape[-1], dtype=float)
    var_hat = np.var(U_arr, axis=0, ddof=1)
    var_mean = float(np.mean(var_hat))
    if not np.isfinite(var_mean) or var_mean <= 0.0:
        return np.ones(U_arr.shape[1], dtype=float)
    inv_m = np.clip((1.0 - eta) * var_hat + eta * var_mean, min_var, max_var)
    m_diag = 1.0 / inv_m
    # Normalize to unit geometric mean so DualAveragingAdapter's step_size scale stays calibrated
    geom_mean = float(np.exp(np.mean(np.log(m_diag))))
    if np.isfinite(geom_mean) and geom_mean > 0.0:
        m_diag = m_diag / geom_mean
    return m_diag

def _adapt_inv_mass_matrix(U, shrinkage=0.05, min_var=1e-6):
    """
    Estimate a dense SPD inverse mass matrix A = M^{-1} ~ Cov(u) with
    diagonal shrinkage and unit determinant normalization (geometric mean
    of eigenvalues == 1.0) so global step_size tuning stays scale-invariant.
    """
    U_arr = np.asarray(U, dtype=float)
    if U_arr.ndim != 2 or len(U_arr) < 2:
        return np.eye(U_arr.shape[-1], dtype=float)
    d = U_arr.shape[1]
    cov = np.cov(U_arr, rowvar=False, ddof=1)
    if cov.ndim == 0:
        cov = np.array([[float(cov)]], dtype=float)
    cov = 0.5 * (cov + cov.T)
    diag_cov = np.diag(np.diag(cov))
    eta = float(np.clip(shrinkage, 0.0, 1.0))
    A = (1.0 - eta) * cov + eta * diag_cov + float(min_var) * np.eye(d, dtype=float)
    A = 0.5 * (A + A.T)
    sign, logdet = np.linalg.slogdet(A)
    if sign > 0 and math.isfinite(logdet):
        scale = math.exp(logdet / float(d))
        if scale > 0.0 and math.isfinite(scale):
            A = A / scale
    return A

def _resolve_nuts_max_tree_depth(
    self, max_tree_depth="auto", residual_std=None, in_adaptation=False
):
    """Resolve explicit or auto-gated NUTS max tree depth in [1, 10]."""
    if not isinstance(max_tree_depth, str):
        return max(1, min(int(max_tree_depth), 10))
    if max_tree_depth.strip().lower() != "auto":
        raise ValueError(
            f"Invalid max_tree_depth '{max_tree_depth}'. Use 'auto' or an integer in [1, 10]."
        )
    if residual_std is None and len(getattr(self, "history", ())) > 0:
        last = self.history[-1]
        u_h = np.asarray(last["samples"], dtype=float)
        y_h = np.asarray(last["target_values"], dtype=float)
        try:
            is_flow = bool(getattr(self.surrogate, "is_normalized_density", False))
            y_hat = (
                self.surrogate.log_prob(u_h)
                if is_flow
                and getattr(self.surrogate, "residual_surrogate", None) is None
                else self.surrogate.evaluate(u_h)
            )
            residual_std = float(np.std(y_h - y_hat))
        except Exception:
            residual_std = None
    if residual_std is None or not math.isfinite(residual_std):
        depth = 4
    elif residual_std < 0.5:
        depth = 6
    elif residual_std < 1.2:
        depth = 4
    elif residual_std < 2.0:
        depth = 3
    else:
        depth = 2
    if in_adaptation:
        depth = min(depth, 4)
    return depth

def _resolve_mass_matrix_type(self, mass_matrix_type, method):
    """Validate mass_matrix_type and apply dim <= 64 and reflective-NUTS guardrails."""
    mtype = str(mass_matrix_type).strip().lower()
    if mtype not in ("diagonal", "dense"):
        raise ValueError(
            f"Unknown mass_matrix_type '{mass_matrix_type}'. Choose 'diagonal' or 'dense'."
        )
    if mtype == "dense" and self.dimension > 64:
        self._logger.warning(
            "mass_matrix_type='dense' is capped at dim <= 64 (got dim=%d); "
            "falling back to 'diagonal'.",
            self.dimension,
        )
        return "diagonal"
    if mtype == "dense" and method == "surrogate_nuts":
        is_per = getattr(self.prior, "is_periodic", None)
        all_per = bool(
            is_per is not None and len(is_per) == self.dimension and np.all(is_per)
        )
        if not all_per:
            msg = (
                "surrogate_nuts with reflective boundaries requires a diagonal mass matrix "
                "to preserve mirror-tiling equivariance; falling back to 'diagonal'."
            )
            self._logger.warning(msg)
            warnings.warn(msg, UserWarning, stacklevel=3)
            return "diagonal"
    return mtype

def _acquire_epistemic_anchors(
    self, U_init, U_mcmc, m_new, rng, gamma=0.25, pool=None
):
    """
    Epistemic active anchor acquisition on [0, 1]^N.
    Reserves 20% of `m_new` slots for pure uniform defense and selects the
    remaining slots greedily from a cheap candidate pool maximizing:
        a(u) = gamma * (L_tilde(u) - max L_tilde_cand)
             + 0.5 * log(max(u_epist(u), 1e-12))
    with a diversity exclusion radius of 0.05 * sqrt(N).
    """
    d = self.dimension
    m_new = max(1, int(m_new))
    n_def = max(1, int(round(0.20 * m_new)))
    n_acq = m_new - n_def
    U_def = rng.uniform(0.0, 1.0, size=(n_def, d))
    if n_acq <= 0:
        return U_def

    n_cand = max(256, 8 * n_acq)
    U_cand = rng.uniform(0.0, 1.0, size=(n_cand, d))
    L_cand = np.asarray(
        self.surrogate.evaluate(U_cand, pool=pool), dtype=float
    ).ravel()

    is_flow = bool(getattr(self.surrogate, "is_normalized_density", False))
    basis_obj = getattr(self.surrogate, "basis", None)
    use_basis_lev = (
        (not is_flow)
        and (basis_obj is not None)
        and hasattr(basis_obj, "get_gram_matrix")
    )

    if use_basis_lev:
        Phi_c = basis_obj.evaluate(U_cand, pool=pool)
        Phi_u = basis_obj.evaluate(U_init, pool=pool)
        Phi_m = basis_obj.evaluate(U_mcmc, pool=pool)
        G = basis_obj.get_gram_matrix()
        C = (Phi_u.T @ Phi_u) + (Phi_m.T @ Phi_m) + float(self.lmbda) * G
        try:
            c_f, low_f = cho_factor(C, lower=True, check_finite=False)
            X = cho_solve((c_f, low_f), Phi_c.T, check_finite=False)
        except np.linalg.LinAlgError:
            X = np.linalg.pinv(C) @ Phi_c.T
        u_epist = np.maximum(np.sum(Phi_c * X.T, axis=1), 0.0)
    else:
        ref_pool = np.vstack([U_init, U_mcmc]) if len(U_init) > 0 else U_mcmc
        u_epist = np.empty(n_cand, dtype=float)
        chunk = max(1, min(n_cand, 2_000_000 // max(1, len(ref_pool))))
        for start in range(0, n_cand, chunk):
            end = min(n_cand, start + chunk)
            diff = U_cand[start:end, None, :] - ref_pool[None, :, :]
            u_epist[start:end] = np.min(np.sum(diff * diff, axis=2), axis=1)

    L_max = float(np.max(L_cand))
    score = float(gamma) * (L_cand - L_max) + 0.5 * np.log(
        np.maximum(u_epist, 1e-12)
    )

    # Greedy diverse selection
    excl_r2 = (0.05 * math.sqrt(float(d))) ** 2
    order = np.argsort(score)[::-1]
    picked_idx = []
    for idx in order:
        cand = U_cand[idx]
        if not picked_idx:
            picked_idx.append(int(idx))
        else:
            dists2 = np.sum((U_cand[picked_idx] - cand[None, :]) ** 2, axis=1)
            if float(np.min(dists2)) >= excl_r2:
                picked_idx.append(int(idx))
        if len(picked_idx) >= n_acq:
            break
    if len(picked_idx) < n_acq:
        picked_set = set(picked_idx)
        for idx in order:
            if int(idx) not in picked_set:
                picked_idx.append(int(idx))
                picked_set.add(int(idx))
            if len(picked_idx) >= n_acq:
                break

    U_acq = U_cand[picked_idx]
    return np.vstack([U_acq, U_def])

def _compute_fit_metrics(y, y_pred, bulk_window_nats=25.0):
    """
    Compute raw and bulk-restricted R^2 plus scale-free residual spread
    sigma_r = Std(L - L_tilde) on walkers inside Omega_bulk = {y >= y_max - bulk_window_nats}.
    Returns (r2_raw, r2_bulk, mse, sigma_r_bulk, sigma_r_all).
    """
    y_arr = np.asarray(y, dtype=float).ravel()
    yp_arr = np.asarray(y_pred, dtype=float).ravel()
    residuals = y_arr - yp_arr
    ss_res = float(np.sum(residuals ** 2))
    mse = ss_res / max(len(y_arr), 1)
    sigma_r_all = float(np.std(residuals)) if len(residuals) > 0 else 0.0
    y_mean = float(np.mean(y_arr)) if len(y_arr) > 0 else 0.0
    denom = float(np.sum((y_arr - y_mean) ** 2))
    if denom == 0.0:
        r2_raw = 1.0 if mse == 0.0 else 0.0
    else:
        r2_raw = float(1.0 - ss_res / denom)

    if len(y_arr) > 0 and np.any(np.isfinite(y_arr)):
        y_max = float(np.max(y_arr[np.isfinite(y_arr)]))
        bulk_mask = (
            np.isfinite(y_arr)
            & np.isfinite(yp_arr)
            & ((y_max - y_arr) <= float(bulk_window_nats))
        )
        if int(np.sum(bulk_mask)) >= 8:
            yb = y_arr[bulk_mask]
            rb = residuals[bulk_mask]
            ss_b = float(np.sum(rb ** 2))
            denom_b = float(np.sum((yb - float(np.mean(yb))) ** 2))
            if denom_b == 0.0:
                r2_bulk = 1.0 if ss_b == 0.0 else 0.0
            else:
                r2_bulk = float(1.0 - ss_b / denom_b)
            sigma_r_bulk = float(np.std(rb))
        else:
            r2_bulk = r2_raw
            sigma_r_bulk = sigma_r_all
    else:
        r2_bulk = r2_raw
        sigma_r_bulk = sigma_r_all

    return r2_raw, r2_bulk, float(mse), sigma_r_bulk, sigma_r_all
