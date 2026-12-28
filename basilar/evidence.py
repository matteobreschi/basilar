"""
Target marginal likelihood (evidence) estimators for BASILAR.

Provides out-of-sample cross-fitted Truncated RIS (Voronoi-disjoint multi-mode
with Owen-scrambled Sobol radial IS), Meng-Wong Bridge Sampling (logit-normal /
GMM / Flow), Forward IS, PSIS-RIS, and self-verifying `auto` selection with
silent overshoot detection and non-circular soft-flooring D_KL safeguards.
"""

import math
import warnings
from contextlib import nullcontext
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.special import logsumexp
from .parallel import pool_map, resolve_pool_size
from .proposal import Proposal


def _safe_cholesky_factor(cov, base_jitter=1e-8):
    """Return lower Cholesky factor of a covariance matrix with adaptive jitter."""
    d = cov.shape[0]
    cov_sym = 0.5 * (cov + cov.T)
    eye_d = np.eye(d, dtype=float)
    for scale in (0.0, 1.0, 100.0, 1e4, 1e6):
        jitter = base_jitter * scale
        try:
            # Zero the upper triangle: cho_factor leaves the original upper
            # triangle untouched, which corrupts downstream `x @ l_chol.T`!
            return np.tril(
                cho_factor(
                    cov_sym + jitter * eye_d, lower=True, check_finite=False
                )[0]
            )
        except np.linalg.LinAlgError:
            continue
    var_diag = np.maximum(np.diag(cov_sym), base_jitter)
    return np.diag(np.sqrt(var_diag))

def _split_evidence_folds(self, u_arr, y_arr, n_chains, fit_samples=None):
    """
    Choose an out-of-sample fitting strategy for proposal-based evidence
    estimators (Truncated RIS and logit-normal Bridge sampling) to prevent
    O(N / M_eff) in-sample overfitting bias.

    Returns:
        (fit_mode, folds) where each fold is (u_fit, u_eval, y_eval, n_chains_eval).
    """
    m, d = u_arr.shape
    min_fit = max(d + 2, 16)

    if fit_samples is not None:
        u_fit = np.asarray(fit_samples, dtype=float)
        if u_fit.ndim == 1:
            u_fit = u_fit[:, np.newaxis]
        elif u_fit.ndim == 3:
            u_fit = u_fit.reshape(-1, d)
        if len(u_fit) >= max(2, d + 1):
            return "external", [(u_fit, u_arr, y_arr, n_chains)]

    de_active = float(getattr(self, "last_prod_de_jump_prob", 0.0) or 0.0) > 0.0

    # Prioritize disjoint production cross-fitting so warm-started chains do not
    # retain correlation with history[-1]["samples"] (which biases GMM bridge).
    if n_chains >= 2 and m % n_chains == 0:
        steps_per_chain = m // n_chains
        if de_active and steps_per_chain >= 40:
            guard = max(2, int(round(0.05 * steps_per_chain)))
            t_end_a = (steps_per_chain // 2) - guard
            t_start_b = (steps_per_chain // 2) + guard
            if t_end_a >= 2 and (steps_per_chain - t_start_b) >= 2:
                u_3d = u_arr.reshape(n_chains, steps_per_chain, d)
                y_2d = y_arr.reshape(n_chains, steps_per_chain)
                u_a = u_3d[:, :t_end_a, :].reshape(-1, d)
                y_a = y_2d[:, :t_end_a].ravel()
                u_b = u_3d[:, t_start_b:, :].reshape(-1, d)
                y_b = y_2d[:, t_start_b:].ravel()
                if len(u_a) >= min_fit and len(u_b) >= min_fit:
                    return "cross_fit_blocks", [
                        (u_a, u_b, y_b, n_chains),
                        (u_b, u_a, y_a, n_chains),
                    ]
        if steps_per_chain >= 2:
            c_a = n_chains // 2
            c_b = n_chains - c_a
            u_3d = u_arr.reshape(n_chains, steps_per_chain, d)
            y_2d = y_arr.reshape(n_chains, steps_per_chain)
            u_a = u_3d[:c_a].reshape(-1, d)
            y_a = y_2d[:c_a].ravel()
            u_b = u_3d[c_a:].reshape(-1, d)
            y_b = y_2d[c_a:].ravel()
            if len(u_a) >= min_fit and len(u_b) >= min_fit:
                return "cross_fit_chains", [
                    (u_a, u_b, y_b, c_b),
                    (u_b, u_a, y_a, c_a),
                ]

    if m >= max(2 * (d + 2), 32):
        if de_active and m >= 80:
            guard = max(2, int(round(0.05 * m)))
            mid = m // 2
            u_a, y_a = u_arr[: mid - guard], y_arr[: mid - guard]
            u_b, y_b = u_arr[mid + guard :], y_arr[mid + guard :]
            if len(u_a) >= min_fit and len(u_b) >= min_fit:
                return "cross_fit_blocks", [
                    (u_a, u_b, y_b, 1),
                    (u_b, u_a, y_a, 1),
                ]
        mid = m // 2
        u_a, y_a = u_arr[:mid], y_arr[:mid]
        u_b, y_b = u_arr[mid:], y_arr[mid:]
        return "cross_fit_split", [
            (u_a, u_b, y_b, 1),
            (u_b, u_a, y_a, 1),
        ]

    if len(getattr(self, "history", ())) > 0:
        last_entry = self.history[-1]
        # Only use history[-1] when it comes from an adapted posterior step
        # (iteration >= 1), never raw uniform initialization (iteration == 0).
        if int(last_entry.get("iteration", 0)) >= 1:
            hist_u = np.asarray(last_entry["samples"], dtype=float)
            if hist_u.ndim == 1:
                hist_u = hist_u[:, np.newaxis]
            if len(hist_u) >= min_fit:
                is_same = hist_u.shape == u_arr.shape and np.array_equal(
                    hist_u, u_arr
                )
                if not is_same:
                    # Guard against unconverged adaptation ensembles (e.g. high-D
                    # hitting max_iters) whose scale mismatch would distort T-RIS/Bridge.
                    std_hist = np.std(hist_u, axis=0)
                    std_arr = np.std(u_arr, axis=0)
                    mean_shift = float(
                        np.max(
                            np.abs(np.mean(hist_u, axis=0) - np.mean(u_arr, axis=0))
                            / (std_arr + 1e-4)
                        )
                    )
                    scale_ratio = float(
                        np.max(
                            np.maximum(
                                (std_hist + 1e-4) / (std_arr + 1e-4),
                                (std_arr + 1e-4) / (std_hist + 1e-4),
                            )
                        )
                    )
                    if mean_shift <= 1.5 and scale_ratio <= 1.5:
                        return "adaptation_pool", [(hist_u, u_arr, y_arr, n_chains)]

    return "in_sample_fallback", [(u_arr, u_arr, y_arr, n_chains)]

def _get_detected_modes(self):
    """Return list of detected mode centers in [0, 1]^N if multimodal (K >= 2)."""
    mm = getattr(self, "last_multimodality_info", None)
    if mm is None and not getattr(self.surrogate, "is_normalized_density", False):
        # Lazily probe the frozen surrogate (zero extra target evaluations) so
        # multimodal envelopes activate regardless of numeric vs "auto" de_jump_prob.
        try:
            mm = self.assess_multimodality()
        except Exception:
            mm = {"is_multimodal": False, "modes": []}
        self.last_multimodality_info = mm
    if not isinstance(mm, dict) or not mm.get("is_multimodal", False):
        return []
    modes = mm.get("modes") or []
    if len(modes) < 2:
        return []
    arr = [np.asarray(m, dtype=float).ravel() for m in modes]
    return [m for m in arr if len(m) == self.dimension and np.all(np.isfinite(m))]

def _fit_logit_gmm(self, u_fit, modes_u, n_em=15, inflate=1.2):
    """
    Lightweight EM Gaussian mixture in logit space initialized at detected
    modes. Falls back to single-component (K=1) if clusters collapse.

    Returns:
        list of (log_pi, mu_z, l_chol, logdet_z) tuples with sum(exp(log_pi)) == 1.
    """
    m_fit, d = u_fit.shape
    u_clip = np.clip(u_fit, 1e-9, 1.0 - 1e-9)
    z = np.log(u_clip) - np.log1p(-u_clip)

    def _single_comp():
        mu_z = np.mean(z, axis=0)
        if m_fit <= d + 1:
            cov_z = np.diag(np.var(z, axis=0) + 0.1)
        elif d == 1:
            cov_z = np.array([[float(np.var(z[:, 0], ddof=1)) + 1e-4]])
        else:
            cov_z = np.cov(z, rowvar=False) + 1e-4 * np.eye(d)
        l_z = self._safe_cholesky_factor(inflate * cov_z, base_jitter=1e-6)
        logdet_z = float(2.0 * np.sum(np.log(np.diag(l_z))))
        return [(0.0, mu_z, l_z, logdet_z)]

    if len(modes_u) < 2 or m_fit < 2 * max(d + 2, 16):
        return _single_comp()

    m_clip = np.clip(np.asarray(modes_u, dtype=float), 1e-6, 1.0 - 1e-6)
    mus = np.log(m_clip) - np.log1p(-m_clip)
    k = len(mus)
    eye_d = np.eye(d, dtype=float)
    base_var = np.maximum(np.var(z, axis=0), 1e-3)
    covs = [np.diag(base_var) for _ in range(k)]
    log_pis = np.full(k, -math.log(k), dtype=float)

    for _ in range(n_em):
        log_resp = np.empty((m_fit, k), dtype=float)
        valid_em = True
        for c in range(k):
            l_c = self._safe_cholesky_factor(covs[c], base_jitter=1e-4)
            logdet_c = float(2.0 * np.sum(np.log(np.diag(l_c))))
            diff_c = z - mus[c]
            w_c = cho_solve((l_c, True), diff_c.T, check_finite=False).T
            quad_c = np.sum(diff_c * w_c, axis=1)
            log_resp[:, c] = log_pis[c] - 0.5 * (
                d * math.log(2.0 * math.pi) + logdet_c + quad_c
            )
        log_norm = logsumexp(log_resp, axis=1, keepdims=True)
        resp = np.exp(log_resp - log_norm)
        nk = np.sum(resp, axis=0)

        keep = nk >= max(float(d + 2), 8.0)
        if int(np.sum(keep)) < 2:
            return _single_comp()
        if not np.all(keep):
            resp = resp[:, keep]
            resp /= np.maximum(np.sum(resp, axis=1, keepdims=True), 1e-300)
            nk = np.sum(resp, axis=0)
            k = resp.shape[1]
            mus = mus[keep]
            covs = [covs[i] for i, flag in enumerate(keep) if flag]

        log_pis = np.log(nk / float(m_fit))
        for c in range(k):
            w = resp[:, c]
            mu_c = (w @ z) / nk[c]
            diff_c = z - mu_c
            cov_c = ((diff_c * w[:, None]).T @ diff_c) / nk[c] + 1e-3 * eye_d
            if not (np.all(np.isfinite(mu_c)) and np.all(np.isfinite(cov_c))):
                valid_em = False
                break
            mus[c] = mu_c
            covs[c] = cov_c
        if not valid_em:
            return _single_comp()

    comps = []
    for c in range(k):
        l_c = self._safe_cholesky_factor(inflate * covs[c], base_jitter=1e-5)
        logdet_c = float(2.0 * np.sum(np.log(np.diag(l_c))))
        comps.append((float(log_pis[c]), mus[c], l_c, logdet_c))
    # Ensure exact normalization of mixture weights
    lse_pi = float(logsumexp([c[0] for c in comps]))
    return [(c[0] - lse_pi, c[1], c[2], c[3]) for c in comps]

def _estimate_evidence_truncated_ris(
    self,
    u_arr,
    y_arr,
    n_chains,
    hpd_fraction=0.80,
    n_mc=8192,
    seed=None,
    fit_samples=None,
    cross_fit=True,
):
    """
    Bounded Truncated Reverse Importance Sampling (Robert & Wraith, 2009)
    on an empirical posterior HPD Mahalanobis ellipsoid A_alpha intersect [0, 1]^N.

    Fits the ellipsoid strictly out-of-sample (via explicit `fit_samples`,
    converged adaptation pool, or 2-fold chain-level cross-fitting) to avoid
    O(N / M_eff) in-sample overfitting bias.
    """
    from .utils import chain_aware_iact, psis_smooth_log_weights, weight_ess

    m_total, d = u_arr.shape
    alpha_cov = float(np.clip(hpd_fraction, 0.2, 0.98))
    is_flow = bool(getattr(self.surrogate, "is_normalized_density", False))
    has_res_basis = getattr(self.surrogate, "residual_surrogate", None) is not None

    if cross_fit or fit_samples is not None:
        fit_mode, folds = self._split_evidence_folds(
            u_arr, y_arr, n_chains, fit_samples=fit_samples
        )
    else:
        fit_mode, folds = "in_sample", [(u_arr, u_arr, y_arr, n_chains)]

    def _eval_single_fold(u_fit, u_eval, y_eval, nc_eval, fold_seed):
        m_fit = len(u_fit)
        m_eval = len(u_eval)
        modes_u = self._get_detected_modes()

        # Build 1 unimodal ellipsoid or K Voronoi-disjoint ellipsoids (if multimodal)
        ellipsoids = []
        if len(modes_u) >= 2 and not is_flow and m_fit >= 2 * max(d + 2, 16):
            mode_mat = np.asarray(modes_u, dtype=float)
            dists = np.linalg.norm(
                u_fit[:, None, :] - mode_mat[None, :, :], axis=-1
            )
            assign = np.argmin(dists, axis=1)
            for c in range(len(modes_u)):
                u_c = u_fit[assign == c]
                if len(u_c) < max(d + 2, 16):
                    continue
                mu_c = np.mean(u_c, axis=0)
                cov_c = (
                    np.array([[float(np.var(u_c[:, 0], ddof=1)) + 1e-10]])
                    if d == 1
                    else np.cov(u_c, rowvar=False) + 1e-6 * np.eye(d)
                )
                l_c = self._safe_cholesky_factor(cov_c, base_jitter=1e-6)
                ld_c = float(2.0 * np.sum(np.log(np.diag(l_c))))
                diff_c = u_c - mu_c
                w_c = cho_solve((l_c, True), diff_c.T, check_finite=False).T
                d2_c = np.sum(diff_c * w_c, axis=1)
                r2_c = float(np.quantile(d2_c, alpha_cov))
                ellipsoids.append(
                    (mu_c, l_c, ld_c, r2_c, math.sqrt(max(r2_c, 1e-12)))
                )

        def _integrate_ellipsoid_trunc_gauss(
            mu_c,
            l_c,
            ld_c,
            r2_c,
            total_n,
            seed_base,
            all_ellipsoids=None,
            cell_idx=None,
            use_flow_logp=False,
        ):
            """
            Integrate exp(L_tilde(u)) over E_c cap [0, 1]^d (optionally restricted
            to Voronoi cell `cell_idx`) via R=8 Owen-scrambled Sobol replicates of
            Truncated-Gaussian Radial Importance Sampling.
            Returns (log_z_c, qmc_se_c) or (None, 0.0) if zero valid draws.
            """
            from scipy.stats import chi2, norm, qmc

            n_rep = 8
            m_rep = max(6, int(np.ceil(np.log2(max(64, total_n // n_rep)))))
            n_per = 1 << m_rep
            p_c = max(float(chi2.cdf(r2_c, df=d)), 1e-12)
            log_p_c = math.log(p_c)
            lo_p = min(1e-12, 0.25 * p_c)
            hi_p = max(lo_p, p_c - 1e-12)
            log_norm_c = -0.5 * (d * math.log(2.0 * math.pi) + ld_c) - log_p_c
            b_seed = 42 if seed_base is None else int(seed_base)

            rep_logz = []
            for r in range(n_rep):
                rep_seed = (b_seed + r) % (2**31 - 1)
                if d == 1:
                    u_sob = qmc.Sobol(
                        d=2, scramble=True, seed=rep_seed
                    ).random_base2(m=m_rep)
                    signs = np.where(u_sob[:, 0] < 0.5, -1.0, 1.0)
                    u_r = np.clip(u_sob[:, 1] * p_c, lo_p, hi_p)
                    r2_draws = chi2.ppf(u_r, df=1)
                    ell_pts = mu_c + (signs * np.sqrt(r2_draws))[:, None] * l_c[0, 0]
                else:
                    u_sob = qmc.Sobol(
                        d=d + 1, scramble=True, seed=rep_seed
                    ).random_base2(m=m_rep)
                    z_dir = norm.ppf(np.clip(u_sob[:, :d], 1e-7, 1.0 - 1e-7))
                    norms = np.maximum(
                        np.linalg.norm(z_dir, axis=1, keepdims=True), 1e-12
                    )
                    u_r = np.clip(u_sob[:, d] * p_c, lo_p, hi_p)
                    r2_draws = chi2.ppf(u_r, df=d)
                    ell_pts = (
                        mu_c
                        + ((z_dir / norms) * np.sqrt(r2_draws)[:, None]) @ l_c.T
                    )

                in_box = np.all((ell_pts >= 0.0) & (ell_pts <= 1.0), axis=1)
                if not np.any(in_box):
                    continue
                pts_kept = ell_pts[in_box]
                r2_kept = r2_draws[in_box]

                if all_ellipsoids is not None and cell_idx is not None:
                    k_all = len(all_ellipsoids)
                    d2_b = np.empty((len(pts_kept), k_all), dtype=float)
                    for c2, (mu_2, l_2, _, _, _) in enumerate(all_ellipsoids):
                        d2_v = pts_kept - mu_2
                        w_v = cho_solve((l_2, True), d2_v.T, check_finite=False).T
                        d2_b[:, c2] = np.sum(d2_v * w_v, axis=1)
                    own_mask = np.argmin(d2_b, axis=1) == cell_idx
                    if not np.any(own_mask):
                        continue
                    pts_kept = pts_kept[own_mask]
                    r2_kept = r2_kept[own_mask]

                log_q = log_norm_c - 0.5 * r2_kept
                if use_flow_logp:
                    y_ell = self.surrogate.log_prob(pts_kept)
                else:
                    y_ell = self.surrogate.evaluate(pts_kept)
                rep_logz.append(float(logsumexp(y_ell - log_q) - math.log(n_per)))

            if not rep_logz:
                return None, 0.0
            rep_arr = np.asarray(rep_logz, dtype=float)
            log_z_c = float(logsumexp(rep_arr) - math.log(n_rep))
            se_c = (
                float(np.std(rep_arr, ddof=1) / math.sqrt(len(rep_arr)))
                if len(rep_arr) > 1
                else 0.0
            )
            return log_z_c, se_c

        qmc_se = 0.0
        if len(ellipsoids) >= 2:
            # Strict Voronoi-disjoint multi-ellipsoid membership (zero double-counting)
            k_ell = len(ellipsoids)
            d2_eval_mat = np.empty((m_eval, k_ell), dtype=float)
            r2_vec = np.empty(k_ell, dtype=float)
            for c, (mu_c, l_c, _, r2_c, _) in enumerate(ellipsoids):
                de = u_eval - mu_c
                we = cho_solve((l_c, True), de.T, check_finite=False).T
                d2_eval_mat[:, c] = np.sum(de * we, axis=1)
                r2_vec[c] = r2_c
            best_eval = np.argmin(d2_eval_mat, axis=1)
            in_ell = d2_eval_mat[np.arange(m_eval), best_eval] <= r2_vec[best_eval]
            if not np.any(in_ell):
                flat_min = np.argmin(np.min(d2_eval_mat, axis=1))
                in_ell[flat_min] = True

            log_z_parts = []
            se_parts = []
            per_cell_n = max(512, int(n_mc) // k_ell)
            for c, (mu_c, l_c, ld_c, r2_c, _) in enumerate(ellipsoids):
                cell_seed = (
                    None if fold_seed is None else int(fold_seed) + 1009 * c
                )
                lz_c, se_c = _integrate_ellipsoid_trunc_gauss(
                    mu_c,
                    l_c,
                    ld_c,
                    r2_c,
                    per_cell_n,
                    cell_seed,
                    all_ellipsoids=ellipsoids,
                    cell_idx=c,
                    use_flow_logp=False,
                )
                if lz_c is not None:
                    log_z_parts.append(lz_c)
                    se_parts.append(se_c)

            if not log_z_parts:
                raise RuntimeError(
                    "Voronoi multi-ellipsoid T-RIS had zero valid volume."
                )
            log_z_surr_trunc = float(logsumexp(log_z_parts))
            qmc_se = float(
                math.sqrt(
                    sum(
                        (math.exp(lz_c - log_z_surr_trunc) * se_c) ** 2
                        for lz_c, se_c in zip(log_z_parts, se_parts)
                    )
                )
            )
            y_surr_in = self.surrogate.evaluate(u_eval[in_ell])
        else:
            mu_hat = np.mean(u_fit, axis=0)
            if m_fit <= d + 1:
                var_diag = np.var(u_fit, axis=0) + 1e-4
                cov_hat = np.diag(var_diag)
            elif d == 1:
                cov_hat = np.array([[float(np.var(u_fit[:, 0], ddof=1)) + 1e-10]])
            else:
                cov_emp = np.cov(u_fit, rowvar=False)
                if d >= 16:
                    var_diag = np.var(u_fit, axis=0, ddof=1) + 1e-8
                    shrink = min(0.85, float(d) / max(0.10 * float(m_fit), 1.0))
                    cov_hat = (
                        (1.0 - shrink) * cov_emp
                        + shrink * np.diag(var_diag)
                        + 1e-8 * np.eye(d)
                    )
                else:
                    cov_hat = cov_emp + 1e-8 * np.eye(d)

            l_chol = self._safe_cholesky_factor(cov_hat, base_jitter=1e-8)
            logdet_cov = float(2.0 * np.sum(np.log(np.diag(l_chol))))

            diff_fit = u_fit - mu_hat
            w_fit = cho_solve((l_chol, True), diff_fit.T, check_finite=False).T
            d2_fit = np.sum(diff_fit * w_fit, axis=1)
            r2_thr = float(np.quantile(d2_fit, alpha_cov))
            if d >= 16:
                from scipy.stats import chi2

                r2_thr = max(r2_thr, float(chi2.ppf(alpha_cov, df=d)))

            diff_eval = u_eval - mu_hat
            w_eval = cho_solve((l_chol, True), diff_eval.T, check_finite=False).T
            d2_eval = np.sum(diff_eval * w_eval, axis=1)
            in_ell = d2_eval <= r2_thr
            if not np.any(in_ell):
                in_ell[np.argmin(d2_eval)] = True

            used_flow_mc = False
            if is_flow:
                u_mc = self.surrogate.sample(n_mc, seed=fold_seed)
                diff_mc = u_mc - mu_hat
                w_mc = cho_solve((l_chol, True), diff_mc.T, check_finite=False).T
                d2_mc = np.sum(diff_mc * w_mc, axis=1)
                in_ell_mc = d2_mc <= r2_thr
                if np.any(in_ell_mc):
                    used_flow_mc = True
                    if has_res_basis:
                        res_mc = self.surrogate.evaluate_residual(u_mc[in_ell_mc])
                        log_z_surr_trunc = float(
                            logsumexp(res_mc) - math.log(len(u_mc))
                        )
                        y_surr_in = self.surrogate.evaluate(u_eval[in_ell])
                    else:
                        log_z_surr_trunc = float(
                            math.log(float(np.sum(in_ell_mc)) / float(len(u_mc)))
                        )
                        y_surr_in = self.surrogate.log_prob(u_eval[in_ell])

            if not used_flow_mc:
                use_flp = bool(is_flow and not has_res_basis)
                lz_trunc, qmc_se = _integrate_ellipsoid_trunc_gauss(
                    mu_hat,
                    l_chol,
                    logdet_cov,
                    r2_thr,
                    max(4096, int(n_mc)),
                    fold_seed,
                    all_ellipsoids=None,
                    cell_idx=None,
                    use_flow_logp=use_flp,
                )
                if lz_trunc is None:
                    raise RuntimeError(
                        "Truncated RIS ellipsoid has zero intersection with [0, 1]^N."
                    )
                log_z_surr_trunc = lz_trunc
                if use_flp:
                    y_surr_in = self.surrogate.log_prob(u_eval[in_ell])
                else:
                    y_surr_in = self.surrogate.evaluate(u_eval[in_ell])

        lw_in = y_surr_in - y_eval[in_ell]
        log_mean_w = float(logsumexp(lw_in) - math.log(m_eval))
        log_z_f = float(log_z_surr_trunc - log_mean_w)

        norm_w_full = np.zeros(m_eval, dtype=float)
        norm_w_full[in_ell] = np.exp(lw_in - log_mean_w)

        iact_w = chain_aware_iact(norm_w_full, n_chains=nc_eval)
        if m_eval > 1:
            rel_std = float(np.std(norm_w_full, ddof=1))
            err_f = float(rel_std * math.sqrt(iact_w / m_eval))
        else:
            err_f = 0.0
        err_f = float(math.sqrt(err_f**2 + qmc_se**2))

        _, pareto_k = psis_smooth_log_weights(lw_in)
        ess_w = weight_ess(lw_in)
        return log_z_f, err_f, log_z_surr_trunc, pareto_k, ess_w, iact_w

    if len(folds) == 1:
        u_fit, u_eval, y_eval, nc_eval = folds[0]
        log_z, log_z_err, log_z_surr_trunc, pareto_k, ess_w, iact_w = (
            _eval_single_fold(u_fit, u_eval, y_eval, nc_eval, seed)
        )
        diags = {
            "method": "truncated_ris",
            "log_z_surrogate": log_z_surr_trunc,
            "pareto_k": float(pareto_k) if np.isfinite(pareto_k) else 0.0,
            "ess_weights": float(ess_w),
            "iact_weights": float(iact_w),
            "hpd_fraction": alpha_cov,
            "fit_mode": fit_mode,
            "n_extra_evals": 0,
        }
        return log_z, log_z_err, diags

    fold_rng = np.random.default_rng(seed)
    f_results = []
    for u_fit, u_eval, y_eval, nc_eval in folds:
        f_seed = int(fold_rng.integers(0, 2**31 - 1)) if seed is not None else None
        f_results.append(_eval_single_fold(u_fit, u_eval, y_eval, nc_eval, f_seed))

    log_z = float(0.5 * (f_results[0][0] + f_results[1][0]))
    log_z_err = float(0.5 * math.sqrt(f_results[0][1] ** 2 + f_results[1][1] ** 2))
    log_z_surr_trunc = float(0.5 * (f_results[0][2] + f_results[1][2]))
    pk_vals = [float(r[3]) for r in f_results if np.isfinite(r[3])]
    diags = {
        "method": "truncated_ris",
        "log_z_surrogate": log_z_surr_trunc,
        "pareto_k": float(max(pk_vals)) if pk_vals else 0.0,
        "ess_weights": float(f_results[0][4] + f_results[1][4]),
        "iact_weights": float(0.5 * (f_results[0][5] + f_results[1][5])),
        "hpd_fraction": alpha_cov,
        "fit_mode": fit_mode,
        "n_extra_evals": 0,
    }
    return log_z, log_z_err, diags

def _estimate_evidence_bridge(
    self,
    u_arr,
    y_arr,
    n_chains,
    log_z_surr,
    n_bridge_samples=None,
    proposal_samples=None,
    proposal_target_values=None,
    proposal_log_prob=None,
    n_jobs=1,
    seed=None,
    pool=None,
    fit_samples=None,
    cross_fit=True,
):
    """
    Optimal Meng & Wong (1996) Bridge Sampling estimator on [0, 1]^N with
    Frühwirth-Schnatter (2004) autocorrelation-adjusted standard error.

    Supports two modes:
      1. Custom / zero-extra-eval proposal (`proposal_samples` + `proposal_target_values`,
         or `n_bridge_samples == 0` reusing `history[0]` i.i.d. uniform draws).
      2. Calibrated logit-normal + defensive Uniform([0,1]^N) mixture proposal
         (`n_bridge_samples > 0`), fitted out-of-sample (external `fit_samples`,
         adaptation pool, or 2-fold chain-level cross-fitting) to avoid
         O(N / M_eff) overfitting bias.
    """
    from .utils import chain_aware_iact, weight_ess

    def _solve_meng_wong(y1, lq1, y2, lq2, nc_eval):
        m1_len = len(y1)
        m2_len = len(y2)
        l1 = y1 - lq1
        l2 = y2 - lq2
        log_s1 = math.log(m1_len / float(m1_len + m2_len))
        log_s2 = math.log(m2_len / float(m1_len + m2_len))

        r = float(log_z_surr) if np.isfinite(log_z_surr) else float(np.median(l1))
        for _ in range(300):
            log_num_terms = l2 - np.logaddexp(log_s1 + l2, log_s2 + r)
            log_den_terms = -np.logaddexp(log_s1 + l1, log_s2 + r)
            r_next = float(
                (logsumexp(log_num_terms) - math.log(m2_len))
                - (logsumexp(log_den_terms) - math.log(m1_len))
            )
            if abs(r_next - r) < 1e-12:
                r = r_next
                break
            r = r_next

        f1 = np.exp(-np.logaddexp(log_s1 + (l1 - r), log_s2))
        f2 = np.exp((l2 - r) - np.logaddexp(log_s1 + (l2 - r), log_s2))

        iact_f1 = chain_aware_iact(f1, n_chains=nc_eval)
        mean_f1 = max(float(np.mean(f1)), 1e-300)
        mean_f2 = max(float(np.mean(f2)), 1e-300)
        var_term_1 = (
            (iact_f1 / m1_len) * (float(np.var(f1, ddof=1)) / (mean_f1 * mean_f1))
            if m1_len > 1
            else 0.0
        )
        var_term_2 = (
            (1.0 / m2_len) * (float(np.var(f2, ddof=1)) / (mean_f2 * mean_f2))
            if m2_len > 1
            else 0.0
        )
        err = float(math.sqrt(max(0.0, var_term_1 + var_term_2)))
        ess_w = float(weight_ess(np.log(np.maximum(f2, 1e-300))))
        return float(r), err, ess_w, float(iact_f1)

    m1, d = u_arr.shape
    n_extra_evals = 0
    fit_mode = "custom"

    if proposal_samples is not None and proposal_target_values is not None:
        u2 = np.asarray(proposal_samples, dtype=float)
        if u2.ndim == 1:
            u2 = u2[:, np.newaxis]
        elif u2.ndim == 3:
            u2 = u2.reshape(-1, d)
        y2 = np.asarray(proposal_target_values, dtype=float).ravel()
        if len(u2) != len(y2) or len(y2) == 0:
            raise ValueError(
                "proposal_samples and proposal_target_values must be non-empty and match in length."
            )
        if proposal_log_prob is None:
            lq1 = np.zeros(m1, dtype=float)
            lq2 = np.zeros(len(u2), dtype=float)
        elif callable(proposal_log_prob):
            lq1 = np.asarray(proposal_log_prob(u_arr), dtype=float).ravel()
            lq2 = np.asarray(proposal_log_prob(u2), dtype=float).ravel()
        else:
            raise TypeError(
                "proposal_log_prob must be None (Uniform) or a callable log_q(u)."
            )
        r, log_z_err, ess_w, iact_f1 = _solve_meng_wong(
            y_arr, lq1, y2, lq2, n_chains
        )
    elif n_bridge_samples is not None and int(n_bridge_samples) == 0:
        fit_mode = "uniform_history"
        if len(self.history) == 0:
            raise ValueError(
                "n_bridge_samples=0 requires non-empty sampler.history (i.i.d. uniform draws) "
                "or explicit (proposal_samples, proposal_target_values)."
            )
        u2 = np.asarray(self.history[0]["samples"], dtype=float)
        if u2.ndim == 1:
            u2 = u2[:, np.newaxis]
        y2 = np.asarray(self.history[0]["target_values"], dtype=float).ravel()
        lq1 = np.zeros(m1, dtype=float)
        lq2 = np.zeros(len(u2), dtype=float)
        r, log_z_err, ess_w, iact_f1 = _solve_meng_wong(
            y_arr, lq1, y2, lq2, n_chains
        )
    else:
        m2 = (
            min(max(256, m1 // 2), 1024)
            if n_bridge_samples is None
            else max(16, int(n_bridge_samples))
        )
        beta_unif = 0.10
        rng = np.random.default_rng(seed)

        def _eval_batch(u_pts, active_pool):
            if active_pool is not None:
                return self._evaluate_target_batch(
                    u_pts, n_jobs=n_jobs, pool=active_pool
                )
            return self._evaluate_target_batch(u_pts, n_jobs=1, pool=None)

        pool_ctx = (
            nullcontext(pool)
            if pool is not None
            else (self.parallel_pool(n_jobs) if n_jobs > 1 else nullcontext(None))
        )

        with pool_ctx as active_pool:
            if getattr(self.surrogate, "is_normalized_density", False):
                fit_mode = "flow"
                n_unif = max(2, int(round(beta_unif * m2)))
                n_flow = m2 - n_unif
                flow_seed = int(rng.integers(0, 2**31 - 1))
                u2_flow = self.surrogate.sample(n_flow, seed=flow_seed)
                u2_unif = rng.uniform(1e-8, 1.0 - 1e-8, size=(n_unif, d))
                u2 = np.vstack([u2_flow, u2_unif])

                def _eval_log_q_flow(u_pts):
                    return np.logaddexp(
                        math.log(1.0 - beta_unif) + self.surrogate.log_prob(u_pts),
                        math.log(beta_unif),
                    )

                y2 = _eval_batch(u2, active_pool)
                n_extra_evals = int(len(u2))
                lq1 = _eval_log_q_flow(u_arr)
                lq2 = _eval_log_q_flow(u2)
                r, log_z_err, ess_w, iact_f1 = _solve_meng_wong(
                    y_arr, lq1, y2, lq2, n_chains
                )
            else:
                if cross_fit or fit_samples is not None:
                    fit_mode, folds = self._split_evidence_folds(
                        u_arr, y_arr, n_chains, fit_samples=fit_samples
                    )
                else:
                    fit_mode, folds = "in_sample", [(u_arr, u_arr, y_arr, n_chains)]

                def _run_logit_normal_fold(u_fit, u_eval, y_eval, nc_eval, m2_fold):
                    modes_u = self._get_detected_modes()
                    gmm_comps = self._fit_logit_gmm(u_fit, modes_u, inflate=1.2)
                    k_gmm = len(gmm_comps)

                    def _eval_log_q(u_pts):
                        uc = np.clip(u_pts, 1e-12, 1.0 - 1e-12)
                        z = np.log(uc) - np.log1p(-uc)
                        log_terms = np.empty((len(uc), k_gmm), dtype=float)
                        for c, (lpi_c, mu_c, l_c, ld_c) in enumerate(gmm_comps):
                            diff_c = z - mu_c
                            w_c = cho_solve(
                                (l_c, True), diff_c.T, check_finite=False
                            ).T
                            quad_c = np.sum(diff_c * w_c, axis=1)
                            log_terms[:, c] = lpi_c - 0.5 * (
                                d * math.log(2.0 * math.pi) + ld_c + quad_c
                            )
                        lp_z = logsumexp(log_terms, axis=1)
                        ljac = -np.sum(np.log(uc) + np.log1p(-uc), axis=-1)
                        return np.logaddexp(
                            math.log(1.0 - beta_unif) + lp_z + ljac,
                            math.log(beta_unif),
                        )

                    n_unif = max(2, int(round(beta_unif * m2_fold)))
                    n_logit = max(1, m2_fold - n_unif)
                    pis = np.array([math.exp(c[0]) for c in gmm_comps], dtype=float)
                    pis /= np.sum(pis)
                    comp_ids = rng.choice(k_gmm, size=n_logit, p=pis)
                    z_draws = np.empty((n_logit, d), dtype=float)
                    for c, (_, mu_c, l_c, _) in enumerate(gmm_comps):
                        mask_c = comp_ids == c
                        n_c = int(np.sum(mask_c))
                        if n_c > 0:
                            z_draws[mask_c] = (
                                mu_c + rng.normal(size=(n_c, d)) @ l_c.T
                            )
                    u2_logit = 1.0 / (1.0 + np.exp(-np.clip(z_draws, -30.0, 30.0)))
                    u2_unif = rng.uniform(1e-9, 1.0 - 1e-9, size=(n_unif, d))
                    u2_f = np.vstack([u2_logit, u2_unif])

                    y2_f = _eval_batch(u2_f, active_pool)
                    lq1_f = _eval_log_q(u_eval)
                    lq2_f = _eval_log_q(u2_f)
                    r_f, err_f, ess_f, iact_f = _solve_meng_wong(
                        y_eval, lq1_f, y2_f, lq2_f, nc_eval
                    )
                    return r_f, err_f, ess_f, iact_f, int(len(u2_f))

                if len(folds) == 1:
                    u_fit, u_eval, y_eval, nc_eval = folds[0]
                    r, log_z_err, ess_w, iact_f1, n_extra_evals = (
                        _run_logit_normal_fold(u_fit, u_eval, y_eval, nc_eval, m2)
                    )
                else:
                    m2_a = max(8, m2 // 2)
                    m2_b = max(8, m2 - m2_a)
                    res_a = _run_logit_normal_fold(*folds[0], m2_a)
                    res_b = _run_logit_normal_fold(*folds[1], m2_b)
                    r = float(0.5 * (res_a[0] + res_b[0]))
                    log_z_err = float(
                        0.5 * math.sqrt(res_a[1] ** 2 + res_b[1] ** 2)
                    )
                    ess_w = float(res_a[2] + res_b[2])
                    iact_f1 = float(0.5 * (res_a[3] + res_b[3]))
                    n_extra_evals = int(res_a[4] + res_b[4])

    diags = {
        "method": "bridge",
        "log_z_surrogate": log_z_surr,
        "pareto_k": 0.0,  # Bridge scores f1, f2 are deterministically bounded in [0, 1/s_k]
        "ess_weights": float(ess_w),
        "iact_weights": float(iact_f1),
        "fit_mode": fit_mode,
        "n_extra_evals": n_extra_evals,
    }
    return float(r), log_z_err, diags

def _estimate_evidence_forward_is(
    self,
    log_z_surr,
    n_is_samples=None,
    proposal_samples=None,
    proposal_target_values=None,
    proposal_log_prob=None,
    n_jobs=1,
    seed=None,
    pool=None,
):
    """
    Forward Importance Sampling estimator Z = E_{u ~ q}[exp(L(u) - log q(u))]
    using either a normalized FlowSurrogate defensive mixture or custom
    proposal evaluations.
    """
    from .utils import psis_smooth_log_weights, weight_ess

    d = self.dimension
    n_extra_evals = 0

    if proposal_samples is not None and proposal_target_values is not None:
        u2 = np.asarray(proposal_samples, dtype=float)
        if u2.ndim == 1:
            u2 = u2[:, np.newaxis]
        elif u2.ndim == 3:
            u2 = u2.reshape(-1, d)
        y2 = np.asarray(proposal_target_values, dtype=float).ravel()
        if len(u2) != len(y2) or len(y2) == 0:
            raise ValueError(
                "proposal_samples and proposal_target_values must be non-empty and match in length."
            )
        if proposal_log_prob is None:
            lq2 = np.zeros(len(u2), dtype=float)
        elif callable(proposal_log_prob):
            lq2 = np.asarray(proposal_log_prob(u2), dtype=float).ravel()
        else:
            raise TypeError(
                "proposal_log_prob must be None (Uniform) or a callable log_q(u)."
            )
    else:
        if not getattr(self.surrogate, "is_normalized_density", False):
            raise ValueError(
                "method='forward_is' without custom proposal arrays requires a normalized "
                "density surrogate (FlowSurrogate)."
            )
        m2 = 512 if n_is_samples is None else max(16, int(n_is_samples))
        beta_unif = 0.10
        rng = np.random.default_rng(seed)
        n_unif = max(2, int(round(beta_unif * m2)))
        n_flow = m2 - n_unif
        flow_seed = int(rng.integers(0, 2**31 - 1))
        u2_flow = self.surrogate.sample(n_flow, seed=flow_seed)
        u2_unif = rng.uniform(1e-8, 1.0 - 1e-8, size=(n_unif, d))
        u2 = np.vstack([u2_flow, u2_unif])

        if pool is not None:
            y2 = self._evaluate_target_batch(u2, n_jobs=n_jobs, pool=pool)
        elif n_jobs > 1:
            with self.parallel_pool(n_jobs) as is_pool:
                y2 = self._evaluate_target_batch(u2, n_jobs=n_jobs, pool=is_pool)
        else:
            y2 = self._evaluate_target_batch(u2, n_jobs=1, pool=None)
        n_extra_evals = int(len(u2))
        lq2 = np.logaddexp(
            math.log(1.0 - beta_unif) + self.surrogate.log_prob(u2),
            math.log(beta_unif),
        )

    raw_log_w = y2 - lq2
    m2_len = len(raw_log_w)
    log_z = float(logsumexp(raw_log_w) - math.log(m2_len))

    _, pareto_k = psis_smooth_log_weights(raw_log_w)
    pareto_k_val = float(pareto_k) if np.isfinite(pareto_k) else 0.0
    if np.isfinite(pareto_k) and pareto_k >= 0.7:
        msg = (
            f"Forward IS weights exhibit heavy upper tail (Pareto k = {pareto_k:.2f} >= 0.7). "
            "Consider method='bridge' for bounded variance."
        )
        self._logger.warning(msg)
        warnings.warn(msg, UserWarning, stacklevel=2)

    norm_w = np.exp(raw_log_w - log_z)
    if m2_len > 1:
        log_z_err = float(np.std(norm_w, ddof=1) / math.sqrt(m2_len))
    else:
        log_z_err = 0.0

    diags = {
        "method": "forward_is",
        "log_z_surrogate": log_z_surr,
        "pareto_k": pareto_k_val,
        "ess_weights": float(weight_ess(raw_log_w)),
        "iact_weights": 1.0,
        "n_extra_evals": n_extra_evals,
    }
    return log_z, log_z_err, diags

def estimate_evidence(
    self,
    samples=None,
    target_values=None,
    method="ris",
    surrogate_method="auto",
    return_diagnostics=False,
    hpd_fraction=0.80,
    n_bridge_samples=None,
    n_is_samples=None,
    proposal_samples=None,
    proposal_target_values=None,
    proposal_log_prob=None,
    n_jobs=1,
    seed=None,
    pool=None,
    n_qmc_replicates=8,
    qmc_seed=42,
):
    """
    Estimate the exact target log-evidence log(Z) on the unit hypercube [0, 1]^N
    with autocorrelation-aware uncertainty quantification and tail diagnostics.

    Because all parameter spaces are mapped onto [0, 1]^N via the implicit prior
    transform (du = pi(theta) dtheta), the evidence is simply:
        Z = int_{[0, 1]^N} exp(L(theta(u))) du

    Parameters:
        samples (array-like, optional): Posterior samples u in [0, 1]^N of shape (M, N)
            or (n_chains, M, N). Defaults to the final adaptation pool if omitted.
        target_values (array-like, optional): Exact target log-likelihood values L(theta(u))
            corresponding to `samples`. Defaults to the final adaptation pool if omitted.
        method (str):
            - 'ris' (default): Gelfand-Dey Reverse Importance Sampling using the
              surrogate density (0 extra target evaluations).
            - 'psis_ris': Pareto Smoothed Importance Sampling applied to RIS weights
              (Vehtari et al., 2024; 0 extra target evaluations, stabilizes heavy tails).
            - 'truncated_ris' (alias 'thm'): Bounded Truncated RIS on an empirical HPD
              Mahalanobis ellipsoid (Robert & Wraith, 2009; 0 extra target evaluations,
              guaranteed finite variance).
            - 'bridge': Optimal Meng & Wong (1996) self-consistent Bridge Sampling
              (0 extra evaluations when `n_bridge_samples=0` or custom proposal arrays
              are supplied; otherwise draws `n_bridge_samples` from a Flow defensive
              mixture for `FlowSurrogate`, or a calibrated logit-normal + uniform mixture).
            - 'forward_is': Unbiased Forward Importance Sampling using `FlowSurrogate`
              defensive mixture (or custom proposal arrays), drawing `n_is_samples`
              target evaluations.
            - 'surrogate': Pure surrogate log-evidence (error reported as 0.0).
        surrogate_method (str): Method passed to `surrogate.compute_log_evidence(...)`.
        return_diagnostics (bool): If True, return `(log_z, log_z_err, diagnostics_dict)`
            with `pareto_k`, `ess_weights`, `iact_weights`, `log_z_surrogate`, and
            `n_extra_evals`. Defaults to False for backward compatibility.
        hpd_fraction (float): Posterior coverage fraction in (0.2, 0.98) for 'truncated_ris'.
        n_bridge_samples (int, optional): Number of proposal draws for `method='bridge'`.
            Set `0` to reuse initial uniform pool with zero new likelihood calls.
        n_is_samples (int, optional): Number of proposal draws for `method='forward_is'`
            (defaults to `n_bridge_samples` if given, else 512).
        proposal_samples (array-like, optional): Custom proposal samples for 'bridge'/'forward_is'.
        proposal_target_values (array-like, optional): Exact target values at `proposal_samples`.
        proposal_log_prob (callable, optional): Normalized log-density `log_q(u)` on [0, 1]^N
            for custom proposals (defaults to Uniform `log_q = 0` when omitted).
        n_jobs (int): Parallel workers if `method='bridge'`/`'forward_is'` evaluates new samples.
        seed (int, optional): RNG seed for proposal draws.

    Returns:
        tuple: `(log_evidence, log_evidence_err)` when `return_diagnostics=False`,
               or `(log_evidence, log_evidence_err, diagnostics)` when True.
    """
    from .utils import chain_aware_iact, psis_smooth_log_weights, weight_ess

    method_lower = method.lower()
    valid_methods = {
        "ris",
        "psis_ris",
        "truncated_ris",
        "thm",
        "bridge",
        "forward_is",
        "surrogate",
        "auto",
    }
    if method_lower not in valid_methods:
        raise ValueError(
            f"Unknown evidence estimation method '{method}'. Choose from "
            "'ris', 'psis_ris', 'truncated_ris', 'bridge', 'forward_is', 'surrogate', or 'auto'."
        )

    try:
        surr_res = self.surrogate.compute_log_evidence(
            method=surrogate_method,
            return_err=True,
            n_qmc_replicates=n_qmc_replicates,
            qmc_seed=qmc_seed,
        )
        if isinstance(surr_res, tuple) and len(surr_res) == 2:
            log_z_surr, log_z_surr_err = float(surr_res[0]), float(surr_res[1])
        else:
            log_z_surr, log_z_surr_err = float(surr_res), 0.0
    except TypeError:
        log_z_surr = float(
            self.surrogate.compute_log_evidence(method=surrogate_method)
        )
        log_z_surr_err = 0.0

    if method_lower == "surrogate":
        diags = {
            "method": "surrogate",
            "surrogate_method": surrogate_method,
            "log_z_surrogate": log_z_surr,
            "log_z_surrogate_err": log_z_surr_err,
            "pareto_k": 0.0,
            "ess_weights": np.nan,
            "iact_weights": 1.0,
            "n_extra_evals": 0,
        }
        return (
            (log_z_surr, log_z_surr_err, diags)
            if return_diagnostics
            else (log_z_surr, log_z_surr_err)
        )

    if method_lower == "forward_is":
        is_seed = self._resolve_seed(seed)
        n_is = n_is_samples if n_is_samples is not None else n_bridge_samples
        if n_is is None and samples is not None:
            n_is = min(
                max(256, len(np.asarray(samples).reshape(-1, self.dimension)) // 2),
                1024,
            )
        log_z, log_z_err, diags = self._estimate_evidence_forward_is(
            log_z_surr=log_z_surr,
            n_is_samples=n_is,
            proposal_samples=proposal_samples,
            proposal_target_values=proposal_target_values,
            proposal_log_prob=proposal_log_prob,
            n_jobs=n_jobs,
            seed=is_seed,
            pool=pool,
        )
        diags["surrogate_method"] = surrogate_method
        diags["log_z_surrogate_err"] = log_z_surr_err
        return (
            (log_z, log_z_err, diags) if return_diagnostics else (log_z, log_z_err)
        )

    used_default_pool = False
    if samples is None or target_values is None:
        if len(self.history) == 0:
            raise ValueError(
                "No samples provided and sampler history is empty. "
                "Pass (samples, target_values) or run fit_surrogate()/sample() first."
            )
        samples = self.history[-1]["samples"]
        target_values = self.history[-1]["target_values"]
        used_default_pool = True

    u_raw = np.asarray(samples, dtype=float)
    y_arr = np.asarray(target_values, dtype=float).ravel()

    # Infer chain count for autocorrelation-aware standard errors
    n_chains = 1
    if u_raw.ndim == 3:
        n_chains = int(u_raw.shape[0])
        u_arr = u_raw.reshape(-1, self.dimension)
    elif u_raw.ndim == 1:
        u_arr = u_raw[:, np.newaxis]
    else:
        u_arr = u_raw
        if not used_default_pool:
            last_c = getattr(self, "_last_production_n_chains", 1)
            last_s = getattr(self, "_last_production_steps", 0)
            if last_c >= 1 and last_s > 0 and len(u_arr) == last_c * last_s:
                n_chains = int(last_c)

    if len(u_arr) != len(y_arr) or len(y_arr) == 0:
        raise ValueError(
            "samples and target_values must be non-empty and have matching lengths."
        )

    if method_lower == "auto":
        lz_psis, err_psis, diag_psis = self.estimate_evidence(
            samples=u_raw,
            target_values=y_arr,
            method="psis_ris",
            surrogate_method=surrogate_method,
            return_diagnostics=True,
            n_qmc_replicates=n_qmc_replicates,
            qmc_seed=qmc_seed,
        )
        pareto_k = float(diag_psis.get("pareto_k", np.nan))
        ess_w = float(diag_psis.get("ess_weights", 0.0))
        qmc_err = float(diag_psis.get("log_z_surrogate_err", 0.0))
        m_eval = len(u_arr)

        reasons = []
        if not (math.isfinite(lz_psis) and math.isfinite(err_psis)):
            reasons.append("non-finite psis_ris estimate")
        if math.isfinite(pareto_k) and pareto_k >= 0.7:
            reasons.append(f"pareto_k={pareto_k:.3f} >= 0.7")
        ess_thresh = max(20.0, 0.01 * m_eval)
        if not math.isfinite(ess_w) or ess_w < ess_thresh:
            reasons.append(f"ess_weights={ess_w:.1f} < {ess_thresh:.1f}")
        if not math.isfinite(qmc_err) or qmc_err >= 0.5:
            reasons.append(f"log_z_surrogate_err={qmc_err:.3f} >= 0.5")

        if not reasons:
            is_flow_auto = bool(
                getattr(self.surrogate, "is_normalized_density", False)
            )
            has_res_auto = (
                getattr(self.surrogate, "residual_surrogate", None) is not None
            )
            spurious_overshoot = False
            soft_floor_risk = False
            lz_tr_chk = float("nan")
            err_tr_chk = float("nan")
            gap_chk = float("nan")
            diag_tr_chk = None
            tris_well_cond = False

            if not is_flow_auto or has_res_auto:
                try:
                    trunc_seed = self._resolve_seed(seed)
                    lz_tr_chk, err_tr_chk, diag_tr_chk = (
                        self._estimate_evidence_truncated_ris(
                            u_arr,
                            y_arr,
                            n_chains=n_chains,
                            hpd_fraction=hpd_fraction,
                            seed=trunc_seed,
                        )
                    )
                    tris_ess = float(diag_tr_chk.get("ess_weights", 0.0))
                    tris_well_cond = (
                        math.isfinite(lz_tr_chk)
                        and math.isfinite(err_tr_chk)
                        and tris_ess >= 20.0
                        and err_tr_chk < max(1.0, 5.0 * max(err_psis, 1e-6))
                    )
                    # Non-circular soft-flooring D_KL bias risk using lz_tr_chk (not lz_psis)
                    if math.isfinite(lz_tr_chk) and np.any(np.isfinite(y_arr)):
                        dkl_tr = max(
                            0.0,
                            float(np.max(y_arr[np.isfinite(y_arr)])) - lz_tr_chk,
                        )
                        if (
                            self._last_soft_floor_active
                            and self._last_effective_clip_range is not None
                            and self._last_effective_clip_range < dkl_tr + 8.0
                        ):
                            soft_floor_risk = True
                    # Silent positive-bias overshoot detector (0 extra target evals)
                    if math.isfinite(lz_tr_chk):
                        gap_chk = float(lz_psis - lz_tr_chk)
                        comb_se = math.hypot(err_psis, err_tr_chk)
                        max_surr_node = getattr(
                            self.surrogate, "_last_max_surr_val", None
                        )
                        node_overshoot = (
                            max_surr_node is not None
                            and math.isfinite(max_surr_node)
                            and np.any(np.isfinite(y_arr))
                            and float(max_surr_node)
                            > float(np.max(y_arr[np.isfinite(y_arr)])) + 5.0
                        )
                        if gap_chk > 3.0 * max(comb_se, 1e-6) or (
                            node_overshoot and gap_chk > 2.0 * max(comb_se, 1e-6)
                        ):
                            spurious_overshoot = True
                except Exception as chk_exc:
                    self._logger.debug(
                        "estimate_evidence(method='auto'): T-RIS cross-check skipped (%s).",
                        chk_exc,
                    )

            if (spurious_overshoot or soft_floor_risk) and tris_well_cond and diag_tr_chk is not None:
                fb_parts = []
                if spurious_overshoot:
                    fb_parts.append(
                        f"spurious_overshoot (psis-tris={gap_chk:+.3f})"
                    )
                if soft_floor_risk:
                    fb_parts.append("soft_floor_dkl_risk")
                diag_tr_chk["surrogate_method"] = surrogate_method
                diag_tr_chk.setdefault("log_z_surrogate_err", 0.0)
                diag_tr_chk["method"] = "auto"
                diag_tr_chk["selected_method"] = "truncated_ris"
                diag_tr_chk["fallback_reason"] = "; ".join(fb_parts)
                diag_tr_chk["spurious_overshoot_detected"] = bool(spurious_overshoot)
                diag_tr_chk["soft_floor_bias_risk"] = bool(soft_floor_risk)
                diag_tr_chk["psis_log_z"] = float(lz_psis)
                diag_tr_chk["psis_vs_tris_gap"] = (
                    float(gap_chk) if math.isfinite(gap_chk) else None
                )
                diag_tr_chk["psis_pareto_k"] = pareto_k
                diag_tr_chk["n_extra_evals"] = 0
                return (
                    (lz_tr_chk, err_tr_chk, diag_tr_chk)
                    if return_diagnostics
                    else (lz_tr_chk, err_tr_chk)
                )

            diag_auto = dict(diag_psis)
            diag_auto["method"] = "auto"
            diag_auto["selected_method"] = "psis_ris"
            diag_auto["fallback_reason"] = None
            diag_auto["spurious_overshoot_detected"] = bool(spurious_overshoot)
            diag_auto["soft_floor_bias_risk"] = bool(soft_floor_risk)
            diag_auto["tris_crosscheck_log_z"] = (
                float(lz_tr_chk) if math.isfinite(lz_tr_chk) else None
            )
            diag_auto["psis_vs_tris_gap"] = (
                float(gap_chk) if math.isfinite(gap_chk) else None
            )
            diag_auto["psis_pareto_k"] = pareto_k
            diag_auto["n_extra_evals"] = 0
            return (
                (lz_psis, err_psis, diag_auto)
                if return_diagnostics
                else (lz_psis, err_psis)
            )

        fallback_reason = "; ".join(reasons)
        self._logger.info(
            "estimate_evidence(method='auto'): falling back from psis_ris to "
            "truncated_ris (%s).",
            fallback_reason,
        )
        try:
            trunc_seed = self._resolve_seed(seed)
            lz_tr, err_tr, diag_tr = self._estimate_evidence_truncated_ris(
                u_arr,
                y_arr,
                n_chains=n_chains,
                hpd_fraction=hpd_fraction,
                seed=trunc_seed,
            )
            diag_tr["surrogate_method"] = surrogate_method
            diag_tr.setdefault("log_z_surrogate_err", 0.0)
            diag_tr["method"] = "auto"
            diag_tr["selected_method"] = "truncated_ris"
            diag_tr["fallback_reason"] = fallback_reason
            diag_tr["psis_pareto_k"] = pareto_k
            diag_tr["n_extra_evals"] = 0
            return (
                (lz_tr, err_tr, diag_tr) if return_diagnostics else (lz_tr, err_tr)
            )
        except Exception as exc:
            self._logger.warning(
                "estimate_evidence(method='auto'): truncated_ris fallback failed (%s); "
                "returning psis_ris.",
                exc,
            )
            diag_auto = dict(diag_psis)
            diag_auto["method"] = "auto"
            diag_auto["selected_method"] = "psis_ris"
            diag_auto["fallback_reason"] = (
                f"{fallback_reason} (truncated_ris failed: {exc})"
            )
            diag_auto["psis_pareto_k"] = pareto_k
            diag_auto["n_extra_evals"] = 0
            return (
                (lz_psis, err_psis, diag_auto)
                if return_diagnostics
                else (lz_psis, err_psis)
            )

    if method_lower in {"truncated_ris", "thm"}:
        trunc_seed = self._resolve_seed(seed)
        log_z, log_z_err, diags = self._estimate_evidence_truncated_ris(
            u_arr,
            y_arr,
            n_chains=n_chains,
            hpd_fraction=hpd_fraction,
            seed=trunc_seed,
        )
        diags["surrogate_method"] = surrogate_method
        diags.setdefault("log_z_surrogate_err", 0.0)
        return (
            (log_z, log_z_err, diags) if return_diagnostics else (log_z, log_z_err)
        )

    if method_lower == "bridge":
        bridge_seed = self._resolve_seed(seed)
        log_z, log_z_err, diags = self._estimate_evidence_bridge(
            u_arr,
            y_arr,
            n_chains=n_chains,
            log_z_surr=log_z_surr,
            n_bridge_samples=n_bridge_samples,
            proposal_samples=proposal_samples,
            proposal_target_values=proposal_target_values,
            proposal_log_prob=proposal_log_prob,
            n_jobs=n_jobs,
            seed=bridge_seed,
            pool=pool,
        )
        diags["surrogate_method"] = surrogate_method
        diags["log_z_surrogate_err"] = log_z_surr_err
        return (
            (log_z, log_z_err, diags) if return_diagnostics else (log_z, log_z_err)
        )

    # 'ris' and 'psis_ris'
    is_flow = bool(getattr(self.surrogate, "is_normalized_density", False))
    has_res_basis = getattr(self.surrogate, "residual_surrogate", None) is not None
    if is_flow and not has_res_basis:
        # Normalized flow density q_phi integrates to 1.0 identically (log Z_tilde = 0.0)
        y_surr = self.surrogate.log_prob(u_arr)
        log_z_ris_base = 0.0
        eff_surr_err = 0.0
    else:
        y_surr = self.surrogate.evaluate(u_arr)
        log_z_ris_base = log_z_surr
        eff_surr_err = log_z_surr_err
    raw_log_w = y_surr - y_arr
    m = len(raw_log_w)

    smoothed_log_w, pareto_k = psis_smooth_log_weights(raw_log_w)
    pareto_k_val = float(pareto_k) if np.isfinite(pareto_k) else 0.0

    if method_lower == "psis_ris":
        active_log_w = smoothed_log_w
    else:
        active_log_w = raw_log_w
        if np.isfinite(pareto_k) and pareto_k >= 0.7:
            msg = (
                f"RIS importance weights exhibit heavy upper tail (Pareto k = {pareto_k:.2f} >= 0.7), "
                "indicating potentially infinite variance. Consider method='psis_ris', "
                "'truncated_ris', or 'bridge'."
            )
            self._logger.warning(msg)
            warnings.warn(msg, UserWarning, stacklevel=2)

    log_mean_w = float(logsumexp(active_log_w) - math.log(m))
    log_z = float(log_z_ris_base - log_mean_w)

    norm_w = np.exp(active_log_w - log_mean_w)
    iact_w = chain_aware_iact(norm_w, n_chains=n_chains)
    if m > 1:
        rel_std = float(np.std(norm_w, ddof=1))
        log_z_mc_err = float(rel_std * math.sqrt(iact_w / m))
    else:
        log_z_mc_err = 0.0
    log_z_err = float(math.hypot(log_z_mc_err, eff_surr_err))

    diags = {
        "method": method_lower,
        "surrogate_method": surrogate_method,
        "log_z_surrogate": log_z_surr,
        "log_z_surrogate_err": float(eff_surr_err),
        "log_z_mc_err": float(log_z_mc_err),
        "pareto_k": pareto_k_val,
        "ess_weights": float(weight_ess(active_log_w)),
        "iact_weights": float(iact_w),
        "n_extra_evals": 0,
    }
    if return_diagnostics:
        return log_z, log_z_err, diags
    return log_z, log_z_err
