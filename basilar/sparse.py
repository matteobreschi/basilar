import numpy as np
from scipy.linalg import cho_factor, cho_solve

from .basis import reduced_margin


def _soft_threshold(z, threshold):
    """Scalar soft-thresholding operator sign(z) * max(|z| - threshold, 0)."""
    if z > threshold:
        return z - threshold
    if z < -threshold:
        return z + threshold
    return 0.0


def _solve_weighted_ridge_subset(Phi_sub, y, G_sub, lmbda_l2, weights=None):
    """
    Solve weighted ridge regression on a subset of basis columns:
        (Phi_sub^T W Phi_sub + lmbda_l2 * G_sub) alpha_sub = Phi_sub^T W y
    Returns (alpha_sub, A_mat, hat_diag) where hat_diag is the leverage vector h_m.
    """
    M, P = Phi_sub.shape
    if P == 0:
        return np.zeros(0, dtype=float), np.zeros((0, 0), dtype=float), np.zeros(M, dtype=float)

    if weights is not None:
        w = np.asarray(weights, dtype=float)
        WPhi = w[:, np.newaxis] * Phi_sub
        XtWX = Phi_sub.T @ WPhi
        rhs = WPhi.T @ y
    else:
        w = None
        XtWX = Phi_sub.T @ Phi_sub
        rhs = Phi_sub.T @ y

    A = XtWX + float(lmbda_l2) * G_sub
    if P == 1:
        a00 = float(A[0, 0])
        if a00 <= 1e-15:
            a00 = 1e-15
        alpha_sub = np.array([float(rhs[0]) / a00], dtype=float)
        if w is not None:
            hat_diag = w * (Phi_sub[:, 0] ** 2) / a00
        else:
            hat_diag = (Phi_sub[:, 0] ** 2) / a00
        return alpha_sub, A, hat_diag

    try:
        c, lower = cho_factor(A, lower=True, check_finite=False)
        alpha_sub = cho_solve((c, lower), rhs, check_finite=False)
        X = cho_solve((c, lower), Phi_sub.T, check_finite=False)
    except np.linalg.LinAlgError:
        try:
            alpha_sub = np.linalg.solve(A, rhs)
            X = np.linalg.solve(A, Phi_sub.T)
        except np.linalg.LinAlgError:
            A_pinv = np.linalg.pinv(A)
            alpha_sub = A_pinv @ rhs
            X = A_pinv @ Phi_sub.T

    hat_diag = np.sum(Phi_sub * X.T, axis=1)
    if w is not None:
        hat_diag = w * hat_diag
    return alpha_sub, A, hat_diag


def coordinate_descent_elastic_net(
    Phi,
    y,
    lmbda_l1,
    lmbda_l2=1e-6,
    weights=None,
    penalty_weights=None,
    unpenalized_mask=None,
    init_alpha=None,
    max_iter=1000,
    tol=1e-6,
    precomputed=None,
):
    """
    Solve L1 / Elastic-Net regression using warm-started active-set cyclic
    coordinate descent:
        min_alpha  (1 / (2 * M_eff)) sum_m w_m (y_m - Phi_m^T alpha)^2
                   + lmbda_l1 * sum_{j in P} gamma_j |alpha_j|
                   + (lmbda_l2 / 2) * sum_{j in P} alpha_j^2

    Parameters:
        Phi (numpy.ndarray): Design matrix of shape (M, J).
        y (numpy.ndarray): Target vector of shape (M,).
        lmbda_l1 (float): L1 penalty strength (>= 0).
        lmbda_l2 (float): L2 ridge penalty strength (>= 0).
        weights (numpy.ndarray, optional): Non-negative sample weights of shape (M,).
        penalty_weights (numpy.ndarray, optional): Per-coefficient adaptive L1 multipliers (J,).
        unpenalized_mask (numpy.ndarray, optional): Boolean mask of shape (J,) for
            coefficients excluded from L1/L2 penalties (typically constant term j=0).
        init_alpha (numpy.ndarray, optional): Warm-start coefficients of shape (J,).
        max_iter (int): Maximum full/active sweeps.
        tol (float): Convergence tolerance on maximum coordinate update.
        precomputed (tuple, optional): Optional (H, b, M_eff) where
            H = Phi^T W Phi / M_eff and b = Phi^T W y / M_eff.

    Returns:
        numpy.ndarray: Solution vector alpha of shape (J,).
    """
    Phi = np.asarray(Phi, dtype=float)
    y = np.asarray(y, dtype=float)
    M, J = Phi.shape

    if J == 0:
        return np.zeros(0, dtype=float)

    l1 = max(0.0, float(lmbda_l1))
    l2 = max(0.0, float(lmbda_l2))

    if penalty_weights is None:
        gamma = np.ones(J, dtype=float)
    else:
        gamma = np.asarray(penalty_weights, dtype=float)
        if gamma.shape != (J,):
            raise ValueError(f"penalty_weights must have shape ({J},).")

    if unpenalized_mask is None:
        unpen = np.zeros(J, dtype=bool)
    else:
        unpen = np.asarray(unpenalized_mask, dtype=bool)
        if unpen.shape != (J,):
            raise ValueError(f"unpenalized_mask must have shape ({J},).")

    if weights is not None:
        w = np.asarray(weights, dtype=float)
        m_eff = float(np.sum(w))
        if m_eff <= 0.0:
            raise ValueError("Sum of sample weights must be positive.")
    else:
        w = None
        m_eff = float(M)

    alpha = (
        np.zeros(J, dtype=float)
        if init_alpha is None
        else np.asarray(init_alpha, dtype=float).copy()
    )

    # Penalty terms per coordinate
    l1_vec = np.where(unpen, 0.0, l1 * gamma)
    l2_vec = np.where(unpen, 0.0, l2)

    use_gram = (precomputed is not None) or (J <= 2000)

    if use_gram:
        if precomputed is not None:
            H, b = precomputed
        else:
            if w is not None:
                WPhi = w[:, np.newaxis] * Phi
                H = (Phi.T @ WPhi) / m_eff
                b = (WPhi.T @ y) / m_eff
            else:
                H = (Phi.T @ Phi) / m_eff
                b = (Phi.T @ y) / m_eff

        diag_H = np.diag(H) + l2_vec
        grad_base = H @ alpha - b  # H alpha - b = -Phi^T W r / M_eff

        def _sweep(indices):
            max_diff = 0.0
            for j in indices:
                denom = float(diag_H[j])
                if denom <= 1e-15:
                    continue
                old_a = float(alpha[j])
                # Partial residual correlation z_j = b_j - sum_{k != j} H_{jk} alpha_k
                # = old_a * H_{jj} - grad_base[j]
                z_j = old_a * float(H[j, j]) - float(grad_base[j])
                new_a = (
                    z_j / denom
                    if unpen[j]
                    else _soft_threshold(z_j, float(l1_vec[j])) / denom
                )
                diff = new_a - old_a
                if diff != 0.0:
                    alpha[j] = new_a
                    grad_base[:] += diff * H[:, j]
                    adiff = abs(diff)
                    if adiff > max_diff:
                        max_diff = adiff
            return max_diff

        all_idx = np.arange(J, dtype=int)
        for _ in range(max_iter):
            max_diff = _sweep(all_idx)
            if max_diff < tol:
                break
            # Active-set inner convergence
            active = np.flatnonzero((alpha != 0.0) | unpen)
            if len(active) > 0 and len(active) < J:
                for _ in range(min(50, max_iter)):
                    if _sweep(active) < tol:
                        break
        return alpha

    # Large J (> 2000): direct residual maintenance O(M) per coordinate update
    if w is not None:
        w_norm = w / m_eff
        col_norms = (w_norm @ (Phi ** 2)) + l2_vec
    else:
        w_norm = np.full(M, 1.0 / m_eff, dtype=float)
        col_norms = (np.sum(Phi ** 2, axis=0) / m_eff) + l2_vec

    r = y - Phi @ alpha
    all_idx = np.arange(J, dtype=int)

    def _sweep_resid(indices):
        max_diff = 0.0
        for j in indices:
            denom = float(col_norms[j])
            if denom <= 1e-15:
                continue
            phi_j = Phi[:, j]
            old_a = float(alpha[j])
            h_jj = float(np.dot(w_norm * phi_j, phi_j))
            z_j = float(np.dot(w_norm * phi_j, r)) + old_a * h_jj
            new_a = (
                z_j / denom
                if unpen[j]
                else _soft_threshold(z_j, float(l1_vec[j])) / denom
            )
            diff = new_a - old_a
            if diff != 0.0:
                alpha[j] = new_a
                r -= diff * phi_j
                adiff = abs(diff)
                if adiff > max_diff:
                    max_diff = adiff
        return max_diff

    for _ in range(max_iter):
        max_diff = _sweep_resid(all_idx)
        if max_diff < tol:
            break
        active = np.flatnonzero((alpha != 0.0) | unpen)
        if len(active) > 0 and len(active) < J:
            for _ in range(min(50, max_iter)):
                if _sweep_resid(active) < tol:
                    break

    return alpha


def fista_elastic_net_gram(
    Phi,
    y,
    G,
    lmbda_l1,
    lmbda_l2=1e-6,
    weights=None,
    penalty_weights=None,
    unpenalized_mask=None,
    init_alpha=None,
    max_iter=1500,
    tol=1e-6,
):
    """
    Solve Elastic-Net with a general non-diagonal Gram matrix G via FISTA
    with adaptive gradient restart:
        min_alpha (1 / (2 * M_eff)) ||W^{1/2}(y - Phi alpha)||_2^2
                  + lmbda_l1 * sum_{j in P} gamma_j |alpha_j|
                  + (lmbda_l2 / 2) * alpha^T G_pen alpha
    """
    Phi = np.asarray(Phi, dtype=float)
    y = np.asarray(y, dtype=float)
    G = np.asarray(G, dtype=float)
    M, J = Phi.shape
    if J == 0:
        return np.zeros(0, dtype=float)

    l1 = max(0.0, float(lmbda_l1))
    l2 = max(0.0, float(lmbda_l2))

    gamma = (
        np.ones(J, dtype=float)
        if penalty_weights is None
        else np.asarray(penalty_weights, dtype=float)
    )
    unpen = (
        np.zeros(J, dtype=bool)
        if unpenalized_mask is None
        else np.asarray(unpenalized_mask, dtype=bool)
    )
    l1_vec = np.where(unpen, 0.0, l1 * gamma)

    G_pen = G.copy()
    if np.any(unpen):
        G_pen[unpen, :] = 0.0
        G_pen[:, unpen] = 0.0

    if weights is not None:
        w = np.asarray(weights, dtype=float)
        m_eff = float(np.sum(w))
        WPhi = w[:, np.newaxis] * Phi
        H = (Phi.T @ WPhi) / m_eff + l2 * G_pen
        b = (WPhi.T @ y) / m_eff
    else:
        m_eff = float(M)
        H = (Phi.T @ Phi) / m_eff + l2 * G_pen
        b = (Phi.T @ y) / m_eff

    # Estimate Lipschitz constant of grad f(alpha) = H alpha - b via power iteration
    v = np.ones(J, dtype=float) / np.sqrt(float(J))
    L = 1.0
    for _ in range(25):
        Hv = H @ v
        norm_hv = float(np.linalg.norm(Hv))
        if norm_hv <= 1e-15:
            L = 1.0
            break
        v = Hv / norm_hv
        L = float(np.dot(v, H @ v))
    L = max(L * 1.05, 1e-8)
    step = 1.0 / L
    thresh = step * l1_vec

    alpha = (
        np.zeros(J, dtype=float)
        if init_alpha is None
        else np.asarray(init_alpha, dtype=float).copy()
    )
    z = alpha.copy()
    t = 1.0

    for _ in range(max_iter):
        grad = H @ z - b
        u = z - step * grad
        alpha_next = np.where(
            unpen, u, np.sign(u) * np.maximum(np.abs(u) - thresh, 0.0)
        )
        diff = alpha_next - alpha
        if float(np.max(np.abs(diff))) < tol:
            alpha = alpha_next
            break

        # Adaptive restart when gradient and momentum oppose
        if float(np.dot(z - alpha_next, diff)) > 0.0:
            t = 1.0
            z = alpha_next.copy()
        else:
            t_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
            z = alpha_next + ((t - 1.0) / t_next) * diff
            t = t_next
        alpha = alpha_next

    return alpha


def compute_blatman_sudret_loo(Phi, y, G, lmbda, weights=None):
    """
    Compute the Blatman & Sudret (2011) corrected Leave-One-Out (LOO) mean
    squared error for weighted/unweighted Ridge regression:
        eps_LOO^2 = T(M, P) * mean_m ((y_m - y_hat_m) / (1 - h_mm))^2,
    where T(M, P) = (M / (M - P)) * (1 + P / M). Returns inf if P >= M - 1.
    """
    M, P = Phi.shape
    if P == 0:
        if weights is not None:
            w = np.asarray(weights, dtype=float)
            m_eff = float(np.sum(w))
            mu = float(np.sum(w * y) / max(m_eff, 1e-15))
            return float(np.sum(w * ((y - mu) ** 2)) / max(m_eff, 1e-15))
        return float(np.mean((y - np.mean(y)) ** 2))
    if P >= M - 1:
        return float("inf")
    alpha_sub, _, hat_diag = _solve_weighted_ridge_subset(
        Phi, y, G, lmbda, weights=weights
    )
    residuals = y - Phi @ alpha_sub
    denom = np.maximum(1.0 - np.minimum(hat_diag, 0.999), 1e-6)
    loo_terms = (residuals / denom) ** 2
    if weights is not None:
        w = np.asarray(weights, dtype=float)
        m_eff = float(np.sum(w))
        loo_err = float(np.sum(w * loo_terms) / max(m_eff, 1e-15))
    else:
        loo_err = float(np.mean(loo_terms))
    correction = (float(M) / float(M - P)) * (1.0 + float(P) / float(M))
    return float(loo_err * correction)


def _score_candidate_support(
    Phi,
    y,
    G,
    support_mask,
    lmbda_l2,
    weights=None,
    selection="loo",
    ebic_gamma=0.5,
):
    """
    Fit debiased Ridge regression on `support_mask` and evaluate the model-selection
    criterion ('loo', 'ebic', or 'kfold').
    Returns (alpha_full, score).
    """
    M, J = Phi.shape
    active_idx = np.flatnonzero(support_mask)
    P = len(active_idx)
    alpha_full = np.zeros(J, dtype=float)

    if P == 0:
        rss = float(np.sum((y - np.mean(y)) ** 2))
        return alpha_full, rss / max(M, 1)

    Phi_sub = Phi[:, active_idx]
    G_sub = G[np.ix_(active_idx, active_idx)]
    alpha_sub, _, hat_diag = _solve_weighted_ridge_subset(
        Phi_sub, y, G_sub, lmbda_l2, weights=weights
    )
    alpha_full[active_idx] = alpha_sub
    y_pred = Phi_sub @ alpha_sub
    residuals = y - y_pred

    if weights is not None:
        w = np.asarray(weights, dtype=float)
        m_eff = float(np.sum(w))
        rss_w = float(np.sum(w * (residuals ** 2)))
        mse_w = rss_w / max(m_eff, 1e-15)
    else:
        w = None
        m_eff = float(M)
        rss_w = float(np.sum(residuals ** 2))
        mse_w = rss_w / max(M, 1)

    sel = str(selection).lower()
    if sel == "loo":
        if P >= M - 1:
            # Penalize over-parameterized models strongly when M <= P + 1
            return alpha_full, 1e12 + mse_w * (1.0 + P)
        denom = np.maximum(1.0 - np.minimum(hat_diag, 0.999), 1e-6)
        loo_terms = (residuals / denom) ** 2
        if w is not None:
            loo_err = float(np.sum(w * loo_terms) / max(m_eff, 1e-15))
        else:
            loo_err = float(np.mean(loo_terms))
        # Blatman & Sudret (2011) finite-sample correction factor T(M, P)
        correction = (float(M) / float(M - P)) * (1.0 + float(P) / float(M))
        return alpha_full, loo_err * correction

    if sel == "ebic":
        rss_floor = max(mse_w, 1e-30)
        ebic = float(
            M * np.log(rss_floor)
            + P * (np.log(max(M, 2)) + 2.0 * float(ebic_gamma) * np.log(max(J, 2)))
        )
        return alpha_full, ebic

    if sel == "kfold":
        n_folds = min(5, M)
        if n_folds < 2:
            return alpha_full, mse_w
        # Deterministic interleaved fold assignment (no RNG dependency)
        fold_ids = np.arange(M) % n_folds
        cv_sq_sum = 0.0
        cv_w_sum = 0.0
        for f in range(n_folds):
            val_mask = fold_ids == f
            tr_mask = ~val_mask
            w_tr = w[tr_mask] if w is not None else None
            a_f, _, _ = _solve_weighted_ridge_subset(
                Phi_sub[tr_mask], y[tr_mask], G_sub, lmbda_l2, weights=w_tr
            )
            res_val = y[val_mask] - Phi_sub[val_mask] @ a_f
            if w is not None:
                cv_sq_sum += float(np.sum(w[val_mask] * (res_val ** 2)))
                cv_w_sum += float(np.sum(w[val_mask]))
            else:
                cv_sq_sum += float(np.sum(res_val ** 2))
                cv_w_sum += float(np.sum(val_mask))
        return alpha_full, cv_sq_sum / max(cv_w_sum, 1e-15)

    raise ValueError(
        f"Unknown selection criterion '{selection}'. Choose from 'loo', 'ebic', or 'kfold'."
    )


def lasso_path_select(
    Phi,
    y,
    G=None,
    lmbda_l1=None,
    lmbda_l2=1e-6,
    weights=None,
    selection="loo",
    n_lambdas=20,
    min_lambda_ratio=1e-4,
    refit_ridge=True,
    penalty_weights=None,
    unpenalized_mask=None,
    ebic_gamma=0.5,
    max_iter=1000,
    tol=1e-6,
):
    """
    Fit sparse surrogate coefficients via L1/Elastic-Net regularization with
    optional automated regularization-path selection (LOO, EBIC, or k-fold CV)
    and debiased Ridge refitting on the selected active support.

    Returns:
        tuple: (alpha_best, info_dict)
    """
    Phi = np.asarray(Phi, dtype=float)
    y = np.asarray(y, dtype=float)
    M, J = Phi.shape

    if J == 0:
        return np.zeros(0, dtype=float), {
            "best_lmbda_l1": 0.0,
            "support_mask": np.zeros(0, dtype=bool),
            "selection_score": 0.0,
            "n_active": 0,
        }

    if G is None:
        G_mat = np.eye(J, dtype=float)
        is_diag_G = True
    else:
        G_mat = np.asarray(G, dtype=float)
        is_diag_G = bool(np.allclose(G_mat, np.diag(np.diag(G_mat)), atol=1e-12))

    if unpenalized_mask is None:
        unpen = np.zeros(J, dtype=bool)
        unpen[0] = True
    else:
        unpen = np.asarray(unpenalized_mask, dtype=bool)

    if penalty_weights is None:
        gamma = np.ones(J, dtype=float)
    else:
        gamma = np.asarray(penalty_weights, dtype=float)

    if weights is not None:
        w = np.asarray(weights, dtype=float)
        m_eff = float(np.sum(w))
    else:
        w = None
        m_eff = float(M)

    # Single explicit lmbda_l1
    if lmbda_l1 is not None and np.ndim(lmbda_l1) == 0:
        l1_val = float(lmbda_l1)
        if is_diag_G:
            alpha = coordinate_descent_elastic_net(
                Phi,
                y,
                lmbda_l1=l1_val,
                lmbda_l2=lmbda_l2,
                weights=w,
                penalty_weights=gamma,
                unpenalized_mask=unpen,
                max_iter=max_iter,
                tol=tol,
            )
        else:
            alpha = fista_elastic_net_gram(
                Phi,
                y,
                G_mat,
                lmbda_l1=l1_val,
                lmbda_l2=lmbda_l2,
                weights=w,
                penalty_weights=gamma,
                unpenalized_mask=unpen,
                max_iter=max_iter,
                tol=tol,
            )
        support = (np.abs(alpha) > 1e-12) | unpen
        if refit_ridge:
            alpha, score = _score_candidate_support(
                Phi,
                y,
                G_mat,
                support,
                lmbda_l2=lmbda_l2,
                weights=w,
                selection=selection,
                ebic_gamma=ebic_gamma,
            )
        else:
            score = float(np.mean((y - Phi @ alpha) ** 2))
        return alpha, {
            "best_lmbda_l1": l1_val,
            "support_mask": support,
            "selection_score": float(score),
            "n_active": int(np.sum(support)),
        }

    # Construct path grid if lmbda_l1 is None
    if lmbda_l1 is None:
        if np.any(unpen):
            # Residual after fitting unpenalized subspace (typically constant mean)
            a_unpen, _, _ = _solve_weighted_ridge_subset(
                Phi[:, unpen],
                y,
                G_mat[np.ix_(unpen, unpen)],
                lmbda_l2=0.0,
                weights=w,
            )
            y_res0 = y - Phi[:, unpen] @ a_unpen
        else:
            y_res0 = y - np.mean(y)

        if w is not None:
            corr = np.abs((w[:, np.newaxis] * Phi).T @ y_res0) / m_eff
        else:
            corr = np.abs(Phi.T @ y_res0) / m_eff

        pen_idx = np.flatnonzero(~unpen)
        if len(pen_idx) == 0:
            a_out, score = _score_candidate_support(
                Phi, y, G_mat, unpen, lmbda_l2, weights=w, selection=selection, ebic_gamma=ebic_gamma
            )
            return a_out, {
                "best_lmbda_l1": 0.0,
                "support_mask": unpen,
                "selection_score": float(score),
                "n_active": int(np.sum(unpen)),
            }

        l1_max = float(np.max(corr[pen_idx] / np.maximum(gamma[pen_idx], 1e-12)))
        if l1_max <= 1e-15:
            a_out, score = _score_candidate_support(
                Phi, y, G_mat, unpen, lmbda_l2, weights=w, selection=selection, ebic_gamma=ebic_gamma
            )
            return a_out, {
                "best_lmbda_l1": 0.0,
                "support_mask": unpen,
                "selection_score": float(score),
                "n_active": int(np.sum(unpen)),
            }

        l1_grid = np.geomspace(l1_max, max(l1_max * float(min_lambda_ratio), 1e-12), int(n_lambdas))
    else:
        l1_grid = np.sort(np.asarray(lmbda_l1, dtype=float))[::-1]

    # Precompute Gram matrix for fast coordinate descent when J <= 2000
    precomputed = None
    if is_diag_G and J <= 2000:
        if w is not None:
            WPhi = w[:, np.newaxis] * Phi
            precomputed = ((Phi.T @ WPhi) / m_eff, (WPhi.T @ y) / m_eff)
        else:
            precomputed = ((Phi.T @ Phi) / m_eff, (Phi.T @ y) / m_eff)

    alpha_warm = np.zeros(J, dtype=float)
    seen_supports = set()
    best_score = np.inf
    best_alpha = None
    best_l1 = float(l1_grid[0])
    best_support = unpen.copy()

    for l1_val in l1_grid:
        if is_diag_G:
            alpha_warm = coordinate_descent_elastic_net(
                Phi,
                y,
                lmbda_l1=float(l1_val),
                lmbda_l2=lmbda_l2,
                weights=w,
                penalty_weights=gamma,
                unpenalized_mask=unpen,
                init_alpha=alpha_warm,
                max_iter=max_iter,
                tol=tol,
                precomputed=precomputed,
            )
        else:
            alpha_warm = fista_elastic_net_gram(
                Phi,
                y,
                G_mat,
                lmbda_l1=float(l1_val),
                lmbda_l2=lmbda_l2,
                weights=w,
                penalty_weights=gamma,
                unpenalized_mask=unpen,
                init_alpha=alpha_warm,
                max_iter=max_iter,
                tol=tol,
            )

        support = (np.abs(alpha_warm) > 1e-12) | unpen
        sup_key = tuple(np.flatnonzero(support).tolist())
        if sup_key in seen_supports:
            continue
        seen_supports.add(sup_key)

        if refit_ridge:
            alpha_cand, score = _score_candidate_support(
                Phi,
                y,
                G_mat,
                support,
                lmbda_l2=lmbda_l2,
                weights=w,
                selection=selection,
                ebic_gamma=ebic_gamma,
            )
        else:
            alpha_cand = alpha_warm.copy()
            res_c = y - Phi @ alpha_cand
            score = (
                float(np.sum(w * (res_c ** 2)) / m_eff)
                if w is not None
                else float(np.mean(res_c ** 2))
            )

        if score < best_score:
            best_score = score
            best_alpha = alpha_cand
            best_l1 = float(l1_val)
            best_support = support

    if best_alpha is None:
        best_alpha, best_score = _score_candidate_support(
            Phi, y, G_mat, unpen, lmbda_l2, weights=w, selection=selection, ebic_gamma=ebic_gamma
        )
        best_support = unpen

    return best_alpha, {
        "best_lmbda_l1": best_l1,
        "support_mask": best_support,
        "selection_score": float(best_score),
        "n_active": int(np.sum(best_support)),
    }


def compute_coordinate_sensitivities(basis, alpha):
    """
    Compute per-coordinate Sobol-like variance sensitivity energy:
        E_d = sum_{j : nu_{j, d} > 0} alpha_j^2
    for multi-index bases (exact variance contribution under Uniform([0, 1]^N)
    for orthonormal bases).

    Parameters:
        basis (OrthonormalBasis): Basis object with 2D multi_indices (J, N).
        alpha (array-like): Surrogate coefficients of shape (J,).

    Returns:
        numpy.ndarray: Sensitivity energy vector of shape (N,).
    """
    alpha = np.asarray(alpha, dtype=float)
    D = int(basis.dimension)
    indices = np.asarray(basis.multi_indices, dtype=int)
    if indices.ndim != 2 or indices.shape[1] != D:
        raise ValueError(
            "compute_coordinate_sensitivities requires a multi-index basis of shape (J, N)."
        )
    if len(alpha) != len(indices):
        raise ValueError("Length of alpha must match len(basis.multi_indices).")

    energies = np.zeros(D, dtype=float)
    a2 = alpha ** 2
    # Vectorized over nonzero entries only
    rows, cols = np.nonzero(indices)
    if len(rows) > 0:
        np.add.at(energies, cols, a2[rows])
    return energies


def estimate_anisotropy_weights(
    basis,
    alpha,
    min_weight=0.5,
    max_weight=4.0,
):
    """
    Convert per-coordinate Sobol sensitivity energies into positive hyperbolic-cross
    anisotropy weights w_d in [min_weight, max_weight], assigning smaller weights
    (higher allowable degree and interactions) to sensitive coordinates.
    """
    energies = compute_coordinate_sensitivities(basis, alpha)
    max_e = float(np.max(energies))
    if max_e <= 1e-30:
        return np.ones(basis.dimension, dtype=float)
    rel = np.sqrt(np.clip(energies / max_e, 0.0, 1.0))
    return float(max_weight) - (float(max_weight) - float(min_weight)) * rel


def select_adaptive_candidates(
    basis,
    alpha,
    u_points,
    residuals,
    max_add=20,
    max_degree=None,
    max_interaction=2,
    top_dims=12,
    pool=None,
):
    """
    Select up to `max_add` downward-closed reduced-margin multi-index candidates
    using combined Sobol sensitivity energy and vectorized marginal residual
    correlations, ranked by orthogonal matching pursuit (OMP) correlation with
    the current residuals.

    Parameters:
        basis (OrthonormalBasis): Current multi-index basis.
        alpha (array-like): Current coefficients (J,).
        u_points (numpy.ndarray): Evaluation coordinates of shape (M, N).
        residuals (numpy.ndarray): Current residuals y - L_tilde(u) of shape (M,).
        max_add (int): Maximum number of new multi-indices to return.
        max_degree (int, optional): Optional cap on per-axis degree.
        max_interaction (int): Maximum interaction order for frontier candidates.
        top_dims (int): Number of active/correlated coordinates to explore.
        pool (multiprocessing.Pool, optional): Optional pool for candidate evaluation.

    Returns:
        numpy.ndarray: Selected candidate multi-indices of shape (K, N).
    """
    u_points = np.asarray(u_points, dtype=float)
    residuals = np.asarray(residuals, dtype=float)
    M, D = u_points.shape
    r_norm = float(np.linalg.norm(residuals))
    if r_norm <= 1e-15 or max_add <= 0:
        return np.zeros((0, D), dtype=int)

    # 1. Rank coordinates by current Sobol energy E_d
    energies = compute_coordinate_sensitivities(basis, alpha)
    top_e_dims = set(np.argsort(energies)[::-1][: min(top_dims, D)].tolist())

    # 2. Vectorized marginal residual correlation across ALL D coordinates at degree 1..2
    # (discovers newly relevant coordinates that are not yet active in the basis)
    probe_deg = min(2, max_degree) if max_degree is not None else 2
    marg_scores = np.zeros(D, dtype=float)
    if probe_deg >= 1:
        vals_probe, _ = basis.eval_1d_upto(u_points, probe_deg)  # (probe_deg+1, M, D)
        for deg in range(1, probe_deg + 1):
            cols = vals_probe[deg]  # (M, D)
            col_norms = np.linalg.norm(cols, axis=0)
            dots = np.abs(residuals @ cols)
            scores_deg = dots / (np.maximum(col_norms, 1e-15) * r_norm)
            marg_scores = np.maximum(marg_scores, scores_deg)
    top_r_dims = set(np.argsort(marg_scores)[::-1][: min(top_dims, D)].tolist())

    active_dims = sorted(top_e_dims | top_r_dims)

    # 3. Generate downward-closed admissible frontier on active_dims
    candidates = reduced_margin(
        basis.multi_indices,
        max_degree=max_degree,
        max_interaction=max_interaction,
        active_dims=active_dims,
    )
    if len(candidates) == 0:
        return np.zeros((0, D), dtype=int)

    # 4. Evaluate candidate columns and rank by OMP correlation |<phi_c, r>| / ||phi_c||
    cand_kwargs = {"dimension": D, "multi_indices": candidates}
    if hasattr(basis, "family_names"):
        cand_kwargs["families"] = list(basis.family_names)
    cand_basis = basis.__class__(**cand_kwargs)
    Phi_cand = cand_basis.evaluate(u_points, pool=pool)
    norms = np.linalg.norm(Phi_cand, axis=0)
    omp_scores = np.abs(residuals @ Phi_cand) / (np.maximum(norms, 1e-15) * r_norm)

    k_keep = min(int(max_add), len(candidates))
    best_order = np.argsort(omp_scores)[::-1][:k_keep]
    # Preserve positive meaningful correlation
    selected = [
        cand_basis.multi_indices[idx]
        for idx in best_order
        if omp_scores[idx] > 1e-12
    ]
    if not selected:
        return np.zeros((0, D), dtype=int)
    return np.array(selected, dtype=int)
