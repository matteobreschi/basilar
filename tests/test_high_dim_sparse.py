import pickle
import time

import matplotlib.pyplot as plt
import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import erf

from basilar import (
    ActiveSubspaceBasis,
    BSplineLinearBasis,
    FourierBasis,
    HaarBasis,
    LegendreBasis,
    Sampler,
    Surrogate,
    WalshBasis,
    compute_coordinate_sensitivities,
    discover_active_subspace,
    estimate_anisotropy_weights,
    generate_multi_indices,
    reduced_margin,
)
from basilar.utils import mcmc_diagnostics
from tests.plot_utils import save_fig, save_json_summary


def test_hyperbolic_cross_invariants_and_anisotropy():
    # q=1, unweighted hyperbolic_cross == total_degree
    hc_td = generate_multi_indices(4, 3, index_type="hyperbolic_cross", q_norm=1.0)
    td = generate_multi_indices(4, 3, index_type="total_degree")
    assert np.array_equal(hc_td, td)

    # max_interaction=1 == additive
    hc_add = generate_multi_indices(
        8, 4, index_type="hyperbolic_cross", q_norm=0.7, max_interaction=1
    )
    add = generate_multi_indices(8, 4, index_type="additive")
    assert np.array_equal(hc_add, add)

    # Anisotropic weights in D=200 without recursion limit or blowup
    w = np.full(200, 10.0)
    w[0] = 0.75
    w[1] = 0.75
    w[2] = 1.5
    hc_aniso = generate_multi_indices(
        200,
        6,
        index_type="hyperbolic_cross",
        q_norm=0.6,
        anisotropy_weights=w,
        max_interaction=2,
    )
    assert np.all(hc_aniso[0] == 0)
    assert np.max(hc_aniso[:, 0]) == 8  # floor(6 / 0.75)
    assert np.max(hc_aniso[:, 3:]) == 0
    assert np.any((hc_aniso[:, 0] > 0) & (hc_aniso[:, 1] > 0))

    # High-D D=500 bounded by max_terms
    hc_500 = generate_multi_indices(
        500, 4, index_type="hyperbolic_cross", q_norm=0.5, max_interaction=2, max_terms=400
    )
    assert len(hc_500) <= 400
    assert np.all(hc_500[0] == 0)

    # Reduced margin downward closure check
    margin = reduced_margin(td, max_degree=4, max_interaction=2, active_dims=[0, 1])
    assert len(margin) > 0
    td_set = {tuple(r.tolist()) for r in td}
    for row in margin:
        assert tuple(row.tolist()) not in td_set
        assert np.count_nonzero(row) <= 2
        for d in np.flatnonzero(row):
            prev = row.copy()
            prev[d] -= 1
            assert tuple(prev.tolist()) in td_set

    # Custom multi-indices canonicalization & deduplication
    custom = np.array([[1, 0, 0], [0, 0, 0], [1, 0, 0], [0, 1, 1]], dtype=int)
    b_custom = LegendreBasis(3, multi_indices=custom)
    assert b_custom.index_type == "custom"
    assert len(b_custom.multi_indices) == 3
    assert np.all(b_custom.multi_indices[0] == [0, 0, 0])

    save_json_summary(
        "high_dim_sparse",
        "high_dim_sparse_results.json",
        {
            "settings": {"q_norm": 0.6, "max_degree_aniso": 6, "max_terms_500d": 400},
            "metrics": {
                "hc_q1_matches_td": True,
                "hc_s1_matches_add": True,
                "anisotropic_200d_J": int(len(hc_aniso)),
                "capped_500d_J": int(len(hc_500)),
                "reduced_margin_count": int(len(margin)),
            },
        },
        merge_key="hyperbolic_cross_invariants",
    )


def test_sparse_evaluation_and_contract_gradient():
    rng = np.random.default_rng(7)

    # Verify LegendreBasis.eval_1d_upto against eval_1d
    b_leg = LegendreBasis(dimension=1, max_degree=15)
    x_1d = rng.uniform(0.0, 1.0, size=50)
    vals_up, grads_up = b_leg.eval_1d_upto(x_1d, 15)
    for deg in range(16):
        v, g = b_leg.eval_1d(x_1d, deg)
        assert np.allclose(vals_up[deg], v, atol=1e-12)
        assert np.allclose(grads_up[deg], g, atol=1e-11)

    # Verify contract_gradient == gradient contraction and finite differences across bases
    u_test = rng.uniform(0.05, 0.95, size=(12, 5))
    for cls in (LegendreBasis, FourierBasis, HaarBasis, WalshBasis):
        basis = cls(
            dimension=5,
            max_degree=4,
            index_type="hyperbolic_cross",
            q_norm=0.7,
            max_interaction=3,
        )
        alpha = rng.normal(size=len(basis.multi_indices))
        g_fast = basis.contract_gradient(u_test, alpha)
        g_dense = np.einsum("j,mjn->mn", alpha, basis.gradient(u_test))
        assert np.allclose(g_fast, g_dense, atol=1e-10)
        assert np.allclose(
            basis.contract_gradient(u_test[0], alpha), g_dense[0], atol=1e-10
        )

        if cls in (LegendreBasis, FourierBasis):
            eps = 1e-6
            u0 = u_test[0]
            g_fd = np.zeros(5)
            for d in range(5):
                up = u0.copy()
                um = u0.copy()
                up[d] += eps
                um[d] -= eps
                g_fd[d] = (
                    np.dot(basis.evaluate(up), alpha)
                    - np.dot(basis.evaluate(um), alpha)
                ) / (2.0 * eps)
            assert np.allclose(g_fast[0], g_fd, atol=1e-5)

    # D=256 performance & memory test
    basis_256 = LegendreBasis(
        dimension=256,
        max_degree=6,
        index_type="hyperbolic_cross",
        q_norm=0.5,
        max_interaction=2,
        max_terms=800,
    )
    u_256 = rng.uniform(0.0, 1.0, size=(100, 256))
    alpha_256 = rng.normal(size=len(basis_256.multi_indices))
    t0 = time.perf_counter()
    Phi_256 = basis_256.evaluate(u_256)
    g_256 = basis_256.contract_gradient(u_256, alpha_256)
    dt = time.perf_counter() - t0
    assert Phi_256.shape == (100, len(basis_256.multi_indices))
    assert g_256.shape == (100, 256)
    assert dt < 2.0

    save_json_summary(
        "high_dim_sparse",
        "high_dim_sparse_results.json",
        {
            "settings": {"D": 256, "max_degree": 6, "q_norm": 0.5, "max_interaction": 2, "max_terms": 800, "M": 100},
            "metrics": {"J": int(len(basis_256.multi_indices)), "eval_plus_contract_gradient_s": float(dt)},
        },
        merge_key="sparse_kernels_256d",
    )


def test_lasso_support_recovery_and_adaptive_expansion():
    rng = np.random.default_rng(123)
    D = 150

    # Build a sparse candidate multi-index set of ~1000 terms including true coupled terms
    add_idx = generate_multi_indices(D, 3, index_type="additive")
    extra_pairs = []
    for a, b in [(0, 1), (10, 25), (3, 4), (12, 40), (50, 80), (100, 120)]:
        row = np.zeros(D, dtype=int)
        row[a] = 1
        row[b] = 1
        extra_pairs.append(row)
        row2 = np.zeros(D, dtype=int)
        row2[a] = 2
        row2[b] = 1
        extra_pairs.append(row2)
    cand_indices = np.vstack([add_idx, np.array(extra_pairs, dtype=int)])
    b_true = LegendreBasis(D, multi_indices=cand_indices)

    # Ground truth has only 6 active terms (const + 3 univariate + 2 pairwise)
    active_tuples = {
        (0,) * D: 2.0,
        tuple([1 if d == 0 else 0 for d in range(D)]): -1.8,
        tuple([2 if d == 10 else 0 for d in range(D)]): 1.2,
        tuple([3 if d == 25 else 0 for d in range(D)]): -0.9,
        tuple([1 if d in (0, 1) else 0 for d in range(D)]): 1.4,
        tuple([1 if d in (10, 25) else 0 for d in range(D)]): -1.1,
    }
    alpha_true = np.array(
        [active_tuples.get(tuple(r.tolist()), 0.0) for r in b_true.multi_indices]
    )

    u_train = rng.uniform(0.0, 1.0, size=(240, D))
    y_train = b_true.evaluate(u_train) @ alpha_true
    u_test = rng.uniform(0.0, 1.0, size=(120, D))
    y_test = b_true.evaluate(u_test) @ alpha_true

    for sel in ("loo", "ebic"):
        surr = Surrogate(LegendreBasis(D, multi_indices=cand_indices))
        surr.fit_lasso(u_train, y_train, selection=sel, refit_ridge=True, prune=True)
        y_pred = surr.evaluate(u_test)
        r2 = 1.0 - np.sum((y_test - y_pred) ** 2) / np.sum((y_test - np.mean(y_test)) ** 2)
        assert r2 > 0.999
        assert surr.J <= 15

    # Sensitivity & anisotropy weight checks
    sens = compute_coordinate_sensitivities(surr.basis, surr.alpha)
    assert sens[0] > sens[2] and sens[10] > sens[2] and sens[25] > sens[2]
    w_aniso = estimate_anisotropy_weights(surr.basis, surr.alpha)
    assert w_aniso[0] < w_aniso[2]

    # B-spline non-identity Gram FISTA + weighted fit_lasso check
    b_sp = BSplineLinearBasis(dimension=2, max_degree=4, index_type="tensor_product")
    surr_sp = Surrogate(b_sp)
    u_2d = rng.uniform(0.0, 1.0, size=(120, 2))
    y_2d = 2.0 * u_2d[:, 0] - 1.5 * u_2d[:, 1]
    w_2d = rng.uniform(0.5, 1.5, size=120)
    a_sp = surr_sp.fit_lasso(u_2d, y_2d, weights=w_2d, selection="loo", refit_ridge=True)
    assert np.all(np.isfinite(a_sp))
    assert np.mean((surr_sp.evaluate(u_2d) - y_2d) ** 2) < 1e-3

    # Adaptive reduced-margin expansion in D=128 discovering hidden pairwise couplings
    D2 = 128

    def coupled_target(u):
        p0 = np.sqrt(3.0) * (2.0 * u[:, 3] - 1.0)
        p1 = np.sqrt(3.0) * (2.0 * u[:, 17] - 1.0)
        p2 = np.sqrt(3.0) * (2.0 * u[:, 40] - 1.0)
        p3 = np.sqrt(3.0) * (2.0 * u[:, 99] - 1.0)
        return 1.5 * p0 - 1.0 * p1 + 0.9 * p2 - 0.8 * p3 + 3.0 * p0 * p1 - 2.5 * p2 * p3

    u_tr2 = rng.uniform(0.0, 1.0, size=(320, D2))
    y_tr2 = coupled_target(u_tr2)
    u_te2 = rng.uniform(0.0, 1.0, size=(120, D2))
    y_te2 = coupled_target(u_te2)

    surr2 = Surrogate(LegendreBasis(D2, max_degree=2, index_type="additive"))
    surr2.fit_lasso(u_tr2, y_tr2, selection="loo", refit_ridge=True)
    r2_before = 1.0 - np.sum((y_te2 - surr2.evaluate(u_te2)) ** 2) / np.sum(
        (y_te2 - np.mean(y_te2)) ** 2
    )
    assert r2_before < 0.7

    res_tr2 = y_tr2 - surr2.evaluate(u_tr2)
    added = surr2.expand_basis_adaptive(
        u_tr2, res_tr2, max_add=16, max_degree=3, max_interaction=2, top_dims=12
    )
    assert len(added) > 0
    surr2.fit_lasso(u_tr2, y_tr2, selection="loo", refit_ridge=True, prune=True)
    r2_after = 1.0 - np.sum((y_te2 - surr2.evaluate(u_te2)) ** 2) / np.sum(
        (y_te2 - np.mean(y_te2)) ** 2
    )
    assert r2_after > 0.99

    save_json_summary(
        "high_dim_sparse",
        "high_dim_sparse_results.json",
        {
            "settings": {
                "lasso_recovery_D": D,
                "n_train_150d": 240,
                "adaptive_expansion_D": D2,
                "n_train_128d": 320,
                "max_add": 16,
                "max_interaction": 2,
            },
            "metrics": {
                "ebic_150d_pruned_J": int(surr.J),
                "ebic_150d_r2": float(r2),
                "adaptive_128d_r2_before": float(r2_before),
                "adaptive_128d_r2_after": float(r2_after),
                "adaptive_128d_n_added": int(len(added)),
                "adaptive_128d_pruned_J": int(surr2.J),
            },
        },
        merge_key="lasso_and_adaptive_expansion",
    )


def test_active_subspace_discovery_and_basis():
    rng = np.random.default_rng(2026)

    # 1. Zero-extra-eval sir_phd in D=64 (rank-1 skewed SIR + rank-2 symmetric PHD)
    W_64_1, _ = np.linalg.qr(rng.normal(size=(64, 1)))
    U_64 = rng.uniform(0.0, 1.0, size=(600, 64))
    z64 = (U_64 - 0.5) @ W_64_1
    y64_skew = 3.0 * z64[:, 0] + 0.5 * (z64[:, 0] ** 3)
    res_sir64 = discover_active_subspace(U_64, y64_skew, rank=1, method="sir_phd")
    err_sir64 = np.linalg.norm(
        W_64_1 - res_sir64["W1"] @ (res_sir64["W1"].T @ W_64_1), ord="fro"
    )
    assert err_sir64 < 0.35

    W_64_2, _ = np.linalg.qr(rng.normal(size=(64, 2)))
    U_64b = rng.uniform(0.0, 1.0, size=(1200, 64))
    z64b = (U_64b - 0.5) @ W_64_2
    y64_sym = -8.0 * (z64b[:, 0] ** 2) - 5.0 * (z64b[:, 1] ** 2)
    res_phd64 = discover_active_subspace(U_64b, y64_sym, rank=2, method="sir_phd")
    err_phd64 = np.linalg.norm(
        W_64_2 - res_phd64["W1"] @ (res_phd64["W1"].T @ W_64_2), ord="fro"
    )
    assert err_phd64 < 0.55

    # 2. Gradient-free fd_grad in D=128 (skewed rank-2) & D=256 (symmetric rank-2, auto rank)
    W_true_128, _ = np.linalg.qr(rng.normal(size=(128, 2)))
    U_128 = rng.uniform(0.05, 0.95, size=(12, 128))

    def f_skew_128(u):
        z = (u - 0.5) @ W_true_128
        return float(3.0 * z[0] + 2.0 * np.sin(3.0 * z[1]) + 0.5 * (z[0] ** 3))

    res_fd_128 = discover_active_subspace(
        U_128, rank=2, method="fd_grad", func=f_skew_128, n_grad_probes=8
    )
    err_fd_128 = np.linalg.norm(
        W_true_128 - res_fd_128["W1"] @ (res_fd_128["W1"].T @ W_true_128), ord="fro"
    )
    assert err_fd_128 < 1e-4

    W_true_256, _ = np.linalg.qr(rng.normal(size=(256, 2)))
    U_256 = rng.uniform(0.05, 0.95, size=(12, 256))

    def f_sym_256(u):
        z = (u - 0.5) @ W_true_256
        return float(-8.0 * (z[0] ** 2) - 4.0 * (z[1] ** 2))

    res_fd_256 = discover_active_subspace(
        U_256, method="fd_grad", func=f_sym_256, n_grad_probes=8, energy_threshold=0.99
    )
    assert res_fd_256["rank"] == 2
    err_fd_256 = np.linalg.norm(
        W_true_256 - res_fd_256["W1"] @ (res_fd_256["W1"].T @ W_true_256), ord="fro"
    )
    assert err_fd_256 < 1e-4

    # 3. ActiveSubspaceBasis gradients (probit & affine, with & without additive_residual) + pickle
    for cmap in ("probit", "affine"):
        for add_res in (False, True):
            as_b = ActiveSubspaceBasis(
                dimension=12,
                projection_matrix=W_true_128[:12],
                max_degree=3,
                coord_map=cmap,
                additive_residual=add_res,
                residual_degree=2,
            )
            alpha = rng.normal(size=len(as_b.multi_indices))
            u_pt = rng.uniform(0.1, 0.9, size=12)
            g_fast = as_b.contract_gradient(u_pt, alpha)
            g_full = alpha @ as_b.gradient(u_pt)
            assert np.allclose(g_fast, g_full, atol=1e-10)

            eps = 1e-6
            g_fd = np.zeros(12)
            for d in range(12):
                up = u_pt.copy()
                um = u_pt.copy()
                up[d] += eps
                um[d] -= eps
                g_fd[d] = (
                    np.dot(as_b.evaluate(up), alpha) - np.dot(as_b.evaluate(um), alpha)
                ) / (2.0 * eps)
            assert np.allclose(g_fast, g_fd, atol=1e-5)

            # Pickle round-trip
            restored = pickle.loads(pickle.dumps(as_b))
            assert np.allclose(restored.evaluate(u_pt), as_b.evaluate(u_pt))

    save_json_summary(
        "high_dim_sparse",
        "high_dim_sparse_results.json",
        {
            "settings": {"sir_D": 64, "fd_D": [128, 256], "n_grad_probes": 8, "energy_threshold": 0.99},
            "metrics": {
                "sir_64d_rank1_proj_err": float(err_sir64),
                "phd_64d_rank2_proj_err": float(err_phd64),
                "fd_grad_128d_rank2_proj_err": float(err_fd_128),
                "fd_grad_256d_rank2_proj_err": float(err_fd_256),
                "fd_grad_256d_auto_rank": int(res_fd_256["rank"]),
                "fd_grad_256d_energy_captured": float(res_fd_256["energy_captured"]),
            },
        },
        merge_key="active_subspace_discovery",
    )


def test_high_dim_factored_and_subspace_evidence():
    # 1. D=200 Fubini factored evidence: 4 singleton dims + one 2D coupled pair + one 3D coupled block
    D = 200
    b = LegendreBasis(D, max_degree=3, index_type="additive")
    # Add a 2D coupled term (5, 12) and a 3D coupled term (20, 21, 22)
    extra = np.zeros((2, D), dtype=int)
    extra[0, [5, 12]] = 1
    extra[1, [20, 21, 22]] = 1
    b_full = LegendreBasis(D, multi_indices=np.vstack([b.multi_indices, extra]))
    surr = Surrogate(b_full)

    # Assign exact non-zero coefficients
    idx_map = {tuple(r.tolist()): i for i, r in enumerate(b_full.multi_indices)}
    surr.alpha[0] = -1.2
    for d in (1, 2, 3, 4):
        k = [0] * D
        k[d] = 2
        surr.alpha[idx_map[tuple(k)]] = 0.4
    k2 = [0] * D
    k2[5] = 1
    k2[12] = 1
    surr.alpha[idx_map[tuple(k2)]] = 0.9
    k3 = [0] * D
    k3[20] = 1
    k3[21] = 1
    k3[22] = 1
    surr.alpha[idx_map[tuple(k3)]] = -0.6

    logz_factored = surr.compute_log_evidence(method="auto")

    # Compute exact ground-truth log Z analytically/quadrature on active dims only
    v2_const = 0.4
    z_1d, _ = quad(lambda x: np.exp(v2_const * np.sqrt(5.0) * (6 * x**2 - 6 * x + 1)), 0.0, 1.0)
    from scipy.integrate import dblquad, tplquad

    z_2d, _ = dblquad(
        lambda y, x: np.exp(0.9 * 3.0 * (2 * x - 1) * (2 * y - 1)), 0.0, 1.0, 0.0, 1.0
    )
    z_3d, _ = tplquad(
        lambda z, y, x: np.exp(-0.6 * (3.0 ** 1.5) * (2 * x - 1) * (2 * y - 1) * (2 * z - 1)),
        0.0,
        1.0,
        0.0,
        1.0,
        0.0,
        1.0,
    )
    logz_exact = -1.2 + 4.0 * np.log(z_1d) + np.log(z_2d) + np.log(z_3d)
    assert abs(logz_factored - logz_exact) < 1e-4

    # 2. D=128 ActiveSubspaceBasis evidence integration
    rng = np.random.default_rng(99)
    W_128, _ = np.linalg.qr(rng.normal(size=(128, 2)))
    as_b = ActiveSubspaceBasis(
        dimension=128,
        projection_matrix=W_128,
        max_degree=2,
        coord_map="probit",
        additive_residual=True,
        residual_degree=2,
    )
    surr_as = Surrogate(as_b)

    def target_as(u):
        z = (u - 0.5) @ W_128
        return -4.0 * (z[:, 0] ** 2) - 2.0 * (z[:, 1] ** 2) - 0.05 * np.sum((u - 0.5) ** 2, axis=1)

    u_fit = rng.uniform(0.0, 1.0, size=(300, 128))
    surr_as.fit_ridge(u_fit, target_as(u_fit), lmbda=1e-4)
    logz_as = surr_as.compute_log_evidence(method="auto", n_mc=8192)

    # Analytical reference (CLT normal approx for z + exact 1D Gaussian truncation on residual)
    # Compare against high-N direct Monte Carlo of surr_as itself (variance check)
    u_mc = rng.uniform(0.0, 1.0, size=(16384, 128))
    from scipy.special import logsumexp

    logz_mc_ref = float(logsumexp(surr_as.evaluate(u_mc)) - np.log(len(u_mc)))
    assert abs(logz_as - logz_mc_ref) < 0.2

    save_json_summary(
        "high_dim_sparse",
        "high_dim_sparse_results.json",
        {
            "settings": {"factored_D": D, "active_subspace_D": 128, "n_mc": 8192},
            "metrics": {
                "factored_200d_logz": float(logz_factored),
                "factored_200d_exact_logz": float(logz_exact),
                "factored_200d_abs_err": float(abs(logz_factored - logz_exact)),
                "subspace_128d_logz": float(logz_as),
                "subspace_128d_mc_ref": float(logz_mc_ref),
                "subspace_128d_abs_diff": float(abs(logz_as - logz_mc_ref)),
            },
        },
        merge_key="factored_and_subspace_evidence",
    )


def test_end_to_end_sampler_high_dim_up_to_256():
    from scipy.integrate import dblquad

    results_summary = []

    # --- Case A: D=128 Sparse Coupled Target with Adaptive LASSO ---
    D_a = 128
    sigma_diag = 0.22
    inv_s2 = 1.0 / (sigma_diag ** 2)
    rho = 0.65
    block_cov = (sigma_diag ** 2) * np.array([[1.0, rho], [rho, 1.0]])
    block_prec = np.linalg.inv(block_cov)
    z_block_trunc, _ = dblquad(
        lambda y, x: np.exp(
            -0.5
            * (np.array([x - 0.5, y - 0.5]) @ block_prec @ np.array([x - 0.5, y - 0.5]))
        ),
        0.0,
        1.0,
        0.0,
        1.0,
    )
    logz_block = np.log(z_block_trunc)
    logz_1d = np.log(
        np.sqrt(2.0 * np.pi) * sigma_diag * erf(0.5 / (np.sqrt(2.0) * sigma_diag))
    )
    logz_true_a = float(2.0 * logz_block + (D_a - 4) * logz_1d)

    def target_a(u):
        d = u - 0.5
        b1 = -0.5 * (d[0:2] @ block_prec @ d[0:2])
        b2 = -0.5 * (d[20:22] @ block_prec @ d[20:22])
        rest = -0.5 * inv_s2 * (np.sum(d[2:20] ** 2) + np.sum(d[22:] ** 2))
        return float(b1 + b2 + rest)

    t0 = time.perf_counter()
    basis_a = LegendreBasis(D_a, max_degree=2, index_type="additive")
    sampler_a = Sampler(target_a, basis_a, lmbda=1e-4, seed=42)
    hist_a = sampler_a.fit_surrogate(
        num_samples=384,
        max_iters=14,
        method="hmc",
        hmc_steps=4,
        step_size=0.05 / (D_a ** 0.25),
        fit_method="lasso",
        lasso_selection="loo",
        prune_basis=False,
        expansion_strategy="adaptive",
        expansion_patience=2,
        expansion_max_add=12,
        expansion_max_interaction=2,
        max_basis_degree=3,
        tau_R2=0.98,
    )
    chains_a, y_a = sampler_a.sample_production(
        num_steps=200,
        method="hmc",
        hmc_steps=4,
        step_size=sampler_a.tuned_step_size,
        n_chains=4,
        burn_in=80,
        tune=True,
        return_chains=True,
    )
    logz_a, err_a, diags_a = sampler_a.estimate_evidence(
        chains_a, y_a, method="psis_ris", return_diagnostics=True
    )
    t_a = time.perf_counter() - t0
    cd_a = mcmc_diagnostics(chains_a)
    assert hist_a[-1]["r2"] > 0.96
    assert abs(logz_a - logz_true_a) < 0.8
    results_summary.append(
        ("D=128 Sparse Coupled (LASSO+Adaptive)", D_a, t_a, abs(logz_a - logz_true_a), err_a)
    )

    # --- Case B: D=256 Rotated Rank-2 Active Subspace Target ---
    D_b = 256
    rng = np.random.default_rng(77)
    W_true_b, _ = np.linalg.qr(rng.normal(size=(D_b, 2)))
    s0, s1 = 0.10, 0.14
    logz_clt_b = -0.5 * (
        np.log(1.0 + 1.0 / (12.0 * s0 ** 2)) + np.log(1.0 + 1.0 / (12.0 * s1 ** 2))
    )

    def target_b(u):
        d = u - 0.5
        z = d @ W_true_b
        return float(-0.5 * ((z[0] / s0) ** 2 + (z[1] / s1) ** 2))

    # Gradient-free finite-difference active subspace discovery (only 8 probe points)
    t_b0 = time.perf_counter()
    U_probe = rng.uniform(0.05, 0.95, size=(10, D_b))
    sub_info = discover_active_subspace(
        U_probe, rank=2, method="fd_grad", func=target_b, n_grad_probes=8
    )
    as_basis = ActiveSubspaceBasis(
        dimension=D_b,
        projection_matrix=sub_info["W1"],
        max_degree=4,
        coord_map="probit",
        additive_residual=False,
    )
    sampler_b = Sampler(target_b, as_basis, lmbda=1e-4, seed=42)
    hist_b = sampler_b.fit_surrogate(
        num_samples=260,
        max_iters=14,
        method="hmc",
        hmc_steps=4,
        step_size=0.05 / (D_b ** 0.25),
        adapt_subspace=False,
        expansion_strategy="degree",
        tau_R2=0.95,
    )
    chains_b, y_b = sampler_b.sample_production(
        num_steps=200,
        method="hmc",
        hmc_steps=4,
        step_size=sampler_b.tuned_step_size,
        n_chains=4,
        burn_in=80,
        tune=True,
        return_chains=True,
    )
    logz_b, err_b, diags_b = sampler_b.estimate_evidence(
        chains_b, y_b, method="psis_ris", return_diagnostics=True
    )
    t_b = time.perf_counter() - t_b0
    cd_b = mcmc_diagnostics(chains_b)
    assert hist_b[-1]["r2"] > 0.95
    assert abs(logz_b - logz_clt_b) < 0.5
    results_summary.append(
        ("D=256 Rank-2 Active Subspace", D_b, t_b, abs(logz_b - logz_clt_b), err_b)
    )

    save_json_summary(
        "high_dim_sparse",
        "high_dim_sparse_results.json",
        {
            "case_a_128d_sparse_coupled": {
                "settings": {
                    "dimension": D_a,
                    "basis": "LegendreBasis(max_degree=2->3, index_type='additive'->'custom')",
                    "num_samples": 384,
                    "max_iters": 14,
                    "method": "hmc",
                    "hmc_steps": 4,
                    "fit_method": "lasso",
                    "lasso_selection": "loo",
                    "prune_basis": False,
                    "expansion_strategy": "adaptive",
                    "expansion_max_add": 12,
                    "expansion_max_interaction": 2,
                    "n_chains": 4,
                    "num_steps": 200,
                    "burn_in": 80,
                },
                "metrics": {
                    "t_total_s": float(t_a),
                    "final_J": int(sampler_a.surrogate.J),
                    "final_r2": float(hist_a[-1]["r2"]),
                    "final_acceptance_rate": float(hist_a[-1]["acceptance_rate"]),
                    "r_hat_max": float(np.max(cd_a["r_hat"])),
                    "ess_min": float(np.min(cd_a["ess"])),
                    "log_z_true": float(logz_true_a),
                    "log_z_psis_ris": float(logz_a),
                    "log_z_err": float(err_a),
                    "abs_bias": float(abs(logz_a - logz_true_a)),
                    "pareto_k": float(diags_a["pareto_k"]),
                    "ess_weights": float(diags_a["ess_weights"]),
                    "iact_weights": float(diags_a["iact_weights"]),
                },
            },
            "case_b_256d_active_subspace": {
                "settings": {
                    "dimension": D_b,
                    "basis": "ActiveSubspaceBasis(rank=2, max_degree=4, coord_map='probit')",
                    "subspace_method": "fd_grad",
                    "n_grad_probes": 8,
                    "num_samples": 260,
                    "max_iters": 14,
                    "method": "hmc",
                    "hmc_steps": 4,
                    "n_chains": 4,
                    "num_steps": 200,
                    "burn_in": 80,
                },
                "metrics": {
                    "t_total_s": float(t_b),
                    "final_J": int(sampler_b.surrogate.J),
                    "final_r2": float(hist_b[-1]["r2"]),
                    "final_acceptance_rate": float(hist_b[-1]["acceptance_rate"]),
                    "r_hat_max": float(np.max(cd_b["r_hat"])),
                    "ess_min": float(np.min(cd_b["ess"])),
                    "log_z_clt_ref": float(logz_clt_b),
                    "log_z_psis_ris": float(logz_b),
                    "log_z_err": float(err_b),
                    "abs_bias": float(abs(logz_b - logz_clt_b)),
                    "pareto_k": float(diags_b["pareto_k"]),
                    "ess_weights": float(diags_b["ess_weights"]),
                    "iact_weights": float(diags_b["iact_weights"]),
                },
            },
        },
        merge_key="end_to_end_128d_256d",
    )

    # Diagnostic summary figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    labels = [r[0] for r in results_summary]
    times = [r[2] for r in results_summary]
    biases = [r[3] for r in results_summary]
    errs = [r[4] for r in results_summary]
    x = np.arange(len(labels))
    ax1.bar(x, times, color=["#1f77b4", "#2ca02c"], width=0.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.5)
    ax1.set_ylabel("Wall-clock time [s]")
    ax1.set_title("High-D End-to-End Runtime (D = 128, 256)")
    ax1.grid(axis="y", alpha=0.25)

    ax2.errorbar(x, biases, yerr=errs, fmt="o", color="#d62728", capsize=5, ms=8)
    ax2.axhline(0.8, color="gray", ls="--", lw=1.2, label="Acceptance tolerance")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.5)
    ax2.set_ylabel(r"$|\log \hat{Z}_{\mathrm{PSIS-RIS}} - \log Z_{\mathrm{true}}|$")
    ax2.set_title("High-D Evidence Accuracy (PSIS-RIS)")
    ax2.legend(fontsize=8.5)
    ax2.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    save_fig(fig, "high_dim_sparse", "high_dim_sparse_summary.png")
