from abc import ABC, abstractmethod
import itertools
import math
import warnings
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.special import logsumexp, roots_legendre
from scipy.stats import qmc


def _log_cosh(r):
    """Overflow-safe computation of log(cosh(r)) for any real r."""
    r = abs(float(r))
    return r + np.log1p(np.exp(-2.0 * r)) - np.log(2.0)


def _apply_soft_floor_and_weights(
    target_vals,
    weights=None,
    clip_range=None,
    soft_scale=1.0,
    bulk_weight_gamma=0.0,
    bulk_weight_floor=0.1,
    return_info=False,
):
    """
    Apply an optional C^infinity soft lower floor and mild bulk-emphasizing
    regression weights to protect polynomial surrogates from extreme negative
    log-likelihood outliers without distorting the posterior bulk.

    Note: Exact MH acceptance and evidence debiasing always use raw unfloored
    log-likelihood values.
    """
    y = np.asarray(target_vals, dtype=float)
    w = None if weights is None else np.asarray(weights, dtype=float).copy()
    floor_active = False
    y_floor_val = None
    if len(y) == 0:
        if return_info:
            return y, w, {"soft_floor_active": False, "y_floor": None}
        return y, w

    y_eff = y
    if clip_range is not None:
        clip_r = float(clip_range)
        y_max = float(np.max(y))
        y_min = float(np.min(y))
        if clip_r > 0.0 and (y_max - y_min) > clip_r:
            y_floor = y_max - clip_r
            y_floor_val = float(y_floor)
            floor_active = True
            s = max(float(soft_scale), 1e-6)
            # Smooth C^infty lower floor approximating max(y, y_floor):
            #   y >> y_floor -> y,   y << y_floor -> y_floor.
            y_eff = y_floor + s * np.logaddexp(0.0, (y - y_floor) / s)

    gamma = float(bulk_weight_gamma)
    if gamma > 0.0:
        eps0 = float(np.clip(bulk_weight_floor, 0.0, 1.0))
        y_eff_max = float(np.max(y_eff))
        bw = eps0 + (1.0 - eps0) * np.exp(
            np.clip(gamma * (y_eff - y_eff_max), -50.0, 0.0)
        )
        w = bw if w is None else (w * bw)

    if return_info:
        return y_eff, w, {"soft_floor_active": floor_active, "y_floor": y_floor_val}
    return y_eff, w


def _clenshaw_curtis_1d(level):
    """
    Nested 1D Clenshaw-Curtis nodes and weights on [0, 1] for level >= 1.
    Level 1 has 1 midpoint; level l >= 2 has 2^(l - 1) + 1 Chebyshev extrema.
    """
    if level <= 1:
        return np.array([0.5], dtype=float), np.array([1.0], dtype=float)
    n = 2 ** (level - 1)
    j = np.arange(n + 1, dtype=float)
    nodes = 0.5 * (1.0 - np.cos(np.pi * j / n))
    theta = np.pi * j / n
    w = np.zeros(n + 1, dtype=float)
    v = np.ones(n - 1, dtype=float)
    for k in range(1, n // 2 + 1):
        b = 1.0 if 2 * k == n else 2.0
        v -= b * np.cos(2.0 * k * theta[1:-1]) / (4.0 * k * k - 1.0)
    w[0] = 1.0 / (n * n - 1.0) if n % 2 == 0 else 1.0 / (n * n)
    w[n] = w[0]
    w[1:-1] = 2.0 * v / n
    return nodes, 0.5 * w


def _build_smolyak_grid(dimension, level):
    """
    Build an isotropic Smolyak sparse grid on [0, 1]^d at accuracy level >= 1
    using nested 1D Clenshaw-Curtis rules.
    """
    d = int(dimension)
    level = max(1, int(level))
    if d == 1:
        nodes_1d, wts_1d = _clenshaw_curtis_1d(level)
        return nodes_1d[:, np.newaxis], wts_1d

    q_min = max(d, level)
    q_max = d + level - 1
    rules = {lvl: _clenshaw_curtis_1d(lvl) for lvl in range(1, level + 1)}
    point_weights = {}

    def _gen_indices(dim_left, sum_min, sum_max):
        if dim_left == 1:
            for v in range(max(1, sum_min), min(level, sum_max) + 1):
                yield (v,)
            return
        upper = min(level, sum_max - (dim_left - 1))
        for v in range(1, upper + 1):
            for rest in _gen_indices(dim_left - 1, sum_min - v, sum_max - v):
                yield (v,) + rest

    for idx in _gen_indices(d, q_min, q_max):
        s = sum(idx)
        coef = ((-1) ** (q_max - s)) * math.comb(d - 1, q_max - s)
        if coef == 0:
            continue
        grids_1d = [rules[lvl][0] for lvl in idx]
        wts_1d = [rules[lvl][1] for lvl in idx]
        for pt_tuple, wt_tuple in zip(
            itertools.product(*grids_1d), itertools.product(*wts_1d)
        ):
            key = tuple(np.round(pt_tuple, 14))
            point_weights[key] = point_weights.get(key, 0.0) + coef * math.prod(
                wt_tuple
            )

    pts = []
    wts = []
    for k, w in point_weights.items():
        if abs(w) > 1e-15:
            pts.append(k)
            wts.append(w)
    return np.array(pts, dtype=float), np.array(wts, dtype=float)


class BaseSurrogate(ABC):
    """
    Abstract interface for surrogate log-density models on [0, 1]^N.
    """

    supports_basis_expansion = False
    is_normalized_density = False

    @abstractmethod
    def evaluate(self, u, pool=None):
        """Evaluate the surrogate log-density at points u."""

    @abstractmethod
    def gradient(self, u, pool=None):
        """Evaluate the gradient of the surrogate log-density at points u."""

    @abstractmethod
    def fit_initial(self, u_points, target_vals, pool=None):
        """Perform initial k=0 surrogate fit on uniform points."""

    @abstractmethod
    def fit_step(self, u_points, target_vals, weights=None, pool=None, **kwargs):
        """Update the surrogate during adaptation iteration k >= 1."""

    @abstractmethod
    def compute_log_evidence(self, method="auto", return_err=False, **kwargs):
        """Estimate surrogate log-evidence log(Z_tilde) (optionally with SE)."""

    @abstractmethod
    def get_snapshot(self):
        """Return a picklable snapshot for worker processes."""

    def compute_evidence(self, method="auto", **kwargs):
        """Compute the surrogate evidence Z = exp(compute_log_evidence(...))."""
        return float(np.exp(self.compute_log_evidence(method=method, **kwargs)))


class Surrogate(BaseSurrogate):
    """
    Surrogate model for target log-density reconstruction on [0, 1]^N
    using an orthogonal basis projection.
    """

    supports_basis_expansion = True
    is_normalized_density = False

    def __init__(self, basis):
        """
        Initialize the Surrogate model.

        Parameters:
            basis (OrthonormalBasis): The orthonormal basis function object.
        """
        self.basis = basis
        self.dimension = basis.dimension
        self.J = len(basis.multi_indices)
        self.alpha = np.zeros(self.J, dtype=float)
        self._last_max_surr_val = None
        self._last_soft_floor_active = False
        self._last_y_floor = None

    def _record_max_surr_val(self, vals):
        """Track maximum surrogate value observed on integration nodes (0 extra evals)."""
        arr = np.asarray(vals, dtype=float)
        finite = arr[np.isfinite(arr)]
        if finite.size == 0:
            return
        cur_max = float(np.max(finite))
        prev = getattr(self, "_last_max_surr_val", None)
        if prev is None or cur_max > prev:
            self._last_max_surr_val = cur_max

    def fit_initial(self, u_points, target_vals, pool=None):
        """Initial k=0 L2 projection onto the basis."""
        return self.project(u_points, target_vals, pool=pool)

    def fit_step(
        self,
        u_points,
        target_vals,
        weights=None,
        pool=None,
        fit_method="ridge",
        lmbda=1e-6,
        **lasso_kwargs,
    ):
        """Update basis coefficients via Ridge or LASSO/Elastic-Net."""
        if str(fit_method).lower() == "ridge":
            return self.fit_ridge(
                u_points, target_vals, lmbda=lmbda, weights=weights, pool=pool
            )
        return self.fit_lasso(
            u_points,
            target_vals,
            lmbda_l2=lmbda,
            weights=weights,
            pool=pool,
            **lasso_kwargs,
        )

    def get_snapshot(self):
        """Return `(basis, alpha)` snapshot for worker processes."""
        return (self.basis, self.alpha)

    def expand_basis(self, degree_increment=1):
        from .basis import SimplexLinearBasis
        from .subspace import ActiveSubspaceBasis

        if isinstance(self.basis, SimplexLinearBasis):
            raise TypeError(
                "SimplexLinearBasis does not support degree-based expansion; "
                "use add_node()/add_nodes() and update_basis() instead."
            )

        if isinstance(self.basis, ActiveSubspaceBasis):
            old_sub = self.basis.sub_basis
            new_sub_deg = old_sub.max_degree + degree_increment
            sub_kwargs = {
                "dimension": old_sub.dimension,
                "max_degree": new_sub_deg,
                "index_type": old_sub.index_type,
            }
            if old_sub.index_type == "hyperbolic_cross":
                sub_kwargs.update(
                    {
                        "q_norm": old_sub.q_norm,
                        "anisotropy_weights": old_sub.anisotropy_weights,
                        "max_interaction": old_sub.max_interaction,
                        "max_terms": old_sub.max_terms,
                    }
                )
            new_sub = old_sub.__class__(**sub_kwargs)
            new_basis = ActiveSubspaceBasis(
                dimension=self.dimension,
                projection_matrix=self.basis.W1,
                sub_basis=new_sub,
                coord_map=self.basis.coord_map,
                center=self.basis.center,
                scale=self.basis.scale,
                additive_residual=self.basis.additive_residual,
                residual_degree=self.basis.residual_degree,
                residual_basis_cls=self.basis.residual_basis_cls,
            )

            old_sub_dict = {
                tuple(idx): coef
                for idx, coef in zip(
                    old_sub.multi_indices, self.alpha[: self.basis.J_sub]
                )
            }
            new_alpha = np.zeros(len(new_basis.multi_indices), dtype=float)
            for i, idx in enumerate(new_sub.multi_indices):
                t = tuple(idx)
                if t in old_sub_dict:
                    new_alpha[i] = old_sub_dict[t]
            if new_basis.J_res > 0 and self.basis.J_res > 0:
                new_alpha[new_basis.J_sub :] = self.alpha[self.basis.J_sub :]

            self.basis = new_basis
            self.dimension = new_basis.dimension
            self.J = len(new_basis.multi_indices)
            if hasattr(self, "_interaction_tensor_cached"):
                delattr(self, "_interaction_tensor_cached")
            self.alpha = new_alpha
            return

        if getattr(self.basis, "index_type", None) == "custom":
            raise TypeError(
                "Custom multi-index basis does not support uniform degree expansion; "
                "use expand_basis_adaptive() or update_basis() instead."
            )

        old_max_deg = self.basis.max_degree
        new_max_deg = old_max_deg + degree_increment

        basis_kwargs = {
            "dimension": self.dimension,
            "max_degree": new_max_deg,
            "index_type": self.basis.index_type,
        }
        if self.basis.index_type == "hyperbolic_cross":
            basis_kwargs.update(
                {
                    "q_norm": getattr(self.basis, "q_norm", 0.5),
                    "anisotropy_weights": getattr(
                        self.basis, "anisotropy_weights", None
                    ),
                    "max_interaction": getattr(self.basis, "max_interaction", None),
                    "max_terms": getattr(self.basis, "max_terms", None),
                }
            )

        if hasattr(self.basis, "family_names"):
            basis_kwargs["families"] = list(self.basis.family_names)

        new_basis = self.basis.__class__(**basis_kwargs)
        self.update_basis(new_basis)

    def update_basis(self, new_basis):
        """
        Update the basis and map the existing coefficients alpha to the new multi-indices.
        Newly introduced terms are initialized to zero.

        Parameters:
            new_basis (OrthonormalBasis): The new basis function object.
        """
        old_dict = {
            tuple(idx): coef for idx, coef in zip(self.basis.multi_indices, self.alpha)
        }

        self.basis = new_basis
        self.dimension = new_basis.dimension
        self.J = len(new_basis.multi_indices)

        # Invalidate cached interaction tensor
        if hasattr(self, "_interaction_tensor_cached"):
            delattr(self, "_interaction_tensor_cached")

        new_alpha = np.zeros(self.J, dtype=float)
        for i, idx in enumerate(new_basis.multi_indices):
            idx_tuple = tuple(idx)
            if idx_tuple in old_dict:
                new_alpha[i] = old_dict[idx_tuple]

        self.alpha = new_alpha

    def fit_mcmc(self, u_samples, target_vals, pool=None):
        """
        Estimate coefficients using direct MCMC/Monte Carlo integration on samples.

        alpha_i = (1 / N) * sum_{m=1}^N target_vals_m * Phi_i(u_m)

        Parameters:
            u_samples (array-like): Samples in [0, 1]^N of shape (M, N).
            target_vals (array-like): Exact target values of shape (M,).
            pool (multiprocessing.Pool, optional): Pre-existing pool for parallel evaluation.

        Returns:
            numpy.ndarray: The updated coefficients alpha.
        """
        u_samples = np.asarray(u_samples, dtype=float)
        target_vals = np.asarray(target_vals, dtype=float)

        M, N = u_samples.shape
        if N != self.dimension:
            raise ValueError(
                f"Points dimension {N} does not match surrogate dimension {self.dimension}."
            )
        if len(target_vals) != M:
            raise ValueError("Size of target_vals must match the number of points.")

        Phi = self.basis.evaluate(u_samples, pool=pool)  # Shape (M, J)
        rhs = np.mean(target_vals[:, np.newaxis] * Phi, axis=0)
        G = self.basis.get_gram_matrix()
        self.alpha = np.linalg.solve(G, rhs)
        return self.alpha

    def project(self, u_points, target_vals, pool=None):
        """
        Project the target log-density onto the orthogonal basis functions
        using Monte Carlo integration (suitable for initial uniform points).

        Stores the computed coefficients in `self.alpha`.

        Parameters:
            u_points (array-like): Uniformly distributed points in [0, 1]^N of shape (M, N).
            target_vals (array-like): Exact target values of shape (M,).
            pool (multiprocessing.Pool, optional): Pre-existing pool for parallel evaluation.

        Returns:
            numpy.ndarray: The updated coefficients alpha.
        """
        return self.fit_mcmc(u_points, target_vals, pool=pool)

    def compute_interaction_tensor(self):
        r"""
        Compute the 3D interaction tensor T_ijk = \int \Phi_i \Phi_j \Phi_k du
        exactly, by exploiting 1D factorization and basis-specific exact quadrature.

        Returns:
            numpy.ndarray: Tensor of shape (J, J, J) where J is the number of basis functions.
        """
        if hasattr(self, "_interaction_tensor_cached"):
            return self._interaction_tensor_cached

        p = self.basis.max_degree
        nodes, weights = self.basis._get_exact_1d_quadrature()

        # 1. Compute 1D tensor t_abc for a,b,c in 0...max_degree
        t_1d = np.zeros((p + 1, p + 1, p + 1))
        # Pre-evaluate basis functions at quadrature nodes for speed
        phi_vals = np.zeros((p + 1, len(nodes)))
        for a in range(p + 1):
            val, _ = self.basis.eval_1d(nodes, a)
            phi_vals[a] = val

        for a in range(p + 1):
            for b in range(p + 1):
                for c in range(p + 1):
                    t_1d[a, b, c] = np.sum(
                        weights * phi_vals[a] * phi_vals[b] * phi_vals[c]
                    )

        # Clean numerical noise
        t_1d[np.abs(t_1d) < 1e-12] = 0.0

        # 2. Build ND tensor T_IJK
        J = len(self.basis.multi_indices)
        if self.dimension == 1:
            indices = np.array(self.basis.multi_indices)[:, 0]
            T_nd = t_1d[
                indices[:, None, None], indices[None, :, None], indices[None, None, :]
            ]
        else:
            T_nd = np.ones((J, J, J), dtype=float)
            indices = np.array(self.basis.multi_indices)
            for d in range(self.dimension):
                idx_d = indices[:, d]
                T_nd *= t_1d[
                    idx_d[:, None, None], idx_d[None, :, None], idx_d[None, None, :]
                ]

        self._interaction_tensor_cached = T_nd
        return T_nd

    def evaluate(self, u, pool=None):
        """
        Evaluate the surrogate log-density at points u.

        Parameters:
            u (array-like): Input coordinates of shape (M, N) or (N,).
            pool (multiprocessing.Pool, optional): Pre-existing pool for parallel evaluation.

        Returns:
            numpy.ndarray: Reconstructed log-density of shape (M,) or scalar.
        """
        u = np.asarray(u, dtype=float)
        single_point = u.ndim == 1

        Phi = self.basis.evaluate(u, pool=pool)
        res = np.dot(Phi, self.alpha)

        if single_point:
            return float(res)
        return res

    def gradient(self, u, pool=None):
        """
        Evaluate the analytical gradient of the surrogate log-density at points u.

        Parameters:
            u (array-like): Input coordinates of shape (M, N) or (N,).
            pool (multiprocessing.Pool, optional): Pre-existing pool for parallel evaluation.

        Returns:
            numpy.ndarray: Gradient of shape (M, N) or (N,).
        """
        u = np.asarray(u, dtype=float)
        if hasattr(self.basis, "contract_gradient"):
            return self.basis.contract_gradient(u, self.alpha, pool=pool)

        single_point = u.ndim == 1
        GradPhi = self.basis.gradient(u, pool=pool)  # Shape (M, J, N) or (J, N)

        if single_point:
            res = np.dot(self.alpha, GradPhi)
        else:
            res = np.einsum("j,mjn->mn", self.alpha, GradPhi)

        return res

    def fit_ridge(
        self,
        u_points,
        target_vals,
        lmbda=1e-6,
        weights=None,
        clip_range=None,
        soft_scale=1.0,
        bulk_weight_gamma=0.0,
        bulk_weight_floor=0.1,
        pool=None,
    ):
        """
        Fit the surrogate coefficients using discrete Ridge regression,
        optionally with importance weights to correct for non-uniform sampling
        and an optional C^infinity soft lower floor + bulk weighting to prevent
        Runge/Gibbs ringing from extreme negative log-likelihood outliers.

        Solves: (Φ^T W Φ + λG) α = Φ^T W y_eff

        Parameters:
            u_points (array-like): Points in [0, 1]^N of shape (M, N).
            target_vals (array-like): Exact target values of shape (M,).
            lmbda (float): Ridge regularization parameter.
            weights (array-like, optional): Importance weights of shape (M,).
                                            If None, all weights are equal (uniform sampling).
            clip_range (float, optional): If set and (y_max - y_min) > clip_range,
                soft-floors target values around y_max - clip_range for surrogate fitting.
            soft_scale (float): Smoothness scale s for the soft floor.
            bulk_weight_gamma (float): Mild bulk-weight decay rate >= 0 (0 disables).
            bulk_weight_floor (float): Minimum relative bulk weight in [0, 1].
            pool (multiprocessing.Pool, optional): Pre-existing pool for parallel evaluation.

        Returns:
            numpy.ndarray: The updated coefficients alpha.
        """
        u_points = np.asarray(u_points, dtype=float)
        target_vals = np.asarray(target_vals, dtype=float)

        M, N = u_points.shape
        if N != self.dimension:
            raise ValueError(
                f"Points dimension {N} does not match surrogate dimension {self.dimension}."
            )
        if len(target_vals) != M:
            raise ValueError("Size of target_vals must match the number of points.")

        if weights is not None and len(weights) != M:
            raise ValueError("Size of weights must match the number of points.")

        y_eff, w_eff, sf_info = _apply_soft_floor_and_weights(
            target_vals,
            weights=weights,
            clip_range=clip_range,
            soft_scale=soft_scale,
            bulk_weight_gamma=bulk_weight_gamma,
            bulk_weight_floor=bulk_weight_floor,
            return_info=True,
        )
        self._last_soft_floor_active = bool(sf_info["soft_floor_active"])
        self._last_y_floor = sf_info["y_floor"]

        Phi = self.basis.evaluate(u_points, pool=pool)  # Shape (M, J)
        G = self.basis.get_gram_matrix()

        if w_eff is not None:
            # Weighted normal equations: (Phi^T W Phi + lambda G) alpha = Phi^T W y_eff
            WPhi = w_eff[:, np.newaxis] * Phi  # (M, J)
            lhs = np.matmul(Phi.T, WPhi) + lmbda * G
            rhs = np.matmul(WPhi.T, y_eff)
        else:
            # Unweighted: (Phi^T Phi + lambda G) alpha = Phi^T y_eff
            lhs = np.matmul(Phi.T, Phi) + lmbda * G
            rhs = np.matmul(Phi.T, y_eff)

        # Prefer Cholesky solve for SPD normal equations; fall back gracefully
        # if numerical ill-conditioning makes lhs slightly indefinite.
        try:
            c_fac = cho_factor(lhs, lower=True, check_finite=False)
            self.alpha = cho_solve(c_fac, rhs, check_finite=False)
        except np.linalg.LinAlgError:
            self.alpha = np.linalg.solve(lhs, rhs)
        return self.alpha

    def fit_lasso(
        self,
        u_points,
        target_vals,
        lmbda_l1=None,
        lmbda_l2=1e-6,
        weights=None,
        selection="loo",
        n_lambdas=20,
        min_lambda_ratio=1e-4,
        refit_ridge=True,
        prune=False,
        prune_tol=1e-8,
        penalty_weights=None,
        ebic_gamma=0.5,
        clip_range=None,
        soft_scale=1.0,
        bulk_weight_gamma=0.0,
        bulk_weight_floor=0.1,
        pool=None,
    ):
        """
        Fit sparse surrogate coefficients via L1 / Elastic-Net regularization with
        optional automated path selection (LOO, EBIC, or k-fold CV), debiased Ridge
        refitting on the active support, and optional basis pruning.

        Parameters:
            u_points (array-like): Points in [0, 1]^N of shape (M, N).
            target_vals (array-like): Exact target values of shape (M,).
            lmbda_l1 (float or sequence, optional): Explicit L1 strength(s); if None,
                sweeps a log-spaced regularization path.
            lmbda_l2 (float): Ridge penalty strength (used for Elastic-Net & refit).
            weights (array-like, optional): Sample weights of shape (M,).
            selection (str): Model selection criterion ('loo', 'ebic', or 'kfold').
            n_lambdas (int): Number of grid points on automatic L1 path.
            min_lambda_ratio (float): Ratio lambda_min / lambda_max for path.
            refit_ridge (bool): Refit debiased Ridge on the selected active support.
            prune (bool): If True, remove pruned zero terms from basilar.multi_indices.
            prune_tol (float): Coefficient magnitude threshold for pruning.
            penalty_weights (array-like, optional): Per-term L1 multipliers (J,).
            ebic_gamma (float): EBIC sparsity penalty parameter in [0, 1].
            pool (multiprocessing.Pool, optional): Pool for basis evaluation.

        Returns:
            numpy.ndarray: Fitted coefficients alpha.
        """
        from .sparse import lasso_path_select
        from .subspace import ActiveSubspaceBasis

        u_points = np.asarray(u_points, dtype=float)
        target_vals = np.asarray(target_vals, dtype=float)
        M, N = u_points.shape
        if N != self.dimension:
            raise ValueError(
                f"Points dimension {N} does not match surrogate dimension {self.dimension}."
            )
        if len(target_vals) != M:
            raise ValueError("Size of target_vals must match the number of points.")

        y_eff, w_eff, sf_info = _apply_soft_floor_and_weights(
            target_vals,
            weights=weights,
            clip_range=clip_range,
            soft_scale=soft_scale,
            bulk_weight_gamma=bulk_weight_gamma,
            bulk_weight_floor=bulk_weight_floor,
            return_info=True,
        )
        self._last_soft_floor_active = bool(sf_info["soft_floor_active"])
        self._last_y_floor = sf_info["y_floor"]

        Phi = self.basis.evaluate(u_points, pool=pool)
        G = self.basis.get_gram_matrix()

        unpen = np.zeros(self.J, dtype=bool)
        if isinstance(self.basis, ActiveSubspaceBasis):
            sub_idx = np.asarray(self.basis.sub_basis.multi_indices, dtype=int)
            sub_zero = np.all(sub_idx == 0, axis=1)
            unpen[: self.basis.J_sub] = sub_zero
        elif getattr(self.basis, "_is_unit_constant_zero", False):
            idx = np.asarray(self.basis.multi_indices, dtype=int)
            unpen = np.all(idx == 0, axis=1)

        alpha, info = lasso_path_select(
            Phi,
            y_eff,
            G=G,
            lmbda_l1=lmbda_l1,
            lmbda_l2=lmbda_l2,
            weights=w_eff,
            selection=selection,
            n_lambdas=n_lambdas,
            min_lambda_ratio=min_lambda_ratio,
            refit_ridge=refit_ridge,
            penalty_weights=penalty_weights,
            unpenalized_mask=unpen,
            ebic_gamma=ebic_gamma,
        )
        self.alpha = alpha
        self.last_sparse_info = info

        if prune and getattr(self.basis, "_is_unit_constant_zero", False):
            self.prune_basis(tol=prune_tol)

        return self.alpha

    def prune_basis(self, tol=1e-8, max_terms=None, preserve_downward_closed=False):
        """
        Prune inactive multi-indices whose coefficients satisfy |alpha_j| <= tol
        (always preserving the constant term (0, ..., 0) if present).

        Returns:
            numpy.ndarray: Updated coefficient vector alpha.
        """
        from .basis import SimplexLinearBasis
        from .subspace import ActiveSubspaceBasis

        if isinstance(self.basis, (SimplexLinearBasis, ActiveSubspaceBasis)):
            raise TypeError(
                f"prune_basis is only supported for multi-index bases, not {self.basis.__class__.__name__}."
            )

        indices = np.asarray(self.basis.multi_indices, dtype=int)
        alpha = np.asarray(self.alpha, dtype=float)
        zero_mask = np.all(indices == 0, axis=1)
        keep_mask = (np.abs(alpha) > float(tol)) | zero_mask

        if not np.any(keep_mask):
            keep_mask[0] = True

        kept_rows = np.flatnonzero(keep_mask)
        if max_terms is not None and len(kept_rows) > int(max_terms):
            cap = max(1, int(max_terms))
            zero_rows = kept_rows[zero_mask[kept_rows]]
            nz_rows = kept_rows[~zero_mask[kept_rows]]
            nz_sorted = nz_rows[np.argsort(np.abs(alpha[nz_rows]))[::-1]]
            rem = max(0, cap - len(zero_rows))
            kept_rows = np.sort(np.concatenate([zero_rows, nz_sorted[:rem]]))

        if preserve_downward_closed:
            kept_set = {tuple(int(v) for v in indices[r]) for r in kept_rows}
            queue = list(kept_set)
            while queue:
                cur = queue.pop()
                for d in range(self.dimension):
                    if cur[d] > 0:
                        prev = list(cur)
                        prev[d] -= 1
                        prev_t = tuple(prev)
                        if prev_t not in kept_set:
                            kept_set.add(prev_t)
                            queue.append(prev_t)
            kept_indices = np.array(sorted(kept_set), dtype=int)
        else:
            kept_indices = indices[kept_rows]

        prune_kwargs = {
            "dimension": self.dimension,
            "multi_indices": kept_indices,
        }
        if hasattr(self.basis, "family_names"):
            prune_kwargs["families"] = list(self.basis.family_names)
        new_basis = self.basis.__class__(**prune_kwargs)
        self.update_basis(new_basis)
        return self.alpha

    def expand_basis_adaptive(
        self,
        u_points,
        residuals,
        max_add=20,
        max_degree=None,
        max_interaction=2,
        top_dims=12,
        pool=None,
    ):
        """
        Expand a multi-index basis adaptively by selecting up to `max_add`
        high-correlation candidates from the downward-closed reduced margin.

        Returns:
            numpy.ndarray: Newly added multi-indices of shape (K, N).
        """
        from .basis import SimplexLinearBasis
        from .sparse import select_adaptive_candidates
        from .subspace import ActiveSubspaceBasis

        if isinstance(self.basis, (SimplexLinearBasis, ActiveSubspaceBasis)):
            raise TypeError(
                f"expand_basis_adaptive requires a multi-index basis, not {self.basis.__class__.__name__}."
            )

        new_cands = select_adaptive_candidates(
            self.basis,
            self.alpha,
            u_points,
            residuals,
            max_add=max_add,
            max_degree=max_degree,
            max_interaction=max_interaction,
            top_dims=top_dims,
            pool=pool,
        )
        if len(new_cands) == 0:
            return new_cands

        combined = np.vstack([self.basis.multi_indices, new_cands])
        exp_kwargs = {
            "dimension": self.dimension,
            "multi_indices": combined,
        }
        if hasattr(self.basis, "family_names"):
            exp_kwargs["families"] = list(self.basis.family_names)
        new_basis = self.basis.__class__(**exp_kwargs)
        self.update_basis(new_basis)
        return new_cands

    def _compute_log_evidence_exact_simplex(self):
        """
        Exact closed-form log-evidence on [0, 1]^d for SimplexLinearBasis.

        On each d-simplex Delta_s of volume V_s with vertex values y_0 <= ... <= y_d,
        L_tilde(u) is affine in barycentric coordinates, so by the Hermite-Genocchi
        divided-difference theorem and Van Loan's bidiagonal matrix-exponential identity:
            int_{Delta_s} exp(L_tilde(u)) du = V_s * d! * exp[y_0, ..., y_d]
                                            = V_s * d! * exp(y_d) * (expm(B))[0, d],
        where B = diag(y_0 - y_d, ..., 0) + superdiag(1, ..., 1) has all non-positive
        diagonal entries (completely immune to overflow and catastrophic cancellation).
        """
        d = self.dimension
        simplices = self.basis.triangulation.simplices
        transforms = self.basis.triangulation.transform
        fact_d = float(math.factorial(d))
        log_fact_d = math.lgamma(d + 1)

        log_simplex_integrals = []
        super_diag = np.diag(np.ones(d, dtype=float), k=1)

        for s_idx in range(len(simplices)):
            verts = simplices[s_idx]
            c_mat = transforms[s_idx, :d, :d]
            det_c = float(np.linalg.det(c_mat))
            if abs(det_c) < 1e-14:
                continue
            log_vol = -log_fact_d - np.log(abs(det_c))

            y_v = np.sort(self.alpha[verts])
            y_max = float(y_v[-1])
            spread = y_max - float(y_v[0])

            if spread < 1e-10:
                # 2nd-order exact cumulant expansion around vertex mean
                y_mean = float(np.mean(y_v))
                var_v = float(np.sum((y_v - y_mean) ** 2)) / ((d + 1.0) * (d + 2.0))
                log_simplex_integrals.append(log_vol + y_mean + 0.5 * var_v)
            else:
                from scipy.linalg import expm

                b_mat = np.diag(y_v - y_max) + super_diag
                div_diff_scaled = float(expm(b_mat)[0, d])
                val = max(fact_d * div_diff_scaled, 1e-300)
                log_simplex_integrals.append(log_vol + y_max + np.log(val))

        if not log_simplex_integrals:
            return 0.0
        return float(logsumexp(log_simplex_integrals))

    def _compute_log_evidence_exact(self):
        """
        Exact closed-form log-evidence on [0, 1]^N for:
          - SimplexLinearBasis in any dimension N >= 1
          - 1D BSplineLinearBasis, HaarBasis, and WalshBasis.
        """
        from .basis import BSplineLinearBasis, HaarBasis, SimplexLinearBasis, WalshBasis

        if isinstance(self.basis, SimplexLinearBasis):
            return self._compute_log_evidence_exact_simplex()

        if self.dimension == 1 and isinstance(
            self.basis, (BSplineLinearBasis, HaarBasis, WalshBasis)
        ):
            return self._compute_log_evidence_exact_1d()

        raise NotImplementedError(
            f"Exact closed-form evidence is not implemented for "
            f"{self.basis.__class__.__name__} in dimension {self.dimension}."
        )

    def _compute_log_evidence_exact_1d(self):
        """
        Exact closed-form log-evidence on [0, 1] for 1D piecewise-linear
        (BSplineLinearBasis) and piecewise-constant (HaarBasis, WalshBasis) bases.
        """
        from .basis import BSplineLinearBasis, HaarBasis, WalshBasis

        if isinstance(self.basis, BSplineLinearBasis):
            p = self.basis.max_degree
            if p == 0:
                return float(self.alpha[0])

            # Ensure nodal values are ordered by knot index 0..p
            knot_indices = self.basis.multi_indices[:, 0]
            order = np.argsort(knot_indices)
            y = self.alpha[order]

            h = 1.0 / p
            log_h = np.log(h)
            y0 = y[:-1]
            y1 = y[1:]
            diff = np.abs(y1 - y0)
            m = np.maximum(y0, y1)

            log_ints = np.empty(p, dtype=float)
            small = diff < 1e-8
            if np.any(small):
                mid = 0.5 * (y0[small] + y1[small])
                d_s = diff[small]
                log_ints[small] = log_h + mid + np.log1p((d_s * d_s) / 24.0)
            if np.any(~small):
                d_l = diff[~small]
                log_ints[~small] = (
                    log_h + m[~small] + np.log(-np.expm1(-d_l)) - np.log(d_l)
                )
            return float(logsumexp(log_ints))

        if isinstance(self.basis, (HaarBasis, WalshBasis)):
            nodes, weights = self.basis._get_exact_1d_quadrature()
            y = self.evaluate(nodes[:, np.newaxis])
            return float(logsumexp(y + np.log(weights)))

        raise NotImplementedError(
            f"Exact 1D evidence is not implemented for {self.basis.__class__.__name__}."
        )

    def _compute_log_evidence_quadrature(self, n_quad=None):
        """
        Compute log-evidence log(int_{[0,1]^d} exp(L_tilde(u)) du) in log-space
        using tensor-product quadrature on the unit hypercube [0, 1]^d.
        """
        from .basis import BSplineLinearBasis, HaarBasis, WalshBasis

        d = self.dimension
        p = self.basis.max_degree

        if isinstance(self.basis, (HaarBasis, WalshBasis)):
            nodes_1d, weights_1d = self.basis._get_exact_1d_quadrature()
            if len(nodes_1d) ** d > 65536:
                return self._compute_log_evidence_mc()
        elif isinstance(self.basis, BSplineLinearBasis):
            if p == 0:
                return float(self.alpha[0])
            # Composite 2-point Gauss-Legendre per knot interval respects C^0 kinks
            n_sub = 2 if d >= 2 else 3
            if (n_sub * p) ** d > 65536:
                return self._compute_log_evidence_mc()
            gl_nodes, gl_weights = roots_legendre(n_sub)
            gl_nodes = 0.5 * (gl_nodes + 1.0)
            gl_weights = 0.5 * gl_weights
            h = 1.0 / p
            starts = np.arange(p, dtype=float) * h
            nodes_1d = (starts[:, None] + gl_nodes[None, :] * h).ravel()
            weights_1d = np.tile(gl_weights * h, p)
        else:
            if n_quad is None:
                if d == 1:
                    n_quad = max(96, 4 * p + 16)
                elif d == 2:
                    n_quad = min(96, max(64, 2 * p + 16))
                else:
                    n_quad = min(32, max(20, p + 10))
            gl_nodes, gl_weights = roots_legendre(n_quad)
            nodes_1d = 0.5 * (gl_nodes + 1.0)
            weights_1d = 0.5 * gl_weights

        if d == 1:
            y = self.evaluate(nodes_1d[:, np.newaxis])
            self._record_max_surr_val(y)
            return float(logsumexp(y + np.log(weights_1d)))

        grids = np.meshgrid(*([nodes_1d] * d), indexing="ij")
        pts = np.column_stack([g.ravel() for g in grids])

        w_grids = np.meshgrid(*([weights_1d] * d), indexing="ij")
        wts = np.ones(pts.shape[0], dtype=float)
        for wg in w_grids:
            wts *= wg.ravel()

        y = self.evaluate(pts)
        self._record_max_surr_val(y)
        return float(logsumexp(y + np.log(wts)))

    def _compute_log_evidence_sparse_grid(self, level=None):
        """
        Compute log-evidence on [0, 1]^d using an isotropic Smolyak sparse grid
        built from nested Clenshaw-Curtis 1D rules, with overflow-safe signed
        summation and automatic fallback to `laplace_mc` if concentrated peaks
        cause non-positive signed cancellation.
        """
        d = self.dimension
        p = self.basis.max_degree
        if level is None:
            if d <= 2:
                level = min(7, max(5, p + 3))
            elif d <= 4:
                level = min(6, max(4, p + 2))
            else:
                level = min(5, max(3, p + 1))

        pts, wts = _build_smolyak_grid(d, level)
        y = self.evaluate(pts)
        self._record_max_surr_val(y)
        shift = float(np.max(y))
        signed_sum = float(np.sum(wts * np.exp(y - shift)))
        if signed_sum <= 1e-14 or not np.isfinite(signed_sum):
            return self._compute_log_evidence_laplace_mc()
        return float(shift + np.log(signed_sum))

    def _build_laplace_mixture(self, n_probe=512, extra_starts=None):
        """
        Construct a deterministic Laplace-informed defensive Gaussian + Uniform
        mixture proposal on R^d covering the surrogate modes inside [0, 1]^d.

        Parameters:
            n_probe (int): Number of Sobol probe points.
            extra_starts (array-like, optional): Additional candidate points in [0, 1]^d
                (e.g. adapted walkers) evaluated on the surrogate at zero target cost so
                narrow secondary modes are not missed.

        Returns:
            tuple: (modes_list, dynamic_range)
                Each element of `modes_list` is (u_mode, chol_cov, inv_cov, logdet_cov, log_z_mode).
        """
        from scipy.optimize import minimize
        from scipy.stats import qmc
        from .basis import HaarBasis, WalshBasis

        d = self.dimension
        m_init = max(8, min(11, int(np.ceil(np.log2(max(256, n_probe))))))
        pts_init = qmc.Sobol(d=d, scramble=False).random_base2(m=m_init)
        y_init = self.evaluate(pts_init)
        dyn_range = float(np.max(y_init) - np.percentile(y_init, 10))

        if isinstance(self.basis, (HaarBasis, WalshBasis)):
            return [], dyn_range

        if extra_starts is not None:
            extra_arr = np.asarray(extra_starts, dtype=float)
            if extra_arr.ndim == 1 and len(extra_arr) == d:
                extra_arr = extra_arr[None, :]
            elif extra_arr.ndim == 3:
                extra_arr = extra_arr.reshape(-1, d)
            if extra_arr.ndim == 2 and extra_arr.shape[1] == d and len(extra_arr) > 0:
                extra_arr = np.clip(extra_arr, 1e-6, 1.0 - 1e-6)
                y_extra = self.evaluate(extra_arr)
                pts_init = np.vstack([pts_init, extra_arr])
                y_init = np.concatenate([y_init, y_extra])

        order = np.argsort(y_init)[::-1]
        starts = []
        min_sep_init = 0.15 * np.sqrt(d)
        for idx in order:
            cand = pts_init[idx]
            if all(np.linalg.norm(cand - s) > min_sep_init for s in starts):
                starts.append(cand)
            if len(starts) >= 6:
                break

        modes = []
        bounds = [(1e-6, 1.0 - 1e-6)] * d
        merge_sep = 0.08 * np.sqrt(d)
        for x0 in starts:
            x0_clipped = np.clip(x0, 1e-6, 1.0 - 1e-6)
            try:
                res = minimize(
                    lambda u: -float(self.evaluate(u)),
                    x0_clipped,
                    jac=lambda u: -np.asarray(self.gradient(u), dtype=float),
                    method="L-BFGS-B",
                    bounds=bounds,
                    options={"maxiter": 60, "gtol": 1e-6},
                )
                u_opt = np.clip(res.x, 1e-6, 1.0 - 1e-6)
            except Exception:
                u_opt = x0_clipped
            f_opt = float(self.evaluate(u_opt))

            merged = False
            for k_idx, (um, fm) in enumerate(modes):
                if np.linalg.norm(u_opt - um) <= merge_sep:
                    if f_opt > fm:
                        modes[k_idx] = (u_opt, f_opt)
                    merged = True
                    break
            if not merged:
                modes.append((u_opt, f_opt))

        if not modes:
            return [], dyn_range

        max_f = max(m[1] for m in modes)
        modes = [(um, fm) for um, fm in modes if fm >= max_f - 25.0]

        comps = []
        eps = 1e-4
        for um, fm in modes:
            # Vectorized central-difference Hessian using a single batched gradient call
            eye_d = np.eye(d, dtype=float)
            steps_pos = np.where(um + eps < 1.0 - 1e-7, eps, 1.0 - 1e-7 - um)
            steps_neg = np.where(um - eps > 1e-7, eps, um - 1e-7)
            steps_pos = np.maximum(steps_pos, 1e-7)
            steps_neg = np.maximum(steps_neg, 1e-7)
            u_plus = um[None, :] + eye_d * steps_pos[:, None]
            u_minus = um[None, :] - eye_d * steps_neg[:, None]
            u_batch = np.vstack([u_plus, u_minus])
            g_batch = np.asarray(self.gradient(u_batch), dtype=float)
            g_plus = g_batch[:d]
            g_minus = g_batch[d:]
            denom = (steps_pos + steps_neg)[None, :]
            hess = -(g_plus.T - g_minus.T) / denom
            hess = 0.5 * (hess + hess.T)
            eigvals, eigvecs = np.linalg.eigh(hess)
            eigvals_pos = np.clip(eigvals, 4.0, 1e6)
            # Inflate covariance by 1.5x for heavier proposal tails around the mode
            cov = 1.5 * ((eigvecs * (1.0 / eigvals_pos)) @ eigvecs.T)
            l_chol = np.linalg.cholesky(cov)
            logdet_cov = float(2.0 * np.sum(np.log(np.diag(l_chol))))
            inv_cov = cho_solve((l_chol, True), eye_d, check_finite=False)
            log_z_gauss = float(fm + 0.5 * (d * np.log(2.0 * np.pi) + logdet_cov))
            comps.append((um, l_chol, inv_cov, logdet_cov, log_z_gauss))

        return comps, dyn_range

    def _compute_log_evidence_laplace_mc(
        self,
        n_mc=8192,
        defensive_weight=0.15,
        return_err=False,
        n_qmc_replicates=8,
        qmc_seed=42,
    ):
        """
        Mode-aware Laplace-preconditioned Quasi-Monte Carlo integration on [0, 1]^d.

        Rewrites Z_tilde = int_{R^d} 1_{[0,1]^d}(u) exp(L_tilde(u)) du and draws
        Sobol QMC samples from a normalized defensive mixture q(u) combining
        multi-start Laplace Gaussian approximations at surrogate modes with a
        Uniform([0, 1]^d) component of weight `defensive_weight`.

        When `return_err=True`, evaluates `n_qmc_replicates` independent
        Owen-scrambled Sobol replicates (same total budget ~`n_mc`) and returns
        `(log_z, log_z_err)` where `log_z_err = std(rep_logz, ddof=1) / sqrt(R)`.
        """
        from scipy.stats import norm, qmc

        d = self.dimension
        comps, _ = self._build_laplace_mixture(n_probe=min(1024, max(256, n_mc // 2)))
        if not comps:
            return self._compute_log_evidence_mc(
                n_mc=n_mc,
                return_err=return_err,
                n_qmc_replicates=n_qmc_replicates,
                qmc_seed=qmc_seed,
            )

        log_wz = np.array([c[4] for c in comps], dtype=float)
        rel_probs = np.exp(log_wz - logsumexp(log_wz))
        beta_unif = float(np.clip(defensive_weight, 0.02, 0.95))
        golden_shift = 0.6180339887498949

        def _eval_one_sobol(u_sobol):
            n_tot = len(u_sobol)
            n_unif = max(16, int(round(beta_unif * n_tot)))
            rem = n_tot - n_unif
            if rem <= 0:
                y_u = self.evaluate(u_sobol)
                self._record_max_surr_val(y_u)
                return float(logsumexp(y_u) - np.log(n_tot))

            pts_list = [u_sobol[:n_unif]]
            comp_counts = []
            cursor = 0
            for idx_c, (um, l_chol, _, _, _) in enumerate(comps):
                cnt = (
                    rem - cursor
                    if idx_c == len(comps) - 1
                    else int(round(rel_probs[idx_c] * rem))
                )
                cnt = max(0, min(cnt, rem - cursor))
                comp_counts.append(cnt)
                cursor += cnt
                if cnt > 0:
                    u_shifted = (u_sobol[:cnt] + (idx_c + 1) * golden_shift) % 1.0
                    z_norm = norm.ppf(np.clip(u_shifted, 1e-7, 1.0 - 1e-7))
                    pts_list.append(um + z_norm @ l_chol.T)

            pts_eval = np.vstack(pts_list)
            n_eval = len(pts_eval)
            in_domain = np.all((pts_eval >= 0.0) & (pts_eval <= 1.0), axis=1)
            if not np.any(in_domain):
                return float("-inf")

            pts_in = pts_eval[in_domain]
            w_unif = n_unif / float(n_eval)
            log_q_terms = [np.full(len(pts_in), np.log(w_unif), dtype=float)]
            for cnt, (um, _, inv_cov, logdet_cov, _) in zip(comp_counts, comps):
                if cnt > 0:
                    w_c = cnt / float(n_eval)
                    diff = pts_in - um
                    quad = np.einsum("...i,ij,...j->...", diff, inv_cov, diff)
                    lp = np.log(w_c) - 0.5 * (
                        d * np.log(2.0 * np.pi) + logdet_cov + quad
                    )
                    log_q_terms.append(lp)

            log_q = logsumexp(np.stack(log_q_terms, axis=0), axis=0)
            y_in = self.evaluate(pts_in)
            self._record_max_surr_val(y_in)
            return float(logsumexp(y_in - log_q) - np.log(n_eval))

        if not return_err:
            m_qmc = max(8, int(np.ceil(np.log2(max(256, n_mc)))))
            u_sobol = qmc.Sobol(d=d, scramble=False).random_base2(m=m_qmc)
            val = _eval_one_sobol(u_sobol)
            if not np.isfinite(val):
                return self._compute_log_evidence_mc(n_mc=n_mc)
            return val

        R = max(2, int(n_qmc_replicates))
        m_rep = max(5, int(np.ceil(np.log2(max(32, n_mc // R)))))
        rep_logz = []
        for r in range(R):
            u_rep = qmc.Sobol(
                d=d, scramble=True, seed=int(qmc_seed) + r
            ).random_base2(m=m_rep)
            v_r = _eval_one_sobol(u_rep)
            if np.isfinite(v_r):
                rep_logz.append(v_r)
        if len(rep_logz) < 2:
            return self._compute_log_evidence_mc(
                n_mc=n_mc,
                return_err=True,
                n_qmc_replicates=n_qmc_replicates,
                qmc_seed=qmc_seed,
            )
        rep_arr = np.asarray(rep_logz, dtype=float)
        log_z = float(logsumexp(rep_arr) - np.log(len(rep_arr)))
        log_z_err = float(np.std(rep_arr, ddof=1) / np.sqrt(len(rep_arr)))
        return log_z, log_z_err

    def _compute_log_evidence_additive(self, n_quad_1d=32):
        """
        Compute exact separable log-evidence on [0, 1]^d for additive orthonormal
        surrogates L_tilde(u) = alpha_0 + sum_d f_d(u_d) by factorizing the integral
        into d independent 1D Gauss-Legendre quadratures in log-space.
        """
        indices = np.asarray(self.basis.multi_indices, dtype=int)
        alpha = np.asarray(self.alpha, dtype=float)

        zero_mask = np.all(indices == 0, axis=1)
        alpha_0 = float(np.sum(alpha[zero_mask]))
        max_deg = int(np.max(indices)) if len(indices) > 0 else 0
        if max_deg == 0:
            return alpha_0

        n_pts = max(int(n_quad_1d), 4 * max_deg + 8)
        nodes_std, weights_std = roots_legendre(n_pts)
        nodes = 0.5 * (nodes_std + 1.0)
        log_weights = np.log(0.5 * weights_std)

        phi_1d = np.empty((max_deg, n_pts), dtype=float)
        for deg in range(1, max_deg + 1):
            val, _ = self.basis.eval_1d(nodes, deg)
            phi_1d[deg - 1] = val

        coef_mat = np.zeros((self.dimension, max_deg), dtype=float)
        for row_idx in np.flatnonzero(~zero_mask):
            nz_dims = np.flatnonzero(indices[row_idx] > 0)
            if len(nz_dims) != 1:
                raise ValueError(
                    "Additive evidence requires each non-constant multi-index to depend on a single dimension."
                )
            dim_d = int(nz_dims[0])
            deg = int(indices[row_idx, dim_d])
            coef_mat[dim_d, deg - 1] += alpha[row_idx]

        f_vals = coef_mat @ phi_1d  # (dimension, n_pts)
        log_int_1d = logsumexp(f_vals + log_weights[np.newaxis, :], axis=1)
        return float(alpha_0 + np.sum(log_int_1d))

    def _compute_log_evidence_factored(
        self,
        n_quad_1d=32,
        n_mc=8192,
        return_err=False,
        n_qmc_replicates=8,
        qmc_seed=42,
    ):
        """
        Exact Fubini connected-component factorization for sparse, hyperbolic-cross,
        pruned, or additive orthonormal surrogates on [0, 1]^D.

        Decomposes active multi-indices into independent variable components C_k:
          - Unused coordinates contribute 0.0.
          - Singleton components (|C_k| == 1) use batched exact 1D quadrature.
          - Coupled components of size 2..3 use exact 2D/3D tensor quadrature.
          - Larger coupled components (|C_k| >= 4) use Laplace-QMC / Sobol-QMC
            strictly inside their reduced subspace C_k (propagating Owen-scrambled
            replicate SEs in quadrature when `return_err=True`).
        """
        from collections import deque
        from scipy.optimize import minimize
        from scipy.stats import qmc
        from .basis import HaarBasis, WalshBasis

        def _wrap(val, err=0.0):
            return (float(val), float(err)) if return_err else float(val)

        indices = np.asarray(self.basis.multi_indices, dtype=int)
        alpha = np.asarray(self.alpha, dtype=float)
        if len(indices) == 0:
            return _wrap(0.0, 0.0)

        zero_mask = np.all(indices == 0, axis=1)
        alpha_0 = float(np.sum(alpha[zero_mask]))

        active_rows = np.flatnonzero((~zero_mask) & (np.abs(alpha) > 0.0))
        if len(active_rows) == 0:
            return _wrap(alpha_0, 0.0)

        adj = {}
        dim_to_rows = {}
        for r in active_rows:
            nz = np.flatnonzero(indices[r] > 0)
            if len(nz) == 0:
                continue
            d0 = int(nz[0])
            dim_to_rows.setdefault(d0, []).append(int(r))
            if d0 not in adj:
                adj[d0] = set()
            for d_other in nz[1:]:
                d_int = int(d_other)
                if d_int not in adj:
                    adj[d_int] = set()
                adj[d0].add(d_int)
                adj[d_int].add(d0)

        visited = set()
        singleton_dims = []
        singleton_rows = []
        coupled_comps = []

        for d_start in sorted(adj.keys()):
            if d_start in visited:
                continue
            comp_dims = []
            queue = deque([d_start])
            visited.add(d_start)
            while queue:
                cur = queue.popleft()
                comp_dims.append(cur)
                for nbr in adj[cur]:
                    if nbr not in visited:
                        visited.add(nbr)
                        queue.append(nbr)
            comp_dims.sort()
            comp_rows = []
            for d_c in comp_dims:
                comp_rows.extend(dim_to_rows.get(d_c, []))
            if len(comp_dims) == 1:
                singleton_dims.append(comp_dims[0])
                singleton_rows.extend(comp_rows)
            else:
                coupled_comps.append((comp_dims, comp_rows))

        total_log_int = 0.0

        # Batched exact 1D integration for all singleton components
        if singleton_dims:
            if isinstance(self.basis, (HaarBasis, WalshBasis)):
                for d_s in singleton_dims:
                    rows_d = dim_to_rows[d_s]
                    sub_idx = indices[rows_d][:, [d_s]]
                    sub_b = self.basis.__class__(dimension=1, multi_indices=sub_idx)
                    sub_s = Surrogate(sub_b)
                    sub_s.alpha = alpha[rows_d]
                    total_log_int += sub_s._compute_log_evidence_exact_1d()
            elif hasattr(self.basis, "eval_1d_upto_axis"):
                # Per-axis exact 1D integration for MixedOrthonormalBasis
                for d_s in singleton_dims:
                    rows_d = dim_to_rows[d_s]
                    degs_d = indices[rows_d, d_s]
                    max_deg_d = int(np.max(degs_d))
                    ab = self.basis.axis_bases[d_s]
                    if isinstance(ab, (HaarBasis, WalshBasis)):
                        sub_b = ab.__class__(dimension=1, multi_indices=degs_d[:, None])
                        sub_s = Surrogate(sub_b)
                        sub_s.alpha = alpha[rows_d]
                        total_log_int += sub_s._compute_log_evidence_exact_1d()
                    else:
                        n_pts = max(int(n_quad_1d), 4 * max_deg_d + 8)
                        nodes_std, weights_std = roots_legendre(n_pts)
                        nodes = 0.5 * (nodes_std + 1.0)
                        log_weights = np.log(0.5 * weights_std)
                        vals_d, _ = self.basis.eval_1d_upto_axis(d_s, nodes, max_deg_d)
                        f_vals = alpha[rows_d] @ vals_d[degs_d]
                        total_log_int += float(logsumexp(f_vals + log_weights))
            else:
                max_deg_s = int(np.max(indices[singleton_rows]))
                n_pts = max(int(n_quad_1d), 4 * max_deg_s + 8)
                nodes_std, weights_std = roots_legendre(n_pts)
                nodes = 0.5 * (nodes_std + 1.0)
                log_weights = np.log(0.5 * weights_std)
                vals_1d, _ = self.basis.eval_1d_upto(nodes, max_deg_s)
                phi_1d = vals_1d[1:]  # (max_deg_s, n_pts)

                dim_pos = {d: i for i, d in enumerate(singleton_dims)}
                coef_mat = np.zeros((len(singleton_dims), max_deg_s), dtype=float)
                for r in singleton_rows:
                    nz = np.flatnonzero(indices[r] > 0)
                    d_s = int(nz[0])
                    deg = int(indices[r, d_s])
                    coef_mat[dim_pos[d_s], deg - 1] += alpha[r]

                f_vals = coef_mat @ phi_1d
                log_int_1d = logsumexp(f_vals + log_weights[np.newaxis, :], axis=1)
                total_log_int += float(np.sum(log_int_1d))

        # Restricted sub-surrogate integration for coupled components
        total_var_qmc = 0.0
        for comp_idx, (comp_dims, comp_rows) in enumerate(coupled_comps):
            d_k = len(comp_dims)
            comp_rows_arr = np.asarray(sorted(set(comp_rows)), dtype=int)
            sub_idx = indices[comp_rows_arr][:, comp_dims]
            sub_kwargs = {"dimension": d_k, "multi_indices": sub_idx}
            if hasattr(self.basis, "family_names"):
                sub_kwargs["families"] = [self.basis.family_names[int(d)] for d in comp_dims]
            sub_b = self.basis.__class__(**sub_kwargs)
            sub_s = Surrogate(sub_b)
            coef_map = {
                tuple(int(v) for v in sub_idx[i]): float(alpha[comp_rows_arr[i]])
                for i in range(len(comp_rows_arr))
            }
            sub_s.alpha = np.array(
                [coef_map[tuple(int(v) for v in row)] for row in sub_b.multi_indices],
                dtype=float,
            )

            if d_k <= 3:
                total_log_int += sub_s._compute_log_evidence_quadrature()
            else:
                comp_seed = int(qmc_seed) + 1000 * comp_idx
                if not isinstance(self.basis, (HaarBasis, WalshBasis)):
                    from scipy.stats import qmc

                    pts_probe = qmc.Sobol(d=d_k, scramble=False).random_base2(m=8)
                    y_probe = sub_s.evaluate(pts_probe)
                    if float(np.max(y_probe) - np.percentile(y_probe, 10)) > 6.0:
                        res_k = sub_s._compute_log_evidence_laplace_mc(
                            n_mc=min(n_mc, 8192),
                            return_err=return_err,
                            n_qmc_replicates=n_qmc_replicates,
                            qmc_seed=comp_seed,
                        )
                        if return_err:
                            total_log_int += res_k[0]
                            total_var_qmc += res_k[1] ** 2
                        else:
                            total_log_int += res_k
                        continue
                res_k = sub_s._compute_log_evidence_mc(
                    n_mc=n_mc,
                    return_err=return_err,
                    n_qmc_replicates=n_qmc_replicates,
                    qmc_seed=comp_seed,
                )
                if return_err:
                    total_log_int += res_k[0]
                    total_var_qmc += res_k[1] ** 2
                else:
                    total_log_int += res_k

        return _wrap(alpha_0 + total_log_int, math.sqrt(total_var_qmc))

    def _compute_log_evidence_active_subspace(
        self,
        n_mc=8192,
        n_quad_1d=32,
        defensive_weight=0.15,
        return_err=False,
        n_qmc_replicates=8,
        qmc_seed=42,
    ):
        """
        High-dimensional log-evidence integration for ActiveSubspaceBasis on [0, 1]^D.

        Uses exact tensor Gauss-Legendre when <= 3 input coordinates are active, and
        exact 1D-tilted + additive-canceling Sobol QMC importance sampling in >= 4D,
        keeping 100% of quadrature samples strictly inside [0, 1]^D.
        """
        def _wrap(val, err=0.0):
            return (float(val), float(err)) if return_err else float(val)
        W1 = self.basis.W1
        J_sub = self.basis.J_sub
        J_res = self.basis.J_res
        alpha_sub = np.asarray(self.alpha[:J_sub], dtype=float)
        alpha_res = np.asarray(self.alpha[J_sub:], dtype=float)

        active_w = np.max(np.abs(W1), axis=1) > 1e-12
        if J_res > 0:
            p_res = self.basis.residual_degree
            # Additive layout: outer deg 1..p_res, inner dim D-1..0
            coef_res = np.zeros((self.dimension, p_res), dtype=float)
            row_cursor = 0
            for deg in range(1, p_res + 1):
                for d in range(self.dimension - 1, -1, -1):
                    coef_res[d, deg - 1] = alpha_res[row_cursor]
                    row_cursor += 1
            active_res = np.any(np.abs(coef_res) > 1e-12, axis=1)
        else:
            p_res = 0
            coef_res = np.zeros((self.dimension, 0), dtype=float)
            active_res = np.zeros(self.dimension, dtype=bool)

        active_dims = np.flatnonzero(active_w | active_res)
        d_act = len(active_dims)
        if d_act == 0:
            return _wrap(float(alpha_sub[0]) if J_sub > 0 else 0.0, 0.0)

        # Exact low-D quadrature when active input coordinates <= 3
        if d_act <= 3:
            n_q = 32 if d_act <= 2 else 14
            gl_n, gl_w = roots_legendre(n_q)
            n_1d = 0.5 * (gl_n + 1.0)
            w_1d = 0.5 * gl_w
            grids = np.meshgrid(*([n_1d] * d_act), indexing="ij")
            pts_act = np.column_stack([g.ravel() for g in grids])
            w_grids = np.meshgrid(*([w_1d] * d_act), indexing="ij")
            wts = np.ones(pts_act.shape[0], dtype=float)
            for wg in w_grids:
                wts *= wg.ravel()
            pts_full = np.full((len(pts_act), self.dimension), 0.5, dtype=float)
            pts_full[:, active_dims] = pts_act
            y = self.evaluate(pts_full)
            return _wrap(float(logsumexp(y + np.log(wts))), 0.0)

        # Locate mode of low-dimensional active-subspace component
        sub_surr = Surrogate(self.basis.sub_basis)
        sub_surr.alpha = alpha_sub
        r = self.basis.rank
        eta_full = np.zeros(self.dimension, dtype=float)

        if J_sub > 1 and float(np.linalg.norm(alpha_sub[1:])) > 1e-6:
            from scipy.optimize import minimize
            from scipy.stats import norm

            z_starts = [np.full(r, 0.5, dtype=float)]
            rng_probe = np.random.default_rng(0)
            for _ in range(3):
                z_starts.append(rng_probe.uniform(0.1, 0.9, size=r))
            best_z = z_starts[0]
            best_f = float(sub_surr.evaluate(best_z))
            bounds_r = [(1e-4, 1.0 - 1e-4)] * r
            for z0 in z_starts:
                try:
                    res_opt = minimize(
                        lambda z: -float(sub_surr.evaluate(z)),
                        z0,
                        jac=lambda z: -np.asarray(sub_surr.gradient(z), dtype=float),
                        method="L-BFGS-B",
                        bounds=bounds_r,
                        options={"maxiter": 35, "gtol": 1e-5},
                    )
                    z_cand = np.clip(res_opt.x, 1e-4, 1.0 - 1e-4)
                    f_cand = float(sub_surr.evaluate(z_cand))
                    if f_cand > best_f:
                        best_f = f_cand
                        best_z = z_cand
                except Exception:
                    pass

            if self.basis.coord_map == "probit":
                s_star = norm.ppf(best_z) * self.basis.scale
                z_raw_target = s_star
            else:
                z_raw_star = self.basis._z_min + best_z * self.basis._z_span
                z_raw_target = z_raw_star - (W1.T @ self.basis.center)

            # First-order exponential tilt matching E[W1^T (u - center)] ~ z_raw_target
            eta_full = np.clip(W1 @ (12.0 * z_raw_target), -6.0, 6.0)

        # Build exact 1D additive + tilted importance samplers on [0, 1] for each d in active_dims
        n_gl = max(int(n_quad_1d), 4 * p_res + 16)
        gl_n, gl_w = roots_legendre(n_gl)
        nodes_gl = 0.5 * (gl_n + 1.0)
        log_w_gl = np.log(0.5 * gl_w)

        n_cdf = 65
        cdf_x = np.linspace(0.0, 1.0, n_cdf)

        if p_res > 0:
            vals_gl, _ = self.basis.residual_basis.eval_1d_upto(nodes_gl, p_res)
            phi_gl = vals_gl[1:]  # (p_res, n_gl)
            vals_cdf, _ = self.basis.residual_basis.eval_1d_upto(cdf_x, p_res)
            phi_cdf = vals_cdf[1:]  # (p_res, n_cdf)
            g_gl = coef_res[active_dims] @ phi_gl  # (d_act, n_gl)
            g_cdf = coef_res[active_dims] @ phi_cdf  # (d_act, n_cdf)
        else:
            g_gl = np.zeros((d_act, n_gl), dtype=float)
            g_cdf = np.zeros((d_act, n_cdf), dtype=float)

        eta_act = eta_full[active_dims]  # (d_act,)

        # Normalizing constants log Z_d for untitled (defensive) and tilted 1D factors
        logZ_0 = logsumexp(g_gl + log_w_gl[np.newaxis, :], axis=1)
        log_f_eta_gl = g_gl + eta_act[:, np.newaxis] * nodes_gl[np.newaxis, :]
        logZ_eta = logsumexp(log_f_eta_gl + log_w_gl[np.newaxis, :], axis=1)

        def _build_cdfs(log_dens_grid, log_norm_const):
            dens = np.exp(log_dens_grid - log_norm_const[:, np.newaxis])
            # Trapezoidal cumulative integral normalized to [0, 1]
            trap = 0.5 * (dens[:, :-1] + dens[:, 1:]) * (1.0 / (n_cdf - 1))
            cdfs = np.zeros((d_act, n_cdf), dtype=float)
            cdfs[:, 1:] = np.cumsum(trap, axis=1)
            cdfs[:, -1] = np.maximum(cdfs[:, -1], 1e-15)
            cdfs /= cdfs[:, -1:]
            return cdfs

        cdfs_0 = _build_cdfs(g_cdf, logZ_0)
        cdfs_eta = _build_cdfs(
            g_cdf + eta_act[:, np.newaxis] * cdf_x[np.newaxis, :], logZ_eta
        )

        from scipy.stats import qmc

        beta_def = float(np.clip(defensive_weight, 0.02, 0.95))

        def _eval_active_sobol(u_sobol):
            n_tot = len(u_sobol)
            n_def = max(16, int(round(beta_def * n_tot)))
            n_tilt = n_tot - n_def

            pts_act = np.empty((n_tot, d_act), dtype=float)
            for idx_a in range(d_act):
                if n_def > 0:
                    pts_act[:n_def, idx_a] = np.interp(
                        u_sobol[:n_def, idx_a], cdfs_0[idx_a], cdf_x
                    )
                if n_tilt > 0:
                    pts_act[n_def:, idx_a] = np.interp(
                        u_sobol[n_def:, idx_a], cdfs_eta[idx_a], cdf_x
                    )

            pts_full = np.full((n_tot, self.dimension), 0.5, dtype=float)
            pts_full[:, active_dims] = pts_act

            # Exact log q(u) evaluates the true normalized densities 1/Z * exp(g_d(u_d) + eta_d u_d)
            if p_res > 0:
                vals_pts, _ = self.basis.residual_basis.eval_1d_upto(pts_act, p_res)
                g_pts = np.einsum("dk,kmd->md", coef_res[active_dims], vals_pts[1:])
            else:
                g_pts = np.zeros((n_tot, d_act), dtype=float)

            log_q0 = np.sum(g_pts - logZ_0[np.newaxis, :], axis=1)
            log_q_eta = np.sum(
                g_pts + pts_act * eta_act[np.newaxis, :] - logZ_eta[np.newaxis, :],
                axis=1,
            )

            if n_tilt == 0:
                log_q = log_q0
            elif n_def == 0:
                log_q = log_q_eta
            else:
                w_def = n_def / float(n_tot)
                w_tilt = n_tilt / float(n_tot)
                log_q = np.logaddexp(
                    math.log(w_def) + log_q0, math.log(w_tilt) + log_q_eta
                )

            y_vals = self.evaluate(pts_full)
            self._record_max_surr_val(y_vals)
            return float(logsumexp(y_vals - log_q) - math.log(n_tot))

        if not return_err:
            m_qmc = max(8, int(np.ceil(np.log2(max(256, n_mc)))))
            u_sobol = qmc.Sobol(d=d_act, scramble=False).random_base2(m=m_qmc)
            return _eval_active_sobol(u_sobol)

        R = max(2, int(n_qmc_replicates))
        m_rep = max(5, int(np.ceil(np.log2(max(32, n_mc // R)))))
        rep_logz = np.empty(R, dtype=float)
        for r in range(R):
            u_rep = qmc.Sobol(
                d=d_act, scramble=True, seed=int(qmc_seed) + r
            ).random_base2(m=m_rep)
            rep_logz[r] = _eval_active_sobol(u_rep)
        log_z = float(logsumexp(rep_logz) - math.log(R))
        log_z_err = float(np.std(rep_logz, ddof=1) / math.sqrt(R))
        return log_z, log_z_err

    def _compute_log_evidence_mc(
        self, n_mc=16384, return_err=False, n_qmc_replicates=8, qmc_seed=42
    ):
        """
        Compute log-evidence on [0, 1]^d using Sobol QMC integration in log-space.

        When `return_err=False` (default), uses deterministic unscrambled Sobol
        points so convergence checks remain jitter-free.
        When `return_err=True`, runs `n_qmc_replicates` independent Owen-scrambled
        Sobol replicates (same total budget ~`n_mc`) and returns `(log_z, log_z_err)`.
        """
        if not return_err:
            m = max(1, int(np.ceil(np.log2(max(2, n_mc)))))
            sampler = qmc.Sobol(d=self.dimension, scramble=False)
            pts = sampler.random_base2(m=m)
            y = self.evaluate(pts)
            self._record_max_surr_val(y)
            return float(logsumexp(y) - np.log(len(y)))

        R = max(2, int(n_qmc_replicates))
        m_rep = max(4, int(np.ceil(np.log2(max(16, n_mc // R)))))
        rep_logz = np.empty(R, dtype=float)
        for r in range(R):
            pts = qmc.Sobol(
                d=self.dimension, scramble=True, seed=int(qmc_seed) + r
            ).random_base2(m=m_rep)
            y = self.evaluate(pts)
            self._record_max_surr_val(y)
            rep_logz[r] = float(logsumexp(y) - np.log(len(y)))
        log_z = float(logsumexp(rep_logz) - np.log(R))
        log_z_err = float(np.std(rep_logz, ddof=1) / np.sqrt(R))
        return log_z, log_z_err

    def _compute_log_evidence_geometric(self):
        """
        Compute log-evidence geometrically using the Aitchison cosh(r) + 3rd-order
        interaction tensor expansion (valid for orthonormal bases with small r).
        """
        from .basis import BSplineLinearBasis, OrthonormalBasis, SimplexLinearBasis

        if isinstance(self.basis, (BSplineLinearBasis, SimplexLinearBasis)):
            warnings.warn(
                f"Geometric Aitchison evidence assumes an orthonormal basis with Phi_0 = 1; "
                f"results for {self.basis.__class__.__name__} are not valid. "
                f"Use method='auto' or 'quadrature' instead.",
                UserWarning,
                stacklevel=3,
            )

        alpha_0 = float(self.alpha[0])
        if len(self.alpha) <= 1:
            return alpha_0

        r_vec = self.alpha[1:]
        r = float(np.linalg.norm(r_vec))
        log_cosh_r = _log_cosh(r)

        try:
            J = len(self.basis.multi_indices)
            if J > 250:
                return float(alpha_0 + log_cosh_r)

            if (
                type(self.basis).compute_interaction_tensor
                is not OrthonormalBasis.compute_interaction_tensor
            ):
                T = self.basis.compute_interaction_tensor()
            else:
                T = self.compute_interaction_tensor()

            T_sub = T[1:, 1:, 1:]
            third_order_term = (
                float(np.einsum("ijk,i,j,k->", T_sub, r_vec, r_vec, r_vec)) / 6.0
            )

            # Combine cosh(r) + third_order_term safely in log-space
            if log_cosh_r > 500.0:
                return float(alpha_0 + log_cosh_r)

            ratio = third_order_term * np.exp(-log_cosh_r)
            if 1.0 + ratio <= 0.0:
                return float(alpha_0 + log_cosh_r)

            return float(alpha_0 + log_cosh_r + np.log1p(ratio))

        except NotImplementedError:
            return float(alpha_0 + log_cosh_r)

    def compute_log_evidence(
        self,
        method="auto",
        n_quad=None,
        n_mc=16384,
        sparse_level=None,
        return_err=False,
        n_qmc_replicates=8,
        qmc_seed=42,
    ):
        """
        Compute log-evidence log(Z) = log(int_{[0, 1]^N} exp(L_tilde(u)) du)
        for the current surrogate on the unit hypercube [0, 1]^N.

        Parameters:
            method (str): Integration method:
                - 'auto' (default): Exact closed-form for SimplexLinearBasis (any d)
                  and 1D B-spline/Haar/Walsh; log-space tensor-product quadrature
                  for d <= 3; mode-aware Laplace-preconditioned QMC ('laplace_mc')
                  for concentrated smooth surrogates in d >= 4 (falling back to
                  uniform Sobol QMC for flat or piecewise-constant surrogates).
                - 'exact': Exact closed-form (SimplexLinearBasis in any d;
                  1D BSplineLinearBasis, HaarBasis, WalshBasis).
                - 'quadrature': Log-space tensor-product quadrature.
                - 'sparse_grid': Isotropic Smolyak Clenshaw-Curtis sparse grid.
                - 'laplace_mc': Mode-aware Laplace + defensive Uniform Sobol QMC.
                - 'mc': Deterministic uniform Sobol QMC integration in log-space.
                - 'geometric': Original Aitchison cosh(r) + 3rd-order tensor expansion
                  (overflow-safe; accurate only for orthonormal bases with small r).
            n_quad (int, optional): Number of 1D quadrature points per dimension.
            n_mc (int): Number of Sobol QMC points (rounded up to power of 2).
            sparse_level (int, optional): Accuracy level for 'sparse_grid'.
            return_err (bool): If True, return `(log_z, log_z_err)` where `log_z_err`
                is 0.0 for exact/deterministic quadrature paths and the standard error
                across `n_qmc_replicates` Owen-scrambled Sobol replicates for QMC paths.
            n_qmc_replicates (int): Number of Owen-scrambled Sobol replicates when `return_err=True`.
            qmc_seed (int): Base RNG seed for Owen-scrambled Sobol replicates.

        Returns:
            float or tuple: `log(Z)` when `return_err=False`, else `(log(Z), log_z_err)`.
        """
        from .basis import BSplineLinearBasis, HaarBasis, SimplexLinearBasis, WalshBasis
        from .subspace import ActiveSubspaceBasis

        def _wrap(val, err=0.0):
            return (float(val), float(err)) if return_err else float(val)

        if self.alpha is None or len(self.alpha) == 0:
            self._last_max_surr_val = None
            return _wrap(0.0, 0.0)

        self._last_max_surr_val = None
        method_lower = method.lower()
        if method_lower == "geometric":
            return _wrap(self._compute_log_evidence_geometric(), 0.0)
        if method_lower == "exact":
            return _wrap(self._compute_log_evidence_exact(), 0.0)
        if method_lower == "quadrature":
            return _wrap(self._compute_log_evidence_quadrature(n_quad=n_quad), 0.0)
        if method_lower == "sparse_grid":
            return _wrap(
                self._compute_log_evidence_sparse_grid(level=sparse_level), 0.0
            )
        if method_lower == "laplace_mc":
            return self._compute_log_evidence_laplace_mc(
                n_mc=n_mc,
                return_err=return_err,
                n_qmc_replicates=n_qmc_replicates,
                qmc_seed=qmc_seed,
            )
        if method_lower == "mc":
            return self._compute_log_evidence_mc(
                n_mc=n_mc,
                return_err=return_err,
                n_qmc_replicates=n_qmc_replicates,
                qmc_seed=qmc_seed,
            )
        if method_lower != "auto":
            raise ValueError(
                f"Unknown evidence method '{method}'. Choose from 'auto', 'exact', "
                "'quadrature', 'sparse_grid', 'laplace_mc', 'mc', or 'geometric'."
            )

        # Auto dispatch
        if isinstance(self.basis, SimplexLinearBasis):
            return _wrap(self._compute_log_evidence_exact_simplex(), 0.0)
        if isinstance(self.basis, ActiveSubspaceBasis):
            return self._compute_log_evidence_active_subspace(
                n_mc=n_mc,
                n_quad_1d=n_quad if n_quad is not None else 32,
                return_err=return_err,
                n_qmc_replicates=n_qmc_replicates,
                qmc_seed=qmc_seed,
            )
        if self.dimension == 1 and isinstance(
            self.basis, (BSplineLinearBasis, HaarBasis, WalshBasis)
        ):
            return _wrap(self._compute_log_evidence_exact_1d(), 0.0)
        if self.dimension <= 3:
            return _wrap(self._compute_log_evidence_quadrature(n_quad=n_quad), 0.0)
        if getattr(self.basis, "_is_unit_constant_zero", False):
            return self._compute_log_evidence_factored(
                n_quad_1d=n_quad if n_quad is not None else 32,
                n_mc=n_mc,
                return_err=return_err,
                n_qmc_replicates=n_qmc_replicates,
                qmc_seed=qmc_seed,
            )

        # High-dimensional auto dispatch (d >= 4):
        # Use mode-aware Laplace-preconditioned QMC when smooth gradients exist
        # and the surrogate is concentrated; otherwise uniform Sobol QMC.
        if not isinstance(self.basis, (HaarBasis, WalshBasis)):
            pts_probe = qmc.Sobol(d=self.dimension, scramble=False).random_base2(m=8)
            y_probe = self.evaluate(pts_probe)
            if float(np.max(y_probe) - np.percentile(y_probe, 10)) > 6.0:
                return self._compute_log_evidence_laplace_mc(
                    n_mc=min(n_mc, 8192),
                    return_err=return_err,
                    n_qmc_replicates=n_qmc_replicates,
                    qmc_seed=qmc_seed,
                )
        return self._compute_log_evidence_mc(
            n_mc=n_mc,
            return_err=return_err,
            n_qmc_replicates=n_qmc_replicates,
            qmc_seed=qmc_seed,
        )

    def compute_evidence(
        self, method="auto", n_quad=None, n_mc=16384, sparse_level=None
    ):
        """
        Compute the evidence Z = exp(compute_log_evidence(...)).

        Parameters:
            method (str): Integration method ('auto', 'exact', 'quadrature',
                'sparse_grid', 'laplace_mc', 'mc', 'geometric').
            n_quad (int, optional): Number of 1D quadrature points per dimension.
            n_mc (int): Number of Sobol QMC points.
            sparse_level (int, optional): Accuracy level for 'sparse_grid'.

        Returns:
            float: Evidence Z.
        """
        return float(
            np.exp(
                self.compute_log_evidence(
                    method=method,
                    n_quad=n_quad,
                    n_mc=n_mc,
                    sparse_level=sparse_level,
                )
            )
        )


BasisSurrogate = Surrogate


def _eval_low_fidelity_batch(low_ll, prior, u_arr, vectorized=False):
    """Evaluate low_fidelity_log_likelihood(prior.map_u_to_theta(u)) for 1D or 2D u."""
    u_in = np.asarray(u_arr, dtype=float)
    single = u_in.ndim == 1
    u_2d = u_in[np.newaxis, :] if single else u_in
    theta_2d = prior.map_u_to_theta(u_2d)
    if vectorized and not single:
        vals = np.asarray(low_ll(theta_2d), dtype=float).ravel()
    else:
        vals = np.array([float(low_ll(theta_2d[i])) for i in range(len(theta_2d))], dtype=float)
    return float(vals[0]) if single else vals


def _eval_low_fidelity_grad_fd(low_ll, prior, u_arr, vectorized=False, eps=1e-5):
    """Central finite-difference gradient of L_low(T(u)) clamped inside (0, 1)^N."""
    u_in = np.asarray(u_arr, dtype=float)
    single = u_in.ndim == 1
    u_2d = u_in[np.newaxis, :] if single else u_in
    M, d = u_2d.shape
    grad = np.empty((M, d), dtype=float)
    for j in range(d):
        up = u_2d.copy()
        um = u_2d.copy()
        up[:, j] = np.minimum(1.0 - 1e-9, u_2d[:, j] + eps)
        um[:, j] = np.maximum(1e-9, u_2d[:, j] - eps)
        step = np.maximum(up[:, j] - um[:, j], 1e-12)
        yp = _eval_low_fidelity_batch(low_ll, prior, up, vectorized=vectorized)
        ym = _eval_low_fidelity_batch(low_ll, prior, um, vectorized=vectorized)
        grad[:, j] = (yp - ym) / step
    return grad[0] if single else grad


class _MultiFidelitySnapshot:
    """
    Picklable snapshot for multi-fidelity discrepancy surrogates:
        L_tilde(u) = L_low(T(u)) + delta_tilde(u)
    """

    def __init__(
        self,
        base_snapshot,
        base_alpha,
        prior,
        low_fidelity_log_likelihood,
        low_fidelity_grad=None,
        vectorized=False,
    ):
        self.base_snapshot = base_snapshot
        self.base_alpha = None if base_alpha is None else np.asarray(base_alpha, dtype=float).copy()
        self.prior = prior
        self.low_fidelity_log_likelihood = low_fidelity_log_likelihood
        self.low_fidelity_grad = low_fidelity_grad
        self.vectorized = bool(vectorized)

    def _get_eval_flow(self, single_thread=True):
        if hasattr(self.base_snapshot, "_get_eval_flow"):
            return self.base_snapshot._get_eval_flow(single_thread=single_thread)
        return None

    def _eval_delta(self, u_2d):
        if self.base_alpha is None and hasattr(self.base_snapshot, "evaluate"):
            return np.asarray(self.base_snapshot.evaluate(u_2d), dtype=float)
        phi = self.base_snapshot.evaluate(u_2d)
        return np.asarray(phi @ self.base_alpha, dtype=float)

    def _grad_delta(self, u_2d):
        if self.base_alpha is None and hasattr(self.base_snapshot, "gradient"):
            return np.asarray(self.base_snapshot.gradient(u_2d), dtype=float)
        if hasattr(self.base_snapshot, "contract_gradient"):
            return np.asarray(self.base_snapshot.contract_gradient(u_2d, self.base_alpha), dtype=float)
        g_phi = self.base_snapshot.gradient(u_2d)
        return np.einsum("j,mjd->md", self.base_alpha, g_phi)

    def evaluate(self, u, pool=None):
        u_arr = np.asarray(u, dtype=float)
        single = u_arr.ndim == 1
        u_2d = u_arr[np.newaxis, :] if single else u_arr
        y_low = _eval_low_fidelity_batch(
            self.low_fidelity_log_likelihood, self.prior, u_2d, vectorized=self.vectorized
        )
        out = y_low + self._eval_delta(u_2d)
        return float(out[0]) if single else out

    def gradient(self, u, pool=None):
        u_arr = np.asarray(u, dtype=float)
        single = u_arr.ndim == 1
        u_2d = u_arr[np.newaxis, :] if single else u_arr
        if self.low_fidelity_grad is not None:
            g_low = np.asarray(self.low_fidelity_grad(u_2d if not single else u_arr), dtype=float)
            if single and g_low.ndim == 1:
                g_low = g_low[np.newaxis, :]
        else:
            g_low = _eval_low_fidelity_grad_fd(
                self.low_fidelity_log_likelihood,
                self.prior,
                u_2d,
                vectorized=self.vectorized,
            )
        out = g_low + self._grad_delta(u_2d)
        return out[0] if single else out


class _MultiFidelitySurrogate(BaseSurrogate):
    """
    Composite multi-fidelity discrepancy surrogate wrapping any `BaseSurrogate`:
        L_tilde(u) = L_low(T(u)) + delta_tilde(u),
    where `base_surrogate` is fitted strictly to the smooth discrepancy
        delta(u) = L_high(T(u)) - L_low(T(u)).
    Exact target MH acceptance and evidence debiasing always evaluate L_high.
    """

    def __init__(
        self,
        base_surrogate,
        prior,
        low_fidelity_log_likelihood,
        low_fidelity_grad=None,
        vectorized=False,
    ):
        self.base_surrogate = base_surrogate
        self.prior = prior
        self.low_fidelity_log_likelihood = low_fidelity_log_likelihood
        self.low_fidelity_grad = low_fidelity_grad
        self.vectorized = bool(vectorized)
        self.dimension = int(base_surrogate.dimension)
        self.supports_basis_expansion = bool(
            getattr(base_surrogate, "supports_basis_expansion", False)
        )
        # Composite L_low + delta_tilde is an unnormalized log-density surrogate
        self.is_normalized_density = False
        self._last_fit_u = None

    def _record_fit_u(self, u_points):
        arr = np.asarray(u_points, dtype=float)
        if arr.ndim == 1:
            arr = arr[:, np.newaxis]
        if len(arr) > 0:
            self._last_fit_u = arr.copy()

    def _delta_targets(self, u_points, y_high):
        y_low = _eval_low_fidelity_batch(
            self.low_fidelity_log_likelihood,
            self.prior,
            u_points,
            vectorized=self.vectorized,
        )
        return np.asarray(y_high, dtype=float).ravel() - np.asarray(y_low, dtype=float).ravel()

    @property
    def basis(self):
        return getattr(self.base_surrogate, "basis", None)

    @property
    def alpha(self):
        return self.base_surrogate.alpha

    @alpha.setter
    def alpha(self, value):
        self.base_surrogate.alpha = value

    @property
    def J(self):
        return int(self.base_surrogate.J)

    @property
    def _last_max_surr_val(self):
        return getattr(self.base_surrogate, "_last_max_surr_val", None)

    @_last_max_surr_val.setter
    def _last_max_surr_val(self, val):
        if hasattr(self.base_surrogate, "_last_max_surr_val"):
            self.base_surrogate._last_max_surr_val = val

    @property
    def _last_soft_floor_active(self):
        return bool(getattr(self.base_surrogate, "_last_soft_floor_active", False))

    @property
    def _last_y_floor(self):
        return getattr(self.base_surrogate, "_last_y_floor", None)

    def fit_initial(self, u_points, target_vals, pool=None, **kwargs):
        self._record_fit_u(u_points)
        delta = self._delta_targets(u_points, target_vals)
        return self.base_surrogate.fit_initial(u_points, delta, pool=pool, **kwargs)

    def fit_step(self, u_points, target_vals, weights=None, pool=None, **kwargs):
        self._record_fit_u(u_points)
        delta = self._delta_targets(u_points, target_vals)
        return self.base_surrogate.fit_step(
            u_points, delta, weights=weights, pool=pool, **kwargs
        )

    def fit_ridge(self, u_points, target_vals, **kwargs):
        self._record_fit_u(u_points)
        delta = self._delta_targets(u_points, target_vals)
        return self.base_surrogate.fit_ridge(u_points, delta, **kwargs)

    def fit_lasso(self, u_points, target_vals, **kwargs):
        self._record_fit_u(u_points)
        delta = self._delta_targets(u_points, target_vals)
        return self.base_surrogate.fit_lasso(u_points, delta, **kwargs)

    def update_basis(self, new_basis):
        return self.base_surrogate.update_basis(new_basis)

    def expand_basis(self):
        return self.base_surrogate.expand_basis()

    def expand_basis_adaptive(self, u_points, residuals, **kwargs):
        return self.base_surrogate.expand_basis_adaptive(u_points, residuals, **kwargs)

    def prune_basis(self, **kwargs):
        return self.base_surrogate.prune_basis(**kwargs)

    def get_snapshot(self):
        if hasattr(self.base_surrogate, "fit_ridge") and self.basis is not None:
            return _MultiFidelitySnapshot(
                base_snapshot=self.basis,
                base_alpha=self.alpha,
                prior=self.prior,
                low_fidelity_log_likelihood=self.low_fidelity_log_likelihood,
                low_fidelity_grad=self.low_fidelity_grad,
                vectorized=self.vectorized,
            )
        return _MultiFidelitySnapshot(
            base_snapshot=self.base_surrogate.get_snapshot(),
            base_alpha=None,
            prior=self.prior,
            low_fidelity_log_likelihood=self.low_fidelity_log_likelihood,
            low_fidelity_grad=self.low_fidelity_grad,
            vectorized=self.vectorized,
        )

    def evaluate(self, u, pool=None):
        return self.get_snapshot().evaluate(u, pool=pool)

    def gradient(self, u, pool=None):
        return self.get_snapshot().gradient(u, pool=pool)

    def compute_log_evidence(
        self,
        method="auto",
        n_quad=None,
        n_mc=16384,
        return_err=False,
        n_qmc_replicates=8,
        qmc_seed=42,
        **kwargs,
    ):
        """
        Integrate exp(L_low(T(u)) + delta_tilde(u)) over [0, 1]^N strictly without
        calling L_high:
          - D <= 3: tensor Gauss-Legendre quadrature (log-space, error = 0.0)
          - D >= 4: Owen-scrambled Sobol QMC with replicate SE propagation
        """
        d = self.dimension
        if d <= 3:
            nq = int(n_quad) if n_quad is not None else (24 if d == 1 else (16 if d == 2 else 12))
            nodes_m1, weights_m1 = np.polynomial.legendre.leggauss(nq)
            nodes = 0.5 * (nodes_m1 + 1.0)
            weights = 0.5 * weights_m1
            mesh = np.meshgrid(*([nodes] * d), indexing="ij")
            pts = np.column_stack([m.ravel() for m in mesh])
            w_mesh = np.meshgrid(*([weights] * d), indexing="ij")
            w_prod = np.prod(np.column_stack([w.ravel() for w in w_mesh]), axis=1)
            vals = np.asarray(self.evaluate(pts), dtype=float)
            lz = float(logsumexp(vals + np.log(np.maximum(w_prod, 1e-300))))
            return (lz, 0.0) if return_err else lz

        from scipy.linalg import cho_solve
        from scipy.stats import norm, qmc

        n_rep = max(1, int(n_qmc_replicates))
        n_per = max(64, int(n_mc) // n_rep)
        m_pow = int(math.ceil(math.log2(max(n_per, 2))))
        n_per = 1 << m_pow

        # Build a defensive logit-normal IS envelope from fitted points when available
        # so localized D >= 4 peaks integrate without exponential QMC miss rates.
        is_params = None
        fit_u = getattr(self, "_last_fit_u", None)
        if fit_u is not None and len(fit_u) >= max(d + 2, 16):
            fit_vals = np.asarray(self.evaluate(fit_u), dtype=float).ravel()
            finite_mask = np.isfinite(fit_vals)
            if int(np.sum(finite_mask)) >= max(d + 2, 16):
                u_ok = fit_u[finite_mask]
                v_ok = fit_vals[finite_mask]
                if float(np.max(v_ok) - np.min(v_ok)) > 1.0:
                    k_top = min(len(v_ok), max(2 * d + 4, len(v_ok) // 3))
                    top_idx = np.argpartition(v_ok, -k_top)[-k_top:]
                    u_top = np.clip(u_ok[top_idx], 1e-7, 1.0 - 1e-7)
                    z_top = np.log(u_top) - np.log1p(-u_top)
                    mu_z = np.mean(z_top, axis=0)
                    cov_z = (
                        1.44 * np.cov(z_top, rowvar=False) + 1e-2 * np.eye(d)
                    )
                    try:
                        l_chol = np.linalg.cholesky(cov_z)
                    except np.linalg.LinAlgError:
                        jitter = 1e-4 * np.eye(d)
                        l_chol = np.linalg.cholesky(
                            0.5 * (cov_z + cov_z.T) + jitter
                        )
                    logdet_z = float(2.0 * np.sum(np.log(np.diag(l_chol))))
                    is_params = (mu_z, l_chol, logdet_z)

        if is_params is None:
            reps = []
            for r_idx in range(n_rep):
                if d <= 21201:
                    sobol = qmc.Sobol(
                        d=d, scramble=True, seed=int(qmc_seed) + 1009 * r_idx
                    )
                    u_s = sobol.random(n_per)
                else:
                    u_s = np.random.default_rng(int(qmc_seed) + 1009 * r_idx).uniform(
                        0.0, 1.0, size=(n_per, d)
                    )
                vals = np.asarray(self.evaluate(u_s), dtype=float)
                reps.append(float(logsumexp(vals) - math.log(n_per)))
            reps_arr = np.asarray(reps, dtype=float)
            lz = float(logsumexp(reps_arr) - math.log(n_rep))
            lz_err = (
                float(np.std(reps_arr, ddof=1) / math.sqrt(n_rep))
                if n_rep > 1
                else 0.0
            )
            return (lz, lz_err) if return_err else lz

        mu_z, l_chol, logdet_z = is_params
        w_ln = 0.85
        n_ln = max(1, int(round(w_ln * n_per)))
        n_unif = n_per - n_ln
        log_w_ln = math.log(float(n_ln) / float(n_per))
        log_w_unif = math.log(float(max(n_unif, 1)) / float(n_per))
        log_norm_c = -0.5 * (d * math.log(2.0 * math.pi) + logdet_z)

        reps = []
        for r_idx in range(n_rep):
            rep_rng = np.random.default_rng(int(qmc_seed) + 1009 * r_idx)
            if d <= 21201:
                sob_all = qmc.Sobol(
                    d=d, scramble=True, seed=int(qmc_seed) + 1009 * r_idx
                ).random(n_per)
                z_std = norm.ppf(np.clip(sob_all[:n_ln], 1e-7, 1.0 - 1e-7))
                u_unif = sob_all[n_ln:]
            else:
                z_std = rep_rng.normal(size=(n_ln, d))
                u_unif = rep_rng.uniform(0.0, 1.0, size=(n_unif, d))

            z_ln = mu_z + z_std @ l_chol.T
            u_ln = 1.0 / (1.0 + np.exp(-np.clip(z_ln, -30.0, 30.0)))
            u_all = np.vstack([u_ln, u_unif]) if n_unif > 0 else u_ln

            u_clip = np.clip(u_all, 1e-12, 1.0 - 1e-12)
            z_all = np.log(u_clip) - np.log1p(-u_clip)
            diff_z = z_all - mu_z
            w_z = cho_solve((l_chol, True), diff_z.T, check_finite=False).T
            quad_z = np.sum(diff_z * w_z, axis=1)
            log_jac = np.sum(np.log(u_clip) + np.log1p(-u_clip), axis=1)
            log_q_ln = log_norm_c - 0.5 * quad_z - log_jac

            if n_unif > 0:
                log_q_def = np.logaddexp(log_w_ln + log_q_ln, log_w_unif)
            else:
                log_q_def = log_q_ln

            vals = np.asarray(self.evaluate(u_all), dtype=float)
            reps.append(float(logsumexp(vals - log_q_def) - math.log(n_per)))

        reps_arr = np.asarray(reps, dtype=float)
        lz = float(logsumexp(reps_arr) - math.log(n_rep))
        lz_err = (
            float(np.std(reps_arr, ddof=1) / math.sqrt(n_rep)) if n_rep > 1 else 0.0
        )
        return (lz, lz_err) if return_err else lz
