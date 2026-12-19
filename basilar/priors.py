import numpy as np


def uniform_inv(u, a=0.0, b=1.0):
    """
    Inverse CDF (quantile function) of the Uniform distribution on [a, b].

    Parameters:
        u (array-like): Probabilities in [0, 1].
        a (float): Lower bound.
        b (float): Upper bound.

    Returns:
        numpy.ndarray: Quantiles.
    """
    u = np.asarray(u, dtype=float)
    if np.any(u < 0.0) or np.any(u > 1.0):
        raise ValueError("Input probabilities u must be strictly within [0, 1].")
    return a + (b - a) * u


def normal_inv(u, mu=0.0, sigma=1.0):
    """
    Inverse CDF (quantile function) of the Normal distribution.

    Parameters:
        u (array-like): Probabilities in [0, 1].
        mu (float): Mean.
        sigma (float): Standard deviation.

    Returns:
        numpy.ndarray: Quantiles.
    """
    u = np.asarray(u, dtype=float)
    if np.any(u < 0.0) or np.any(u > 1.0):
        raise ValueError("Input probabilities u must be strictly within [0, 1].")
    if sigma <= 0.0:
        raise ValueError("Standard deviation sigma must be positive.")
    from scipy import stats

    return stats.norm.ppf(u, loc=mu, scale=sigma)


def beta_inv(u, alpha=1.0, beta=1.0):
    """
    Inverse CDF (quantile function) of the Beta distribution.

    Parameters:
        u (array-like): Probabilities in [0, 1].
        alpha (float): Shape parameter (a > 0).
        beta (float): Shape parameter (b > 0).

    Returns:
        numpy.ndarray: Quantiles.
    """
    u = np.asarray(u, dtype=float)
    if np.any(u < 0.0) or np.any(u > 1.0):
        raise ValueError("Input probabilities u must be strictly within [0, 1].")
    if alpha <= 0.0 or beta <= 0.0:
        raise ValueError("Beta shape parameters alpha and beta must be positive.")
    from scipy import stats

    return stats.beta.ppf(u, a=alpha, b=beta)


def gamma_inv(u, shape=1.0, scale=1.0):
    """
    Inverse CDF (quantile function) of the Gamma distribution.

    Parameters:
        u (array-like): Probabilities in [0, 1].
        shape (float): Shape parameter (k > 0).
        scale (float): Scale parameter (theta > 0).

    Returns:
        numpy.ndarray: Quantiles.
    """
    u = np.asarray(u, dtype=float)
    if np.any(u < 0.0) or np.any(u > 1.0):
        raise ValueError("Input probabilities u must be strictly within [0, 1].")
    if shape <= 0.0 or scale <= 0.0:
        raise ValueError("Gamma shape and scale parameters must be positive.")
    from scipy import stats

    return stats.gamma.ppf(u, a=shape, scale=scale)


def lognormal_inv(u, mu=0.0, sigma=1.0):
    """
    Inverse CDF (quantile function) of the Log-Normal distribution.

    Parameters:
        u (array-like): Probabilities in [0, 1].
        mu (float): Location parameter (mean of the underlying normal).
        sigma (float): Scale parameter (std dev of the underlying normal).

    Returns:
        numpy.ndarray: Quantiles.
    """
    u = np.asarray(u, dtype=float)
    if np.any(u < 0.0) or np.any(u > 1.0):
        raise ValueError("Input probabilities u must be strictly within [0, 1].")
    if sigma <= 0.0:
        raise ValueError("Log-normal scale parameter sigma must be positive.")
    from scipy import stats

    return stats.lognorm.ppf(u, s=sigma, scale=np.exp(mu))


def exponential_inv(u, lambd=1.0):
    """
    Inverse CDF (quantile function) of the Exponential distribution.

    Parameters:
        u (array-like): Probabilities in [0, 1].
        lambd (float): Rate parameter (lambda > 0).

    Returns:
        numpy.ndarray: Quantiles.
    """
    u = np.asarray(u, dtype=float)
    if np.any(u < 0.0) or np.any(u > 1.0):
        raise ValueError("Input probabilities u must be strictly within [0, 1].")
    if lambd <= 0.0:
        raise ValueError("Exponential rate parameter lambd must be positive.")
    from scipy import stats

    return stats.expon.ppf(u, scale=1.0 / lambd)


def uniform_cdf(theta, a=0.0, b=1.0):
    """
    Cumulative distribution function (CDF) of the Uniform distribution on [a, b].

    Parameters:
        theta (array-like): Mapped values.
        a (float): Lower bound.
        b (float): Upper bound.

    Returns:
        numpy.ndarray: Cumulative probabilities.
    """
    theta = np.asarray(theta, dtype=float)
    if b <= a:
        raise ValueError("Upper bound b must be greater than lower bound a.")
    # Clamp to [0, 1] for points outside [a, b]
    return np.clip((theta - a) / (b - a), 0.0, 1.0)


def normal_cdf(theta, mu=0.0, sigma=1.0):
    """
    Cumulative distribution function (CDF) of the Normal distribution.

    Parameters:
        theta (array-like): Mapped values.
        mu (float): Mean.
        sigma (float): Standard deviation.

    Returns:
        numpy.ndarray: Cumulative probabilities.
    """
    theta = np.asarray(theta, dtype=float)
    if sigma <= 0.0:
        raise ValueError("Standard deviation sigma must be positive.")
    from scipy import stats

    return stats.norm.cdf(theta, loc=mu, scale=sigma)


def beta_cdf(theta, alpha=1.0, beta=1.0):
    """
    Cumulative distribution function (CDF) of the Beta distribution.

    Parameters:
        theta (array-like): Mapped values.
        alpha (float): Shape parameter (a > 0).
        beta (float): Shape parameter (b > 0).

    Returns:
        numpy.ndarray: Cumulative probabilities.
    """
    theta = np.asarray(theta, dtype=float)
    if alpha <= 0.0 or beta <= 0.0:
        raise ValueError("Beta shape parameters alpha and beta must be positive.")
    from scipy import stats

    return stats.beta.cdf(theta, a=alpha, b=beta)


def gamma_cdf(theta, shape=1.0, scale=1.0):
    """
    Cumulative distribution function (CDF) of the Gamma distribution.

    Parameters:
        theta (array-like): Mapped values.
        shape (float): Shape parameter (k > 0).
        scale (float): Scale parameter (theta > 0).

    Returns:
        numpy.ndarray: Cumulative probabilities.
    """
    theta = np.asarray(theta, dtype=float)
    if shape <= 0.0 or scale <= 0.0:
        raise ValueError("Gamma shape and scale parameters must be positive.")
    from scipy import stats

    return stats.gamma.cdf(theta, a=shape, scale=scale)


def lognormal_cdf(theta, mu=0.0, sigma=1.0):
    """
    Cumulative distribution function (CDF) of the Log-Normal distribution.

    Parameters:
        theta (array-like): Mapped values.
        mu (float): Location parameter (mean of the underlying normal).
        sigma (float): Scale parameter (std dev of the underlying normal).

    Returns:
        numpy.ndarray: Cumulative probabilities.
    """
    theta = np.asarray(theta, dtype=float)
    if sigma <= 0.0:
        raise ValueError("Log-normal scale parameter sigma must be positive.")
    from scipy import stats

    return stats.lognorm.cdf(theta, s=sigma, scale=np.exp(mu))


def exponential_cdf(theta, lambd=1.0):
    """
    Cumulative distribution function (CDF) of the Exponential distribution.

    Parameters:
        theta (array-like): Mapped values.
        lambd (float): Rate parameter (lambda > 0).

    Returns:
        numpy.ndarray: Cumulative probabilities.
    """
    theta = np.asarray(theta, dtype=float)
    if lambd <= 0.0:
        raise ValueError("Exponential rate parameter lambd must be positive.")
    from scipy import stats

    return stats.expon.cdf(theta, scale=1.0 / lambd)


VALID_BOUNDARIES = ("reflective", "periodic")
VALID_INTERP_METHODS = ("linear", "pchip")


def _normalize_interp(interp):
    """Validate and normalize a grid interpolation method."""
    if not isinstance(interp, str):
        raise ValueError(
            f"Invalid interpolation method '{interp}'. Choose from {VALID_INTERP_METHODS}."
        )
    v = interp.strip().lower()
    if v not in VALID_INTERP_METHODS:
        raise ValueError(
            f"Invalid interpolation method '{interp}'. Choose from {VALID_INTERP_METHODS}."
        )
    return v


def _eval_log_prior_1d(log_prior, theta_grid):
    """Evaluate a 1D log-prior callable on a grid, preferring vectorized batch evaluation."""
    if not callable(log_prior):
        raise TypeError("log_prior must be a callable.")
    try:
        vals = np.asarray(log_prior(theta_grid), dtype=float)
        if vals.shape == theta_grid.shape:
            return vals
    except Exception:
        pass
    return np.array([float(log_prior(float(x))) for x in theta_grid], dtype=float)


def _eval_log_prior_nd(log_prior, grid_points):
    """Evaluate an N-D log-prior callable on (G, N) points, preferring vectorized batch evaluation."""
    if not callable(log_prior):
        raise TypeError("log_prior must be a callable.")
    n_pts = grid_points.shape[0]
    try:
        vals = np.asarray(log_prior(grid_points), dtype=float)
        if vals.shape == (n_pts,):
            return vals
        if vals.ndim == 2 and vals.shape == (n_pts, 1):
            return vals[:, 0]
    except Exception:
        pass
    return np.array([float(log_prior(row)) for row in grid_points], dtype=float)


def _normalize_log_weights_to_density(log_p):
    """Convert log-prior values to finite non-negative unnormalized density weights."""
    finite_mask = np.isfinite(log_p)
    if not np.any(finite_mask):
        raise ValueError("log_prior returned no finite values on the specified grid.")
    max_lp = float(np.max(log_p[finite_mask]))
    weights = np.zeros_like(log_p, dtype=float)
    weights[finite_mask] = np.exp(np.clip(log_p[finite_mask] - max_lp, -745.0, 0.0))
    return weights


def _trapezoidal_cdf_1d(weights, grid):
    """Compute a strictly increasing normalized CDF in [0, 1] along the last axis."""
    dx = np.diff(grid)
    seg = 0.5 * (weights[..., :-1] + weights[..., 1:]) * dx
    cdf = np.zeros_like(weights, dtype=float)
    cdf[..., 1:] = np.cumsum(seg, axis=-1)
    total = cdf[..., -1:]
    zero_mass = total <= 0.0
    u_lin = np.linspace(0.0, 1.0, grid.size, dtype=float)
    safe_total = np.where(zero_mass, 1.0, total)
    cdf = cdf / safe_total
    if np.any(zero_mass):
        cdf = np.where(zero_mass, u_lin, cdf)
    # Tiny uniform blend guarantees strict monotonicity across flat zero-density plateaus.
    eps = 1e-12
    cdf = (1.0 - eps) * cdf + eps * u_lin
    cdf[..., 0] = 0.0
    cdf[..., -1] = 1.0
    return cdf


class _Tabulated1DInv:
    """Picklable 1D inverse-CDF (quantile) interpolator on a tabulated uniform grid."""

    def __init__(self, theta_grid, cdf_grid, interp="linear"):
        self.theta_grid = np.asarray(theta_grid, dtype=float)
        self.cdf_grid = np.asarray(cdf_grid, dtype=float)
        self.interp = _normalize_interp(interp)
        self._pchip = None
        if self.interp == "pchip":
            from scipy.interpolate import PchipInterpolator

            self._pchip = PchipInterpolator(self.cdf_grid, self.theta_grid, extrapolate=False)

    def __call__(self, u):
        u = np.asarray(u, dtype=float)
        if np.any(u < 0.0) or np.any(u > 1.0):
            raise ValueError("Input probabilities u must be strictly within [0, 1].")
        if self.interp == "linear":
            return np.interp(u, self.cdf_grid, self.theta_grid)
        out = self._pchip(u)
        return np.clip(out, self.theta_grid[0], self.theta_grid[-1])


class _Tabulated1DCdf:
    """Picklable 1D forward-CDF interpolator on a tabulated uniform grid."""

    def __init__(self, theta_grid, cdf_grid, interp="linear"):
        self.theta_grid = np.asarray(theta_grid, dtype=float)
        self.cdf_grid = np.asarray(cdf_grid, dtype=float)
        self.interp = _normalize_interp(interp)
        self._pchip = None
        if self.interp == "pchip":
            from scipy.interpolate import PchipInterpolator

            self._pchip = PchipInterpolator(self.theta_grid, self.cdf_grid, extrapolate=False)

    def __call__(self, theta):
        theta = np.asarray(theta, dtype=float)
        if self.interp == "linear":
            return np.interp(theta, self.theta_grid, self.cdf_grid)
        theta_c = np.clip(theta, self.theta_grid[0], self.theta_grid[-1])
        return np.clip(self._pchip(theta_c), 0.0, 1.0)


def _build_tabulated_1d_transforms(log_prior, a, b, n_grid=2048, interp="linear"):
    """Tabulate a 1D log_prior on [a, b] and return picklable (inv_fn, cdf_fn) callables."""
    a = float(a)
    b = float(b)
    if not (np.isfinite(a) and np.isfinite(b)) or b <= a:
        raise ValueError(f"Bounds must be finite with b > a, got ({a}, {b}).")
    n_grid = int(n_grid)
    if n_grid < 16:
        raise ValueError(f"n_grid must be >= 16, got {n_grid}.")
    interp = _normalize_interp(interp)

    theta_grid = np.linspace(a, b, n_grid, dtype=float)
    log_p = _eval_log_prior_1d(log_prior, theta_grid)
    weights = _normalize_log_weights_to_density(log_p)
    if float(np.trapezoid(weights, theta_grid) if hasattr(np, "trapezoid") else np.trapz(weights, theta_grid)) <= 0.0:
        raise ValueError("log_prior has zero integrated probability mass on [a, b].")

    cdf_grid = _trapezoidal_cdf_1d(weights, theta_grid)
    return _Tabulated1DInv(theta_grid, cdf_grid, interp=interp), _Tabulated1DCdf(
        theta_grid, cdf_grid, interp=interp
    )


class _JointGridPriorTransform:
    """Picklable N-D Rosenblatt conditional CDF/inverse-CDF on a uniform Cartesian grid."""

    def __init__(
        self,
        log_prior,
        bounds,
        n_grid=64,
        interp="linear",
        max_grid_points=2_000_000,
    ):
        self.dim = len(bounds)
        self.interp = _normalize_interp(interp)

        if np.ndim(n_grid) == 0:
            grid_sizes = [int(n_grid)] * self.dim
        else:
            grid_sizes = [int(g) for g in n_grid]
            if len(grid_sizes) != self.dim:
                raise ValueError("Length of n_grid must match number of bounds.")

        total_points = 1
        self.grids = []
        for d, ((a, b), k) in enumerate(zip(bounds, grid_sizes)):
            a, b = float(a), float(b)
            if not (np.isfinite(a) and np.isfinite(b)) or b <= a:
                raise ValueError(f"Bounds for dim {d} must be finite with b > a, got ({a}, {b}).")
            if k < 8:
                raise ValueError(f"Grid size for dim {d} must be >= 8, got {k}.")
            total_points *= k
            self.grids.append(np.linspace(a, b, k, dtype=float))

        if total_points > int(max_grid_points):
            raise ValueError(
                f"Joint grid requires {total_points} evaluations (> max_grid_points={max_grid_points}). "
                "Use separable 1D log_prior list for high dimensions or reduce n_grid."
            )

        mesh = np.meshgrid(*self.grids, indexing="ij")
        pts = np.column_stack([m.ravel() for m in mesh])
        log_p = _eval_log_prior_nd(log_prior, pts)
        weights = _normalize_log_weights_to_density(log_p).reshape(tuple(grid_sizes))

        # Precompute marginal weights W^{(d+1)} of shape (K_0, ..., K_d) from d = N-1 down to 0
        marginals = [None] * self.dim
        marginals[self.dim - 1] = weights
        for d in range(self.dim - 1, 0, -1):
            trap_fn = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
            marginals[d - 1] = trap_fn(marginals[d], x=self.grids[d], axis=-1)

        if float(
            (np.trapezoid if hasattr(np, "trapezoid") else np.trapz)(
                marginals[0], x=self.grids[0], axis=-1
            )
        ) <= 0.0:
            raise ValueError("Joint log_prior has zero integrated probability mass on bounds.")

        self.cond_cdfs = [
            _trapezoidal_cdf_1d(marginals[d], self.grids[d]) for d in range(self.dim)
        ]

    def _interp_cond_cdf_rows(self, d, theta_prefix):
        """Multilinearly interpolate cond_cdfs[d] at theta_prefix of shape (M, d) -> (M, K_d)."""
        table = self.cond_cdfs[d]
        if d == 0:
            return np.broadcast_to(table, (theta_prefix.shape[0], table.shape[0]))

        M = theta_prefix.shape[0]
        idxs = []
        ws = []
        for j in range(d):
            g = self.grids[j]
            idx = np.clip(np.searchsorted(g, theta_prefix[:, j], side="right") - 1, 0, g.size - 2)
            w = np.clip((theta_prefix[:, j] - g[idx]) / (g[idx + 1] - g[idx]), 0.0, 1.0)
            idxs.append(idx)
            ws.append(w)

        out = np.zeros((M, self.grids[d].size), dtype=float)
        for mask in range(1 << d):
            corner_idx = []
            weight = np.ones(M, dtype=float)
            for j in range(d):
                bit = (mask >> j) & 1
                corner_idx.append(idxs[j] + bit)
                weight *= ws[j] if bit else (1.0 - ws[j])
            out += weight[:, None] * table[tuple(corner_idx)]
        return out

    def map_u_to_theta(self, u):
        u = np.asarray(u, dtype=float)
        if np.any(u < 0.0) or np.any(u > 1.0):
            raise ValueError("Input probabilities u must be strictly within [0, 1].")
        single = u.ndim == 1
        if single:
            u = u[np.newaxis, :]
        M, N = u.shape
        theta = np.empty((M, N), dtype=float)

        # Dimension 0: direct 1D inverse lookup
        if self.interp == "linear":
            theta[:, 0] = np.interp(u[:, 0], self.cond_cdfs[0], self.grids[0])
        else:
            from scipy.interpolate import PchipInterpolator

            pchip0 = PchipInterpolator(self.cond_cdfs[0], self.grids[0], extrapolate=False)
            theta[:, 0] = np.clip(pchip0(u[:, 0]), self.grids[0][0], self.grids[0][-1])

        # Subsequent dimensions: vectorized conditional CDF interpolation + row-wise inversion
        row_arange = np.arange(M)
        for d in range(1, N):
            g = self.grids[d]
            cdf_rows = self._interp_cond_cdf_rows(d, theta[:, :d])
            u_d = u[:, d]
            if self.interp == "linear":
                # Count how many grid CDF entries are <= u_d for each row
                j = np.clip(np.sum(cdf_rows <= u_d[:, None], axis=1) - 1, 0, g.size - 2)
                c_lo = cdf_rows[row_arange, j]
                c_hi = cdf_rows[row_arange, j + 1]
                frac = np.where(c_hi > c_lo, (u_d - c_lo) / np.maximum(c_hi - c_lo, 1e-30), 0.0)
                theta[:, d] = g[j] + np.clip(frac, 0.0, 1.0) * (g[j + 1] - g[j])
            else:
                from scipy.interpolate import PchipInterpolator

                for m in range(M):
                    p = PchipInterpolator(cdf_rows[m], g, extrapolate=False)
                    theta[m, d] = float(np.clip(p(u_d[m]), g[0], g[-1]))

        return theta[0] if single else theta

    def map_theta_to_u(self, theta):
        theta = np.asarray(theta, dtype=float)
        single = theta.ndim == 1
        if single:
            theta = theta[np.newaxis, :]
        M, N = theta.shape
        u = np.empty((M, N), dtype=float)

        if self.interp == "linear":
            u[:, 0] = np.interp(theta[:, 0], self.grids[0], self.cond_cdfs[0])
        else:
            from scipy.interpolate import PchipInterpolator

            pchip0 = PchipInterpolator(self.grids[0], self.cond_cdfs[0], extrapolate=False)
            u[:, 0] = np.clip(pchip0(np.clip(theta[:, 0], self.grids[0][0], self.grids[0][-1])), 0.0, 1.0)

        for d in range(1, N):
            g = self.grids[d]
            cdf_rows = self._interp_cond_cdf_rows(d, theta[:, :d])
            th_d = np.clip(theta[:, d], g[0], g[-1])
            if self.interp == "linear":
                j = np.clip(np.searchsorted(g, th_d, side="right") - 1, 0, g.size - 2)
                w = np.clip((th_d - g[j]) / (g[j + 1] - g[j]), 0.0, 1.0)
                row_arange = np.arange(M)
                u[:, d] = np.clip(
                    (1.0 - w) * cdf_rows[row_arange, j] + w * cdf_rows[row_arange, j + 1],
                    0.0,
                    1.0,
                )
            else:
                from scipy.interpolate import PchipInterpolator

                for m in range(M):
                    p = PchipInterpolator(g, cdf_rows[m], extrapolate=False)
                    u[m, d] = float(np.clip(p(th_d[m]), 0.0, 1.0))

        return u[0] if single else u


def _normalize_boundary(value):
    """Validate and normalize a single boundary specification."""
    if isinstance(value, bool):
        return "periodic" if value else "reflective"
    if not isinstance(value, str):
        raise ValueError(
            f"Invalid boundary specification '{value}'. "
            f"Choose from {VALID_BOUNDARIES}."
        )
    v = value.strip().lower()
    if v in ("reflective", "reflect"):
        return "reflective"
    if v in ("periodic", "wrap", "wrapped"):
        return "periodic"
    raise ValueError(
        f"Invalid boundary specification '{value}'. "
        f"Choose from {VALID_BOUNDARIES}."
    )


class Prior:

    def __init__(
        self,
        dim,
        names=None,
        prior_transforms=None,
        cdf_transforms=None,
        boundaries=None,
        joint_transform=None,
    ):
        """
        Initialize a Prior with given transformation functions.

        Parameters:
            dim (int): Dimension of the prior distribution parameter space.
            names (list of str, optional): Names of the parameters for the prior distribution.
            prior_transforms (list of callables, optional): A list of functions that take an array
                of uniform samples in [0, 1] and transform them to the desired prior distribution.
            cdf_transforms (list of callables, optional): A list of functions that take an array
                of prior samples and transform them back to uniform [0, 1] space.
            boundaries (str or list of str, optional): Boundary condition per parameter,
                either 'reflective' (default) or 'periodic'. A single string applies to all
                dimensions.
            joint_transform (_JointGridPriorTransform, optional): Joint N-D Rosenblatt
                transform object handling coupled prior/CDF mappings.
        """
        self.dim = dim
        self.names = names
        self.prior_transforms = prior_transforms
        self.cdf_transforms = cdf_transforms
        self._joint_transform = joint_transform

        if boundaries is None:
            self.boundaries = ["reflective"] * self.dim
        elif isinstance(boundaries, (str, bool)):
            self.boundaries = [_normalize_boundary(boundaries)] * self.dim
        else:
            if len(boundaries) != self.dim:
                raise ValueError(
                    "Length of boundaries must match the dimension of the prior."
                )
            self.boundaries = [_normalize_boundary(b) for b in boundaries]
        self.is_periodic = np.array(
            [b == "periodic" for b in self.boundaries], dtype=bool
        )

        if self.prior_transforms is not None:
            if len(self.prior_transforms) != self.dim:
                raise ValueError(
                    "Length of prior_transforms must match the dimension of the prior."
                )
            for transform in self.prior_transforms:
                if not callable(transform):
                    raise ValueError(
                        "Each prior transform must be a callable function."
                    )

        if self.cdf_transforms is not None:
            if len(self.cdf_transforms) != self.dim:
                raise ValueError(
                    "Length of cdf_transforms must match the dimension of the prior."
                )
            for transform in self.cdf_transforms:
                if not callable(transform):
                    raise ValueError(
                        "Each cdf transform must be a callable function."
                    )

        if self.names is not None:
            if len(self.names) != self.dim:
                raise ValueError(
                    "Length of names must match the dimension of the prior."
                )
        else:
            self.names = [f"theta_{i}" for i in range(self.dim)]

    def map_u_to_theta(self, u):
        """
        Map uniform coordinates u in [0, 1]^N to real/prior space theta.

        Parameters:
            u (numpy.ndarray): Array of shape (M, N) or (N,).

        Returns:
            numpy.ndarray: Mapped coordinates in prior space.
        """
        u = np.asarray(u, dtype=float)
        single_point = u.ndim == 1
        if single_point:
            u = u[np.newaxis, :]

        if self._joint_transform is not None:
            theta = self._joint_transform.map_u_to_theta(u)
            return theta[0] if single_point else theta

        M, N = u.shape
        theta = np.zeros_like(u)

        if self.prior_transforms is not None:
            for d in range(N):
                transform = self.prior_transforms[d]
                theta[:, d] = transform(u[:, d])
        else:
            theta = u.copy()

        if single_point:
            return theta[0]
        return theta

    def map_theta_to_u(self, theta):
        """
        Map coordinates in physical prior space theta to uniform coordinates u in [0, 1]^N.

        Parameters:
            theta (numpy.ndarray): Array of shape (M, N) or (N,).

        Returns:
            numpy.ndarray: Mapped coordinates in uniform space.
        """
        theta = np.asarray(theta, dtype=float)
        single_point = theta.ndim == 1
        if single_point:
            theta = theta[np.newaxis, :]

        if self._joint_transform is not None:
            u = self._joint_transform.map_theta_to_u(theta)
            return u[0] if single_point else u

        M, N = theta.shape
        u = np.zeros_like(theta)

        if self.cdf_transforms is not None:
            for d in range(N):
                transform = self.cdf_transforms[d]
                u[:, d] = transform(theta[:, d])
        else:
            u = theta.copy()

        if single_point:
            return u[0]
        return u

    def sample(self, num_samples=1, seed=None):
        """
        Generate random samples directly in physical prior space.

        Parameters:
            num_samples (int): Number of samples to generate.
            seed (int, optional): Random seed for reproducible draws.

        Returns:
            numpy.ndarray: Array of shape (num_samples, dim) of samples in prior space.
        """
        if seed is not None:
            u = np.random.default_rng(seed).uniform(0.0, 1.0, size=(num_samples, self.dim))
        else:
            u = np.random.uniform(0.0, 1.0, size=(num_samples, self.dim))
        return self.map_u_to_theta(u)

    @classmethod
    def from_distributions(cls, dist_configs, names=None, boundaries=None):
        """
        Create a Prior from a list of distribution configurations.

        Parameters:
            dist_configs (list): A list of dictionaries or tuples.
                If a dictionary: {"type": "normal", "mu": 0, "sigma": 1}
                    Optionally includes "boundary": "reflective" | "periodic"
                    (or boolean "periodic": True | False).
                If a tuple: ("normal", 0, 1) or ("uniform", 0, 5)
            names (list of str, optional): Parameter names.
            boundaries (str or list of str, optional): Default boundary condition(s)
                ('reflective' or 'periodic') for parameters that do not specify one
                in their dictionary config.

        Returns:
            Prior: A new Prior instance.
        """
        import functools

        inv_mappers = {
            "uniform": uniform_inv,
            "normal": normal_inv,
            "beta": beta_inv,
            "gamma": gamma_inv,
            "lognormal": lognormal_inv,
            "exponential": exponential_inv,
        }

        cdf_mappers = {
            "uniform": uniform_cdf,
            "normal": normal_cdf,
            "beta": beta_cdf,
            "gamma": gamma_cdf,
            "lognormal": lognormal_cdf,
            "exponential": exponential_cdf,
        }

        prior_transforms = []
        cdf_transforms = []

        dim = len(dist_configs)
        if boundaries is None:
            default_boundaries = ["reflective"] * dim
        elif isinstance(boundaries, (str, bool)):
            default_boundaries = [_normalize_boundary(boundaries)] * dim
        else:
            if len(boundaries) != dim:
                raise ValueError(
                    "Length of boundaries must match the number of distributions."
                )
            default_boundaries = [_normalize_boundary(b) for b in boundaries]

        resolved_boundaries = []

        for idx, cfg in enumerate(dist_configs):
            b_spec = default_boundaries[idx]
            if isinstance(cfg, dict):
                cfg = cfg.copy()
                dist_type = cfg.pop("type").lower()
                has_boundary = "boundary" in cfg
                has_periodic = "periodic" in cfg
                if has_boundary and has_periodic:
                    b1 = _normalize_boundary(cfg.pop("boundary"))
                    b2 = _normalize_boundary(bool(cfg.pop("periodic")))
                    if b1 != b2:
                        raise ValueError(
                            f"Conflicting 'boundary' ({b1}) and 'periodic' ({b2}) "
                            f"settings for parameter index {idx}."
                        )
                    b_spec = b1
                elif has_boundary:
                    b_spec = _normalize_boundary(cfg.pop("boundary"))
                elif has_periodic:
                    b_spec = _normalize_boundary(bool(cfg.pop("periodic")))
                params = cfg
            elif isinstance(cfg, (tuple, list)):
                dist_type = cfg[0].lower()
                # Positional arguments mapping:
                if dist_type == "uniform":
                    keys = ["a", "b"]
                elif dist_type == "normal":
                    keys = ["mu", "sigma"]
                elif dist_type == "beta":
                    keys = ["alpha", "beta"]
                elif dist_type == "gamma":
                    keys = ["shape", "scale"]
                elif dist_type == "lognormal":
                    keys = ["mu", "sigma"]
                elif dist_type == "exponential":
                    keys = ["lambd"]
                else:
                    raise ValueError(f"Unknown distribution type: {dist_type}")
                params = dict(zip(keys, cfg[1:]))
            else:
                raise TypeError("Each distribution config must be a dict or tuple/list.")

            # Standardize distribution type name
            if dist_type in ["unif", "uniform"]:
                dist_type = "uniform"
            elif dist_type in ["norm", "normal"]:
                dist_type = "normal"
            elif dist_type in ["beta"]:
                dist_type = "beta"
            elif dist_type in ["gamma"]:
                dist_type = "gamma"
            elif dist_type in ["lognorm", "lognormal"]:
                dist_type = "lognormal"
            elif dist_type in ["expon", "exponential", "exp"]:
                dist_type = "exponential"
            elif dist_type in ["custom", "log_prior", "tabulated"]:
                dist_type = "custom"
            else:
                raise ValueError(f"Unsupported distribution type: {dist_type}")

            if dist_type == "custom":
                if "log_prior" not in params:
                    raise ValueError(
                        f"Custom distribution at index {idx} requires a 'log_prior' callable."
                    )
                lp_fn = params.pop("log_prior")
                if "bounds" in params:
                    a, b = params.pop("bounds")
                elif "a" in params and "b" in params:
                    a = params.pop("a")
                    b = params.pop("b")
                else:
                    raise ValueError(
                        f"Custom distribution at index {idx} requires finite 'a' and 'b' (or 'bounds=(a, b)')."
                    )
                n_grid = params.pop("n_grid", 2048)
                interp = params.pop("interp", "linear")
                if params:
                    raise ValueError(
                        f"Unexpected parameters for custom distribution at index {idx}: {list(params.keys())}"
                    )
                inv_fun, cdf_fun = _build_tabulated_1d_transforms(
                    lp_fn, a, b, n_grid=n_grid, interp=interp
                )
                prior_transforms.append(inv_fun)
                cdf_transforms.append(cdf_fun)
            else:
                inv_fun = inv_mappers[dist_type]
                cdf_fun = cdf_mappers[dist_type]
                prior_transforms.append(functools.partial(inv_fun, **params))
                cdf_transforms.append(functools.partial(cdf_fun, **params))
            resolved_boundaries.append(b_spec)

        return cls(
            dim=dim,
            names=names,
            prior_transforms=prior_transforms,
            cdf_transforms=cdf_transforms,
            boundaries=resolved_boundaries,
        )

    @classmethod
    def from_log_prior(
        cls,
        log_prior,
        bounds,
        n_grid=None,
        interp="linear",
        names=None,
        boundaries=None,
        joint=False,
        max_grid_points=2_000_000,
    ):
        """
        Create a Prior from arbitrary user-defined log-prior callable(s) on finite bounds.

        Evaluates ``log_prior`` on a uniform grid, constructs the normalized CDF via
        trapezoidal integration, and builds picklable forward and inverse prior transforms.

        Parameters:
            log_prior (callable or list of callables): Either a list of N 1D callables
                (separable prior scaling O(N * n_grid)), or a single callable (for 1D, or
                for coupled N-D when ``joint=True``).
            bounds (tuple or list of tuples): ``(a, b)`` for 1D, or sequence of N ``(a_d, b_d)``
                pairs.
            n_grid (int or list of int, optional): Number of uniform grid points per dimension.
                Defaults to 2048 for separable 1D, or ``128`` (2D) / ``64`` (3D+) when ``joint=True``.
            interp (str): Grid interpolation method, ``"linear"`` (default) or ``"pchip"``.
            names (list of str, optional): Parameter names.
            boundaries (str or list of str, optional): Boundary conditions ('reflective' or 'periodic').
            joint (bool): If True, treat ``log_prior`` as a coupled N-D log-density and build a
                Rosenblatt conditional grid transform on the Cartesian product grid.
            max_grid_points (int): Safety cap on total Cartesian grid evaluations when ``joint=True``.

        Returns:
            Prior: A new Prior instance.
        """
        # Normalize bounds to list of (a, b) pairs
        if (
            isinstance(bounds, (tuple, list))
            and len(bounds) == 2
            and not isinstance(bounds[0], (tuple, list, np.ndarray))
        ):
            bounds_list = [(float(bounds[0]), float(bounds[1]))]
        else:
            bounds_list = [(float(b[0]), float(b[1])) for b in bounds]

        dim = len(bounds_list)
        if dim < 1:
            raise ValueError("bounds must specify at least one dimension.")

        if joint and dim > 1:
            if not callable(log_prior):
                raise TypeError("When joint=True, log_prior must be a single callable.")
            eff_n_grid = (128 if dim == 2 else 64) if n_grid is None else n_grid
            joint_tf = _JointGridPriorTransform(
                log_prior=log_prior,
                bounds=bounds_list,
                n_grid=eff_n_grid,
                interp=interp,
                max_grid_points=max_grid_points,
            )
            return cls(
                dim=dim,
                names=names,
                boundaries=boundaries,
                joint_transform=joint_tf,
            )

        eff_n_grid = 2048 if n_grid is None else n_grid

        # Separable 1D path (either single 1D callable or list of N 1D callables)
        if callable(log_prior):
            if dim != 1:
                raise ValueError(
                    "Received a single log_prior callable with dim > 1. "
                    "Pass a list of N 1D callables for a separable prior, or set joint=True "
                    "for a coupled N-D Rosenblatt grid prior."
                )
            lp_list = [log_prior]
        else:
            lp_list = list(log_prior)
            if len(lp_list) != dim:
                raise ValueError(
                    f"Length of log_prior ({len(lp_list)}) must match number of bounds ({dim})."
                )

        if np.ndim(eff_n_grid) == 0:
            grid_sizes = [int(eff_n_grid)] * dim
        else:
            grid_sizes = [int(g) for g in eff_n_grid]
            if len(grid_sizes) != dim:
                raise ValueError("Length of n_grid must match number of dimensions.")

        prior_transforms = []
        cdf_transforms = []
        for lp_fn, (a, b), ng in zip(lp_list, bounds_list, grid_sizes):
            inv_fun, cdf_fun = _build_tabulated_1d_transforms(
                lp_fn, a, b, n_grid=ng, interp=interp
            )
            prior_transforms.append(inv_fun)
            cdf_transforms.append(cdf_fun)

        return cls(
            dim=dim,
            names=names,
            prior_transforms=prior_transforms,
            cdf_transforms=cdf_transforms,
            boundaries=boundaries,
        )
