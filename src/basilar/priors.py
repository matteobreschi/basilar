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
        """
        self.dim = dim
        self.names = names
        self.prior_transforms = prior_transforms
        self.cdf_transforms = cdf_transforms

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
            else:
                raise ValueError(f"Unsupported distribution type: {dist_type}")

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
