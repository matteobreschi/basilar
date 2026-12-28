import math
import warnings
import numpy as np

def closure(x):
    """
    Normalize compositional data vectors to sum to 1.
    
    Parameters:
        x (array-like): Input array. The last axis is normalized.
        
    Returns:
        numpy.ndarray: Normalized composition.
    """
    x = np.asarray(x, dtype=float)
    if np.any(x < 0):
        raise ValueError("Compositional data must be non-negative.")
    total = np.sum(x, axis=-1, keepdims=True)
    if np.any(total == 0):
        raise ValueError("Sum of components cannot be zero.")
    return x / total

def alr(x, ref_idx=-1):
    """
    Additive log-ratio (ALR) transformation.
    
    Parameters:
        x (array-like): Compositional data (strictly positive).
        ref_idx (int): Index of the reference component. Default is -1 (last).
        
    Returns:
        numpy.ndarray: ALR-transformed coordinates of dimension D-1.
    """
    x = closure(x)
    if np.any(x <= 0):
        raise ValueError("ALR requires strictly positive compositions (no zero components).")
    
    d = x.shape[-1]
    ref = ref_idx if ref_idx >= 0 else d + ref_idx
    if ref < 0 or ref >= d:
        raise ValueError(f"Reference index {ref_idx} is out of bounds for dimension {d}.")
        
    ref_val = x[..., ref:ref+1]
    other_indices = [i for i in range(d) if i != ref]
    others = x[..., other_indices]
    
    return np.log(others / ref_val)

def alr_inv(y, ref_idx=-1):
    """
    Inverse additive log-ratio (ALR) transformation.
    
    Parameters:
        y (array-like): Real-space coordinates of dimension D-1.
        ref_idx (int): Index of the reference component. Default is -1 (last).
        
    Returns:
        numpy.ndarray: Reconstructed composition summing to 1.
    """
    y = np.asarray(y, dtype=float)
    d = y.shape[-1] + 1
    ref = ref_idx if ref_idx >= 0 else d + ref_idx
    if ref < 0 or ref >= d:
        raise ValueError(f"Reference index {ref_idx} is out of bounds for dimension {d}.")
        
    exp_y = np.exp(y)
    
    shape = list(y.shape)
    shape[-1] = d
    res = np.ones(shape, dtype=float)
    
    other_indices = [i for i in range(d) if i != ref]
    res[..., other_indices] = exp_y
    
    return closure(res)

def clr(x):
    """
    Centered log-ratio (CLR) transformation.
    
    Parameters:
        x (array-like): Compositional data (strictly positive).
        
    Returns:
        numpy.ndarray: CLR-transformed coordinates of dimension D.
    """
    x = closure(x)
    if np.any(x <= 0):
        raise ValueError("CLR requires strictly positive compositions.")
    
    log_x = np.log(x)
    mean_log = np.mean(log_x, axis=-1, keepdims=True)
    return log_x - mean_log

def clr_inv(y):
    """
    Inverse centered log-ratio (CLR) transformation.
    
    Parameters:
        y (array-like): Real-space coordinates of dimension D.
        
    Returns:
        numpy.ndarray: Reconstructed composition summing to 1.
    """
    y = np.asarray(y, dtype=float)
    return closure(np.exp(y))

def default_ilr_basis(d):
    """
    Generate the standard Helmert orthonormal basis for ILR in dimension d.
    
    Parameters:
        d (int): Dimension of the simplex representation.
        
    Returns:
        numpy.ndarray: Matrix of shape (d, d-1) with orthonormal columns.
    """
    if d < 2:
        raise ValueError("Simplex dimension d must be at least 2.")
    V = np.zeros((d, d - 1))
    for j in range(1, d):
        val = 1.0 / np.sqrt(j * (j + 1))
        V[:j, j - 1] = val
        V[j, j - 1] = -j * val
    return V

def ilr(x, V=None):
    """
    Isometric log-ratio (ILR) transformation.
    
    Parameters:
        x (array-like): Compositional data (strictly positive).
        V (array-like, optional): Orthonormal basis matrix of shape (D, D-1).
        
    Returns:
        numpy.ndarray: ILR-transformed coordinates of dimension D-1.
    """
    x = closure(x)
    d = x.shape[-1]
    if V is None:
        V = default_ilr_basis(d)
    else:
        V = np.asarray(V, dtype=float)
        if V.shape != (d, d - 1):
            raise ValueError(f"Orthonormal basis matrix V must have shape ({d}, {d-1}).")
            
    clr_x = clr(x)
    return np.matmul(clr_x, V)

def ilr_inv(y, V=None):
    """
    Inverse isometric log-ratio (ILR) transformation.
    
    Parameters:
        y (array-like): Real-space coordinates of dimension D-1.
        V (array-like, optional): Orthonormal basis matrix of shape (D, D-1).
        
    Returns:
        numpy.ndarray: Reconstructed composition summing to 1.
    """
    y = np.asarray(y, dtype=float)
    d_minus_1 = y.shape[-1]
    d = d_minus_1 + 1
    if V is None:
        V = default_ilr_basis(d)
    else:
        V = np.asarray(V, dtype=float)
        if V.shape != (d, d - 1):
            raise ValueError(f"Orthonormal basis matrix V must have shape ({d}, {d-1}).")
            
    clr_y = np.matmul(y, V.T)
    return clr_inv(clr_y)


def autocovariance(x):
    """
    Compute autocovariance of 1D array x using FFT for efficiency.
    """
    n = len(x)
    if n == 0:
        return np.array([], dtype=float)
    x_centered = x - np.mean(x)
    n_padded = 2 ** int(np.ceil(np.log2(2 * n - 1)))
    x_fft = np.fft.fft(x_centered, n=n_padded)
    acf_fft = x_fft * np.conjugate(x_fft)
    acf = np.fft.ifft(acf_fft).real[:n]
    return acf / n


def integrated_autocorrelation_time(x, c=5.0):
    """
    Compute the Integrated Autocorrelation Time (IACT) of a 1D sequence x
    using Sokal's adaptive windowing method.
    """
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n < 3:
        return 1.0

    cov = autocovariance(x)
    if len(cov) == 0 or cov[0] <= 1e-15:
        return 1.0

    rho = cov / cov[0]

    tau = 1.0
    for lag in range(1, n):
        tau += 2.0 * rho[lag]
        if lag >= c * tau:
            break

    return max(1.0, tau)


def gelman_rubin(chains):
    """
    Compute the Gelman-Rubin diagnostic (R-hat) for MCMC chains.

    Parameters:
        chains (array-like): MCMC samples of shape (M, N, D) or (M, N),
                             where M is the number of chains, N is the chain length,
                             and D is the dimension of the parameters.

    Returns:
        numpy.ndarray or float: R-hat values for each parameter.
    """
    chains = np.asarray(chains, dtype=float)
    if chains.ndim == 2:
        _warn_if_flattened_2d(chains, "mcmc_diagnostics")
        chains = chains[..., np.newaxis]
    elif chains.ndim < 2:
        raise ValueError("chains must have at least 2 dimensions (M, N).")

    M, N, D = chains.shape
    if M < 2:
        raise ValueError("Gelman-Rubin diagnostic requires at least 2 chains.")
    if N < 2:
        raise ValueError("Chain length N must be at least 2.")

    chain_means = np.mean(chains, axis=1)
    overall_mean = np.mean(chain_means, axis=0)
    chain_vars = np.var(chains, axis=1, ddof=1)

    W = np.mean(chain_vars, axis=0)
    B = (N / (M - 1)) * np.sum((chain_means - overall_mean) ** 2, axis=0)

    var_est = ((N - 1) / N) * W + (1.0 / N) * B

    r_hat = np.zeros(D)
    for d in range(D):
        if W[d] <= 1e-15:
            r_hat[d] = 1.0
        else:
            r_hat[d] = np.sqrt(var_est[d] / W[d])

    if D == 1:
        return float(r_hat[0])
    return r_hat


def effective_sample_size(chains):
    """
    Compute the Effective Sample Size (ESS) for MCMC chains.

    Parameters:
        chains (array-like): MCMC samples of shape (M, N, D) or (M, N).

    Returns:
        numpy.ndarray or float: ESS values for each parameter.
    """
    chains = np.asarray(chains, dtype=float)
    if chains.ndim == 2:
        _warn_if_flattened_2d(chains, "mcmc_diagnostics")
        chains = chains[..., np.newaxis]
    elif chains.ndim < 2:
        raise ValueError("chains must have at least 2 dimensions (M, N).")

    M, N, D = chains.shape
    ess = np.zeros(D)

    for d in range(D):
        iacts = []
        for m in range(M):
            iacts.append(integrated_autocorrelation_time(chains[m, :, d]))
        mean_iact = np.mean(iacts)
        ess[d] = (M * N) / mean_iact

    if D == 1:
        return float(ess[0])
    return ess


def _warn_if_flattened_2d(arr, func_name):
    """Warn when a 2D array looks like flattened (n_samples, dim) rather than (n_chains, n_steps)."""
    if arr.ndim == 2 and arr.shape[0] > 4 * arr.shape[1] and arr.shape[1] <= 32:
        warnings.warn(
            f"{func_name} received a 2D array of shape {arr.shape}, which is interpreted as "
            f"M={arr.shape[0]} chains of length N={arr.shape[1]} in D=1. If this is a flattened "
            "(n_samples, dim) array, pass return_chains=True to sample_production().",
            UserWarning,
            stacklevel=3,
        )


def _split_chains(chains):
    """
    Split MCMC chains (M, N, D) into two halves (2*M, N//2, D), dropping the
    trailing odd sample if N is odd (Vehtari et al., 2021).
    """
    arr = np.asarray(chains, dtype=float)
    if arr.ndim == 2:
        _warn_if_flattened_2d(arr, "_split_chains")
        arr = arr[..., np.newaxis]
    elif arr.ndim != 3:
        raise ValueError("chains must have shape (M, N) or (M, N, D).")
    M, N, D = arr.shape
    if N < 4:
        return None
    n_half = N // 2
    first = arr[:, :n_half, :]
    second = arr[:, n_half : 2 * n_half, :]
    return np.concatenate([first, second], axis=0)


def _rank_normalize_2d(split_2d):
    """Apply pooled average ranks + Blom normal-scores transform (ndtri)."""
    from scipy.special import ndtri
    from scipy.stats import rankdata

    m_s, n_s = split_2d.shape
    S = m_s * n_s
    r = rankdata(split_2d.ravel(), method="average")
    z = ndtri((r - 0.375) / (S + 0.25))
    return z.reshape(m_s, n_s)


def _classic_r_hat_1d(chains_2d):
    """Classic Gelman-Rubin R-hat on a 2D array (M_split, N_split)."""
    m_s, n_s = chains_2d.shape
    if m_s < 2 or n_s < 2:
        return float("nan")
    chain_means = np.mean(chains_2d, axis=1)
    overall_mean = float(np.mean(chain_means))
    chain_vars = np.var(chains_2d, axis=1, ddof=1)
    W = float(np.mean(chain_vars))
    if not np.isfinite(W) or W <= 1e-15:
        if float(np.var(chain_means)) <= 1e-15:
            return 1.0
        return float("inf")
    B = (n_s / float(m_s - 1)) * float(np.sum((chain_means - overall_mean) ** 2))
    var_plus = ((n_s - 1.0) / n_s) * W + (1.0 / n_s) * B
    return float(np.sqrt(max(var_plus / W, 1.0)))


def _split_chain_ess_1d(split_2d):
    """
    Vehtari et al. (2021) multi-chain split-chain ESS using FFT autocovariance,
    pooled variance var^+, and Geyer's initial positive/monotone sequence.
    """
    m_s, n_s = split_2d.shape
    S = float(m_s * n_s)
    if m_s < 2 or n_s < 4:
        return float(max(1.0, S))

    chain_means = np.mean(split_2d, axis=1)
    chain_vars = np.var(split_2d, axis=1, ddof=1)
    W = float(np.mean(chain_vars))
    if not np.isfinite(W) or W <= 1e-15:
        if float(np.var(chain_means)) <= 1e-15:
            return S
        return 1.0

    B = (n_s / float(m_s - 1)) * float(np.sum((chain_means - float(np.mean(chain_means))) ** 2))
    var_plus = ((n_s - 1.0) / n_s) * W + (1.0 / n_s) * B
    if not np.isfinite(var_plus) or var_plus <= 1e-15:
        return S

    # Mean autocovariance at each lag via FFT, aligned with unbiased chain_vars
    # (ddof=1) so acov_mean[0] == W identically for all n_s >= 4 (Vehtari et al., 2021).
    acov_mean = np.zeros(n_s, dtype=float)
    n_fft = 1 << int(np.ceil(np.log2(2 * n_s)))
    for m in range(m_s):
        x = split_2d[m] - chain_means[m]
        f = np.fft.rfft(x, n=n_fft)
        ac = np.fft.irfft(f * np.conjugate(f), n=n_fft)[:n_s]
        if ac[0] > 0.0 and chain_vars[m] > 0.0:
            acov_mean += ac * (chain_vars[m] / ac[0])
    acov_mean /= float(m_s)

    rho_hat = 1.0 - (W - acov_mean) / var_plus
    rho_hat[0] = 1.0

    # Geyer's initial positive sequence + monotone sequence on pairs (2k, 2k+1)
    max_pairs = (n_s - 1) // 2
    if max_pairs <= 0:
        return float(np.clip(S, 1.0, S))

    pair_sums = []
    prev_pair = np.inf
    k_stop = max_pairs
    for k in range(max_pairs):
        p_sum = float(rho_hat[2 * k] + rho_hat[2 * k + 1])
        if p_sum <= 0.0:
            k_stop = k
            break
        p_sum = min(p_sum, prev_pair)
        prev_pair = p_sum
        pair_sums.append(p_sum)

    if not pair_sums:
        tau = 1.0
    else:
        tau = -1.0 + 2.0 * float(sum(pair_sums))
        # Terminal lag correction (Vehtari et al., 2021, Eq. 11)
        if 2 * k_stop < n_s and rho_hat[2 * k_stop] > 0.0:
            tau += float(rho_hat[2 * k_stop])
    tau = max(tau, 1.0 / math.log10(max(S, 10.0)))
    ess = S / tau
    return float(np.clip(ess, 1.0, S * math.log10(max(S, 10.0))))


def split_r_hat(chains):
    """
    Rank-normalized Split-R-hat diagnostic (Vehtari et al., 2021).
    Returns max(bulk_split_r_hat, folded_split_r_hat) per coordinate, working
    even for a single chain (M == 1) when N >= 4.
    """
    split = _split_chains(chains)
    arr = np.asarray(chains, dtype=float)
    D = 1 if arr.ndim == 2 else arr.shape[2]
    if split is None:
        return float("nan") if D == 1 else np.full(D, np.nan, dtype=float)

    out = np.empty(D, dtype=float)
    for d in range(D):
        x_s = split[:, :, d]
        z_bulk = _rank_normalize_2d(x_s)
        r_bulk = _classic_r_hat_1d(z_bulk)
        folded = np.abs(x_s - float(np.median(x_s)))
        z_fold = _rank_normalize_2d(folded)
        r_fold = _classic_r_hat_1d(z_fold)
        out[d] = max(r_bulk, r_fold)
    return float(out[0]) if D == 1 else out


def bulk_ess(chains):
    """Rank-normalized Bulk Effective Sample Size (Vehtari et al., 2021)."""
    split = _split_chains(chains)
    arr = np.asarray(chains, dtype=float)
    D = 1 if arr.ndim == 2 else arr.shape[2]
    if split is None:
        return float("nan") if D == 1 else np.full(D, np.nan, dtype=float)

    out = np.empty(D, dtype=float)
    for d in range(D):
        z_bulk = _rank_normalize_2d(split[:, :, d])
        out[d] = _split_chain_ess_1d(z_bulk)
    return float(out[0]) if D == 1 else out


def tail_ess(chains):
    """Tail Effective Sample Size min(ESS(q05), ESS(q95)) (Vehtari et al., 2021)."""
    split = _split_chains(chains)
    arr = np.asarray(chains, dtype=float)
    D = 1 if arr.ndim == 2 else arr.shape[2]
    if split is None:
        return float("nan") if D == 1 else np.full(D, np.nan, dtype=float)

    out = np.empty(D, dtype=float)
    for d in range(D):
        x_s = split[:, :, d]
        q05 = float(np.quantile(x_s, 0.05))
        q95 = float(np.quantile(x_s, 0.95))
        ind_lo = (x_s <= q05).astype(float)
        ind_hi = (x_s <= q95).astype(float)
        out[d] = min(_split_chain_ess_1d(ind_lo), _split_chain_ess_1d(ind_hi))
    return float(out[0]) if D == 1 else out


def mcmc_diagnostics(chains):
    """
    Compute comprehensive MCMC diagnostics (R-hat, rank-normalized Split-R-hat,
    mean IACT, overall ESS, Bulk-ESS, and Tail-ESS) for chains.

    Parameters:
        chains (array-like): MCMC samples of shape (M, N, D) or (M, N).

    Returns:
        dict: Dictionary containing 'r_hat', 'iact', 'ess', 'r_hat_split',
              'ess_bulk', and 'ess_tail'.
    """
    chains = np.asarray(chains, dtype=float)
    if chains.ndim == 2:
        _warn_if_flattened_2d(chains, "mcmc_diagnostics")
        chains = chains[..., np.newaxis]
    M, N, D = chains.shape

    if M > 1:
        r_hat = gelman_rubin(chains)
    else:
        r_hat = np.full(D, np.nan) if D > 1 else np.nan

    iact = np.zeros(D)
    for d in range(D):
        iact[d] = np.mean([integrated_autocorrelation_time(chains[m, :, d]) for m in range(M)])

    ess = (M * N) / iact
    r_split = split_r_hat(chains)
    e_bulk = bulk_ess(chains)
    e_tail = tail_ess(chains)

    if D == 1:
        return {
            "r_hat": float(r_hat) if M > 1 else np.nan,
            "iact": float(iact[0]),
            "ess": float(ess[0]),
            "r_hat_split": float(r_split),
            "ess_bulk": float(e_bulk),
            "ess_tail": float(e_tail),
        }

    return {
        "r_hat": r_hat,
        "iact": iact,
        "ess": ess,
        "r_hat_split": r_split,
        "ess_bulk": e_bulk,
        "ess_tail": e_tail,
    }


def weight_ess(log_weights):
    """
    Compute Kish's Effective Sample Size (ESS) for log importance weights:
        ESS_w = (sum_m w_m)^2 / sum_m w_m^2 = 1 / sum_m w_norm_m^2.

    Parameters:
        log_weights (array-like): 1D or multi-dimensional array of log-weights.

    Returns:
        float: Importance weight effective sample size in [1, M] (0.0 if empty).
    """
    lw = np.asarray(log_weights, dtype=float).ravel()
    if lw.size == 0:
        return 0.0
    finite = np.isfinite(lw)
    if not np.any(finite):
        return 0.0
    lw = lw[finite]
    max_lw = float(np.max(lw))
    w_shifted = np.exp(lw - max_lw)
    s1 = float(np.sum(w_shifted))
    s2 = float(np.sum(w_shifted * w_shifted))
    if s2 <= 0.0 or s1 <= 0.0:
        return 0.0
    return float((s1 * s1) / s2)


def fit_gpd_zhang_stephens(exceedances, prior_bs=True):
    """
    Fit a Generalized Pareto Distribution (GPD) to positive exceedances x > 0
    using Zhang & Stephens (2009) empirical-Bayes estimator with Vehtari et al.
    (2024) weakly-informative Gaussian prior on k when `prior_bs=True`.

    The GPD survival function is P(X > x) = (1 + k * x / sigma)^(-1 / k) for k != 0,
    and exp(-x / sigma) for k == 0, where k is the tail shape parameter (1/k moments
    exist for k > 0).

    Parameters:
        exceedances (array-like): Positive tail exceedances sorted or unsorted.
        prior_bs (bool): Apply Vehtari et al. shrinkage towards k=0.5 for small M_tail.

    Returns:
        tuple: (k_hat, sigma_hat)
    """
    x = np.sort(np.asarray(exceedances, dtype=float).ravel())
    x = x[x > 0.0]
    n = len(x)
    if n < 5:
        return np.nan, np.nan

    x_star = x[int(np.floor(n / 4.0 + 0.5)) - 1]
    if x_star <= 0.0:
        x_star = x[0]
    x_max = x[-1]
    if x_max <= 0.0:
        return np.nan, np.nan

    m_grid = 20 + int(np.floor(np.sqrt(n)))
    j_idx = np.arange(1, m_grid + 1, dtype=float)
    b_grid = (1.0 / x_max) + (1.0 - np.sqrt(m_grid / (j_idx - 0.5))) / (3.0 * x_star)

    # Filter admissible b values where 1 - b * x_i > 0 for all i
    valid = b_grid < (1.0 / x_max - 1e-15)
    if not np.any(valid):
        return 0.0, float(np.mean(x))
    b_grid = b_grid[valid]

    # Vectorized profile log-likelihood over b_grid:
    # For GPD survival P(X > x) = (1 + k x / sigma)^(-1/k) parameterized by b = -k / sigma:
    # E[log(1 - b X)] = +k, so k_hat(b) = mean(log(1 - b * x)), sigma_hat(b) = -k_hat(b) / b > 0,
    # and profile log-likelihood is l(b) = n * (-log(sigma_hat(b)) - k_hat(b) - 1).
    bx = np.outer(b_grid, x)
    log_one_minus_bx = np.log1p(-bx)
    k_b = np.mean(log_one_minus_bx, axis=1)

    safe = (np.abs(k_b) > 1e-12) & ((-k_b / b_grid) > 0.0)
    if not np.any(safe):
        return 0.0, float(np.mean(x))
    b_grid = b_grid[safe]
    k_b = k_b[safe]
    sigma_b = -k_b / b_grid

    log_lik = n * (-np.log(sigma_b) - k_b - 1.0)
    log_lik -= np.max(log_lik)

    # Empirical-Bayes trapezoidal / quadrature weights over grid
    weights = np.exp(log_lik)
    w_sum = np.sum(weights)
    if w_sum <= 0.0 or not np.isfinite(w_sum):
        b_hat = float(b_grid[np.argmax(log_lik)])
    else:
        weights /= w_sum
        b_hat = float(np.sum(b_grid * weights))

    k_hat = float(np.mean(np.log1p(-b_hat * x)))
    sigma_hat = float(-k_hat / b_hat) if abs(b_hat) > 1e-15 else float(np.mean(x))

    if prior_bs:
        # Vehtari et al. (2024) weakly informative shrinkage toward 0.5 for small tail n
        k_hat = float((n * k_hat + 5.0 * 0.5) / (n + 5.0))

    if not np.isfinite(sigma_hat) or sigma_hat <= 0.0:
        sigma_hat = float(np.mean(x))

    return k_hat, sigma_hat


def psis_smooth_log_weights(log_weights):
    """
    Pareto Smoothed Importance Sampling (PSIS; Vehtari et al., 2024) on raw
    unnormalized log importance weights (preserving scale so shift invariance holds).

    Replaces the M_tail largest importance weights above an adaptive empirical
    threshold u_thr with Generalized Pareto expected order statistics, truncated
    at max(log_weights).

    Parameters:
        log_weights (array-like): Unnormalized log-weights of shape (M,) or arbitrary shape.

    Returns:
        tuple: (smoothed_log_weights, pareto_k)
            `smoothed_log_weights` has the same shape as `log_weights`.
            `pareto_k` is the estimated GPD tail index:
                - k < 0.5: finite variance, fast CLT convergence
                - 0.5 <= k < 0.7: finite mean, acceptable PSIS stabilization
                - k >= 0.7: infinite variance / unreliable importance sampling
    """
    orig = np.asarray(log_weights, dtype=float)
    lw = orig.ravel().copy()
    m = len(lw)
    if m < 25:
        return orig.copy(), np.nan

    if not np.all(np.isfinite(lw)):
        return orig.copy(), np.nan

    m_tail = int(min(np.floor(0.2 * m), np.ceil(3.0 * np.sqrt(m))))
    if m_tail < 5:
        return orig.copy(), np.nan

    order = np.argsort(lw)
    cutoff_pos = m - m_tail - 1
    if cutoff_pos < 0:
        return orig.copy(), np.nan

    lw_cutoff = float(lw[order[cutoff_pos]])
    tail_idx = order[cutoff_pos + 1 :]
    lw_tail_rel = lw[tail_idx] - lw_cutoff
    max_rel = float(np.max(lw_tail_rel))

    # If the log-weight tail spans > 500 nats, weights have extreme infinite variance (k >> 1)
    if max_rel > 500.0:
        k_extreme = float(np.mean(lw_tail_rel[lw_tail_rel > 0.0]))
        return orig.copy(), max(1.0, k_extreme)

    # Shift relative to lw_cutoff so exceedances = expm1(lw - lw_cutoff) never underflow
    exceedances = np.expm1(lw_tail_rel)
    pos_mask = exceedances > 1e-15
    if np.sum(pos_mask) < 5:
        return orig.copy(), 0.0

    k_hat, sigma_hat = fit_gpd_zhang_stephens(exceedances[pos_mask])
    if not np.isfinite(k_hat) or not np.isfinite(sigma_hat) or sigma_hat <= 0.0:
        return orig.copy(), k_hat

    # Smooth tail order statistics using GPD inverse CDF at p_j = (j - 0.5) / M_tail
    n_pos = int(np.sum(pos_mask))
    pos_tail_idx = tail_idx[pos_mask]
    probs = (np.arange(1, n_pos + 1, dtype=float) - 0.5) / float(n_pos)

    if abs(k_hat) < 1e-6:
        q_exceed = -sigma_hat * np.log1p(-probs)
    else:
        q_exceed = (sigma_hat / k_hat) * (np.power(1.0 - probs, -k_hat) - 1.0)
        q_exceed = np.maximum(q_exceed, 0.0)

    max_exceed = float(np.expm1(max_rel))
    q_exceed = np.minimum(q_exceed, max_exceed)
    lw[pos_tail_idx] = lw_cutoff + np.log1p(q_exceed)

    return lw.reshape(orig.shape), float(k_hat)


def chain_aware_iact(values, n_chains=1):
    """
    Compute mean Integrated Autocorrelation Time (IACT) across chains for a 1D or 2D
    array of scalar sequence evaluations (e.g., importance weights or bridge scores).

    Parameters:
        values (array-like): Shape (n_chains, steps) or flat (M,).
        n_chains (int): Number of chains if `values` is passed flat and evenly divisible.

    Returns:
        float: Mean IACT >= 1.0 (returns 1.0 for independent / unchained pools).
    """
    arr = np.asarray(values, dtype=float)
    if arr.ndim == 2:
        c, n = arr.shape
        if n < 4:
            return 1.0
        taus = [integrated_autocorrelation_time(arr[idx]) for idx in range(c)]
        return float(max(1.0, np.mean(taus)))
    if arr.ndim == 1 and n_chains > 1 and len(arr) % n_chains == 0:
        reshaped = arr.reshape(n_chains, -1)
        if reshaped.shape[1] >= 4:
            taus = [integrated_autocorrelation_time(reshaped[idx]) for idx in range(n_chains)]
            return float(max(1.0, np.mean(taus)))
    return 1.0

