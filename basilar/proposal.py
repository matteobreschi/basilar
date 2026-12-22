import math
import numpy as np
from scipy.linalg import cho_factor, solve_triangular
from scipy.special import logsumexp


def _parse_periodic_mask(dim, boundaries):
    """Return a boolean array of length `dim` indicating periodic coordinates."""
    if boundaries is None:
        return np.zeros(dim, dtype=bool)
    if isinstance(boundaries, (str, bool)):
        is_per = boundaries is True or (
            isinstance(boundaries, str)
            and boundaries.strip().lower() in ("periodic", "wrap", "wrapped")
        )
        return np.full(dim, is_per, dtype=bool)
    if len(boundaries) != dim:
        raise ValueError(
            f"Length of boundaries ({len(boundaries)}) must match dimension ({dim})."
        )
    mask = np.zeros(dim, dtype=bool)
    for d, b in enumerate(boundaries):
        if isinstance(b, (bool, np.bool_)):
            mask[d] = bool(b)
        elif isinstance(b, str):
            v = b.strip().lower()
            if v in ("periodic", "wrap", "wrapped"):
                mask[d] = True
            elif v in ("reflective", "reflect"):
                mask[d] = False
            else:
                raise ValueError(
                    f"Invalid boundary '{b}' at dimension {d}. Use 'reflective' or 'periodic'."
                )
        else:
            raise ValueError(
                f"Invalid boundary '{b}' at dimension {d}. Use 'reflective' or 'periodic'."
            )
    return mask


def _wrap_unit_scalar(val):
    """Wrap a scalar coordinate periodically into [0, 1)."""
    w = val % 1.0
    if w >= 1.0 or w < 0.0:
        w = 0.0
    return w


def reflect_boundaries(u):
    """
    Reflect coordinates repeatedly until they are inside [0, 1]^N.

    Parameters:
        u (numpy.ndarray): 1D array of coordinates.

    Returns:
        numpy.ndarray: Reflected coordinates in [0, 1]^N.
    """
    u = np.asarray(u, dtype=float).copy()
    while np.any(u < 0.0) or np.any(u > 1.0):
        u = np.where(u < 0.0, -u, u)
        u = np.where(u > 1.0, 2.0 - u, u)
    return u


def apply_boundaries(u, boundaries=None):
    """
    Map coordinates into [0, 1]^N according to per-dimension boundary conditions
    ('reflective' or 'periodic').

    Parameters:
        u (numpy.ndarray): 1D array of coordinates.
        boundaries (str or sequence of str/bool, optional): Boundary condition per
            dimension. Defaults to all 'reflective'.

    Returns:
        numpy.ndarray: Coordinates mapped into [0, 1]^N.
    """
    u = np.asarray(u, dtype=float).copy()
    periodic_mask = _parse_periodic_mask(len(u), boundaries)
    for d in range(len(u)):
        if periodic_mask[d]:
            u[d] = _wrap_unit_scalar(u[d])
        else:
            r_mod = u[d] % 2.0
            if r_mod > 1.0:
                u[d] = 2.0 - r_mod
            else:
                u[d] = r_mod
    return u


def _mala_log_transition(u_to, u_from, grad_from, tau, periodic_mask):
    """
    Compute the unnormalized MALA log transition density log q(u_to | u_from)
    on [0, 1]^N with mixed reflective (Gaussian) and periodic (wrapped Gaussian)
    coordinates. Common normalizing constants cancel in MH ratios.
    """
    diff = u_to - u_from - tau * grad_from
    log_q = 0.0
    sigma = math.sqrt(2.0 * tau)
    k_max = max(3, int(math.ceil(6.0 * sigma)))
    ks = np.arange(-k_max, k_max + 1, dtype=float)
    inv_4tau = 0.25 / tau

    for d in range(len(diff)):
        if periodic_mask[d]:
            # Center displacement in [-0.5, 0.5) before summing periodic images
            delta = ((diff[d] + 0.5) % 1.0) - 0.5
            log_q += float(logsumexp(-inv_4tau * ((delta + ks) ** 2)))
        else:
            log_q += -inv_4tau * float(diff[d] ** 2)
    return log_q


def boundary_reflecting_leapfrog(
    u_start, p_start, grad_fun, num_steps, step_size, mass_diag, boundaries=None
):
    """
    Perform Leapfrog integration on [0, 1]^N with per-dimension boundary handling
    ('reflective' specular reflection with momentum flip, or 'periodic' torus
    wrapping without momentum flip), incorporating a diagonal mass matrix.

    Parameters:
        u_start (numpy.ndarray): Starting position.
        p_start (numpy.ndarray): Starting momentum.
        grad_fun (callable): Function returning the gradient at a position.
        num_steps (int): Number of leapfrog steps.
        step_size (float): Step size for integration.
        mass_diag (numpy.ndarray): Diagonal elements of the Mass Matrix.
        boundaries (str or sequence of str/bool, optional): Boundary condition per
            dimension ('reflective' or 'periodic'). Defaults to all 'reflective'.

    Returns:
        tuple: (u_final, p_final) final position and momentum.
    """
    u = u_start.copy()
    p = p_start.copy()
    periodic_mask = _parse_periodic_mask(len(u), boundaries)

    # Half step for momentum
    p += 0.5 * step_size * grad_fun(u)

    for step in range(num_steps):
        # Full step for position preconditioned by mass matrix
        u += step_size * (p / mass_diag)

        # Per-dimension boundary handling
        for d in range(len(u)):
            if periodic_mask[d]:
                if u[d] < 0.0 or u[d] >= 1.0:
                    u[d] = _wrap_unit_scalar(u[d])
            else:
                if u[d] < 0.0 or u[d] > 1.0:
                    r_mod = u[d] % 2.0
                    if r_mod > 1.0:
                        u[d] = 2.0 - r_mod
                        p[d] = -p[d]
                    else:
                        u[d] = r_mod

        # Full step for momentum (except the last step)
        if step < num_steps - 1:
            p += step_size * grad_fun(u)

    # Last half step for momentum
    p += 0.5 * step_size * grad_fun(u)

    return u, p


def _surrogate_gradient_from_snapshot(u, basis, alpha=None):
    """
    Evaluate surrogate gradient at one point using a picklable snapshot.

    Supports either `(basis, alpha)` pairs or a snapshot object exposing `.gradient(u)`.

    Parameters:
        u (numpy.ndarray): Point in [0, 1]^N.
        basis (OrthonormalBasis or object): Basis object or surrogate snapshot.
        alpha (numpy.ndarray, optional): Coefficients snapshot.

    Returns:
        numpy.ndarray: Gradient vector of shape (N,).
    """
    if alpha is None and hasattr(basis, "gradient"):
        return basis.gradient(u)
    if hasattr(basis, "contract_gradient"):
        return basis.contract_gradient(u, alpha)
    grad_phi = basis.gradient(u)
    return np.dot(alpha, grad_phi)


def _mh_accept_prob(log_alpha):
    """Overflow-safe continuous MH acceptance probability min(1, exp(log_alpha))."""
    la = float(log_alpha)
    if not math.isfinite(la):
        return 0.0
    if la >= 0.0:
        return 1.0
    return math.exp(la)


def _mh_accept_prob_batch(log_alpha):
    """Vectorized overflow-safe continuous MH acceptance probability."""
    la = np.asarray(log_alpha, dtype=float)
    finite = np.isfinite(la)
    out = np.zeros_like(la, dtype=float)
    if np.any(finite):
        out[finite] = np.exp(np.minimum(la[finite], 0.0))
    return out


class DualAveragingAdapter:
    """Nesterov Dual Averaging step-size adapter (Hoffman & Gelman, 2014)."""

    def __init__(
        self,
        init_step_size,
        target_accept=0.65,
        gamma=0.15,
        t0=10.0,
        kappa=0.75,
        min_step=1e-5,
        max_step=0.5,
    ):
        self.target_accept = float(target_accept)
        self.gamma = float(gamma)
        self.t0 = float(t0)
        self.kappa = float(kappa)
        self.min_step = float(min_step)
        self.max_step = float(max_step)
        init_clamped = max(float(init_step_size), self.min_step)
        # Center mu at init_step_size (not 10x) so short 10-15 iter adaptation
        # loops do not overshoot on step 1.
        self.mu = math.log(init_clamped)
        self.log_eps = math.log(init_clamped)
        self.log_eps_bar = self.log_eps
        self.h_bar = 0.0
        self.m = 0

    def update(self, accept_prob):
        """Update with observed acceptance rate and return current step size."""
        self.m += 1
        eta = 1.0 / (self.m + self.t0)
        self.h_bar = (1.0 - eta) * self.h_bar + eta * (
            self.target_accept - float(np.clip(accept_prob, 0.0, 1.0))
        )
        self.log_eps = self.mu - (math.sqrt(self.m) / self.gamma) * self.h_bar
        w = self.m ** (-self.kappa)
        self.log_eps_bar = w * self.log_eps + (1.0 - w) * self.log_eps_bar
        return float(np.clip(math.exp(self.log_eps), self.min_step, self.max_step))

    def final_step_size(self):
        """Return the smoothed step size to lock after warmup/adaptation."""
        return float(np.clip(math.exp(self.log_eps_bar), self.min_step, self.max_step))


class Proposal:
    """
    HMC and MALA proposal generators for the BASILAR.
    """

    @staticmethod
    def reflect(u):
        """Reflect coordinates repeatedly until they are inside [0, 1]^N."""
        return reflect_boundaries(u)

    @staticmethod
    def apply_boundaries(u, boundaries=None):
        """Map coordinates into [0, 1]^N using per-dimension reflective/periodic rules."""
        return apply_boundaries(u, boundaries=boundaries)

    @staticmethod
    def leapfrog(
        u_start, p_start, grad_fun, num_steps, step_size, mass_diag, boundaries=None
    ):
        """Perform Leapfrog integration with boundary handling on [0, 1]^N."""
        return boundary_reflecting_leapfrog(
            u_start,
            p_start,
            grad_fun,
            num_steps,
            step_size,
            mass_diag,
            boundaries=boundaries,
        )

    @staticmethod
    def propose_hmc(
        u_curr,
        surrogate_grad,
        dim,
        mass_diag,
        hmc_steps,
        step_size,
        boundaries=None,
        rng=None,
        jitter_steps=False,
    ):
        """Generate a boundary-aware (reflective and/or periodic) HMC proposal."""
        if rng is not None:
            p_curr = rng.normal(0.0, np.sqrt(mass_diag))
        else:
            p_curr = np.random.normal(0.0, np.sqrt(mass_diag))
        n_steps = int(hmc_steps)
        if jitter_steps and n_steps > 1:
            low = max(1, int(math.ceil(0.5 * n_steps)))
            n_steps = (
                int(rng.integers(low, n_steps + 1))
                if rng is not None
                else int(np.random.randint(low, n_steps + 1))
            )
        u_prop, p_prop = boundary_reflecting_leapfrog(
            u_curr,
            p_curr,
            surrogate_grad,
            n_steps,
            step_size,
            mass_diag,
            boundaries=boundaries,
        )
        K_curr = 0.5 * np.sum((p_curr**2) / mass_diag)
        K_prop = 0.5 * np.sum((p_prop**2) / mass_diag)
        return u_prop, K_curr, K_prop

    @staticmethod
    def propose_mala(
        u_curr,
        surrogate_grad,
        dim,
        proposal_std,
        boundaries=None,
        rng=None,
    ):
        """
        Generate a MALA proposal on [0, 1]^N with reflective and/or periodic
        boundaries.
        - Reflective coordinates outside [0, 1] are rejected immediately
          (signaled by log_q_curr_prop = -inf) to preserve exact detailed balance.
        - Periodic coordinates wrap modulo 1 and use the exact wrapped-normal
          transition log-density.
        """
        tau = 0.5 * (proposal_std**2)
        periodic_mask = _parse_periodic_mask(dim, boundaries)
        g_curr = surrogate_grad(u_curr)
        if rng is not None:
            noise = rng.normal(0.0, 1.0, size=dim)
        else:
            noise = np.random.normal(0.0, 1.0, size=dim)

        u_prop = u_curr + tau * g_curr + np.sqrt(2.0 * tau) * noise

        # Check reflective dimensions for out-of-bounds rejection
        refl_mask = ~periodic_mask
        if np.any(refl_mask):
            u_refl = u_prop[refl_mask]
            if np.any(u_refl < 0.0) or np.any(u_refl > 1.0):
                return u_curr.copy(), 0.0, -np.inf

        # Wrap periodic dimensions into [0, 1)
        if np.any(periodic_mask):
            for d in np.where(periodic_mask)[0]:
                u_prop[d] = _wrap_unit_scalar(u_prop[d])

        g_prop = surrogate_grad(u_prop)
        if np.any(periodic_mask):
            log_q_prop_curr = _mala_log_transition(
                u_prop, u_curr, g_curr, tau, periodic_mask
            )
            log_q_curr_prop = _mala_log_transition(
                u_curr, u_prop, g_prop, tau, periodic_mask
            )
        else:
            log_q_prop_curr = (
                -0.25 * np.sum((u_prop - u_curr - tau * g_curr) ** 2) / tau
            )
            log_q_curr_prop = (
                -0.25 * np.sum((u_curr - u_prop - tau * g_prop) ** 2) / tau
            )
        return u_prop, log_q_prop_curr, log_q_curr_prop

    @staticmethod
    def propose_imh(u_curr, flow_snapshot, rng=None):
        """
        Generate an Independent Metropolis-Hastings (IMH) proposal u' ~ q_phi
        from a normalized FlowSurrogate snapshot.
        """
        seed = int(rng.integers(0, 2**31 - 1)) if rng is not None else None
        u_prop, lq_prop = flow_snapshot.sample_and_log_prob(1, seed=seed)
        lq_curr = float(flow_snapshot.log_prob(u_curr))
        return u_prop[0], lq_curr, float(lq_prop[0])

    @staticmethod
    def propose_neutra_hmc(
        u_curr,
        flow_snapshot,
        dim,
        mass_diag,
        hmc_steps,
        step_size,
        rng=None,
    ):
        """
        Generate a Latent-Space Neural Transport (NeuTra) HMC proposal in
        unconstrained Gaussian latent space z_unc in R^N, requiring zero flow
        autograd calls inside the leapfrog loop.
        """
        z_curr, lq_curr = flow_snapshot.u_to_latent_and_log_prob(u_curr)
        if rng is not None:
            p_curr = rng.normal(0.0, np.sqrt(mass_diag))
        else:
            p_curr = np.random.normal(0.0, np.sqrt(mass_diag))

        z = z_curr.copy()
        p = p_curr.copy()
        grad_fn = flow_snapshot.latent_surrogate_gradient

        p += 0.5 * step_size * grad_fn(z)
        periodic_mask = getattr(flow_snapshot, "periodic_mask", None)
        has_per = bool(periodic_mask is not None and np.any(periodic_mask))
        refl_mask = (~periodic_mask) if has_per else None
        for step in range(hmc_steps):
            z += step_size * (p / mass_diag)
            if has_per:
                z[periodic_mask] = np.mod(z[periodic_mask], 1.0)
            if step < hmc_steps - 1:
                p += step_size * grad_fn(z)
        p += 0.5 * step_size * grad_fn(z)

        if not np.all(np.isfinite(z)) or (
            np.any(np.abs(z[refl_mask]) > 5.8)
            if (has_per and np.any(refl_mask))
            else ((not has_per) and np.any(np.abs(z) > 5.8))
        ):
            return u_curr.copy(), lq_curr, lq_curr, 0.0, 0.0, 0.0, 0.0, False

        u_prop, lq_prop = flow_snapshot.latent_to_u_and_log_prob(z)
        if has_per:
            lp_base_curr = (
                -0.5 * float(np.sum(z_curr[refl_mask] * z_curr[refl_mask]))
                if np.any(refl_mask)
                else 0.0
            )
            lp_base_prop = (
                -0.5 * float(np.sum(z[refl_mask] * z[refl_mask]))
                if np.any(refl_mask)
                else 0.0
            )
        else:
            lp_base_curr = -0.5 * float(np.sum(z_curr * z_curr))
            lp_base_prop = -0.5 * float(np.sum(z * z))
        K_curr = 0.5 * float(np.sum((p_curr * p_curr) / mass_diag))
        K_prop = 0.5 * float(np.sum((p * p) / mass_diag))
        return (
            u_prop,
            lq_curr,
            lq_prop,
            lp_base_curr,
            lp_base_prop,
            K_curr,
            K_prop,
            True,
        )

    @staticmethod
    def propose_hmc_batched(
        U_curr,
        grad_batch_fn,
        dim,
        mass_diag,
        hmc_steps,
        step_size,
        boundaries=None,
        rng=None,
        P_curr=None,
        jitter_steps=False,
        hmc_steps_per_walker=None,
    ):
        """
        Batched boundary-aware HMC leapfrog across M parallel walkers in [0, 1]^N.
        Supports scalar or per-walker (M,) `step_size` and optional per-walker
        `hmc_steps_per_walker` for exact bitwise parity with scalar workers.
        """
        U_arr = np.asarray(U_curr, dtype=float)
        M = len(U_arr)
        if P_curr is not None:
            P_curr = np.asarray(P_curr, dtype=float)
        elif rng is not None:
            P_curr = rng.normal(0.0, np.sqrt(mass_diag), size=(M, dim))
        else:
            P_curr = np.random.normal(0.0, np.sqrt(mass_diag), size=(M, dim))

        step_arr = np.asarray(step_size, dtype=float)
        per_walker_step = step_arr.ndim == 1
        eps_bc = step_arr[:, None] if per_walker_step else float(step_arr)

        if hmc_steps_per_walker is not None:
            n_steps_vec = np.asarray(hmc_steps_per_walker, dtype=int)
            if n_steps_vec.shape != (M,):
                raise ValueError(
                    f"hmc_steps_per_walker must have shape ({M},), got {n_steps_vec.shape}."
                )
            max_steps = int(np.max(n_steps_vec))
            use_mask = bool(np.any(n_steps_vec != max_steps))
        else:
            n_steps = int(hmc_steps)
            if jitter_steps and n_steps > 1:
                low = max(1, int(math.ceil(0.5 * n_steps)))
                n_steps = (
                    int(rng.integers(low, n_steps + 1))
                    if rng is not None
                    else int(np.random.randint(low, n_steps + 1))
                )
            n_steps_vec = None
            max_steps = n_steps
            use_mask = False

        periodic_mask = _parse_periodic_mask(dim, boundaries)
        refl_mask = ~periodic_mask
        has_periodic = bool(np.any(periodic_mask))
        has_refl = bool(np.any(refl_mask))

        U = U_arr.copy()
        P = P_curr.copy()

        def _apply_bounds_inplace(u_mat, p_mat):
            if has_periodic:
                u_mat[:, periodic_mask] = np.mod(u_mat[:, periodic_mask], 1.0)
            if has_refl:
                u_r = u_mat[:, refl_mask]
                p_r = p_mat[:, refl_mask]
                r_mod = np.mod(u_r, 2.0)
                flipped = r_mod > 1.0
                u_mat[:, refl_mask] = np.where(flipped, 2.0 - r_mod, r_mod)
                p_mat[:, refl_mask] = np.where(flipped, -p_r, p_r)

        if not use_mask:
            P += 0.5 * eps_bc * grad_batch_fn(U)
            for step in range(max_steps):
                U += eps_bc * (P / mass_diag)
                if not np.all(np.isfinite(U)):
                    K_curr = 0.5 * np.sum((P_curr * P_curr) / mass_diag, axis=1)
                    K_prop = np.where(
                        np.all(np.isfinite(U), axis=1),
                        0.5 * np.sum((P * P) / mass_diag, axis=1),
                        np.inf,
                    )
                    U_safe = np.where(np.isfinite(U), U, U_arr)
                    return np.clip(U_safe, 0.0, 1.0), K_curr, K_prop
                _apply_bounds_inplace(U, P)
                if step < max_steps - 1:
                    P += eps_bc * grad_batch_fn(U)
            P += 0.5 * eps_bc * grad_batch_fn(U)
        else:
            # Per-walker masked leapfrog: exact bitwise match to scalar boundary_reflecting_leapfrog
            P += 0.5 * eps_bc * grad_batch_fn(U)
            for step in range(max_steps):
                active = step < n_steps_vec
                if not np.any(active):
                    break
                eps_a = eps_bc[active] if per_walker_step else eps_bc
                U_a = U[active] + eps_a * (P[active] / mass_diag)
                P_a = P[active].copy()
                if not np.all(np.isfinite(U_a)):
                    U[active] = np.where(np.isfinite(U_a), U_a, U_arr[active])
                    K_curr = 0.5 * np.sum((P_curr * P_curr) / mass_diag, axis=1)
                    K_prop = 0.5 * np.sum((P * P) / mass_diag, axis=1)
                    bad_local = ~np.all(np.isfinite(U_a), axis=1)
                    bad_idx = np.flatnonzero(active)[bad_local]
                    K_prop[bad_idx] = np.inf
                    return np.clip(U, 0.0, 1.0), K_curr, K_prop
                _apply_bounds_inplace(U_a, P_a)
                U[active] = U_a
                P[active] = P_a

                # Apply full kick for walkers continuing, final half-kick for walkers finishing now
                g_a = np.asarray(grad_batch_fn(U_a), dtype=float)
                still = step < (n_steps_vec[active] - 1)
                kick_mult = np.where(still, 1.0, 0.5)[:, None]
                P[active] = P_a + kick_mult * eps_a * g_a

            # Any walker with n_steps == 0 gets its closing half-kick
            zero_mask = n_steps_vec <= 0
            if np.any(zero_mask):
                eps_z = eps_bc[zero_mask] if per_walker_step else eps_bc
                P[zero_mask] += 0.5 * eps_z * np.asarray(
                    grad_batch_fn(U[zero_mask]), dtype=float
                )

        K_curr = 0.5 * np.sum((P_curr * P_curr) / mass_diag, axis=1)
        K_prop = 0.5 * np.sum((P * P) / mass_diag, axis=1)
        return U, K_curr, K_prop

    @staticmethod
    def propose_mala_batched(
        U_curr,
        grad_batch_fn,
        dim,
        proposal_std,
        boundaries=None,
        rng=None,
        noise=None,
    ):
        """
        Batched boundary-aware MALA proposals across M walkers in [0, 1]^N.
        Supports scalar or per-walker (M,) `proposal_std`.
        - Reflective coordinates outside [0, 1] are rejected immediately
          (log_q_curr_prop = -inf) to preserve exact detailed balance.
        - Periodic coordinates wrap modulo 1 and use the exact wrapped-normal
          transition log-density.
        """
        U_arr = np.asarray(U_curr, dtype=float)
        M = len(U_arr)
        std_arr = np.asarray(proposal_std, dtype=float)
        per_walker_std = std_arr.ndim == 1
        tau_vec = 0.5 * (std_arr**2)
        tau_bc = tau_vec[:, None] if per_walker_std else float(tau_vec)

        periodic_mask = _parse_periodic_mask(dim, boundaries)
        refl_mask = ~periodic_mask
        has_periodic = bool(np.any(periodic_mask))
        has_refl = bool(np.any(refl_mask))

        G_curr = np.asarray(grad_batch_fn(U_arr), dtype=float)
        if noise is not None:
            noise = np.asarray(noise, dtype=float)
        elif rng is not None:
            noise = rng.normal(0.0, 1.0, size=(M, dim))
        else:
            noise = np.random.normal(0.0, 1.0, size=(M, dim))

        U_prop = U_arr + tau_bc * G_curr + np.sqrt(2.0 * tau_bc) * noise
        log_q_prop_curr = np.zeros(M, dtype=float)
        log_q_curr_prop = np.full(M, -np.inf, dtype=float)

        if has_refl:
            U_r = U_prop[:, refl_mask]
            in_bounds = np.all((U_r >= 0.0) & (U_r <= 1.0), axis=1)
        else:
            in_bounds = np.ones(M, dtype=bool)

        if not np.any(in_bounds):
            return U_arr.copy(), log_q_prop_curr, log_q_curr_prop

        valid_idx = np.flatnonzero(in_bounds)
        U_v = U_prop[valid_idx].copy()
        U_c = U_arr[valid_idx]
        G_c = G_curr[valid_idx]
        tau_v_bc = tau_bc[valid_idx] if per_walker_std else tau_bc
        tau_v_1d = tau_vec[valid_idx] if per_walker_std else float(tau_vec)

        if has_periodic:
            U_v[:, periodic_mask] = np.mod(U_v[:, periodic_mask], 1.0)
            U_v[:, periodic_mask] = np.where(
                U_v[:, periodic_mask] >= 1.0, 0.0, U_v[:, periodic_mask]
            )

        G_v = np.asarray(grad_batch_fn(U_v), dtype=float)
        diff_fwd = U_v - U_c - tau_v_bc * G_c
        diff_bwd = U_c - U_v - tau_v_bc * G_v
        inv_4tau_1d = 0.25 / tau_v_1d

        if has_periodic:
            sigma_max = float(np.max(np.sqrt(2.0 * tau_v_1d)))
            k_max = max(3, int(math.ceil(6.0 * sigma_max)))
            ks = np.arange(-k_max, k_max + 1, dtype=float)

            lq_f = np.zeros(len(valid_idx), dtype=float)
            lq_b = np.zeros(len(valid_idx), dtype=float)
            if has_refl:
                lq_f -= inv_4tau_1d * np.sum(diff_fwd[:, refl_mask] ** 2, axis=1)
                lq_b -= inv_4tau_1d * np.sum(diff_bwd[:, refl_mask] ** 2, axis=1)
            inv_4tau_col = inv_4tau_1d[:, None] if per_walker_std else inv_4tau_1d
            for d_p in np.flatnonzero(periodic_mask):
                df = ((diff_fwd[:, d_p] + 0.5) % 1.0) - 0.5
                db = ((diff_bwd[:, d_p] + 0.5) % 1.0) - 0.5
                lq_f += logsumexp(
                    -inv_4tau_col * ((df[:, None] + ks[None, :]) ** 2), axis=1
                )
                lq_b += logsumexp(
                    -inv_4tau_col * ((db[:, None] + ks[None, :]) ** 2), axis=1
                )
        else:
            lq_f = -inv_4tau_1d * np.sum(diff_fwd * diff_fwd, axis=1)
            lq_b = -inv_4tau_1d * np.sum(diff_bwd * diff_bwd, axis=1)

        U_out = U_arr.copy()
        U_out[valid_idx] = U_v
        log_q_prop_curr[valid_idx] = lq_f
        log_q_curr_prop[valid_idx] = lq_b
        return U_out, log_q_prop_curr, log_q_curr_prop

    @staticmethod
    def propose_neutra_hmc_batched(
        U_curr,
        flow_snapshot,
        dim,
        mass_diag,
        hmc_steps,
        step_size,
        rng=None,
    ):
        """
        Batched Latent-Space NeuTra HMC proposal across M walkers in parallel.
        """
        U_arr = np.asarray(U_curr, dtype=float)
        M = len(U_arr)
        Z_curr, Lq_curr = flow_snapshot.u_to_latent_and_log_prob(U_arr)
        if rng is not None:
            P_curr = rng.normal(0.0, np.sqrt(mass_diag), size=(M, dim))
        else:
            P_curr = np.random.normal(0.0, np.sqrt(mass_diag), size=(M, dim))

        Z = Z_curr.copy()
        P = P_curr.copy()
        grad_fn = flow_snapshot.latent_surrogate_gradient

        periodic_mask = getattr(flow_snapshot, "periodic_mask", None)
        has_per = bool(periodic_mask is not None and np.any(periodic_mask))
        refl_mask = (~periodic_mask) if has_per else None

        P += 0.5 * step_size * grad_fn(Z)
        for step in range(hmc_steps):
            Z += step_size * (P / mass_diag)
            if has_per:
                Z[:, periodic_mask] = np.mod(Z[:, periodic_mask], 1.0)
            if step < hmc_steps - 1:
                P += step_size * grad_fn(Z)
        P += 0.5 * step_size * grad_fn(Z)

        if has_per:
            if np.any(refl_mask):
                valid = np.all(np.isfinite(Z), axis=1) & np.all(
                    np.abs(Z[:, refl_mask]) <= 5.8, axis=1
                )
            else:
                valid = np.all(np.isfinite(Z), axis=1)
        else:
            valid = np.all(np.isfinite(Z), axis=1) & np.all(np.abs(Z) <= 5.8, axis=1)
        U_prop = U_arr.copy()
        Lq_prop = Lq_curr.copy()
        if np.any(valid):
            u_v, lq_v = flow_snapshot.latent_to_u_and_log_prob(Z[valid])
            U_prop[valid] = u_v
            Lq_prop[valid] = lq_v

        if has_per:
            if np.any(refl_mask):
                Lp_base_curr = -0.5 * np.sum(Z_curr[:, refl_mask] ** 2, axis=1)
                Lp_base_prop = -0.5 * np.sum(Z[:, refl_mask] ** 2, axis=1)
            else:
                Lp_base_curr = np.zeros(M, dtype=float)
                Lp_base_prop = np.zeros(M, dtype=float)
        else:
            Lp_base_curr = -0.5 * np.sum(Z_curr * Z_curr, axis=1)
            Lp_base_prop = -0.5 * np.sum(Z * Z, axis=1)
        K_curr = 0.5 * np.sum((P_curr * P_curr) / mass_diag, axis=1)
        K_prop = 0.5 * np.sum((P * P) / mass_diag, axis=1)
        return (
            U_prop,
            Lq_curr,
            Lq_prop,
            Lp_base_curr,
            Lp_base_prop,
            K_curr,
            K_prop,
            valid,
        )

    @staticmethod
    def propose_imh_batched(U_curr, flow_snapshot, rng=None):
        """Batched Independent MH proposals u' ~ q_phi across M walkers."""
        U_arr = np.asarray(U_curr, dtype=float)
        M = len(U_arr)
        seed = int(rng.integers(0, 2**31 - 1)) if rng is not None else None
        U_prop, Lq_prop = flow_snapshot.sample_and_log_prob(M, seed=seed)
        Lq_curr = flow_snapshot.log_prob(U_arr)
        return U_prop, Lq_curr, Lq_prop

    @staticmethod
    def propose_surrogate_nuts(
        u_curr,
        surrogate_val_grad,
        dim,
        mass_diag,
        step_size,
        max_tree_depth=6,
        boundaries=None,
        beta=1.0,
        rng=None,
        inv_mass_matrix=None,
    ):
        """
        Mirror-tiled Betancourt (2017) multinomial NUTS proposal on the surrogate
        density proportional to exp(beta * L_tilde(u)) on [0, 1]^N.

        Guarantees exact reversibility w.r.t. the tempered surrogate so the outer
        exact residual MH step in `Sampler` targets p_beta(u) exactly with at
        most one exact target evaluation per step.

        Note: Mirror-tiling reflection flips individual momentum components, which
        only preserves kinetic energy symmetry when M is diagonal on reflective
        axes. If any axis is reflective, diagonal mass is enforced automatically.

        Returns:
            (u_prop, surr_curr, surr_prop, mean_tree_accept, tree_depth, n_leapfrog, diverged)
        """
        local_rng = rng if rng is not None else np.random.default_rng()
        periodic_mask = _parse_periodic_mask(dim, boundaries)
        has_refl = bool(np.any(~periodic_mask))

        beta_f = float(beta)
        m_diag = np.asarray(mass_diag, dtype=float)
        use_dense = (inv_mass_matrix is not None) and (not has_refl)
        if use_dense:
            inv_mass = np.asarray(inv_mass_matrix, dtype=float)
            L_A = _safe_cholesky_lower(inv_mass)
        else:
            inv_mass = 1.0 / np.maximum(m_diag, 1e-12)
            L_A = None

        def _logp_grad_ext(x):
            u_fold, signs = _fold_unfolded_x(x, periodic_mask)
            val, grad_u = surrogate_val_grad(u_fold)
            return beta_f * float(val), beta_f * (signs * np.asarray(grad_u, dtype=float))

        x0 = np.asarray(u_curr, dtype=float).copy()
        u0_fold, _ = _fold_unfolded_x(x0, periodic_mask)
        surr_curr, _ = surrogate_val_grad(u0_fold)
        surr_curr = float(surr_curr)

        x_prop, logp_prop, mean_acc, depth, n_leap, diverged = _multinomial_nuts_step(
            x_start=x0,
            logp_grad_fn=_logp_grad_ext,
            inv_mass=inv_mass,
            step_size=float(step_size),
            max_tree_depth=int(max_tree_depth),
            rng=local_rng,
            L_A=L_A,
            safe_box_bound=None,
            max_delta_h=1000.0,
        )
        u_prop, _ = _fold_unfolded_x(x_prop, periodic_mask)
        if np.array_equal(x_prop, x0):
            u_prop = np.asarray(u_curr, dtype=float).copy()
            surr_prop = surr_curr
        elif beta_f != 0.0:
            surr_prop = float(logp_prop / beta_f)
        else:
            sp, _ = surrogate_val_grad(u_prop)
            surr_prop = float(sp)

        return u_prop, surr_curr, surr_prop, float(mean_acc), int(depth), int(n_leap), bool(diverged)

    @staticmethod
    def propose_neutra_nuts(
        u_curr,
        flow_snapshot,
        dim,
        mass_diag,
        step_size,
        max_tree_depth=6,
        rng=None,
        inv_mass_matrix=None,
    ):
        """
        Latent-space Betancourt (2017) multinomial NUTS proposal inside a
        FlowSurrogate's unconstrained Gaussian space z in R^N.
        Runs zero PyTorch calls inside tree doubling and enforces |z|_inf <= 5.8.

        Returns:
            (u_prop, lq_curr, lq_prop, lres_curr, lres_prop,
             mean_tree_accept, tree_depth, n_leapfrog, diverged)
        """
        local_rng = rng if rng is not None else np.random.default_rng()
        z_curr, lq_curr = flow_snapshot.u_to_latent_and_log_prob(u_curr)
        z_curr = np.asarray(z_curr, dtype=float)
        lq_curr = float(lq_curr)

        if inv_mass_matrix is not None:
            inv_mass = np.asarray(inv_mass_matrix, dtype=float)
            L_A = _safe_cholesky_lower(inv_mass)
        else:
            inv_mass = 1.0 / np.maximum(np.asarray(mass_diag, dtype=float), 1e-12)
            L_A = None

        _, _, lres_curr = flow_snapshot.latent_surrogate_val_and_grad(z_curr)
        lres_curr = float(lres_curr)

        periodic_mask = getattr(flow_snapshot, "periodic_mask", None)
        has_per = bool(periodic_mask is not None and np.any(periodic_mask))
        refl_mask = (~periodic_mask) if has_per else None

        def _logp_grad_z(z):
            lp, gr, _ = flow_snapshot.latent_surrogate_val_and_grad(z)
            return float(lp), np.asarray(gr, dtype=float)

        z_prop, _, mean_acc, depth, n_leap, diverged = _multinomial_nuts_step(
            x_start=z_curr,
            logp_grad_fn=_logp_grad_z,
            inv_mass=inv_mass,
            step_size=float(step_size),
            max_tree_depth=int(max_tree_depth),
            rng=local_rng,
            L_A=L_A,
            safe_box_bound=5.8,
            max_delta_h=1000.0,
            safe_box_mask=refl_mask if has_per else None,
        )

        if has_per and np.all(np.isfinite(z_prop)):
            z_prop = z_prop.copy()
            z_prop[periodic_mask] = np.mod(z_prop[periodic_mask], 1.0)

        out_of_box = (
            (np.any(np.abs(z_prop[refl_mask]) > 5.8) if np.any(refl_mask) else False)
            if has_per
            else (np.max(np.abs(z_prop)) > 5.8)
        )
        if np.array_equal(z_prop, z_curr) or not np.all(np.isfinite(z_prop)) or out_of_box:
            return (
                np.asarray(u_curr, dtype=float).copy(),
                lq_curr,
                lq_curr,
                lres_curr,
                lres_curr,
                float(mean_acc),
                int(depth),
                int(n_leap),
                bool(diverged),
            )

        u_prop, lq_prop = flow_snapshot.latent_to_u_and_log_prob(z_prop)
        _, _, lres_prop = flow_snapshot.latent_surrogate_val_and_grad(z_prop)
        return (
            np.asarray(u_prop, dtype=float),
            lq_curr,
            float(lq_prop),
            lres_curr,
            float(lres_prop),
            float(mean_acc),
            int(depth),
            int(n_leap),
            bool(diverged),
        )

    @staticmethod
    def propose_hmc_dense(
        u_curr,
        surrogate_grad,
        dim,
        inv_mass_matrix,
        hmc_steps,
        step_size,
        boundaries=None,
        rng=None,
        jitter_steps=False,
    ):
        """
        Boundary-aware HMC proposal with a dense SPD inverse mass matrix
        A = M^{-1} and exact M^{-1}-orthogonal event-driven wall reflections.
        """
        local_rng = rng if rng is not None else np.random.default_rng()
        A = np.asarray(inv_mass_matrix, dtype=float)
        L_A = _safe_cholesky_lower(A)

        # Sample p ~ N(0, M) = N(0, A^{-1}) by solving L_A^T p = z, z ~ N(0, I)
        z = local_rng.normal(0.0, 1.0, size=dim)
        p_curr = solve_triangular(L_A.T, z, lower=False, check_finite=False)
        K_curr = 0.5 * float(np.dot(z, z))

        n_steps = int(hmc_steps)
        if jitter_steps and n_steps > 1:
            low = max(1, int(math.ceil(0.5 * n_steps)))
            n_steps = int(local_rng.integers(low, n_steps + 1))

        u_prop, p_prop, ok = dense_boundary_reflecting_leapfrog(
            u_curr,
            p_curr,
            surrogate_grad,
            n_steps,
            float(step_size),
            A,
            boundaries=boundaries,
        )
        if not ok or not (np.all(np.isfinite(u_prop)) and np.all(np.isfinite(p_prop))):
            return np.asarray(u_curr, dtype=float).copy(), K_curr, np.inf

        lp_prop = L_A.T @ p_prop
        K_prop = 0.5 * float(np.dot(lp_prop, lp_prop))
        return u_prop, K_curr, K_prop


def _safe_cholesky_lower(mat, base_jitter=1e-8):
    """Return lower Cholesky factor L such that mat ≈ L @ L.T with adaptive jitter."""
    d = mat.shape[0]
    sym = 0.5 * (mat + mat.T)
    eye_d = np.eye(d, dtype=float)
    for scale in (0.0, 1.0, 100.0, 1e4, 1e6):
        try:
            return np.tril(
                cho_factor(sym + (base_jitter * scale) * eye_d, lower=True, check_finite=False)[0]
            )
        except np.linalg.LinAlgError:
            continue
    return np.diag(np.sqrt(np.maximum(np.diag(sym), base_jitter)))


def _fold_unfolded_x(x, periodic_mask):
    """
    Mirror-tiling fold map F: R^N -> [0, 1]^N with Jacobian signs sigma in {-1, +1}^N.
    - Periodic axis: u_j = x_j mod 1, sigma_j = +1.
    - Reflective axis: r_j = x_j mod 2; if r_j > 1, u_j = 2 - r_j, sigma_j = -1, else u_j = r_j, sigma_j = +1.
    """
    x_arr = np.asarray(x, dtype=float)
    u = np.empty_like(x_arr, dtype=float)
    signs = np.ones_like(x_arr, dtype=float)
    if np.any(periodic_mask):
        w = np.mod(x_arr[periodic_mask], 1.0)
        w = np.where((w >= 1.0) | (w < 0.0), 0.0, w)
        u[periodic_mask] = w
    refl_mask = ~periodic_mask
    if np.any(refl_mask):
        r = np.mod(x_arr[refl_mask], 2.0)
        flip = r > 1.0
        u[refl_mask] = np.where(flip, 2.0 - r, r)
        signs[refl_mask] = np.where(flip, -1.0, 1.0)
    return u, signs


def _dense_reflect_event(u, p, A, dt, periodic_mask, max_bounces=64):
    """
    Exact event-driven drift over time `dt` inside [0, 1]^N under dense inverse
    mass matrix A = M^{-1} using M^{-1}-orthogonal specular reflections:
        p <- p - (2 * v_{j*} / A_{j* j*}) * e_{j*}
    which strictly preserves K(p) = 0.5 p^T A p, R^2 = I, and |det R| = 1.
    Returns `(u_out, p_out, ok)`.
    """
    u_c = u.copy()
    p_c = p.copy()
    refl_idx = np.flatnonzero(~periodic_mask)
    per_idx = np.flatnonzero(periodic_mask)
    A_diag = np.diag(A)
    if len(refl_idx) == 0:
        v = A @ p_c
        u_c = u_c + dt * v
        if len(per_idx) > 0:
            for d_p in per_idx:
                u_c[d_p] = _wrap_unit_scalar(u_c[d_p])
        return u_c, p_c, bool(np.all(np.isfinite(u_c)) and np.all(np.isfinite(p_c)))

    rem = float(dt)
    bounces = 0
    eps_v = 1e-15
    tol_wall = 1e-14

    while rem > 0.0:
        v = A @ p_c
        if not (np.all(np.isfinite(u_c)) and np.all(np.isfinite(v))):
            return u_c, p_c, False

        # Immediately reflect any reflective coordinate already on a wall pointing outward
        bounced_now = False
        for j in refl_idx:
            if (u_c[j] <= tol_wall and v[j] < -eps_v) or (
                u_c[j] >= 1.0 - tol_wall and v[j] > eps_v
            ):
                p_c[j] -= (2.0 * v[j]) / A_diag[j]
                if u_c[j] <= tol_wall:
                    u_c[j] = 0.0
                else:
                    u_c[j] = 1.0
                bounces += 1
                bounced_now = True
                if bounces > max_bounces:
                    return u_c, p_c, False
                break
        if bounced_now:
            continue

        t_min = rem
        hit_j = -1
        hit_wall = 0.0
        for j in refl_idx:
            vj = v[j]
            if vj < -eps_v:
                tj = -u_c[j] / vj
                if tj < t_min:
                    t_min = tj
                    hit_j = int(j)
                    hit_wall = 0.0
            elif vj > eps_v:
                tj = (1.0 - u_c[j]) / vj
                if tj < t_min:
                    t_min = tj
                    hit_j = int(j)
                    hit_wall = 1.0

        if hit_j < 0:
            # No wall hit within remaining time
            u_c = u_c + rem * v
            if len(per_idx) > 0:
                for d_p in per_idx:
                    u_c[d_p] = _wrap_unit_scalar(u_c[d_p])
            # Clamp tiny floating-point overshoot on reflective walls
            u_c[refl_idx] = np.clip(u_c[refl_idx], 0.0, 1.0)
            return u_c, p_c, bool(np.all(np.isfinite(u_c)) and np.all(np.isfinite(p_c)))

        if t_min < 0.0:
            t_min = 0.0
        u_c = u_c + t_min * v
        u_c[hit_j] = hit_wall
        p_c[hit_j] -= (2.0 * v[hit_j]) / A_diag[hit_j]
        rem -= t_min
        bounces += 1
        if bounces > max_bounces:
            return u_c, p_c, False

    if len(per_idx) > 0:
        for d_p in per_idx:
            u_c[d_p] = _wrap_unit_scalar(u_c[d_p])
    u_c[refl_idx] = np.clip(u_c[refl_idx], 0.0, 1.0)
    return u_c, p_c, bool(np.all(np.isfinite(u_c)) and np.all(np.isfinite(p_c)))


def dense_boundary_reflecting_leapfrog(
    u_start, p_start, grad_fun, num_steps, step_size, inv_mass_matrix, boundaries=None, max_bounces=64
):
    """
    Leapfrog integration on [0, 1]^N with a dense SPD inverse mass matrix
    A = M^{-1} and exact M^{-1}-orthogonal event-driven wall reflections.

    Returns `(u_final, p_final, ok)`.
    """
    u = np.asarray(u_start, dtype=float).copy()
    p = np.asarray(p_start, dtype=float).copy()
    A = np.asarray(inv_mass_matrix, dtype=float)
    periodic_mask = _parse_periodic_mask(len(u), boundaries)

    g = np.asarray(grad_fun(u), dtype=float)
    if not np.all(np.isfinite(g)):
        return u, p, False
    p += 0.5 * step_size * g

    for step in range(num_steps):
        u, p, ok = _dense_reflect_event(
            u, p, A, step_size, periodic_mask, max_bounces=max_bounces
        )
        if not ok:
            return u, p, False
        if step < num_steps - 1:
            g = np.asarray(grad_fun(u), dtype=float)
            if not np.all(np.isfinite(g)):
                return u, p, False
            p += step_size * g

    g = np.asarray(grad_fun(u), dtype=float)
    if not np.all(np.isfinite(g)):
        return u, p, False
    p += 0.5 * step_size * g
    return u, p, bool(np.all(np.isfinite(u)) and np.all(np.isfinite(p)))


def _log_sigmoid(x):
    """Numerically stable log(sigmoid(x)) = -log(1 + exp(-x))."""
    if x >= 0.0:
        return -math.log1p(math.exp(-x))
    ex = math.exp(x)
    return x - math.log1p(ex)


def _multinomial_nuts_step(
    x_start,
    logp_grad_fn,
    inv_mass,
    step_size,
    max_tree_depth,
    rng,
    L_A=None,
    safe_box_bound=None,
    max_delta_h=1000.0,
    safe_box_mask=None,
):
    """
    Betancourt (2017) multinomial No-U-Turn Sampler (NUTS) tree builder on R^N.

    Supports either 1D diagonal `inv_mass` (M^{-1}_ii) or 2D SPD `inv_mass`
    with its lower Cholesky factor `L_A` (inv_mass = L_A @ L_A.T).

    Returns:
        (x_prop, logp_prop, mean_tree_accept, tree_depth, n_leapfrog, diverged)
    """
    is_dense = inv_mass.ndim == 2
    dim = len(x_start)

    def _velocity(p):
        return (inv_mass @ p) if is_dense else (inv_mass * p)

    def _kinetic(p):
        if is_dense:
            lp = L_A.T @ p
            return 0.5 * float(np.dot(lp, lp))
        return 0.5 * float(np.sum((p * p) * inv_mass))

    def _is_uturn(x_m, p_m, x_p, p_p):
        dx = x_p - x_m
        v_m = _velocity(p_m)
        v_p = _velocity(p_p)
        return (float(np.dot(dx, v_m)) < 0.0) or (float(np.dot(dx, v_p)) < 0.0)

    x0 = np.asarray(x_start, dtype=float).copy()
    logp0, grad0 = logp_grad_fn(x0)
    logp0 = float(logp0)
    grad0 = np.asarray(grad0, dtype=float)

    if is_dense:
        z0 = rng.normal(0.0, 1.0, size=dim)
        p0 = solve_triangular(L_A.T, z0, lower=False, check_finite=False)
        K0 = 0.5 * float(np.dot(z0, z0))
    else:
        p0 = rng.normal(0.0, 1.0 / np.sqrt(np.maximum(inv_mass, 1e-12)))
        K0 = _kinetic(p0)

    H0 = -logp0 + K0
    if not math.isfinite(H0):
        return x0, logp0, 0.0, 0, 0, True

    def _build_tree(x, p, grad, direction, depth):
        if depth == 0:
            eps_dir = float(direction) * float(step_size)
            p_half = p + 0.5 * eps_dir * grad
            x_new = x + eps_dir * _velocity(p_half)
            outside_box = False
            if safe_box_bound is not None:
                if safe_box_mask is not None:
                    if np.any(safe_box_mask):
                        outside_box = float(np.max(np.abs(x_new[safe_box_mask]))) > safe_box_bound
                else:
                    outside_box = float(np.max(np.abs(x_new))) > safe_box_bound
            if not np.all(np.isfinite(x_new)) or outside_box:
                return (
                    x_new,
                    p_half,
                    grad,
                    x_new,
                    p_half,
                    grad,
                    x_new,
                    -np.inf,
                    -np.inf,
                    False,
                    0.0,
                    1,
                    True,
                )
            lp_new, g_new = logp_grad_fn(x_new)
            lp_new = float(lp_new)
            g_new = np.asarray(g_new, dtype=float)
            p_new = p_half + 0.5 * eps_dir * g_new
            if not (
                math.isfinite(lp_new)
                and np.all(np.isfinite(g_new))
                and np.all(np.isfinite(p_new))
            ):
                return (
                    x_new,
                    p_new,
                    g_new,
                    x_new,
                    p_new,
                    g_new,
                    x_new,
                    -np.inf,
                    -np.inf,
                    False,
                    0.0,
                    1,
                    True,
                )
            H_new = -lp_new + _kinetic(p_new)
            delta_h = H_new - H0
            if not math.isfinite(delta_h) or delta_h > max_delta_h:
                return (
                    x_new,
                    p_new,
                    g_new,
                    x_new,
                    p_new,
                    g_new,
                    x_new,
                    lp_new,
                    -np.inf,
                    False,
                    0.0,
                    1,
                    True,
                )
            log_w = -delta_h
            acc_prob = 1.0 if delta_h <= 0.0 else math.exp(-delta_h)
            return (
                x_new,
                p_new,
                g_new,
                x_new,
                p_new,
                g_new,
                x_new,
                lp_new,
                log_w,
                True,
                acc_prob,
                1,
                False,
            )

        (
            xm,
            pm,
            gm,
            xp,
            pp,
            gp,
            x_cand,
            lp_cand,
            lw_1,
            valid_1,
            sum_acc_1,
            n_1,
            div_1,
        ) = _build_tree(x, p, grad, direction, depth - 1)
        if not valid_1:
            return (
                xm,
                pm,
                gm,
                xp,
                pp,
                gp,
                x_cand,
                lp_cand,
                lw_1,
                False,
                sum_acc_1,
                n_1,
                div_1,
            )

        if direction == -1:
            (
                xm,
                pm,
                gm,
                _,
                _,
                _,
                x_cand2,
                lp_cand2,
                lw_2,
                valid_2,
                sum_acc_2,
                n_2,
                div_2,
            ) = _build_tree(xm, pm, gm, direction, depth - 1)
        else:
            (
                _,
                _,
                _,
                xp,
                pp,
                gp,
                x_cand2,
                lp_cand2,
                lw_2,
                valid_2,
                sum_acc_2,
                n_2,
                div_2,
            ) = _build_tree(xp, pp, gp, direction, depth - 1)

        sum_acc = sum_acc_1 + sum_acc_2
        n_steps = n_1 + n_2
        diverged = div_1 or div_2
        lw_tot = float(np.logaddexp(lw_1, lw_2)) if (math.isfinite(lw_1) or math.isfinite(lw_2)) else -np.inf

        if valid_2 and math.isfinite(lw_2):
            if not math.isfinite(lw_1):
                x_cand, lp_cand = x_cand2, lp_cand2
            elif math.log(max(float(rng.uniform(0.0, 1.0)), 1e-300)) < _log_sigmoid(lw_2 - lw_1):
                x_cand, lp_cand = x_cand2, lp_cand2

        valid = valid_2 and (not _is_uturn(xm, pm, xp, pp))
        return xm, pm, gm, xp, pp, gp, x_cand, lp_cand, lw_tot, valid, sum_acc, n_steps, diverged

    xm = x0.copy()
    pm = p0.copy()
    gm = grad0.copy()
    xp = x0.copy()
    pp = p0.copy()
    gp = grad0.copy()
    x_best = x0.copy()
    lp_best = logp0
    log_w_tree = 0.0  # -delta_h(x0) = 0
    sum_acc = 0.0
    n_leap = 0
    tree_depth = 0
    diverged = False

    max_depth = max(1, int(max_tree_depth))
    for depth in range(max_depth):
        direction = -1 if float(rng.uniform(0.0, 1.0)) < 0.5 else 1
        if direction == -1:
            (
                xm,
                pm,
                gm,
                _,
                _,
                _,
                x_sub,
                lp_sub,
                lw_sub,
                valid_sub,
                s_acc_sub,
                n_sub,
                div_sub,
            ) = _build_tree(xm, pm, gm, direction, depth)
        else:
            (
                _,
                _,
                _,
                xp,
                pp,
                gp,
                x_sub,
                lp_sub,
                lw_sub,
                valid_sub,
                s_acc_sub,
                n_sub,
                div_sub,
            ) = _build_tree(xp, pp, gp, direction, depth)

        sum_acc += s_acc_sub
        n_leap += n_sub
        tree_depth = depth + 1
        if div_sub:
            diverged = True

        if not valid_sub:
            break

        # Biased progressive transition (Betancourt 2017)
        if math.isfinite(lw_sub):
            log_prob_acc = min(0.0, lw_sub - log_w_tree)
            if math.log(max(float(rng.uniform(0.0, 1.0)), 1e-300)) < log_prob_acc:
                x_best = x_sub
                lp_best = lp_sub
            log_w_tree = float(np.logaddexp(log_w_tree, lw_sub))

        if _is_uturn(xm, pm, xp, pp):
            break

    mean_acc = (sum_acc / float(n_leap)) if n_leap > 0 else 0.0
    return x_best, float(lp_best), float(mean_acc), int(tree_depth), int(n_leap), bool(diverged)
