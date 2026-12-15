import math
import numpy as np
from scipy.special import logsumexp


def _parse_periodic_mask(dim, boundaries):
    """Return a boolean array of length `dim` indicating periodic coordinates."""
    if boundaries is None:
        return np.zeros(dim, dtype=bool)
    if isinstance(boundaries, (str, bool)):
        is_per = boundaries is True or (
            isinstance(boundaries, str) and boundaries.strip().lower() in ("periodic", "wrap", "wrapped")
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
            while u[d] < 0.0 or u[d] > 1.0:
                if u[d] < 0.0:
                    u[d] = -u[d]
                elif u[d] > 1.0:
                    u[d] = 2.0 - u[d]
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
                while u[d] < 0.0 or u[d] > 1.0:
                    if u[d] < 0.0:
                        u[d] = -u[d]
                        p[d] = -p[d]
                    elif u[d] > 1.0:
                        u[d] = 2.0 - u[d]
                        p[d] = -p[d]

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


def _proposal_evolution_worker(args):
    """
    Worker function for parallel proposal evolution (HMC or MALA).

    Parameters:
        args (tuple): (u_curr, y_curr, method, basis, alpha, dim, mass_diag,
                       hmc_steps, step_size, proposal_std[, boundaries])

    Returns:
        tuple: Context needed for MH correction and acceptance step.
    """
    if len(args) == 11:
        (
            u_curr,
            y_curr,
            method,
            basis,
            alpha,
            dim,
            mass_diag,
            hmc_steps,
            step_size,
            proposal_std,
            boundaries,
        ) = args
    else:
        (
            u_curr,
            y_curr,
            method,
            basis,
            alpha,
            dim,
            mass_diag,
            hmc_steps,
            step_size,
            proposal_std,
        ) = args
        boundaries = None

    u_curr = np.asarray(u_curr, dtype=float)

    def surrogate_grad(u):
        return _surrogate_gradient_from_snapshot(u, basis, alpha)

    if method == "hmc":
        u_prop, K_curr, K_prop = Proposal.propose_hmc(
            u_curr,
            surrogate_grad,
            dim,
            mass_diag,
            hmc_steps,
            step_size,
            boundaries=boundaries,
        )
        return ("hmc", u_curr, y_curr, u_prop, K_curr, K_prop)

    if method == "mala":
        u_prop, log_q_prop_curr, log_q_curr_prop = Proposal.propose_mala(
            u_curr,
            surrogate_grad,
            dim,
            proposal_std,
            boundaries=boundaries,
        )
        return ("mala", u_curr, y_curr, u_prop, log_q_prop_curr, log_q_curr_prop)

    raise ValueError(f"Unknown sampling method: {method}")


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
    ):
        """Generate a boundary-aware (reflective and/or periodic) HMC proposal."""
        if rng is not None:
            p_curr = rng.normal(0.0, np.sqrt(mass_diag))
        else:
            p_curr = np.random.normal(0.0, np.sqrt(mass_diag))
        u_prop, p_prop = boundary_reflecting_leapfrog(
            u_curr,
            p_curr,
            surrogate_grad,
            hmc_steps,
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
            log_q_prop_curr = -0.25 * np.sum((u_prop - u_curr - tau * g_curr) ** 2) / tau
            log_q_curr_prop = -0.25 * np.sum((u_curr - u_prop - tau * g_prop) ** 2) / tau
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
        for step in range(hmc_steps):
            z += step_size * (p / mass_diag)
            if step < hmc_steps - 1:
                p += step_size * grad_fn(z)
        p += 0.5 * step_size * grad_fn(z)

        if not np.all(np.isfinite(z)) or np.any(np.abs(z) > 5.8):
            return u_curr.copy(), lq_curr, lq_curr, 0.0, 0.0, 0.0, 0.0, False

        u_prop, lq_prop = flow_snapshot.latent_to_u_and_log_prob(z)
        lp_base_curr = -0.5 * float(np.sum(z_curr * z_curr))
        lp_base_prop = -0.5 * float(np.sum(z * z))
        K_curr = 0.5 * float(np.sum((p_curr * p_curr) / mass_diag))
        K_prop = 0.5 * float(np.sum((p * p) / mass_diag))
        return u_prop, lq_curr, lq_prop, lp_base_curr, lp_base_prop, K_curr, K_prop, True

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
    ):
        """
        Batched boundary-aware HMC leapfrog across M parallel walkers in [0, 1]^N.
        Eliminates per-walker Python/PyTorch dispatch overhead when serial.
        """
        U_arr = np.asarray(U_curr, dtype=float)
        M = len(U_arr)
        if rng is not None:
            P_curr = rng.normal(0.0, np.sqrt(mass_diag), size=(M, dim))
        else:
            P_curr = np.random.normal(0.0, np.sqrt(mass_diag), size=(M, dim))

        periodic_mask = _parse_periodic_mask(dim, boundaries)
        refl_mask = ~periodic_mask
        has_periodic = bool(np.any(periodic_mask))
        has_refl = bool(np.any(refl_mask))

        U = U_arr.copy()
        P = P_curr.copy()

        P += 0.5 * step_size * grad_batch_fn(U)
        for step in range(hmc_steps):
            U += step_size * (P / mass_diag)
            if has_periodic:
                U[:, periodic_mask] = np.mod(U[:, periodic_mask], 1.0)
            if has_refl:
                U_r = U[:, refl_mask]
                P_r = P[:, refl_mask]
                while np.any(U_r < 0.0) or np.any(U_r > 1.0):
                    neg = U_r < 0.0
                    if np.any(neg):
                        U_r = np.where(neg, -U_r, U_r)
                        P_r = np.where(neg, -P_r, P_r)
                    gt1 = U_r > 1.0
                    if np.any(gt1):
                        U_r = np.where(gt1, 2.0 - U_r, U_r)
                        P_r = np.where(gt1, -P_r, P_r)
                U[:, refl_mask] = U_r
                P[:, refl_mask] = P_r
            if step < hmc_steps - 1:
                P += step_size * grad_batch_fn(U)
        P += 0.5 * step_size * grad_batch_fn(U)

        K_curr = 0.5 * np.sum((P_curr * P_curr) / mass_diag, axis=1)
        K_prop = 0.5 * np.sum((P * P) / mass_diag, axis=1)
        return U, K_curr, K_prop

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

        P += 0.5 * step_size * grad_fn(Z)
        for step in range(hmc_steps):
            Z += step_size * (P / mass_diag)
            if step < hmc_steps - 1:
                P += step_size * grad_fn(Z)
        P += 0.5 * step_size * grad_fn(Z)

        valid = np.all(np.isfinite(Z), axis=1) & np.all(np.abs(Z) <= 5.8, axis=1)
        U_prop = U_arr.copy()
        Lq_prop = Lq_curr.copy()
        if np.any(valid):
            u_v, lq_v = flow_snapshot.latent_to_u_and_log_prob(Z[valid])
            U_prop[valid] = u_v
            Lq_prop[valid] = lq_v

        Lp_base_curr = -0.5 * np.sum(Z_curr * Z_curr, axis=1)
        Lp_base_prop = -0.5 * np.sum(Z * Z, axis=1)
        K_curr = 0.5 * np.sum((P_curr * P_curr) / mass_diag, axis=1)
        K_prop = 0.5 * np.sum((P * P) / mass_diag, axis=1)
        return U_prop, Lq_curr, Lq_prop, Lp_base_curr, Lp_base_prop, K_curr, K_prop, valid

    @staticmethod
    def propose_imh_batched(U_curr, flow_snapshot, rng=None):
        """Batched Independent MH proposals u' ~ q_phi across M walkers."""
        U_arr = np.asarray(U_curr, dtype=float)
        M = len(U_arr)
        seed = int(rng.integers(0, 2**31 - 1)) if rng is not None else None
        U_prop, Lq_prop = flow_snapshot.sample_and_log_prob(M, seed=seed)
        Lq_curr = flow_snapshot.log_prob(U_arr)
        return U_prop, Lq_curr, Lq_prop
