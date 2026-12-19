import copy
import math
import numpy as np
from scipy.special import logsumexp, ndtr

from .surrogate import BaseSurrogate, Surrogate

# Process-local cache mapping (snapshot_id, version) -> initialized eval flow module
_SNAPSHOT_FLOW_CACHE = {}
_SNAPSHOT_CACHE_LIMIT = 16


def _require_flow_deps():
    """Lazily import optional PyTorch and glasflow dependencies."""
    try:
        import torch
        import torch.nn.functional as F
        from glasflow.flows import CouplingNSF
        from glasflow.flows.base import Flow
        from glasflow.nflows.distributions import StandardNormal
        from glasflow.nflows.transforms.base import CompositeTransform
        from glasflow.nflows.transforms.nonlinearities import (
            Logit,
            PiecewiseRationalQuadraticCDF,
        )
    except ImportError as exc:
        raise ImportError(
            "FlowSurrogate requires optional dependencies 'torch' and 'glasflow'. "
            "Install them with `pip install basilar[flow]`."
        ) from exc

    return {
        "torch": torch,
        "F": F,
        "StandardNormal": StandardNormal,
        "CouplingNSF": CouplingNSF,
        "Flow": Flow,
        "CompositeTransform": CompositeTransform,
        "Logit": Logit,
        "PiecewiseRationalQuadraticCDF": PiecewiseRationalQuadraticCDF,
    }


def _enforce_torch_single_thread(num_threads=1):
    """Ensure PyTorch uses a controlled CPU thread count to avoid OpenMP contention."""
    try:
        import torch

        if num_threads is not None:
            torch.set_num_threads(int(num_threads))
    except Exception:
        pass


def _build_logit_nsf(config):
    """Build a Logit-warped Rational Quadratic Spline normalizing flow with StandardNormal base."""
    deps = _require_flow_deps()
    torch = deps["torch"]
    F = deps["F"]
    dim = int(config["dimension"])
    n_transforms = int(config["n_transforms"])
    n_neurons = int(config["n_neurons"])
    n_blocks = int(config["n_blocks_per_transform"])
    num_bins = int(config["num_bins"])
    linear_transform = config["linear_transform"]
    tail_type = config.get("tail_type", "linear")
    tail_bound = float(config.get("tail_bound", 5.0))
    eps = float(config.get("eps", 1e-7))
    dtype_str = config.get("dtype_str", "float64")
    dtype = torch.float64 if dtype_str == "float64" else torch.float32

    logit_tx = deps["Logit"](temperature=1.0, eps=eps)

    if dim == 1:
        transforms = [logit_tx] + [
            deps["PiecewiseRationalQuadraticCDF"](
                shape=[1],
                num_bins=num_bins,
                tails=tail_type,
                tail_bound=tail_bound,
                identity_init=True,
            )
            for _ in range(n_transforms)
        ]
        dist = deps["StandardNormal"]([1])
        flow = deps["Flow"](deps["CompositeTransform"](transforms), dist)
    else:
        if linear_transform not in (None, "permutation", "lu", "svd"):
            raise ValueError(
                "linear_transform must be None, 'permutation', 'lu', or 'svd'."
            )
        inner = deps["CouplingNSF"](
            n_inputs=dim,
            n_transforms=n_transforms,
            n_neurons=n_neurons,
            n_blocks_per_transform=n_blocks,
            batch_norm_within_blocks=False,
            batch_norm_between_transforms=False,
            activation=F.silu,
            dropout_probability=0.0,
            linear_transform=linear_transform,
            distribution=None,
            num_bins=num_bins,
            tail_type=tail_type,
            tail_bound=tail_bound,
        )
        flow = deps["Flow"](
            deps["CompositeTransform"]([logit_tx, inner._transform]),
            inner._distribution,
        )

    flow = flow.to(dtype=dtype)
    return flow, dtype


def _std_normal_pdf(z):
    """Standard normal probability density function evaluated elementwise."""
    return np.exp(-0.5 * (z * z)) / math.sqrt(2.0 * math.pi)


class _FlowSnapshot:
    """
    Lightweight, picklable snapshot of a trained FlowSurrogate (and optional
    z-space residual basis) for parallel MCMC and evidence workers.
    """

    def __init__(
        self,
        config,
        state_dict,
        c,
        residual_basis=None,
        residual_alpha=None,
        version=0,
    ):
        self.config = dict(config)
        self.state_dict = state_dict
        self.c = float(c)
        self.residual_basis = residual_basis
        self.residual_alpha = (
            None if residual_alpha is None else np.asarray(residual_alpha, dtype=float).copy()
        )
        self.version = int(version)
        self.dimension = int(config["dimension"])
        self.eps = float(config.get("eps", 1e-7))
        self._residual_surrogate_cached = None

    def _get_eval_flow(self, single_thread=True):
        key = (id(self), self.version)
        cached = _SNAPSHOT_FLOW_CACHE.get(key)
        if cached is not None:
            return cached

        if single_thread and self.config.get("num_threads", 1) is not None:
            _enforce_torch_single_thread(self.config.get("num_threads", 1))

        flow, dtype = _build_logit_nsf(self.config)
        flow.load_state_dict(self.state_dict)
        flow.eval()
        for param in flow.parameters():
            param.requires_grad_(False)

        if len(_SNAPSHOT_FLOW_CACHE) >= _SNAPSHOT_CACHE_LIMIT:
            _SNAPSHOT_FLOW_CACHE.clear()
        _SNAPSHOT_FLOW_CACHE[key] = (flow, dtype)
        return flow, dtype

    def _get_residual_surrogate(self):
        if self.residual_basis is None or self.residual_alpha is None:
            return None
        if self._residual_surrogate_cached is None:
            surr = Surrogate(self.residual_basis)
            surr.alpha = self.residual_alpha
            self._residual_surrogate_cached = surr
        return self._residual_surrogate_cached

    def _forward_all_torch(self, u_tensor, flow):
        """Map u -> (z_unc, z_box, log_q(u)) in one pass using glasflow conventions."""
        import torch

        z_unc, logabsdet = flow._transform.forward(u_tensor)
        log_q = flow._distribution.log_prob(z_unc) + logabsdet
        z_box = (0.5 * torch.erfc(-z_unc * 0.7071067811865475)).clamp(
            self.eps, 1.0 - self.eps
        )
        return z_unc, z_box, log_q

    def log_prob(self, u):
        """Evaluate normalized flow log-density log q_phi(u) on [0, 1]^N."""
        deps = _require_flow_deps()
        torch = deps["torch"]
        flow, dtype = self._get_eval_flow()

        u_arr = np.asarray(u, dtype=float)
        single = u_arr.ndim == 1
        u_2d = u_arr[np.newaxis, :] if single else u_arr

        with torch.inference_mode():
            u_t = torch.as_tensor(u_2d, dtype=dtype).clamp(self.eps, 1.0 - self.eps)
            _, _, log_q_t = self._forward_all_torch(u_t, flow)
            res = log_q_t.detach().cpu().numpy().astype(float)

        return float(res[0]) if single else res

    def evaluate(self, u):
        """
        Evaluate surrogate log-density L_tilde(u) = log q_phi(u) + c
        (or log q_phi(u) + L_tilde_res(z_box(u)) when residual_basis is set).
        """
        deps = _require_flow_deps()
        torch = deps["torch"]
        flow, dtype = self._get_eval_flow()

        u_arr = np.asarray(u, dtype=float)
        single = u_arr.ndim == 1
        u_2d = u_arr[np.newaxis, :] if single else u_arr

        with torch.inference_mode():
            u_t = torch.as_tensor(u_2d, dtype=dtype).clamp(self.eps, 1.0 - self.eps)
            _, z_box_t, log_q_t = self._forward_all_torch(u_t, flow)
            log_q = log_q_t.detach().cpu().numpy().astype(float)
            z_np = z_box_t.detach().cpu().numpy().astype(float)

        res_surr = self._get_residual_surrogate()
        if res_surr is None:
            out = log_q + self.c
        else:
            out = log_q + res_surr.evaluate(z_np)

        return float(out[0]) if single else out

    def gradient(self, u):
        """Evaluate analytical gradient grad_u L_tilde(u)."""
        deps = _require_flow_deps()
        torch = deps["torch"]
        flow, dtype = self._get_eval_flow()

        u_arr = np.asarray(u, dtype=float)
        single = u_arr.ndim == 1
        u_2d = u_arr[np.newaxis, :] if single else u_arr

        res_surr = self._get_residual_surrogate()

        with torch.enable_grad():
            u_t = torch.as_tensor(u_2d, dtype=dtype).clamp(self.eps, 1.0 - self.eps)
            u_t = u_t.detach().requires_grad_(True)
            _, z_box_t, log_q_t = self._forward_all_torch(u_t, flow)

            if res_surr is None:
                obj = log_q_t.sum()
            else:
                z_np = z_box_t.detach().cpu().numpy().astype(float)
                grad_z = np.asarray(res_surr.gradient(z_np), dtype=float)
                grad_z_t = torch.as_tensor(grad_z, dtype=dtype)
                obj = log_q_t.sum() + (z_box_t * grad_z_t).sum()

            (grad_u_t,) = torch.autograd.grad(obj, u_t, create_graph=False)
            grad_np = grad_u_t.detach().cpu().numpy().astype(float)

        return grad_np[0] if single else grad_np

    def sample(self, n_samples, seed=None):
        """Draw i.i.d. samples from q_phi on [0, 1]^N."""
        u, _ = self.sample_and_log_prob(n_samples, seed=seed)
        return u

    def sample_and_log_prob(self, n_samples, seed=None):
        """Draw i.i.d. samples u ~ q_phi along with exact log q_phi(u)."""
        deps = _require_flow_deps()
        torch = deps["torch"]
        flow, dtype = self._get_eval_flow()
        n = int(n_samples)
        rng = np.random.default_rng(seed)
        z_np = rng.standard_normal(size=(n, self.dimension))

        with torch.inference_mode():
            z_t = torch.as_tensor(z_np, dtype=dtype)
            u_t, logabsdet_inv = flow._transform.inverse(z_t)
            u_t = u_t.clamp(self.eps, 1.0 - self.eps)
            log_q_t = flow._distribution.log_prob(z_t) - logabsdet_inv
            u_out = u_t.detach().cpu().numpy().astype(float)
            lq_out = log_q_t.detach().cpu().numpy().astype(float)

        return u_out, lq_out

    def u_to_latent(self, u):
        """Map u in [0, 1]^N to unconstrained Gaussian latent space z_unc in R^N."""
        z_unc, _ = self.u_to_latent_and_log_prob(u)
        return z_unc

    def u_to_latent_and_log_prob(self, u):
        """
        Map u in [0, 1]^N to unconstrained Gaussian latent space z_unc in R^N
        and evaluate exact log q_phi(u) in a single flow pass.
        """
        deps = _require_flow_deps()
        torch = deps["torch"]
        flow, dtype = self._get_eval_flow()

        u_arr = np.asarray(u, dtype=float)
        single = u_arr.ndim == 1
        u_2d = u_arr[np.newaxis, :] if single else u_arr

        with torch.inference_mode():
            u_t = torch.as_tensor(u_2d, dtype=dtype).clamp(self.eps, 1.0 - self.eps)
            z_unc_t, _, lq_t = self._forward_all_torch(u_t, flow)
            z_unc = z_unc_t.detach().cpu().numpy().astype(float)
            lq = lq_t.detach().cpu().numpy().astype(float)

        if single:
            return z_unc[0], float(lq[0])
        return z_unc, lq

    def latent_to_u_and_log_prob(self, z_unc):
        """
        Map unconstrained Gaussian latent coordinate z_unc in R^N to u in [0, 1]^N
        and evaluate exact log q_phi(u).
        """
        deps = _require_flow_deps()
        torch = deps["torch"]
        flow, dtype = self._get_eval_flow()

        z_arr = np.asarray(z_unc, dtype=float)
        single = z_arr.ndim == 1
        z_2d = z_arr[np.newaxis, :] if single else z_arr

        with torch.inference_mode():
            z_t = torch.as_tensor(z_2d, dtype=dtype)
            u_t, logabsdet_inv = flow._transform.inverse(z_t)
            u_t = u_t.clamp(self.eps, 1.0 - self.eps)
            log_q_t = flow._distribution.log_prob(z_t) - logabsdet_inv
            u_out = u_t.detach().cpu().numpy().astype(float)
            lq_out = log_q_t.detach().cpu().numpy().astype(float)

        if single:
            return u_out[0], float(lq_out[0])
        return u_out, lq_out

    def latent_surrogate_gradient(self, z_unc):
        """
        Evaluate exact latent-space surrogate gradient in pure NumPy/SciPy:
            grad_{z_unc} L_tilde_Z(z_unc) = -z_unc + phi_N(z_unc) * grad_z L_tilde_res(Phi_N(z_unc)).
        Requires zero PyTorch calls inside NeuTra HMC leapfrog loops.
        """
        z_arr = np.asarray(z_unc, dtype=float)
        grad = -z_arr
        res_surr = self._get_residual_surrogate()
        if res_surr is not None:
            z_box = np.clip(ndtr(z_arr), self.eps, 1.0 - self.eps)
            grad_box = np.asarray(res_surr.gradient(z_box), dtype=float)
            grad = grad + _std_normal_pdf(z_arr) * grad_box
        return grad


class FlowSurrogate(BaseSurrogate):
    """
    Normalizing Flow surrogate density model on [0, 1]^N powered by `glasflow`
    Rational Quadratic Spline coupling transforms (`CouplingNSF`), with a
    mandatory scalar log-evidence offset `c` (corresponding to alpha_0^(Z) in
    warped z-space) and an optional flow-warped Hilbert-space residual basis
    in z = f_phi^{-1}(u) in [0, 1]^N.
    """

    supports_basis_expansion = False
    is_normalized_density = True

    def __init__(
        self,
        dimension,
        n_transforms=4,
        n_neurons=32,
        n_blocks_per_transform=2,
        num_bins=6,
        linear_transform="lu",
        tail_type="linear",
        tail_bound=5.0,
        lr=5e-3,
        weight_decay=1e-4,
        epochs_init=60,
        epochs_step=25,
        batch_size=256,
        tail_clip_nats=25.0,
        kl_weight=0.10,
        residual_basis=None,
        residual_lmbda=1.0,
        dtype="float64",
        eps=1e-7,
        num_threads=1,
        seed=None,
    ):
        deps = _require_flow_deps()
        torch = deps["torch"]
        _enforce_torch_single_thread(num_threads)

        self.dimension = int(dimension)
        if self.dimension <= 0:
            raise ValueError("dimension must be positive.")

        if residual_basis is not None and int(residual_basis.dimension) != self.dimension:
            raise ValueError(
                f"residual_basis dimension ({residual_basis.dimension}) must match "
                f"FlowSurrogate dimension ({self.dimension})."
            )

        self.config = {
            "dimension": self.dimension,
            "n_transforms": int(n_transforms),
            "n_neurons": int(n_neurons),
            "n_blocks_per_transform": int(n_blocks_per_transform),
            "num_bins": int(num_bins),
            "linear_transform": linear_transform if self.dimension >= 2 else None,
            "tail_type": tail_type,
            "tail_bound": float(tail_bound),
            "dtype_str": "float64" if str(dtype) == "float64" else "float32",
            "eps": float(eps),
            "num_threads": None if num_threads is None else int(num_threads),
        }

        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.epochs_init = int(epochs_init)
        self.epochs_step = int(epochs_step)
        self.batch_size = max(16, int(batch_size))
        self.tail_clip_nats = float(tail_clip_nats)
        self.kl_weight = float(kl_weight)
        self.residual_basis = residual_basis
        self.residual_lmbda = float(residual_lmbda)
        self.eps = float(eps)
        self.seed = seed

        if seed is not None:
            torch.manual_seed(int(seed))
        self._rng = np.random.default_rng(seed)

        self.flow, self._dtype = _build_logit_nsf(self.config)
        self._c_delta = torch.nn.Parameter(torch.zeros(1, dtype=self._dtype))
        self._optimizer = None
        self.c = 0.0
        self.residual_surrogate = (
            Surrogate(residual_basis) if residual_basis is not None else None
        )
        self._version = 0
        self._cached_snapshot = None

    def set_seed(self, seed):
        """Reset PyTorch and NumPy RNGs for reproducible flow initialization/training."""
        if seed is None:
            return
        deps = _require_flow_deps()
        deps["torch"].manual_seed(int(seed))
        self._rng = np.random.default_rng(int(seed))
        self.seed = int(seed)

    def _invalidate_snapshot(self):
        self._version += 1
        self._cached_snapshot = None

    def get_snapshot(self):
        """Return a lightweight picklable snapshot of the flow and optional residual basis."""
        if self._cached_snapshot is None:
            cpu_state = {
                k: v.detach().cpu().clone() for k, v in self.flow.state_dict().items()
            }
            res_alpha = (
                None
                if self.residual_surrogate is None
                else self.residual_surrogate.alpha.copy()
            )
            self._cached_snapshot = _FlowSnapshot(
                config=self.config,
                state_dict=cpu_state,
                c=self.c,
                residual_basis=self.residual_basis,
                residual_alpha=res_alpha,
                version=self._version,
            )
        return self._cached_snapshot

    def _ensure_optimizer(self):
        deps = _require_flow_deps()
        torch = deps["torch"]
        if self._optimizer is None:
            params = list(self.flow.parameters()) + [self._c_delta]
            self._optimizer = torch.optim.AdamW(
                params, lr=self.lr, weight_decay=self.weight_decay
            )

    def _train_flow(
        self, u_points, target_vals, epochs, mcmc_samples=None, mcmc_target_values=None
    ):
        deps = _require_flow_deps()
        torch = deps["torch"]
        F = deps["F"]

        u_arr = np.asarray(u_points, dtype=float)
        y_arr = np.asarray(target_vals, dtype=float).ravel()
        M, d = u_arr.shape
        if d != self.dimension:
            raise ValueError(
                f"Points dimension {d} does not match surrogate dimension {self.dimension}."
            )
        if len(y_arr) != M:
            raise ValueError("Size of target_vals must match number of points.")

        # Shift-invariant centering around y_max
        finite_mask = np.isfinite(y_arr)
        if not np.any(finite_mask):
            return
        u_arr = u_arr[finite_mask]
        y_arr = y_arr[finite_mask]
        M = len(y_arr)

        y_ref = float(np.max(y_arr))
        y_cent = y_arr - y_ref  # <= 0.0

        # Active bulk mask: within tail_clip_nats of peak, or at least top 15% (min 8)
        min_active = min(M, max(8, int(math.ceil(0.15 * M))))
        order_desc = np.argsort(y_cent)[::-1]
        in_bulk = y_cent >= -self.tail_clip_nats
        if int(np.sum(in_bulk)) < min_active:
            in_bulk = np.zeros(M, dtype=bool)
            in_bulk[order_desc[:min_active]] = True

        # Smooth importance weights emphasizing bulk and intermediate tails
        temp = max(2.0, 0.25 * self.tail_clip_nats)
        sample_w = np.maximum(0.05, np.exp(np.clip(y_cent / temp, -20.0, 0.0)))
        sample_w[in_bulk] = np.maximum(sample_w[in_bulk], 0.25)
        sample_w /= float(np.mean(sample_w))

        # Re-center _c_delta into the current y_ref frame so shifting y_max never perturbs phi
        with torch.no_grad():
            if self._optimizer is None:
                u_bulk_t = torch.as_tensor(u_arr[in_bulk], dtype=self._dtype).clamp(
                    self.eps, 1.0 - self.eps
                )
                z_b, lad_b = self.flow._transform.forward(u_bulk_t)
                lq_b = self.flow._distribution.log_prob(z_b) + lad_b
                init_delta = float(np.mean(y_cent[in_bulk]) - lq_b.mean().item())
                self._c_delta.fill_(init_delta)
            else:
                self._c_delta.fill_(self.c - y_ref)

        self._ensure_optimizer()
        self.flow.train()

        u_t = torch.as_tensor(u_arr, dtype=self._dtype).clamp(self.eps, 1.0 - self.eps)
        yc_t = torch.as_tensor(y_cent, dtype=self._dtype)
        w_t = torch.as_tensor(sample_w, dtype=self._dtype)
        bulk_t = torch.as_tensor(in_bulk, dtype=torch.bool)

        has_mcmc = mcmc_samples is not None and len(mcmc_samples) > 0 and self.kl_weight > 0.0
        if has_mcmc:
            u_mcmc_arr = np.asarray(mcmc_samples, dtype=float)
            if mcmc_target_values is not None and len(mcmc_target_values) == len(u_mcmc_arr):
                y_m = np.asarray(mcmc_target_values, dtype=float).ravel()
                # Filter out un-converged deep-tail walkers during early adaptation
                keep_m = np.isfinite(y_m) & ((y_m - y_ref) >= -self.tail_clip_nats)
                if int(np.sum(keep_m)) >= max(8, int(0.15 * len(y_m))):
                    u_mcmc_arr = u_mcmc_arr[keep_m]
                else:
                    top_k = min(len(y_m), max(8, int(0.25 * len(y_m))))
                    u_mcmc_arr = u_mcmc_arr[np.argsort(y_m)[::-1][:top_k]]
            u_mcmc_t = torch.as_tensor(u_mcmc_arr, dtype=self._dtype).clamp(
                self.eps, 1.0 - self.eps
            )
            m_mcmc = len(u_mcmc_t)
        else:
            # At k=0 (uniform only), gentle self-normalized IS weighting pulls toward high y
            is_temp = max(1.0, float(np.std(y_cent[in_bulk])) + 1.0)
            lw_is = y_cent / is_temp
            w_is_np = np.exp(lw_is - logsumexp(lw_is))
            w_is_t = torch.as_tensor(w_is_np, dtype=self._dtype)

        bs = min(self.batch_size, M)
        n_batches = max(1, int(math.ceil(M / float(bs))))

        for _ in range(int(epochs)):
            perm = self._rng.permutation(M)
            for b_idx in range(n_batches):
                idx_np = perm[b_idx * bs : (b_idx + 1) * bs]
                idx_t = torch.as_tensor(idx_np, dtype=torch.long)

                u_b = u_t[idx_t]
                yc_b = yc_t[idx_t]
                w_b = w_t[idx_t]
                is_b = bulk_t[idx_t]

                self._optimizer.zero_grad()

                z_b, lad_b = self.flow._transform.forward(u_b)
                lq_b = self.flow._distribution.log_prob(z_b) + lad_b
                pred_b = lq_b + self._c_delta

                # Exact Huber match inside bulk; one-sided upper bound in deep tails
                loss_vals = torch.zeros_like(pred_b)
                if torch.any(is_b):
                    loss_vals[is_b] = F.huber_loss(
                        pred_b[is_b], yc_b[is_b], reduction="none", delta=2.0
                    )
                if torch.any(~is_b):
                    tail_floor = torch.maximum(
                        yc_b[~is_b],
                        torch.full_like(yc_b[~is_b], -self.tail_clip_nats),
                    )
                    excess = torch.relu(pred_b[~is_b] - tail_floor)
                    loss_vals[~is_b] = 0.5 * (excess * excess)

                loss_match = torch.mean(w_b * loss_vals)

                if has_mcmc:
                    m_sub = min(bs, m_mcmc)
                    m_idx = torch.as_tensor(
                        self._rng.choice(m_mcmc, size=m_sub, replace=False),
                        dtype=torch.long,
                    )
                    um_b = u_mcmc_t[m_idx]
                    zm_b, lad_m = self.flow._transform.forward(um_b)
                    lqm_b = self.flow._distribution.log_prob(zm_b) + lad_m
                    loss_kl = -torch.mean(lqm_b)
                    loss = loss_match + self.kl_weight * loss_kl
                else:
                    w_is_b = w_is_t[idx_t]
                    w_is_b = w_is_b / torch.clamp(w_is_b.sum(), min=1e-12)
                    loss_is = -0.25 * torch.sum(w_is_b * lq_b)
                    loss = loss_match + loss_is

                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    list(self.flow.parameters()) + [self._c_delta], max_norm=5.0
                )
                self._optimizer.step()

        self.flow.eval()

        # Calibrate c (and optional z-space residual basis) analytically on bulk residuals
        with torch.no_grad():
            z_unc_all_t, lad_all_t = self.flow._transform.forward(u_t)
            lq_all_t = self.flow._distribution.log_prob(z_unc_all_t) + lad_all_t
            z_box_all_t = (0.5 * torch.erfc(-z_unc_all_t * 0.7071067811865475)).clamp(
                self.eps, 1.0 - self.eps
            )
            z_all = z_box_all_t.detach().cpu().numpy().astype(float)
            lq_all = lq_all_t.detach().cpu().numpy().astype(float)

        resid_cent = y_cent - lq_all
        w_bulk = sample_w[in_bulk]
        c_delta_val = float(np.sum(w_bulk * resid_cent[in_bulk]) / max(float(np.sum(w_bulk)), 1e-12))
        with torch.no_grad():
            self._c_delta.fill_(c_delta_val)
        self.c = float(y_ref + c_delta_val)

        if self.residual_surrogate is not None:
            # Fit z-space residual strictly on clipped bulk discrepancies while
            # anchoring deep-tail / boundary corners back to constant c so that
            # extreme Logit tail values never cause quadrature explosion.
            resid_clipped = np.clip(resid_cent, c_delta_val - 6.0, c_delta_val + 6.0)
            resid_safe = np.where(in_bulk, y_ref + resid_clipped, self.c)
            fit_weights = np.where(in_bulk, 1.0, 0.05)
            self.residual_surrogate.fit_ridge(
                z_all,
                resid_safe,
                lmbda=self.residual_lmbda,
                weights=fit_weights,
            )

        self._invalidate_snapshot()

    def fit_initial(self, u_points, target_vals, pool=None):
        """Initial k=0 fit on uniform samples (U^{(0)}, y^{(0)})."""
        self._train_flow(u_points, target_vals, epochs=self.epochs_init, mcmc_samples=None)
        return self.c

    def fit_step(
        self,
        u_points,
        target_vals,
        weights=None,
        pool=None,
        mcmc_samples=None,
        mcmc_target_values=None,
        **kwargs,
    ):
        """Warm-started flow update (plus optional z-space residual basis Ridge fit)."""
        self._train_flow(
            u_points,
            target_vals,
            epochs=self.epochs_step,
            mcmc_samples=mcmc_samples,
            mcmc_target_values=mcmc_target_values,
        )
        return self.c

    def log_prob(self, u):
        """Evaluate normalized flow log-density log q_phi(u) on [0, 1]^N."""
        return self.get_snapshot().log_prob(u)

    def evaluate(self, u, pool=None):
        """Evaluate surrogate log-density L_tilde(u)."""
        return self.get_snapshot().evaluate(u)

    def gradient(self, u, pool=None):
        """Evaluate gradient grad_u L_tilde(u)."""
        return self.get_snapshot().gradient(u)

    def sample(self, n_samples, seed=None):
        """Draw i.i.d. samples u ~ q_phi on [0, 1]^N."""
        return self.get_snapshot().sample(n_samples, seed=seed)

    def sample_and_log_prob(self, n_samples, seed=None):
        """Draw i.i.d. samples u ~ q_phi along with exact log q_phi(u)."""
        return self.get_snapshot().sample_and_log_prob(n_samples, seed=seed)

    @property
    def basis(self):
        """Return optional z-space residual basis (None for pure FlowSurrogate)."""
        return self.residual_basis

    @property
    def alpha(self):
        """Return scalar c (or residual basis coefficients) for history/API compatibility."""
        if self.residual_surrogate is not None:
            return self.residual_surrogate.alpha
        return np.array([self.c], dtype=float)

    @alpha.setter
    def alpha(self, value):
        arr = np.asarray(value, dtype=float).ravel()
        if self.residual_surrogate is not None:
            self.residual_surrogate.alpha = arr
            if len(arr) > 0:
                self.c = float(arr[0])
        elif len(arr) > 0:
            self.c = float(arr[0])
        self._invalidate_snapshot()

    @property
    def J(self):
        """Effective linear parameter count (1 for pure flow, J_res with residual basis)."""
        if self.residual_surrogate is not None:
            return self.residual_surrogate.J
        return 1

    def u_to_latent(self, u):
        """Map u in [0, 1]^N to unconstrained Gaussian latent space z_unc in R^N."""
        return self.get_snapshot().u_to_latent(u)

    def latent_to_u_and_log_prob(self, z_unc):
        """Map z_unc in R^N to u in [0, 1]^N and compute exact log q_phi(u)."""
        return self.get_snapshot().latent_to_u_and_log_prob(z_unc)

    def evaluate_residual(self, u):
        """
        Evaluate the z-space residual surrogate L_tilde_res(f_phi^{-1}(u))
        for points u in [0, 1]^N (returns c if residual_surrogate is None).
        """
        if self.residual_surrogate is None:
            u_arr = np.asarray(u, dtype=float)
            if u_arr.ndim == 1:
                return float(self.c)
            return np.full(len(u_arr), self.c, dtype=float)
        deps = _require_flow_deps()
        torch = deps["torch"]
        snap = self.get_snapshot()
        flow, dtype = snap._get_eval_flow()
        u_arr = np.asarray(u, dtype=float)
        single = u_arr.ndim == 1
        u_2d = u_arr[np.newaxis, :] if single else u_arr
        with torch.no_grad():
            u_t = torch.as_tensor(u_2d, dtype=dtype).clamp(self.eps, 1.0 - self.eps)
            _, z_box_t, _ = snap._forward_all_torch(u_t, flow)
            z_np = z_box_t.detach().cpu().numpy().astype(float)
        out = self.residual_surrogate.evaluate(z_np)
        return float(out[0]) if single else out

    def compute_log_evidence(self, method="auto", return_err=False, **kwargs):
        """
        Return the surrogate log-evidence:
          - If `residual_surrogate` is None: returns the learned scalar offset `c`
            (monitoring convergence of log Z_tilde during adaptation; note that RIS/PSIS-RIS
            uses exact `log_prob` with `log_z_surr = 0.0`).
          - If `residual_surrogate` is set: integrates exp(L_tilde_res(z)) over [0, 1]^N
            via the z-space BasisSurrogate (exact / Fubini / 1D quadrature).
        """
        if self.residual_surrogate is not None:
            return self.residual_surrogate.compute_log_evidence(
                method=method, return_err=return_err, **kwargs
            )
        val = float(self.c)
        return (val, 0.0) if return_err else val
