import copy
import math
import numpy as np
from scipy.special import logsumexp, ndtr

from .proposal import _parse_periodic_mask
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


def _build_mixed_circular_flow(config):
    """
    Build a mixed periodic/reflective normalizing flow on U^N using:
      - Exact C^1-periodic Circular Rational Quadratic Splines + shifts on periodic axes
        with Uniform([0, 1)) base distribution.
      - Standard Logit + RQS (linear tails) on reflective axes with StandardNormal base.
      - Exact C^infty periodic conditioner encoding [cos(2*pi*u), sin(2*pi*u)].
    """
    deps = _require_flow_deps()
    torch = deps["torch"]
    F = deps["F"]
    nn = torch.nn

    dim = int(config["dimension"])
    n_transforms = int(config["n_transforms"])
    n_neurons = int(config["n_neurons"])
    n_blocks = int(config["n_blocks_per_transform"])
    num_bins = max(4, int(config["num_bins"]))
    tail_bound = float(config.get("tail_bound", 5.0))
    eps = float(config.get("eps", 1e-7))
    dtype_str = config.get("dtype_str", "float64")
    dtype = torch.float64 if dtype_str == "float64" else torch.float32
    periodic_mask = np.asarray(config["periodic_mask"], dtype=bool)
    per_idx = np.flatnonzero(periodic_mask).tolist()
    refl_idx = np.flatnonzero(~periodic_mask).tolist()

    def _rqs_1d(
        x,
        w_raw,
        h_raw,
        d_raw,
        inverse=False,
        circular=True,
        bound=1.0,
        min_bin=1e-3,
        min_deriv=1e-3,
    ):
        """
        Vectorized 1D Rational Quadratic Spline on [0, 1) (circular=True, exact
        d_K = d_0 C^1 matching) or [-bound, bound] with identity linear tails (circular=False).
        Shapes: x (B, D), w_raw/h_raw (B, D, K), d_raw (B, D, K if circular else K-1).
        """
        K = w_raw.shape[-1]
        if circular:
            x_work = torch.remainder(x, 1.0)
            low, high, span = 0.0, 1.0, 1.0
            inside = torch.ones_like(x_work, dtype=torch.bool)
        else:
            x_work = x
            low, high, span = -bound, bound, 2.0 * bound
            inside = (x_work >= low) & (x_work <= high)

        widths = F.softmax(w_raw, dim=-1)
        widths = min_bin + (1.0 - min_bin * K) * widths
        cumwidths = torch.cumsum(widths, dim=-1)
        cumwidths = F.pad(cumwidths, (1, 0), value=0.0)
        cumwidths = low + span * cumwidths
        widths = cumwidths[..., 1:] - cumwidths[..., :-1]

        heights = F.softmax(h_raw, dim=-1)
        heights = min_bin + (1.0 - min_bin * K) * heights
        cumheights = torch.cumsum(heights, dim=-1)
        cumheights = F.pad(cumheights, (1, 0), value=0.0)
        cumheights = low + span * cumheights
        heights = cumheights[..., 1:] - cumheights[..., :-1]

        if circular:
            derivs_k = min_deriv + F.softplus(d_raw)
            # Enforce exact C^1 circular continuity: d_K == d_0
            derivs = torch.cat([derivs_k, derivs_k[..., :1]], dim=-1)
        else:
            inner_d = min_deriv + F.softplus(d_raw)
            ones = torch.ones_like(inner_d[..., :1])
            derivs = torch.cat([ones, inner_d, ones], dim=-1)

        if inverse:
            y_clamped = x_work.clamp(low, high - 1e-12)
            bin_idx = torch.searchsorted(cumheights, y_clamped.unsqueeze(-1), right=True) - 1
            bin_idx = bin_idx.clamp(0, K - 1)
            xk = cumwidths.gather(-1, bin_idx).squeeze(-1)
            wk = widths.gather(-1, bin_idx).squeeze(-1)
            yk = cumheights.gather(-1, bin_idx).squeeze(-1)
            hk = heights.gather(-1, bin_idx).squeeze(-1)
            dk = derivs.gather(-1, bin_idx).squeeze(-1)
            dk1 = derivs.gather(-1, bin_idx + 1).squeeze(-1)
            sk = hk / wk

            dy = y_clamped - yk
            a = hk * (sk - dk) + dy * (dk1 + dk - 2.0 * sk)
            b = hk * dk - dy * (dk1 + dk - 2.0 * sk)
            c_q = -sk * dy
            disc = (b * b - 4.0 * a * c_q).clamp(min=0.0)
            denom = -b - torch.sqrt(disc)
            theta = torch.where(
                denom.abs() > 1e-15,
                (2.0 * c_q) / torch.where(denom.abs() > 1e-15, denom, torch.ones_like(denom)),
                torch.zeros_like(c_q),
            )
            theta = theta.clamp(0.0, 1.0)
            out_in = xk + theta * wk
            if circular:
                out_in = torch.remainder(out_in, 1.0)
        else:
            x_clamped = x_work.clamp(low, high - 1e-12)
            bin_idx = torch.searchsorted(cumwidths, x_clamped.unsqueeze(-1), right=True) - 1
            bin_idx = bin_idx.clamp(0, K - 1)
            xk = cumwidths.gather(-1, bin_idx).squeeze(-1)
            wk = widths.gather(-1, bin_idx).squeeze(-1)
            yk = cumheights.gather(-1, bin_idx).squeeze(-1)
            hk = heights.gather(-1, bin_idx).squeeze(-1)
            dk = derivs.gather(-1, bin_idx).squeeze(-1)
            dk1 = derivs.gather(-1, bin_idx + 1).squeeze(-1)
            sk = hk / wk

            theta = ((x_clamped - xk) / wk).clamp(0.0, 1.0)
            t1m = theta * (1.0 - theta)
            num = hk * (sk * theta * theta + dk * t1m)
            den = sk + (dk1 + dk - 2.0 * sk) * t1m
            out_in = yk + num / den
            if circular:
                out_in = torch.remainder(out_in, 1.0)

        t1m = theta * (1.0 - theta)
        d_num = sk * sk * (dk1 * theta * theta + 2.0 * sk * t1m + dk * (1.0 - theta) ** 2)
        d_den = sk + (dk1 + dk - 2.0 * sk) * t1m
        logabsdet_in = torch.log(d_num.clamp(min=1e-30)) - 2.0 * torch.log(d_den.clamp(min=1e-30))
        if inverse:
            logabsdet_in = -logabsdet_in

        out = torch.where(inside, out_in, x_work)
        lad = torch.where(inside, logabsdet_in, torch.zeros_like(logabsdet_in))
        return out, lad.sum(dim=-1)

    class _ResBlock(nn.Module):
        def __init__(self, hidden):
            super().__init__()
            self.lin1 = nn.Linear(hidden, hidden)
            self.lin2 = nn.Linear(hidden, hidden)

        def forward(self, x):
            h = F.silu(self.lin1(x))
            h = F.silu(self.lin2(h))
            return x + h

    class _CondNet(nn.Module):
        def __init__(self, in_dim, out_dim, hidden, n_blk):
            super().__init__()
            self.inp = nn.Linear(in_dim, hidden)
            self.blocks = nn.ModuleList([_ResBlock(hidden) for _ in range(n_blk)])
            self.out = nn.Linear(hidden, out_dim)
            # Start near identity spline
            nn.init.zeros_(self.out.weight)
            nn.init.zeros_(self.out.bias)

        def forward(self, x):
            h = F.silu(self.inp(x))
            for blk in self.blocks:
                h = blk(h)
            return self.out(h)

    class _MixedBaseDist(nn.Module):
        def __init__(self, d, p_idx, r_idx):
            super().__init__()
            self.dim = d
            self.p_idx = list(p_idx)
            self.r_idx = list(r_idx)
            self.register_buffer("_dummy", torch.zeros(1))

        def log_prob(self, z):
            if not self.r_idx:
                return torch.zeros(z.shape[0], dtype=z.dtype, device=z.device)
            zr = z[:, self.r_idx]
            const = -0.5 * math.log(2.0 * math.pi)
            return (-0.5 * (zr * zr) + const).sum(dim=-1)

        def sample(self, n):
            z = torch.zeros((int(n), self.dim), dtype=self._dummy.dtype, device=self._dummy.device)
            if self.p_idx:
                z[:, self.p_idx] = torch.rand(
                    (int(n), len(self.p_idx)), dtype=z.dtype, device=z.device
                )
            if self.r_idx:
                z[:, self.r_idx] = torch.randn(
                    (int(n), len(self.r_idx)), dtype=z.dtype, device=z.device
                )
            return z

    class _CircularCouplingLayer(nn.Module):
        def __init__(self, cond_idx, tgt_idx, shift_val):
            super().__init__()
            self.cond_idx = list(cond_idx)
            self.tgt_idx = list(tgt_idx)
            self.cond_per = [i for i in self.cond_idx if periodic_mask[i]]
            self.cond_refl = [i for i in self.cond_idx if not periodic_mask[i]]
            self.tgt_per_pos = [pos for pos, i in enumerate(self.tgt_idx) if periodic_mask[i]]
            self.tgt_refl_pos = [pos for pos, i in enumerate(self.tgt_idx) if not periodic_mask[i]]
            self.shift_val = float(shift_val)
            self.n_bins = num_bins
            self.in_dim = 2 * len(self.cond_per) + len(self.cond_refl)
            self.p_params = 3 * num_bins
            self.r_params = 3 * num_bins - 1
            self.out_dim = (
                len(self.tgt_per_pos) * self.p_params
                + len(self.tgt_refl_pos) * self.r_params
            )
            if self.in_dim > 0:
                self.net = _CondNet(self.in_dim, self.out_dim, n_neurons, n_blocks)
            else:
                self.net = None
                self.raw_params = nn.Parameter(torch.zeros(1, self.out_dim))
                # Constant bias init for softplus^{-1}(1 - min_d)
                self._init_d_bias()

        def _init_d_bias(self):
            d_init = math.log(math.expm1(1.0 - 1e-3))
            with torch.no_grad():
                off = 0
                for _ in self.tgt_per_pos:
                    self.raw_params[0, off + 2 * self.n_bins : off + 3 * self.n_bins] = d_init
                    off += self.p_params
                for _ in self.tgt_refl_pos:
                    self.raw_params[0, off + 2 * self.n_bins : off + self.r_params] = d_init
                    off += self.r_params

        def _encode_cond(self, z):
            parts = []
            if self.cond_per:
                up = 2.0 * math.pi * z[:, self.cond_per]
                parts.append(torch.cos(up))
                parts.append(torch.sin(up))
            if self.cond_refl:
                parts.append(z[:, self.cond_refl])
            return torch.cat(parts, dim=-1)

        def _transform_step(self, z, inverse=False):
            B = z.shape[0]
            if self.net is not None:
                raw = self.net(self._encode_cond(z))
            else:
                raw = self.raw_params.expand(B, -1)
            z_out = z.clone()
            lad = torch.zeros(B, dtype=z.dtype, device=z.device)
            off = 0
            if self.tgt_per_pos:
                np_t = len(self.tgt_per_pos)
                g_idx = [self.tgt_idx[p] for p in self.tgt_per_pos]
                chunk = raw[:, off : off + np_t * self.p_params].reshape(B, np_t, self.p_params)
                off += np_t * self.p_params
                w_r = chunk[..., : self.n_bins]
                h_r = chunk[..., self.n_bins : 2 * self.n_bins]
                d_r = chunk[..., 2 * self.n_bins :]
                x_t = z[:, g_idx]
                if inverse:
                    x_t = torch.remainder(x_t - self.shift_val, 1.0)
                    y_t, ld = _rqs_1d(x_t, w_r, h_r, d_r, inverse=True, circular=True)
                else:
                    y_t, ld = _rqs_1d(x_t, w_r, h_r, d_r, inverse=False, circular=True)
                    y_t = torch.remainder(y_t + self.shift_val, 1.0)
                z_out[:, g_idx] = y_t
                lad = lad + ld
            if self.tgt_refl_pos:
                nr_t = len(self.tgt_refl_pos)
                g_idx = [self.tgt_idx[p] for p in self.tgt_refl_pos]
                chunk = raw[:, off : off + nr_t * self.r_params].reshape(B, nr_t, self.r_params)
                w_r = chunk[..., : self.n_bins]
                h_r = chunk[..., self.n_bins : 2 * self.n_bins]
                d_r = chunk[..., 2 * self.n_bins :]
                y_t, ld = _rqs_1d(
                    z[:, g_idx], w_r, h_r, d_r, inverse=inverse, circular=False, bound=tail_bound
                )
                z_out[:, g_idx] = y_t
                lad = lad + ld
            return z_out, lad

    class _MixedCircularTransform(nn.Module):
        def __init__(self):
            super().__init__()
            self.logit_tx = deps["Logit"](temperature=1.0, eps=eps)
            layers = []
            if dim == 1:
                for k in range(n_transforms):
                    layers.append(_CircularCouplingLayer([], [0], shift_val=0.5))
            else:
                half = dim // 2
                for k in range(n_transforms):
                    if k % 2 == 0:
                        cond = list(range(half))
                        tgt = list(range(half, dim))
                    else:
                        cond = list(range(half, dim))
                        tgt = list(range(half))
                    layers.append(
                        _CircularCouplingLayer(cond, tgt, shift_val=(0.5 if k % 2 == 0 else 0.37))
                    )
            self.layers = nn.ModuleList(layers)

        def forward(self, u):
            z = u.clone()
            lad = torch.zeros(u.shape[0], dtype=u.dtype, device=u.device)
            if per_idx:
                z[:, per_idx] = torch.remainder(z[:, per_idx], 1.0)
            if refl_idx:
                zr, lr = self.logit_tx.forward(z[:, refl_idx])
                z[:, refl_idx] = zr
                lad = lad + lr
            for layer in self.layers:
                z, ll = layer._transform_step(z, inverse=False)
                lad = lad + ll
            return z, lad

        def inverse(self, z):
            u = z.clone()
            lad = torch.zeros(z.shape[0], dtype=z.dtype, device=z.device)
            for layer in reversed(self.layers):
                u, ll = layer._transform_step(u, inverse=True)
                lad = lad + ll
            if refl_idx:
                ur, lr = self.logit_tx.inverse(u[:, refl_idx])
                u[:, refl_idx] = ur.clamp(eps, 1.0 - eps)
                lad = lad + lr
            if per_idx:
                u[:, per_idx] = torch.remainder(u[:, per_idx], 1.0)
            return u, lad

    class _MixedCircularFlow(nn.Module):
        def __init__(self):
            super().__init__()
            self._transform = _MixedCircularTransform()
            self._distribution = _MixedBaseDist(dim, per_idx, refl_idx)

    flow = _MixedCircularFlow().to(dtype=dtype)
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
        self.periodic_mask = np.asarray(
            config.get("periodic_mask", np.zeros(self.dimension, dtype=bool)), dtype=bool
        )
        self.has_periodic = bool(np.any(self.periodic_mask))
        self._residual_surrogate_cached = None

    def _get_eval_flow(self, single_thread=True):
        key = (id(self), self.version)
        cached = _SNAPSHOT_FLOW_CACHE.get(key)
        if cached is not None:
            return cached

        if single_thread and self.config.get("num_threads", 1) is not None:
            _enforce_torch_single_thread(self.config.get("num_threads", 1))

        if self.has_periodic:
            flow, dtype = _build_mixed_circular_flow(self.config)
        else:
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
        if self.has_periodic:
            z_box = (0.5 * torch.erfc(-z_unc * 0.7071067811865475)).clamp(
                self.eps, 1.0 - self.eps
            )
            p_idx = np.flatnonzero(self.periodic_mask).tolist()
            z_box = z_box.clone()
            z_box[:, p_idx] = torch.remainder(z_unc[:, p_idx], 1.0)
        else:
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
            u_t = torch.as_tensor(u_2d, dtype=dtype)
            if self.has_periodic:
                r_idx = np.flatnonzero(~self.periodic_mask).tolist()
                if r_idx:
                    u_t = u_t.clone()
                    u_t[:, r_idx] = u_t[:, r_idx].clamp(self.eps, 1.0 - self.eps)
            else:
                u_t = u_t.clamp(self.eps, 1.0 - self.eps)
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
            if self.has_periodic:
                r_idx = np.flatnonzero(~self.periodic_mask).tolist()
                p_idx = np.flatnonzero(self.periodic_mask).tolist()
                u_t = u_t.clone()
                if r_idx:
                    u_t[:, r_idx] = u_t[:, r_idx].clamp(self.eps, 1.0 - self.eps)
                if p_idx:
                    u_t[:, p_idx] = torch.remainder(u_t[:, p_idx], 1.0)
            else:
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
            u_t = torch.as_tensor(u_2d, dtype=dtype)
            if self.has_periodic:
                r_idx = np.flatnonzero(~self.periodic_mask).tolist()
                if r_idx:
                    u_t = u_t.clone()
                    u_t[:, r_idx] = u_t[:, r_idx].clamp(self.eps, 1.0 - self.eps)
            else:
                u_t = u_t.clamp(self.eps, 1.0 - self.eps)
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
            if self.has_periodic:
                r_idx = np.flatnonzero(~self.periodic_mask).tolist()
                p_idx = np.flatnonzero(self.periodic_mask).tolist()
                u_t = u_t.clone()
                if r_idx:
                    u_t[:, r_idx] = u_t[:, r_idx].clamp(self.eps, 1.0 - self.eps)
                if p_idx:
                    u_t[:, p_idx] = torch.remainder(u_t[:, p_idx], 1.0)
            else:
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
            grad_{z_unc} L_tilde_Z(z_unc) = -z_unc (reflective) / 0 (periodic)
                                            + dz_box/dz_unc * grad_z L_tilde_res(z_box).
        Requires zero PyTorch calls inside NeuTra HMC leapfrog loops.
        """
        z_arr = np.asarray(z_unc, dtype=float)
        if self.has_periodic:
            grad = np.where(self.periodic_mask, 0.0, -z_arr)
        else:
            grad = -z_arr
        res_surr = self._get_residual_surrogate()
        if res_surr is not None:
            if self.has_periodic:
                z_box = np.where(
                    self.periodic_mask,
                    np.mod(z_arr, 1.0),
                    np.clip(ndtr(z_arr), self.eps, 1.0 - self.eps),
                )
                jac = np.where(self.periodic_mask, 1.0, _std_normal_pdf(z_arr))
            else:
                z_box = np.clip(ndtr(z_arr), self.eps, 1.0 - self.eps)
                jac = _std_normal_pdf(z_arr)
            grad_box = np.asarray(res_surr.gradient(z_box), dtype=float)
            grad = grad + jac * grad_box
        return grad

    def latent_surrogate_val_and_grad(self, z_unc):
        """
        Evaluate exact latent-space surrogate log-density and gradient in pure NumPy/SciPy:
            log p_Z(z_unc) = -0.5 ||z_refl||^2 + L_tilde_res(z_box)
        Returns `(logp, grad, l_res)` with zero PyTorch calls.
        """
        z_arr = np.asarray(z_unc, dtype=float)
        if self.has_periodic:
            refl = ~self.periodic_mask
            logp = float(-0.5 * np.dot(z_arr[refl], z_arr[refl])) if np.any(refl) else 0.0
            grad = np.where(self.periodic_mask, 0.0, -z_arr)
        else:
            logp = float(-0.5 * np.dot(z_arr, z_arr))
            grad = -z_arr
        l_res = 0.0
        res_surr = self._get_residual_surrogate()
        if res_surr is not None:
            if self.has_periodic:
                z_box = np.where(
                    self.periodic_mask,
                    np.mod(z_arr, 1.0),
                    np.clip(ndtr(z_arr), self.eps, 1.0 - self.eps),
                )
                jac = np.where(self.periodic_mask, 1.0, _std_normal_pdf(z_arr))
            else:
                z_box = np.clip(ndtr(z_arr), self.eps, 1.0 - self.eps)
                jac = _std_normal_pdf(z_arr)
            l_res = float(res_surr.evaluate(z_box))
            grad_box = np.asarray(res_surr.gradient(z_box), dtype=float)
            logp += l_res
            grad = grad + jac * grad_box
        return logp, grad, l_res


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
        boundaries=None,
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

        self.periodic_mask = _parse_periodic_mask(self.dimension, boundaries)
        self.has_periodic = bool(np.any(self.periodic_mask))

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
            "periodic_mask": self.periodic_mask.tolist(),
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

        if self.has_periodic:
            self.flow, self._dtype = _build_mixed_circular_flow(self.config)
        else:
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


class _SubspaceFlowSnapshot:
    """
    Picklable snapshot of a `SubspaceFlowSurrogate` combining an orthonormal
    projection W1 (N x r), coordinate map ('probit' or 'affine'), an r-D
    `_FlowSnapshot`, scalar offset `c`, and optional O(N) additive Legendre residual.
    """

    def __init__(
        self,
        dimension,
        W1,
        coord_map,
        center,
        scale,
        sub_flow_snapshot,
        c,
        residual_basis=None,
        residual_alpha=None,
        eps=1e-7,
    ):
        self.dimension = int(dimension)
        self.W1 = np.asarray(W1, dtype=float).copy()
        self.rank = int(self.W1.shape[1])
        self.coord_map = str(coord_map)
        self.center = float(center)
        self.scale = float(scale)
        self.sub_flow_snapshot = sub_flow_snapshot
        self.c = float(c)
        self.residual_basis = residual_basis
        self.residual_alpha = (
            None if residual_alpha is None else np.asarray(residual_alpha, dtype=float).copy()
        )
        self.eps = float(eps)
        self._res_surr_cached = None

        if self.coord_map == "affine":
            self._z_min = np.sum(np.minimum(self.W1, 0.0), axis=0)
            self._z_max = np.sum(np.maximum(self.W1, 0.0), axis=0)
            self._z_span = np.maximum(self._z_max - self._z_min, 1e-12)
        else:
            self._z_min = None
            self._z_max = None
            self._z_span = None

    def _get_eval_flow(self, single_thread=True):
        return self.sub_flow_snapshot._get_eval_flow(single_thread=single_thread)

    def _get_res_surr(self):
        if self.residual_basis is None or self.residual_alpha is None:
            return None
        if self._res_surr_cached is None:
            s = Surrogate(self.residual_basis)
            s.alpha = self.residual_alpha
            self._res_surr_cached = s
        return self._res_surr_cached

    def map_to_subspace(self, u):
        """Map u (..., N) -> (z in (0, 1)^r, dz_ds Jacobian diag)."""
        u_arr = np.asarray(u, dtype=float)
        single = u_arr.ndim == 1
        u_2d = u_arr[np.newaxis, :] if single else u_arr

        if self.coord_map == "affine":
            raw = u_2d @ self.W1
            z = np.clip((raw - self._z_min) / self._z_span, self.eps, 1.0 - self.eps)
            jac = np.broadcast_to(1.0 / self._z_span, z.shape).copy()
        else:
            s = ((u_2d - self.center) @ self.W1) / max(self.scale, 1e-12)
            z = np.clip(ndtr(s), self.eps, 1.0 - self.eps)
            jac = _std_normal_pdf(s) / max(self.scale, 1e-12)
            # Zero gradient on clipped tails
            clipped = (ndtr(s) <= self.eps) | (ndtr(s) >= 1.0 - self.eps)
            jac = np.where(clipped, 0.0, jac)

        if single:
            return z[0], jac[0]
        return z, jac

    def evaluate(self, u, pool=None):
        u_arr = np.asarray(u, dtype=float)
        single = u_arr.ndim == 1
        u_2d = u_arr[np.newaxis, :] if single else u_arr
        z, _ = self.map_to_subspace(u_2d)
        out = np.asarray(self.sub_flow_snapshot.log_prob(z), dtype=float) + self.c
        res_surr = self._get_res_surr()
        if res_surr is not None:
            out = out + np.asarray(res_surr.evaluate(u_2d), dtype=float)
        return float(out[0]) if single else out

    def gradient(self, u, pool=None):
        u_arr = np.asarray(u, dtype=float)
        single = u_arr.ndim == 1
        u_2d = u_arr[np.newaxis, :] if single else u_arr
        z, jac = self.map_to_subspace(u_2d)
        grad_z = np.asarray(self.sub_flow_snapshot.gradient(z), dtype=float)
        grad_u = (grad_z * jac) @ self.W1.T
        res_surr = self._get_res_surr()
        if res_surr is not None:
            grad_u = grad_u + np.asarray(res_surr.gradient(u_2d), dtype=float)
        return grad_u[0] if single else grad_u


class SubspaceFlowSurrogate(BaseSurrogate):
    """
    Active-subspace normalizing flow surrogate on [0, 1]^N:
        L_tilde(u) = log q_phi(A(W1^T u)) + c + L_tilde_add(u; alpha_add),
    where W1 in R^{N x r} is QR-orthonormalized (r << N), A(.) is a CLT-conditioned
    'probit' (default) or 'affine' map onto (0, 1)^r, q_phi is an r-D `FlowSurrogate`,
    and L_tilde_add is an optional zero-mean O(N) additive `LegendreBasis` residual.
    """

    supports_basis_expansion = False
    is_normalized_density = False

    def __init__(
        self,
        dimension,
        W1,
        coord_map="probit",
        center=0.5,
        scale=None,
        additive_residual=True,
        residual_degree=2,
        residual_lmbda=1e-2,
        n_transforms=4,
        n_neurons=32,
        n_blocks_per_transform=2,
        num_bins=6,
        lr=5e-3,
        weight_decay=1e-4,
        epochs_init=60,
        epochs_step=25,
        batch_size=256,
        tail_clip_nats=25.0,
        kl_weight=0.10,
        dtype="float64",
        eps=1e-7,
        num_threads=1,
        seed=None,
    ):
        from .basis import LegendreBasis
        from .subspace import _canonicalize_columns

        self.dimension = int(dimension)
        W_arr = np.asarray(W1, dtype=float)
        if W_arr.ndim == 1:
            W_arr = W_arr[:, np.newaxis]
        if W_arr.shape[0] != self.dimension:
            raise ValueError(
                f"W1 row count ({W_arr.shape[0]}) must match dimension ({self.dimension})."
            )
        Q, _ = np.linalg.qr(W_arr, mode="reduced")
        self.W1 = _canonicalize_columns(Q)
        self.rank = int(self.W1.shape[1])

        self.coord_map = str(coord_map).lower()
        if self.coord_map not in ("probit", "affine"):
            raise ValueError("coord_map must be 'probit' or 'affine'.")
        self.center = float(center)
        self.scale = float(scale) if scale is not None else (1.0 / math.sqrt(12.0))
        self.eps = float(eps)
        self.seed = seed
        self.residual_lmbda = float(residual_lmbda)
        self.additive_residual = bool(additive_residual)
        self.residual_degree = int(residual_degree)

        self.sub_flow = FlowSurrogate(
            dimension=self.rank,
            n_transforms=n_transforms,
            n_neurons=n_neurons,
            n_blocks_per_transform=n_blocks_per_transform,
            num_bins=num_bins,
            lr=lr,
            weight_decay=weight_decay,
            epochs_init=epochs_init,
            epochs_step=epochs_step,
            batch_size=batch_size,
            tail_clip_nats=tail_clip_nats,
            kl_weight=kl_weight,
            dtype=dtype,
            eps=eps,
            num_threads=num_threads,
            seed=seed,
        )
        if self.additive_residual:
            self.residual_basis = LegendreBasis(
                dimension=self.dimension,
                max_degree=self.residual_degree,
                index_type="additive",
            )
            self.residual_surrogate = Surrogate(self.residual_basis)
            self.residual_surrogate.alpha = np.zeros(self.residual_surrogate.J, dtype=float)
        else:
            self.residual_basis = None
            self.residual_surrogate = None

        self.c = 0.0
        self._version = 0
        self._cached_snapshot = None

    def set_seed(self, seed):
        self.seed = seed
        self.sub_flow.set_seed(seed)

    def _invalidate_snapshot(self):
        self._version += 1
        self._cached_snapshot = None

    def update_subspace(self, W1):
        """Update orthonormal projection W1 (N x r) and invalidate cached snapshot."""
        from .subspace import _canonicalize_columns

        W_arr = np.asarray(W1, dtype=float)
        if W_arr.ndim == 1:
            W_arr = W_arr[:, np.newaxis]
        if W_arr.shape != (self.dimension, self.rank):
            raise ValueError(
                f"Expected W1 shape ({self.dimension}, {self.rank}), got {W_arr.shape}."
            )
        Q, _ = np.linalg.qr(W_arr, mode="reduced")
        self.W1 = _canonicalize_columns(Q)
        self._invalidate_snapshot()

    def get_snapshot(self):
        if self._cached_snapshot is None:
            res_alpha = (
                None
                if self.residual_surrogate is None
                else self.residual_surrogate.alpha.copy()
            )
            self._cached_snapshot = _SubspaceFlowSnapshot(
                dimension=self.dimension,
                W1=self.W1,
                coord_map=self.coord_map,
                center=self.center,
                scale=self.scale,
                sub_flow_snapshot=self.sub_flow.get_snapshot(),
                c=self.c,
                residual_basis=self.residual_basis,
                residual_alpha=res_alpha,
                eps=self.eps,
            )
        return self._cached_snapshot

    @property
    def basis(self):
        return self.residual_basis

    @property
    def alpha(self):
        if self.residual_surrogate is not None:
            out = self.residual_surrogate.alpha.copy()
            out[0] = self.c
            return out
        return np.array([self.c], dtype=float)

    @alpha.setter
    def alpha(self, value):
        arr = np.asarray(value, dtype=float).ravel()
        if len(arr) > 0:
            self.c = float(arr[0])
        if self.residual_surrogate is not None and len(arr) == self.residual_surrogate.J:
            res = arr.copy()
            res[0] = 0.0
            self.residual_surrogate.alpha = res
        self._invalidate_snapshot()

    @property
    def J(self):
        return int(self.residual_surrogate.J) if self.residual_surrogate is not None else 1

    def _fit_additive_residual(self, u_arr, target_vals):
        if self.residual_surrogate is None:
            return
        z, _ = self.get_snapshot().map_to_subspace(u_arr)
        pred_sub = np.asarray(self.sub_flow.log_prob(z), dtype=float) + self.c
        res = target_vals - pred_sub
        # Clip extreme tails to [-6, +6] and anchor out-of-bulk points to 0.0
        # so the additive residual cannot overshoot in unvisited corners.
        y_max = float(np.max(target_vals))
        in_bulk = target_vals >= (y_max - 20.0)
        m_bulk = max(int(np.sum(in_bulk)), 1)
        res_clip = np.where(in_bulk, np.clip(res, -6.0, 6.0), 0.0)
        w = np.where(in_bulk, 1.0, 0.05)
        # Dimension-safe Ridge floor prevents overfitting when J_res ~ M_bulk
        eff_lmbda = max(self.residual_lmbda, float(self.dimension) / float(m_bulk))
        self.residual_surrogate.fit_ridge(
            u_arr, res_clip, lmbda=eff_lmbda, weights=w
        )
        # Keep constant mode strictly inside self.c so additive residual is zero-mean
        alpha_add = self.residual_surrogate.alpha.copy()
        self.c += float(alpha_add[0])
        self.sub_flow.c = float(self.c)
        alpha_add[0] = 0.0
        self.residual_surrogate.alpha = alpha_add

    def fit_initial(self, u_points, target_vals, pool=None, **kwargs):
        u_arr = np.asarray(u_points, dtype=float)
        y_arr = np.asarray(target_vals, dtype=float).ravel()
        z, _ = self.get_snapshot().map_to_subspace(u_arr)
        if self.residual_surrogate is not None:
            self.residual_surrogate.alpha = np.zeros(self.residual_surrogate.J, dtype=float)
        self.c = float(self.sub_flow.fit_initial(z, y_arr))
        self._invalidate_snapshot()
        self._fit_additive_residual(u_arr, y_arr)
        self._invalidate_snapshot()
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
        u_arr = np.asarray(u_points, dtype=float)
        y_arr = np.asarray(target_vals, dtype=float).ravel()
        snap = self.get_snapshot()
        z, _ = snap.map_to_subspace(u_arr)
        if self.residual_surrogate is not None:
            y_add = np.asarray(self.residual_surrogate.evaluate(u_arr), dtype=float)
        else:
            y_add = 0.0
        z_mcmc = None
        y_mcmc_adj = None
        if mcmc_samples is not None:
            um = np.asarray(mcmc_samples, dtype=float)
            z_mcmc, _ = snap.map_to_subspace(um)
            if mcmc_target_values is not None:
                ym = np.asarray(mcmc_target_values, dtype=float).ravel()
                ym_add = (
                    np.asarray(self.residual_surrogate.evaluate(um), dtype=float)
                    if self.residual_surrogate is not None
                    else 0.0
                )
                y_mcmc_adj = ym - ym_add
        self.c = float(
            self.sub_flow.fit_step(
                z, y_arr - y_add, mcmc_samples=z_mcmc, mcmc_target_values=y_mcmc_adj
            )
        )
        self._invalidate_snapshot()
        self._fit_additive_residual(u_arr, y_arr)
        self._invalidate_snapshot()
        return self.c

    def evaluate(self, u, pool=None):
        return self.get_snapshot().evaluate(u, pool=pool)

    def gradient(self, u, pool=None):
        return self.get_snapshot().gradient(u, pool=pool)

    def compute_log_evidence(
        self,
        method="auto",
        n_mc=16384,
        return_err=False,
        n_qmc_replicates=8,
        qmc_seed=42,
        **kwargs,
    ):
        """
        Integrate exp(L_tilde(u)) over [0, 1]^N using 1D-tilted + additive-canceling
        Owen-scrambled Sobol QMC (matching ActiveSubspaceBasis).
        """
        from scipy.stats import qmc

        snap = self.get_snapshot()
        d = self.dimension
        n_rep = max(1, int(n_qmc_replicates))
        n_per = max(64, int(n_mc) // n_rep)
        # Round to power of 2 for clean Sobol balance
        m_pow = int(math.ceil(math.log2(max(n_per, 2))))
        n_per = 1 << m_pow

        # Locate approximate r-D mode in raw subspace coordinates for exponential tilt
        z_probe = self.sub_flow.sample(512, seed=int(qmc_seed))
        lq_probe = np.asarray(self.sub_flow.log_prob(z_probe), dtype=float)
        z_star = np.clip(z_probe[int(np.argmax(lq_probe))], 1e-5, 1.0 - 1e-5)
        if self.coord_map == "probit":
            from scipy.special import ndtri

            s_star = ndtri(z_star)
            eta = np.clip(self.W1 @ (12.0 * s_star), -6.0, 6.0)
        else:
            eta = np.zeros(d, dtype=float)

        # Build exact 1D-factorized tilted densities q_j(u_j) ~ exp(g_j(u_j) + eta_j u_j)
        grid = np.linspace(0.0, 1.0, 65)
        mid = 0.5 * (grid[:-1] + grid[1:])
        dx = grid[1:] - grid[:-1]
        res_surr = self.residual_surrogate
        g_1d = np.zeros((d, len(mid)), dtype=float)
        if res_surr is not None:
            basis = self.residual_basis
            alpha_add = res_surr.alpha
            for idx_j in range(1, res_surr.J):
                mi = basis.multi_indices[idx_j]
                nz = np.flatnonzero(mi)
                if len(nz) == 1:
                    axis = int(nz[0])
                    deg = int(mi[axis])
                    vals = basis.eval_1d_upto(mid, deg)[0][deg]
                    g_1d[axis] += float(alpha_add[idx_j]) * vals

        def _build_1d_proposal(eta_vec):
            cdfs = np.empty((d, len(grid)), dtype=float)
            log_z1 = np.empty(d, dtype=float)
            for j in range(d):
                lp = g_1d[j] + eta_vec[j] * mid
                m_lp = float(np.max(lp))
                w = np.exp(lp - m_lp) * dx
                s_w = float(np.sum(w))
                log_z1[j] = m_lp + math.log(max(s_w, 1e-300))
                cdf = np.concatenate([[0.0], np.cumsum(w) / max(s_w, 1e-300)])
                cdf[-1] = 1.0
                cdfs[j] = cdf
            return cdfs, float(np.sum(log_z1))

        cdfs_0, lz_0 = _build_1d_proposal(np.zeros(d, dtype=float))
        cdfs_t, lz_t = _build_1d_proposal(eta)
        has_tilt = bool(np.max(np.abs(eta)) > 1e-6)
        w_tilt = 0.85 if has_tilt else 0.0
        w_base = 1.0 - w_tilt

        log_z_reps = []
        for r_idx in range(n_rep):
            rng_r = np.random.default_rng(int(qmc_seed) + 1009 * r_idx)
            if d <= 21201:
                sobol = qmc.Sobol(d=d, scramble=True, seed=int(qmc_seed) + 1009 * r_idx)
                u_base = sobol.random(n_per)
            else:
                u_base = rng_r.uniform(0.0, 1.0, size=(n_per, d))
            use_t = rng_r.uniform(0.0, 1.0, size=n_per) < w_tilt
            u_samp = np.empty_like(u_base)
            for j in range(d):
                if has_tilt:
                    u_samp[~use_t, j] = np.interp(u_base[~use_t, j], cdfs_0[j], grid)
                    u_samp[use_t, j] = np.interp(u_base[use_t, j], cdfs_t[j], grid)
                else:
                    u_samp[:, j] = np.interp(u_base[:, j], cdfs_0[j], grid)

            # Evaluate log L_tilde(u) - log q(u): g_j(u_j) cancels identically!
            z_sub, _ = snap.map_to_subspace(u_samp)
            l_sub = np.asarray(self.sub_flow.log_prob(z_sub), dtype=float) + self.c
            if has_tilt:
                dot_e = u_samp @ eta
                lq_diff = np.logaddexp(
                    math.log(max(w_base, 1e-300)) - lz_0,
                    math.log(max(w_tilt, 1e-300)) + dot_e - lz_t,
                )
            else:
                lq_diff = -lz_0
            log_w = l_sub - lq_diff
            log_z_reps.append(float(logsumexp(log_w) - math.log(n_per)))

        log_z_arr = np.asarray(log_z_reps, dtype=float)
        log_z = float(logsumexp(log_z_arr) - math.log(n_rep))
        log_z_err = (
            float(np.std(log_z_arr, ddof=1) / math.sqrt(n_rep)) if n_rep > 1 else 0.0
        )
        return (log_z, log_z_err) if return_err else log_z
