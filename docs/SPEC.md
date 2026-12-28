# BASILAR Technical & Scientific Specification

**BASILAR** (**B**ayesian-**A**itchisonian **S**ampler and **I**ntegrator with **L**og-surrogate **A**daptive **R**egression) is a Python package (`v0.1.0`, Python >= 3.9) for gradient-free, asymptotically exact Bayesian posterior sampling, marginal likelihood (evidence) estimation, and Compositional Data Analysis (CoDa).

### Core Idea & Three-Stage Pipeline

Directly sampling or integrating a black-box, non-differentiable, or computationally expensive log-likelihood $\mathcal{L}(\theta)$ in $D$ dimensions is difficult because gradient-based MCMC requires analytical derivatives and naive Monte Carlo integration degrades exponentially with dimension. BASILAR decouples these difficulties in three stages:

1. **Implicit-Prior Mapping ($\Theta \to [0, 1]^D$):** Prior distributions are absorbed into bijective quantile transforms $T : [0, 1]^D \to \Theta$ (separable 1D analytical/tabulated transforms or coupled $D$-dimensional Rosenblatt grid transforms), reducing any Bayesian inference problem to an unweighted density $p(u \mid \mathcal{D}) \propto \exp(L(u))$ and evidence integral $Z = \int_{[0, 1]^D} \exp(L(u))\,du$ on the unit hypercube.
2. **Adaptive Surrogate Regression:** Starting from low-discrepancy Sobol QMC points, BASILAR iteratively fits a differentiable surrogate $\tilde{L}(u) \approx L(u)$—using orthogonal/piecewise polynomial bases, sparse hyperbolic-cross expansions, active subspaces, or a normalizing flow (`FlowSurrogate`, optionally refined by a $z$-space Hilbert-space residual basis)—while advancing an ensemble of walkers via **exact** Metropolis-Hastings (MH) transitions.
3. **Exact Production Sampling & Debiased Evidence:** Once adapted, the surrogate is frozen to drive exact production MCMC chains (HMC, MALA, Latent-Space NeuTra HMC, Independent MH, or hybrid/DE-MC ensembles) whose stationary distribution is **strictly exact** regardless of surrogate error. Marginal likelihoods are computed by integrating the surrogate ($\log \tilde{Z}$) and debiasing against the exact target ($\log \hat{Z}$) with autocorrelation-aware standard errors and Pareto tail diagnostics.

### Notation Conventions

Throughout this specification:
- $\mathcal{D}$: observed data; $\theta \in \Theta \subseteq \mathbb{R}^D$: physical parameters; $u \in [0, 1]^D$: uniform hypercube coordinates.
- $D$: parameter-space dimension (`dimension` / `dim`).
- $N$: adaptation walker pool size (`num_samples`).
- $M$: generic batch or sample count (e.g., regression points, posterior draws); $M_1, M_2$: posterior and proposal sample counts in bridge sampling.
- $J$: number of surrogate basis functions; $p$: maximum per-axis degree (`max_degree`); $r$: active subspace rank.

---

## 1. Mathematical & Scientific Methodology

### 1.1 Implicit-Prior Unit Hypercube Formulation

Consider a Bayesian inference problem with physical parameters $\theta \in \Theta \subseteq \mathbb{R}^D$, prior density $\pi(\theta)$, and log-likelihood $\mathcal{L}(\theta) = \log p(\mathcal{D} \mid \theta)$.

- **Separable Priors** ($\pi(\theta) = \prod_{d=1}^D \pi_d(\theta_d)$): Each coordinate maps bijectively from $u_d \in [0, 1]$ through its marginal inverse CDF (quantile function) $T_d = F_d^{-1}$:
  $$\theta_d = T_d(u_d), \qquad F_d(\theta_d) = \int_{-\infty}^{\theta_d} \pi_d(t)\,dt = u_d, \qquad d\theta_d = \left|\frac{dT_d}{du_d}\right| du_d = \frac{1}{\pi_d(\theta_d)}\,du_d.$$
- **Coupled Priors** (`Prior.from_log_prior(..., joint=True)`): For correlated $D$-dimensional priors on finite bounds, BASILAR constructs the sequential Rosenblatt transformation $u_1 = F_1(\theta_1)$, $u_d = F_{d \mid 1:d-1}(\theta_d \mid \theta_{1:d-1})$ on a uniform Cartesian grid and inverts it conditionally dimension by dimension, yielding unit Jacobian determinant $\pi(T(u))\left|\det J_T(u)\right| = 1$.

In both cases, under $u \in [0, 1]^D$ and the pulled-back log-likelihood $L(u) \equiv \mathcal{L}(T(u))$:
1. **Uniform Induced Prior:** $\pi(u) = \mathbf{1}_{[0, 1]^D}(u)$ with unit domain volume $\int_{[0, 1]^D} du = 1$.
2. **Posterior Density in $u$-Space:**
   $$p(u \mid \mathcal{D}) = \frac{1}{Z}\,\exp\!\big(L(u)\big)\,\mathbf{1}_{[0, 1]^D}(u).$$
   Physical-space draws are recovered directly via $\theta^{(m)} = T(u^{(m)})$. For 1D density plots (`postprocessing.plot_results_1d`), the physical posterior density is recovered numerically without evaluating $\pi(\theta)$ explicitly:
   $$p(\theta \mid \mathcal{D}) = \frac{p(u \mid \mathcal{D})}{\left|\frac{dT}{du}\right|}.$$
3. **Marginal Likelihood (Evidence):**
   $$Z = \int_\Theta \pi(\theta)\,e^{\mathcal{L}(\theta)}\,d\theta = \int_{[0, 1]^D} e^{L(u)}\,du.$$

Because the prior is absorbed into $T$, all surrogate regression, MCMC proposals, and evidence integrals operate solely on $[0, 1]^D$.

---

### 1.2 Surrogate Models & Basis Spaces

BASILAR supports two surrogate families under a common `BaseSurrogate` interface: linear basis-function surrogates (`Surrogate` / `BasisSurrogate`) and normalizing-flow surrogates (`FlowSurrogate`).

#### Choosing a Surrogate Family

| Regime / Target Geometry | Recommended Surrogate & Basis | Why |
| :--- | :--- | :--- |
| Low to moderate $D$ ($D \lesssim 8$), smooth correlated target | `Surrogate` + `LegendreBasis` (`"total_degree"`), or `MixedOrthonormalBasis.from_boundaries` if some axes are periodic | Exact $C^\infty$ gradients, exact $G = I_J$, fast quadrature/Fubini evidence |
| Moderate to high $D$ ($D \gtrsim 10$) with sparse or anisotropic couplings | `Surrogate` + `LegendreBasis` (`"hyperbolic_cross"` or `"additive"`) + `fit_method="lasso"` + `"adaptive"` expansion | Avoids $\binom{D+p}{p}$ curse of dimensionality; exact Fubini evidence |
| Very high $D$ ($D \gg 50$) governed by rotated low-rank ridges | `Surrogate` + `ActiveSubspaceBasis` (`coord_map="probit"`, optional `additive_residual=True`) | Compresses $D$ coordinates into $r \ll D$ active directions |
| Low-$D$ irregular or piecewise-smooth targets | `Surrogate` + `BSplineLinearBasis` (`"tensor_product"`) or `SimplexLinearBasis` | Local support without global polynomial ringing; exact closed-form evidence |
| Strongly curved, twisted, or multimodal targets ($D \ge 2$) | `FlowSurrogate` (optionally with `residual_basis`) + `method="hybrid_flow"` | Straightens curved geometry into $\mathcal{N}(0, I_D)$ for NeuTra HMC & global IMH jumps |

#### 1.2.1 Linear Basis Expansion & Structured Multi-Index Sets

A basis surrogate models $L(u)$ on $[0, 1]^D$ as a linear combination of $J$ multivariate basis functions $\{\Phi_i\}_{i=0}^{J-1}$:
$$\tilde{L}(u; \alpha) = \sum_{i=0}^{J-1} \alpha_i\,\Phi_i(u) = \Phi(u)^\top \alpha, \qquad \nabla_u \tilde{L}(u; \alpha) = \sum_{i=0}^{J-1} \alpha_i\,\nabla_u \Phi_i(u) = \big(\nabla_u \Phi(u)\big)^\top \alpha.$$

For product bases (`FourierBasis`, `LegendreBasis`, `MixedOrthonormalBasis`, `HaarBasis`, `WalshBasis`, `BSplineLinearBasis`), each function is indexed by a multi-index $\boldsymbol{\nu}_i = (\nu_{i,1}, \dots, \nu_{i,D}) \in \mathbb{N}_0^D$:
$$\Phi_i(u) = \prod_{d=1}^D \phi_{\nu_{i,d}}^{(d)}(u_d), \qquad \frac{\partial \Phi_i(u)}{\partial u_j} = \big(\phi_{\nu_{i,j}}^{(j)}\big)'(u_j)\prod_{d \neq j} \phi_{\nu_{i,d}}^{(d)}(u_d).$$

- **`MixedOrthonormalBasis`** (including `MixedOrthonormalBasis.from_boundaries(dimension, max_degree, boundaries)`) assigns an independent 1D orthonormal family (`"fourier"`, `"legendre"`, `"haar"`, `"walsh"`) to each axis—for example, `FourierBasis` on periodic coordinates and `LegendreBasis` on reflective coordinates. Because every constituent family is orthonormal on $L^2([0, 1])$ with $\phi_0 \equiv 1$ and $\phi_0' \equiv 0$, the product basis remains strictly orthonormal ($G = I_J$), preserves exact periodicity on wrapped axes, and inherits all sparse evaluation, gradient contraction, and Fubini evidence fast paths.

The active multi-index set $\mathcal{I} \subset \mathbb{N}_0^D$ for maximum per-axis degree $p \ge 0$ is selected via `index_type`:
- **`"total_degree"` (default):** $\mathcal{I}_{\text{TD}} = \big\{\boldsymbol{\nu} \in \mathbb{N}_0^D : \sum_{d=1}^D \nu_d \le p\big\}$, size $J = \binom{D+p}{p}$.
- **`"tensor_product"`:** $\mathcal{I}_{\text{TP}} = \{0, \dots, p\}^D$, size $J = (p+1)^D$. Required in $D \ge 2$ for non-unit-zero bases such as `BSplineLinearBasis` when full corner support across $[0, 1]^D$ is needed.
- **`"additive"`:** $\mathcal{I}_{\text{add}} = \big\{\boldsymbol{\nu} \in \mathbb{N}_0^D : \|\boldsymbol{\nu}\|_0 \le 1,\; \sum_d \nu_d \le p\big\}$, size $J = 1 + Dp$, yielding $\tilde{L}(u;\alpha) = \alpha_0 + \sum_{d=1}^D \sum_{k=1}^p \alpha_{d,k}\phi_k^{(d)}(u_d)$ for unit-constant-zero orthonormal bases. Unmodeled cross-dimension correlations remain exact in MH acceptance and evidence debiasing.
- **`"hyperbolic_cross"` (Anisotropic Weighted $q$-Norm):** Controlled by `q_norm` $q \in (0, 1]$ (default `0.5`), positive `anisotropy_weights` $w \in \mathbb{R}_{>0}^D$, `max_interaction` $s_{\max}$, and `max_terms`:
  $$\mathcal{I}_{\text{HC}} = \left\{\boldsymbol{\nu} \in \mathbb{N}_0^D : \left(\sum_{d=1}^D (w_d \nu_d)^q\right)^{1/q} \le p,\; \|\boldsymbol{\nu}\|_0 \le s_{\max}\right\}.$$
  Setting $q = 1, w = \mathbf{1}$ recovers `"total_degree"`; setting $s_{\max} = 1$ recovers `"additive"`. Smaller $q$ prunes high-order interactions while keeping higher univariate degrees; smaller $w_d$ concentrates polynomial capacity on sensitive coordinates estimated via orthonormal Sobol variance energies $E_d = \sum_{j : \nu_{j,d} > 0} \alpha_j^2$:
  $$w_d = w_{\max} - (w_{\max} - w_{\min})\,\sqrt{\frac{E_d}{\max_k E_k}}, \qquad w_d \in [0.5, 4.0].$$
- **`"custom"` (Adaptive Sparse & Reduced Margin):** Arbitrary multi-index matrix passed via `multi_indices=...`. `reduced_margin` grows $\mathcal{I}$ greedily along downward-closed admissible forward neighbors:
  $$\mathcal{M}^+(\mathcal{I}) = \big\{\boldsymbol{\mu} = \boldsymbol{\nu} + e_d \notin \mathcal{I} : \boldsymbol{\nu} \in \mathcal{I},\; \|\boldsymbol{\mu}\|_0 \le s_{\max},\; \mu_d \le p_{\max},\; \forall d' \text{ with } \mu_{d'} > 0,\; \boldsymbol{\mu} - e_{d'} \in \mathcal{I}\big\}.$$
  Candidate coordinates are selected by unioning the top coordinates in Sobol energy $E_d$ and vectorized marginal residual correlations at degrees $1\dots 2$, and frontier terms in $\mathcal{M}^+(\mathcal{I})$ are ranked by orthogonal matching pursuit (OMP) correlation $|\langle \Phi_c, r\rangle| / (\|\Phi_c\|_2 \|r\|_2)$.

Multi-indices are deterministically canonicalized by $(\sum_d \nu_d, \boldsymbol{\nu})$, ensuring $\boldsymbol{\nu}_0 = \mathbf{0}$ comes first. For unit-constant-zero orthonormal bases (`FourierBasis`, `LegendreBasis`, `MixedOrthonormalBasis`, `HaarBasis`, `WalshBasis`), `evaluate()` and `contract_gradient()` evaluate only active coordinates and group terms by support size $s$, achieving $O(M \cdot \operatorname{nnz}(\mathcal{I}))$ time and $O(MD)$ gradient memory without allocating $(M, J, D)$ tensors.

#### 1.2.2 Active Subspaces (`ActiveSubspaceBasis` & `discover_active_subspace`)

When $L(u)$ varies predominantly along $r \ll D$ linear combinations $W_1^\top u$ ($W_1 \in \mathbb{R}^{D \times r}$, $W_1^\top W_1 = I_r$), `ActiveSubspaceBasis` (`index_type="active_subspace"`) expands on a low-dimensional `sub_basis` over $[0, 1]^r$ plus an optional $O(D)$ additive residual (omitting the duplicate constant mode):
$$\tilde{L}(u; \alpha) = \sum_{j=0}^{J_{\text{sub}}-1} \alpha_j^{\text{sub}}\,\Phi_j^{\text{sub}}\!\big(A(W_1^\top u)\big) + \sum_{d=1}^D \sum_{k=1}^{p_{\text{res}}} \alpha_{d,k}^{\text{res}}\,\phi_k(u_d).$$

Two maps $A : \mathbb{R}^r \to [0, 1]^r$ are available:
- **`coord_map="probit"` (default):** By the central limit theorem under $u \sim \mathcal{U}([0, 1]^D)$, $w_k^\top (u - \mu)$ is nearly Gaussian with mean $0$ and standard deviation $\sigma_k = 1/\sqrt{12}$. Applying $A_k(u) = \operatorname{clip}\!\big(\Phi_{\mathcal{N}}((w_k^\top (u - \mu_k)) / \sigma_k),\, 10^{-7},\, 1 - 10^{-7}\big)$ keeps projected points nearly uniform on $[0, 1]^r$ for any $D$ and asymptotically preserves basis orthonormality ($G_{\text{sub}} \approx I$).
- **`coord_map="affine"`:** Linearly rescales $w_k^\top u$ between exact hypercube zonotope bounds $z_{\min,k} = \sum_d \min(W_{1,dk}, 0)$ and $z_{\max,k} = \sum_d \max(W_{1,dk}, 0)$. Best limited to sparse or axis-aligned $W_1$, since zonotope width grows as $\|w_k\|_1 \sim \sqrt{D}$ on dense vectors.

`discover_active_subspace` estimates $W_1$ (selecting rank $r$ explicitly or via cumulative spectral `energy_threshold` capped at `max_rank`) using five estimators:
1. **`"sir_phd"`** (default for `method="auto"` given only $(U, y)$; *0 extra target calls*): Combines Sliced Inverse Regression ($M_{\text{SIR}}$, odd/monotonic variation) with squared Principal Hessian Directions ($M_{\text{PHD}}^2$, even/quadratic ridges), weighted by spectral excess above their Marchenko–Pastur noise edges, using an $O(M^2 D)$ QR projection onto $\operatorname{span}(X)$ when $M < D$ or $D > 512$.
2. **`"fd_grad"`** (auto-selected when scalar `func` is supplied): Forward finite-difference gradients at `n_grad_probes` points (costing $n_{\text{probes}}(D + 1)$ evaluations) followed by SVD.
3. **`"local_linear"`** (*0 extra target calls*): Constantine's local linear regression gradient estimator on $k$-nearest neighbors around up to $256$ anchors, using the dual Woodbury solve when $k < D$.
4. **`"surrogate_grad"`** (*0 extra target calls*): SVD of `surrogate.gradient(u_samples) / sqrt(M)`.
5. **`"exact_grad"`** (auto-selected when vectorized `grad_func` is supplied): SVD of `grad_func(u_samples) / sqrt(M)`.

#### 1.2.3 Unstructured Simplex Linear Basis (`SimplexLinearBasis`)

`SimplexLinearBasis` (`index_type="simplex"`) defines continuous piecewise-linear barycentric hat functions over a `scipy.spatial.Delaunay` triangulation of $[0, 1]^D$, initialized with the $2^D$ hypercube corners and extensible dynamically via `add_node()`/`add_nodes()`. Points outside the convex hull evaluate to `0`; gradients are constant per simplex; and the Gram matrix $G$, interaction tensor $T$, and surrogate evidence $\log \tilde{Z}$ are all integrated analytically over simplices.

#### 1.2.4 Normalizing Flow Surrogate & Flow-Warped Residual Basis (`FlowSurrogate`)

`FlowSurrogate` (`flow.py`, requiring `pip install basilar[flow]` with `torch>=2.0` and `glasflow>=0.4`) learns an explicitly normalized posterior approximation $q_\phi(u) \approx p(u \mid \mathcal{D})$ directly on $(0, 1)^D$ in double precision (`float64` default):

- **Bijective Map:** Composes a boundary `Logit(temperature=1.0, eps=1e-7)` bijection $(0, 1)^D \leftrightarrow \mathbb{R}^D$ with `glasflow.flows.CouplingNSF` rational quadratic splines and a `StandardNormal` base (`PiecewiseRationalQuadraticCDF` directly in 1D). Forward evaluation $u \mapsto z_{\text{unc}} = f_\phi(u) \in \mathbb{R}^D$ yields exact normalized log-density:
  $$\log q_\phi(u) = \log \mathcal{N}(z_{\text{unc}}; 0, I_D) + \log\left|\det \frac{\partial f_\phi(u)}{\partial u}\right|, \qquad \int_{[0, 1]^D} q_\phi(u)\,du = 1.$$
- **Shift-Invariant Hybrid Value-Matching + KL Training:** Centering targets as $y_{\text{cent}} = y - y_{\max}$ with a trainable offset $c_\delta$ ($c = y_{\max} + c_\delta \approx \log Z$), `FlowSurrogate` minimizes temperature-weighted Huber loss ($\delta = 2.0$) on $\log q_\phi(u) + c_\delta - y_{\text{cent}}$ inside the bulk ($y_{\text{cent}} \ge -\text{tail\_clip\_nats}$, or at least the top $15\%$, min $8$ points) while applying a one-sided excess penalty $\frac{1}{2}\operatorname{ReLU}(\text{pred} - \text{tail\_floor})^2$ in deep tails. This value-matching loss is paired with gentle self-normalized IS weighting at $k = 0$ (weight `0.25`) or filtered forward-KL MLE (`kl_weight=0.10`) on active MCMC walkers for $k \ge 1$. After each `AdamW` stage, $c$ is recalibrated analytically on weighted bulk residuals.
- **Optional Flow-Warped $z$-Space Residual Basis (`residual_basis`):** Mapping samples into the flow's uniform latent box $z_{\text{box}}(u) = \Phi_{\mathcal{N}}(z_{\text{unc}}(u)) \in (0, 1)^D$, an optional orthogonal `Basis` surrogate $\tilde{L}_{\text{res}}(z_{\text{box}}; \alpha)$ is fitted via weighted Ridge (`residual_lmbda=1.0`) to bulk discrepancies clipped to $[c_\delta - 6, c_\delta + 6]$ while anchoring out-of-bulk points to constant $c$ (weight `0.05` vs `1.0`). By change of variables ($dz_{\text{box}} = q_\phi(u)\,du$), $\tilde{L}(u) = \log q_\phi(u) + \tilde{L}_{\text{res}}(z_{\text{box}}(u))$ and $\tilde{Z} = \int_{[0, 1]^D} e^{\tilde{L}_{\text{res}}(z_{\text{box}})}\,dz_{\text{box}}$. Pure `FlowSurrogate` (`residual_basis=None`) has exact normalization $\int q_\phi(u)\,du = 1$.
- **Mixed Periodic / Reflective Circular RQS Flows (`boundaries=...`):** Passing `boundaries` with one or more `"periodic"` axes selects `_build_mixed_circular_flow`, using a product `Uniform([0, 1))` (periodic) $\times$ `StandardNormal` (reflective) base, identity pre-transform on periodic coordinates (`u % 1.0`), exact $C^1$-periodic Circular Rational Quadratic Splines ($d_K \equiv d_0$) composed with volume-preserving circular shifts, and exact $C^\infty$-periodic conditioner embeddings $[\cos(2\pi u), \sin(2\pi u)]$. Enables `neutra_hmc`, `hybrid_flow`, and `neutra_nuts` on periodic and mixed manifolds whenever `FlowSurrogate.periodic_mask` matches `Prior.is_periodic`.
- **Active-Subspace Flow Surrogate (`SubspaceFlowSurrogate`):** Combines an orthonormal projection $W_1 \in \mathbb{R}^{N \times r}$ ($r \ll N$) and CLT-conditioned probit map (`coord_map="probit"|"affine"`) with an $r$-D `FlowSurrogate` plus an optional zero-mean $\mathcal{O}(N)$ additive `LegendreBasis` residual:
  $$\tilde{L}(u) = \log q_\phi\!\big(A(W_1^\top u)\big) + c + \tilde{L}_{\text{add}}(u; \alpha^{\text{add}}).$$
  Exposes picklable `_SubspaceFlowSnapshot` with exact chain-rule gradients, supports `adapt_subspace=True`, and integrates $\log \tilde{Z}$ via 1D-tilted + additive-canceling Owen-scrambled Sobol QMC (`compute_log_evidence(..., return_err=True)`).

---

### 1.3 Coefficient Estimation, Regularization & Anchor Pool Management

Let $G \in \mathbb{R}^{J \times J}$ be the exact $L^2([0, 1]^D)$ Gram matrix, $G_{ij} = \int_{[0, 1]^D} \Phi_i(u)\,\Phi_j(u)\,du$: $G = I_J$ for orthonormal bases, $G = \bigotimes_{d=1}^D G_{\text{1D}}$ for `BSplineLinearBasis`, exact simplex integrals for `SimplexLinearBasis`, and $\operatorname{block\_diag}(G_{\text{sub}}, G_{\text{res}})$ for `ActiveSubspaceBasis`.

1. **Initial $L^2$ Projection ($k = 0$, `Surrogate.project` / `fit_mcmc`):** Given $M$ uniform/QMC points $u_m \in [0, 1]^D$ and evaluations $y_m = L(u_m)$, Monte Carlo integration of $\int \Phi_i L\,du = \sum_j G_{ij}\alpha_j$ yields:
   $$G\,\alpha^{(0)} = \frac{1}{M} \sum_{m=1}^M y_m\,\Phi(u_m).$$
2. **Gram-Regularized Ridge Regression ($k \ge 1$, `Surrogate.fit_ridge`):** On the combined pool (uniform anchors + MCMC walkers) with design matrix $\Phi \in \mathbb{R}^{M \times J}$, optional sample weights $W = \operatorname{diag}(w_1, \dots, w_M)$, and penalty $\lambda > 0$:
   $$\min_{\alpha \in \mathbb{R}^J} \left\{\sum_{m=1}^M w_m\big(y_m - \Phi(u_m)^\top \alpha\big)^2 + \lambda\,\alpha^\top G\,\alpha\right\} \implies \big(\Phi^\top W \Phi + \lambda G\big)\,\alpha = \Phi^\top W y.$$
   Penalizing $\lambda \|\tilde{L}\|_{L^2([0, 1]^D)}^2 = \lambda \alpha^\top G \alpha$ ensures coordinate-invariant regularization across both orthonormal and non-orthonormal bases. Solved via Cholesky (`cho_factor`/`cho_solve`) with `np.linalg.solve` fallback.
3. **Tail-Robust Soft-Flooring, Bulk Weighting & $D_{\text{KL}}$ Safeguard:** Both `fit_ridge` and `fit_lasso` support optional `clip_range`, `soft_scale` ($s > 0$), `bulk_weight_gamma` ($\gamma \ge 0$), and `bulk_weight_floor` ($\epsilon_0 \in [0, 1]$). When $y_{\max} - y_{\min} > \Delta_{\text{clip}}$, regression targets pass through a $C^\infty$ soft lower floor $y_{\text{floor}} = y_{\max} - \Delta_{\text{clip}}$:
   $$y_{\text{eff}}(y) = y_{\text{floor}} + s\,\log\!\left(1 + \exp\!\left(\frac{y - y_{\text{floor}}}{s}\right)\right),$$
   and (if $\gamma > 0$) weights are multiplied by $\epsilon_0 + (1 - \epsilon_0)\exp\!\big(\gamma(y_{\text{eff}} - y_{\max})\big)$, preventing Runge/Gibbs ringing from extreme negative log-likelihood outliers while leaving exact MH acceptance and evidence debiasing strictly on raw unfloored $L(u)$. During adaptation ($k \ge 1$), `Sampler.fit_surrogate` prevents spurious floor mass from contaminating global $\log \tilde{Z}$ via a non-circular $D_{\text{KL}}$ safeguard combining the current log-evidence gap and an empirical walker-volume bound:
   $$\hat{D}_{\text{KL}} = \min\!\Big(10^6,\;\max\!\big(0,\; y_{\max} - \log \tilde{Z}^{(k-1)},\; -\tfrac{1}{2}\log\det(2\pi e\,\widehat{\operatorname{Cov}}(U))\big)\Big), \qquad \Delta_{\text{clip,eff}} = \max(\Delta_{\text{clip}},\, \hat{D}_{\text{KL}} + 10).$$
4. **Sparse L1 / Elastic-Net & Support Pruning (`Surrogate.fit_lasso` / `prune_basis`):** For over-complete bases ($J \gg M$), minimizes the weighted Elastic-Net objective with unpenalized constant mode ($\mathcal{U} = \{j : \boldsymbol{\nu}_j = \mathbf{0}\}$, $M_{\text{eff}} = \sum_m w_m$):
   $$\min_{\alpha \in \mathbb{R}^J} \left\{\frac{1}{2 M_{\text{eff}}}\sum_{m=1}^M w_m\big(y_m - \Phi(u_m)^\top \alpha\big)^2 + \lambda_1 \sum_{j \notin \mathcal{U}} \gamma_j |\alpha_j| + \frac{\lambda_2}{2}\alpha_{\mathcal{P}}^\top G_{\mathcal{P}} \alpha_{\mathcal{P}}\right\},$$
   dispatching automatically to active-set cyclic coordinate descent (`coordinate_descent_elastic_net`) for diagonal $G$ and FISTA with adaptive gradient restart (`fista_elastic_net_gram`) for general $G$. When `lmbda_l1=None`, a log-spaced path from $\lambda_{\max}$ to `min_lambda_ratio * lambda_max` is swept, unique supports $\mathcal{S}$ are deduplicated, and the optimal support is chosen by:
   - **`"loo"` (default):** Blatman–Sudret corrected analytical Leave-One-Out error on the debiased ridge refit over $\mathcal{S}$ ($P = |\mathcal{S}| < M - 1$, leverage $h_m = w_m \Phi_{\mathcal{S},m}^\top(\Phi_{\mathcal{S}}^\top W \Phi_{\mathcal{S}} + \lambda_2 G_{\mathcal{S}})^{-1}\Phi_{\mathcal{S},m}$):
     $$\varepsilon_{\text{LOO}}^2 = \frac{1}{M_{\text{eff}}}\sum_{m=1}^M w_m\left(\frac{y_m - \hat{y}_m}{1 - \min(h_m, 0.999)}\right)^2 \cdot \frac{M}{M - P}\left(1 + \frac{P}{M}\right).$$
   - **`"ebic"`:** Extended BIC $M\log(\max(\text{MSE}_w, 10^{-30})) + P(\log M + 2\gamma\log J)$.
   - **`"kfold"`:** Deterministic interleaved 5-fold CV MSE on the debiased ridge refit.
   Debiased Ridge refitting on $\mathcal{S}$ (`refit_ridge=True`) removes L1 shrinkage bias before gradient or RIS evaluation; `prune=True` physically removes zeroed terms ($|\alpha_j| \le \text{prune\_tol}$).
5. **Bounded Informative Anchor Pool (`Sampler._prune_uniform_pool`):** As MCMC walkers concentrate inside posterior modes, retaining uniform anchor points $(U_{\text{init}}, y_{\text{init}})$ prevents global ill-conditioning. Rather than letting $U_{\text{init}}$ grow linearly with iterations, `fit_surrogate` caps its size at `max_uniform_samples` (default $N$, a $1:1$ anchor-to-walker ratio) using `uniform_pool_strategy`:
   - **`"hybrid"` (default) & `"leverage"`:** For basis surrogates, computes each anchor's combined-pool ridge leverage score $h_m = \Phi(u_m)^\top(\Phi_{\text{init}}^\top \Phi_{\text{init}} + \Phi_{\text{mcmc}}^\top \Phi_{\text{mcmc}} + \lambda G)^{-1}\Phi(u_m)$ (which maximizes $\log\det A$ to first order, i.e., D-optimal design; for `FlowSurrogate`, uses maximin squared Euclidean distance to the current MCMC walkers). `"leverage"` keeps the top $h_m$ points; `"hybrid"` reserves `leverage_fraction` (default `0.75`) for top-$h_m$ points and fills the remaining slots with the largest absolute surrogate residuals $|y_m - \tilde{L}(u_m)|$.
   - **`"fifo"`:** Retains the most recent `max_uniform_samples` uniform draws.
   - **`"unbounded"`:** Accumulates all uniform draws without pruning.

---

### 1.4 Exact Surrogate-Driven MCMC Kernels

Every MCMC transition evaluates the **exact** target $L(u')$ in the Metropolis-Hastings acceptance step. Surrogate accuracy governs acceptance rate and mixing speed, never asymptotic exactness.

#### Boundary-Aware Hamiltonian Monte Carlo (`method="hmc"`)
Each axis $d \in \{1, \dots, D\}$ has a boundary condition (`"reflective"` default, or `"periodic"`) configured on `Prior`. With diagonal mass matrix $M = \operatorname{diag}(m_1, \dots, m_D)$, surrogate potential $U(u) = -\tilde{L}(u)$, and kinetic energy $K(p) = \frac{1}{2}\sum_d p_d^2 / m_d$:
1. Sample momentum $p \sim \mathcal{N}(0, M)$ and run $L_{\text{hmc}}$ leapfrog steps of size $\epsilon$ (`boundary_reflecting_leapfrog`): half-kick $p \leftarrow p + \frac{\epsilon}{2}\nabla_u \tilde{L}(u)$, drift $u \leftarrow u + \epsilon M^{-1} p$ with per-axis boundary handling—**reflective** axes fold into $[0, 1]$ with specular momentum flip ($p_d \leftarrow -p_d$), while **periodic** axes wrap modulo $1$ ($u_d \leftarrow u_d \bmod 1$) preserving $p_d$—followed by full kicks and a final half-kick.
2. Because specular reflection and torus wrapping preserve phase-space volume (unit Jacobian) and time-reversibility under $(u, p) \mapsto (u', -p')$, the exact MH acceptance probability is:
   $$\alpha_{\text{MH}}(u \to u') = \min\!\Big(1,\;\exp\!\big[\beta\big(L(u') - L(u)\big) - \big(K(p') - K(p)\big)\big]\Big),$$
   with $\beta = 1$ in production (and $\beta = \beta_k \in (0, 1]$ during optional tempered adaptation).

#### Boundary-Aware MALA (`method="mala"`)
With step variance $2\tau = \sigma_{\text{prop}}^2$, the proposal $\tilde{u}' = u + \tau\nabla_u \tilde{L}(u) + \sqrt{2\tau}\,\xi$ ($\xi \sim \mathcal{N}(0, I_D)$):
- Rejects immediately ($\log q(u \mid u') = -\infty$, saving the target call) if any **reflective** coordinate leaves $[0, 1]$, preserving exact detailed balance without boundary pile-up.
- Wraps **periodic** coordinates modulo $1$ and evaluates their truncated wrapped-normal transition density $\log \sum_{k = -k_{\max}}^{k_{\max}} \exp(-(\delta_d + k)^2 / (4\tau))$, $k_{\max} = \max(3, \lceil 6\sqrt{2\tau}\rceil)$, $\delta_d = ((b_d - a_d - \tau g_d(a) + \tfrac{1}{2}) \bmod 1) - \tfrac{1}{2}$.
- Accepts with $\alpha_{\text{MH}} = \min\!\big(1, \exp[\beta(L(u') - L(u)) + \log q(u \mid u') - \log q(u' \mid u)]\big)$.

#### Normalizing-Flow Kernels (`imh`, `neutra_hmc`, `hybrid_flow`)
Available when `surrogate` is a `FlowSurrogate`:
- **Independent MH (`method="imh"`):** Proposes global draws $u' \sim q_\phi$ directly across disconnected modes with exact MH ratio $\min\!\big(1, \exp[\beta(L(u') - L(u)) - (\log q_\phi(u') - \log q_\phi(u))]\big)$.
- **Latent-Space NeuTra HMC (`method="neutra_hmc"`):** Maps $u \mapsto z_{\text{unc}} = f_\phi(u) \in \mathbb{R}^D$ and integrates leapfrog trajectories in unconstrained Gaussian space using the pure-NumPy/SciPy gradient (zero PyTorch autograd calls inside the leapfrog loop):
  $$\nabla_{z_{\text{unc}}} \tilde{L}_Z(z_{\text{unc}}) = -z_{\text{unc}} + \phi_{\mathcal{N}}(z_{\text{unc}}) \odot \nabla_{z_{\text{box}}} \tilde{L}_{\text{res}}\!\big(\Phi_{\mathcal{N}}(z_{\text{unc}})\big).$$
  Trajectories exceeding $|z_{\text{unc}, d}| > 5.8$ are cleanly rejected before inversion to avoid `Logit` underflow; otherwise $u' = f_\phi^{-1}(z'_{\text{unc}})$ is accepted with base density $p_0(z) = \mathcal{N}(z; 0, I_D)$:
  $$\alpha_{\text{MH}} = \min\!\Big(1,\;\exp\!\big[\beta(L(u') - L(u)) - (\log q_\phi(u') - \log q_\phi(u)) + (\log p_0(z'_{\text{unc}}) - \log p_0(z_{\text{unc}})) - (K(p') - K(p))\big]\Big).$$
  Incompatible with periodic priors (raises `ValueError`).
- **Hybrid Flow (`method="hybrid_flow"`, default for `method="auto"` on non-periodic `FlowSurrogate`):** Randomly mixes $20\%$ `imh` global mode hops with $80\%$ `neutra_hmc` local geometry-straightened trajectories. Periodic `FlowSurrogate` models default to $u$-space `hmc`.

#### Mirror-Tiled Surrogate-NUTS & Latent-Space NeuTra-NUTS (`method="surrogate_nuts" | "neutra_nuts"`)
Available for smooth basis surrogates (`"surrogate_nuts"`; raises `ValueError` on piecewise-constant `HaarBasis`/`WalshBasis`) and `FlowSurrogate` on non-periodic priors (`"neutra_nuts"`):
- **Mirror-Tiling Lift (`_fold_unfolded_x`):** Lifts $(\tilde{L}, \nabla_u \tilde{L})$ to flat $\mathbb{R}^D$ via $\tilde{L}_{\text{ext}}(x) = \tilde{L}(\mathcal{F}(x))$ and $\nabla_{x_j}\tilde{L}_{\text{ext}}(x) = \sigma_j(x_j)\,\partial_{u_j}\tilde{L}(\mathcal{F}(x))$, where periodic axes wrap mod $1$ ($\sigma_j = +1$) and reflective axes fold mod $2$ ($\sigma_j = -1$ on $(1, 2]$). When any reflective axis is present, diagonal mass $\mathbf{M}$ is automatically enforced to preserve mirror-tiling equivariance (emitting a `UserWarning` if `mass_matrix_type="dense"` is requested).
- **Betancourt (2017) Multinomial Tree (`_multinomial_nuts_step`):** Shared recursive tree builder using symmetric generalized U-turn checks, multinomial sub-tree selection, biased progressive transitions, divergence capping ($\Delta H > 1000$), and (for `"neutra_nuts"`) `safe_box_bound=5.8` with zero PyTorch calls inside tree doubling. Dual Averaging targets $a^* = 0.80$ using the inner `mean_tree_accept`.
- **Exact Outer Residual MH:** Evaluates the exact target $L(u')$ **at most once** per step (0 calls if $u' = u$), correcting surrogate error via $\log \alpha_{\text{MH}} = \beta\big[(L(u') - \tilde{L}(u')) - (L(u) - \tilde{L}(u))\big]$ for `"surrogate_nuts"` and $\big[\beta L(u') - \log q_\phi(u') - \tilde{L}_{\text{res}}(z'_{\text{box}})\big] - \big[\beta L(u) - \log q_\phi(u) - \tilde{L}_{\text{res}}(z_{\text{box}})\big]$ for `"neutra_nuts"`.
- **Auto-Gated Tree Depth (`max_tree_depth="auto"`):** Selects depth in $[2, 6]$ from empirical surrogate residual standard deviation $\hat{\sigma}_{\text{res}}$ (capped at `4` during adaptation), or accepts an explicit integer in $[1, 10]$.

#### Dense-Mass Preconditioned HMC (`mass_matrix_type="dense"`)
For strongly correlated targets with $D \le 64$ (automatically falls back to `"diagonal"` with a warning for $D > 64$):
- Represents $\mathbf{A} = \mathbf{M}^{-1} \succ 0$ via its lower Cholesky factor $\mathbf{L}_A$ (`_safe_cholesky_lower`, zero explicit inversions), normalized to unit determinant so global `step_size` stays scale-invariant.
- **`dense_boundary_reflecting_leapfrog`:** Performs exact event-driven specular wall reflections strictly in the $\mathbf{M}^{-1}$-orthogonal metric, $\mathbf{p} \leftarrow \mathbf{p} - \frac{2 v_{j^*}}{A_{j^* j^*}}\mathbf{e}_{j^*}$, conserving $K(\mathbf{p}) = \frac{1}{2}\mathbf{p}^\top \mathbf{A}\mathbf{p}$, involution $\mathbf{R}_j^2 = \mathbf{I}$, and $|\det \mathbf{R}_j| = 1$.

#### Exact Red–Black Differential-Evolution MCMC (`_de_mc_step`)
To jump across deep low-density barriers between separated modes (opt-in via `de_jump_prob > 0` in adaptation or `de_jump_prob > 0` / `"auto"` in production, requiring ensemble size $\ge 3$), BASILAR implements Ter Braak's (2006) Differential-Evolution proposal $u'_m = u_m + \gamma(u_{r_1} - u_{r_2}) + \varepsilon$ ($\varepsilon \sim \mathcal{N}(0, 10^{-8} I_D)$, mixing $65\%$ stretch moves $\gamma = 2.38/\sqrt{2D}$ and $35\%$ full mode swaps $\gamma = 1.0$, mapped back via `apply_boundaries`). On `gamma = 1.0` mode hops in $D \ge 4$, with probability `0.5` an independent Ter Braak & Vrugt (2008) randomized-crossover mask (per-axis probability $\min(1.0, 2.5 / D)$, at least one coordinate active) updates a random coordinate subset so unimodal narrow axes are not needlessly perturbed. For ensemble size $\ge 4$, walkers are randomly split into two disjoint halves $(S_1, S_2)$: $S_1$ updates in parallel using frozen donors in $S_2$, then $S_2$ updates using the updated $S_1$ (falling back to a randomized sequential scan for size $3$), guaranteeing strict reversibility and exact product-target invariance.

---

### 1.5 Adaptive Surrogate & Production Workflow

1. **Initialization ($k = 0$, `fit_surrogate`):** Draws $N$ Owen-scrambled Sobol QMC points $U^{(0)} \in (0, 1)^{N \times D}$ (falling back to pseudo-random uniform above SciPy's $D = 21{,}201$ limit), evaluates $y^{(0)} = L(U^{(0)})$, initializes $(U_{\text{init}}, y_{\text{init}})$, and fits $\tilde{L}^{(0)}$ via `surrogate.fit_initial(U, y)`.
2. **Adaptation Loop ($k = 1, \dots, k_{\max}$):**
   - **Tempering (optional):** When `tempering_iters > 0`, `initial_beta < 1`, and $k \le K_{\text{temp}}$, sets $\beta_k = \beta_0^{1 - (k-1)/K_{\text{temp}}}$; otherwise $\beta_k = 1.0$.
   - **Walker Evolution:** With probability `de_jump_prob` ($N \ge 3$), executes one Red–Black DE-MC step; otherwise advances all $N$ walkers by `adapt_mcmc_steps` MH steps (default `1`, or `3` for `FlowSurrogate` when $D \ge 8$). Serial runs (`n_jobs=1`) execute batched proposals (`propose_hmc_batched`, `propose_mala_batched`, `propose_neutra_hmc_batched`, `propose_imh_batched`) using per-walker RNG streams for basis surrogates to preserve bitwise serial-vs-parallel reproducibility. Optional `jitter_steps=True` randomizes HMC / NeuTra HMC leapfrog length $L_{\text{eff}} \sim \mathcal{U}\{\lceil 0.5 L_{\text{hmc}}\rceil, \dots, L_{\text{hmc}}\}$ across all serial and parallel paths in `fit_surrogate`, `sample_production`, and `sample` to break periodic orbit resonance.
   - **Anchor Refresh & Pruning:** If `resample_uniform=True`, draws $\max(\lfloor N \cdot \text{resample\_fraction}\rfloor, 1)$ points (uniformly by default, or via `anchor_acquisition="epistemic"` reserving 20% uniform defense + greedy diverse log-space acquisition $\gamma(\tilde{L} - \max\tilde{L}) + \tfrac{1}{2}\log u_{\text{epist}}$), evaluates $L$, appends to $(U_{\text{init}}, y_{\text{init}})$, and prunes to `max_uniform_samples`.
   - **Subspace Rotation & Surrogate Refit:** Optionally updates $W_1$ on `ActiveSubspaceBasis` every `subspace_update_interval` steps when `patience_counter == 0`, then refits via `fit_step` (`FlowSurrogate`), `fit_ridge`, or `fit_lasso` (forwarding `surrogate_clip_range` and `bulk_weight_gamma`).
   - **Nesterov Dual Averaging & Optional Mass-Matrix Adaptation:** Updates $\epsilon$ (target $a^* = 0.65$ for HMC / NeuTra HMC / `hybrid_flow`) or $\sigma_{\text{prop}}$ (target $a^* = 0.50$ for MALA; skipped for `imh` and DE-MC steps) via `DualAveragingAdapter` ($\gamma = 0.15, t_0 = 10, \kappa = 0.75$, clamped to $[10^{-5}, 0.5]$), locking the smoothed step size $\bar{\epsilon}$ when adaptation ends. If `adapt_mass_matrix=True` (opt-in, untempered, no user `mass_diag`, $N \ge \max(4, D+1)$), updates diagonal masses from shrunken empirical walker variances normalized to unit geometric mean:
     $$m_d^{-1} \propto \operatorname{clip}\!\big((1 - \eta)\widehat{\operatorname{Var}}(u_d) + \eta\bar{v},\; 10^{-6},\; 1.0\big), \qquad \eta = 0.05.$$
   - **Convergence, Scale-Free $\hat{\sigma}_r$ & Automatic Basis Expansion:** Computes $\Delta Z_{\text{rel}} = |\log \tilde{Z}^{(k)} - \log \tilde{Z}^{(k-1)}|$, $\Delta\alpha_{\text{rel}}$ (multi-index tuple-matched across expansions/pruning, or relative prediction-norm change for flows and rotated subspaces), raw $R^2$, **bulk-restricted** $R^2_{\text{bulk}}$, and **scale-free walker residual spread** $\hat{\sigma}_r = \operatorname{Std}_{\Omega_{\text{bulk}}}(L - \tilde{L})$ on $\Omega_{\text{bulk}} = \{y \ge y_{\max} - 25\}$ (via `_compute_fit_metrics`). Flow surrogates gate convergence on $R^2_{\text{bulk}}$ so intentional one-sided deep-tail Huber relaxation does not produce false non-convergence. Stops when $\beta_k = 1.0$, $\Delta Z_{\text{rel}} < \tau_Z$, $\Delta\alpha_{\text{rel}} < \tau_\alpha$, and `fit_ok` ($R^2_{\text{eff}} > \tau_{R^2}$, or $\hat{\sigma}_r < \text{residual\_std\_tol}$ when supplied) hold for `patience_window` consecutive iterations. If `not fit_ok` for `expansion_patience` consecutive iterations (and `supports_basis_expansion=True`), expands via `expansion_strategy`: `"degree"` (`max_degree += 1`), `"adaptive"` (OMP on `reduced_margin`), `"anisotropic_hc"` (re-weighted hyperbolic cross), or `"auto"` (`"adaptive"` for `hyperbolic_cross`/`custom`, else `"degree"`). When `loo_overfit_guard=True` (default), expansions are validated against `compute_blatman_sudret_loo` with a `1.02` relative tolerance: worsening expansions are rolled back for the current iteration, and further expansion is permanently halted after **2 consecutive LOO rejections** (or immediately if $J_{\text{new}} \ge M_{\text{comb}} - 1$).
3. **Production Phase (`sample_production` & `assess_multimodality`):**
   - Freezes the surrogate snapshot (`(basis, alpha)` or `_FlowSnapshot`), `tuned_step_size` / `tuned_proposal_std`, and `tuned_mass_diag`, then warm-starts `n_chains` chains (sampled from `history[-1]["samples"]` when `initial_state=None`).
   - During `burn_in`, if `tune=True` (default `True` in `sample()`, `False` in `sample_production()`), each chain independently runs **per-step continuous Nesterov Dual Averaging** (`DualAveragingAdapter`, updating with $\min(1, e^{\log \alpha_{\text{MH}}})$ on every non-IMH, non-DE-MC warmup step) and locks `final_step_size()` at the end of warmup. For serial (`n_jobs=1`) basis surrogates with `n_chains > 1` and `method` in `("hmc", "mala")`, both independent chains and DE-MC local steps execute in lock-step batched mode (`propose_hmc_batched`/`propose_mala_batched` + `_evaluate_target_batch`), enabling vectorized `(n_chains, D)` likelihood calls while maintaining bitwise parity with `n_jobs > 1` workers.
   - If `de_jump_prob="auto"` (requires `n_chains >= 3`), `assess_multimodality()` probes the **frozen** surrogate once (including adapted walker positions as extra `L-BFGS-B` starts, **0 extra target evaluations**) to estimate effective mode count $K_{\text{eff}} = \exp(-\sum_k w_k \log w_k)$, inter-mode separation $s_{\text{sep}}$, and surrogate barrier depth $\Delta L_{\text{barrier}}$. If multimodal ($K \ge 2$ and either $\Delta L_{\text{barrier}} \ge 1.5$ or $\Delta L_{\text{barrier}} \ge 1.0 \wedge K_{\text{eff}} \ge 1.4 \wedge s_{\text{sep}} \ge 1.5$), it sets $f_k = 1 - K_{\text{eff}}^{-1}$, $f_b = \Delta L/(\Delta L + 6)$, $f_{\text{sep}} = s_{\text{sep}}/(s_{\text{sep}} + 2)$, `score` $= \operatorname{clip}(f_k \max(f_b, 0.75 f_{\text{sep}}), 0, 1)$, and $p_{\text{DE}} = \operatorname{clip}(0.20 + 0.20\cdot\text{score},\, 0.20,\, 0.38)$ (strictly `0.0` on unimodal targets), running a lock-step exact mixture kernel $P = (1 - p_{\text{DE}})P_{\text{local}} + p_{\text{DE}}P_{\text{DE-MC}}$ at $\beta = 1$.

---

### 1.6 Evidence Estimation

BASILAR estimates marginal likelihoods in two layers: integrating the surrogate ($\log \tilde{Z}$) and debiasing against exact target evaluations ($\log \hat{Z}$).

#### 1.6.1 Surrogate Log-Evidence $\log \tilde{Z} = \log \int_{[0, 1]^D} e^{\tilde{L}(u)}\,du$ (`Surrogate.compute_log_evidence`)

- **`"exact"` (Closed-Form Integration):**
  - *1D `BSplineLinearBasis`, `HaarBasis`, `WalshBasis`:* Exact log-space piecewise exponential integral on each knot interval $[i/p, (i+1)/p]$ (with 2nd-order midpoint Taylor guard when $|y_{i+1} - y_i| < 10^{-8}$) or exact dyadic midpoints.
  - *Arbitrary-$D$ `SimplexLinearBasis`:* Uses the Hermite–Genocchi divided-difference theorem and Van Loan's bidiagonal matrix exponential on each simplex $\Delta_s$ with sorted vertex values $y_0 \le \dots \le y_D$:
    $$\int_{\Delta_s} e^{\tilde{L}(u)}\,du = V_s\,D!\,e^{y_D}\,\big(\exp(B_s)\big)_{0, D}, \qquad B_s = \operatorname{diag}(y_0 - y_D, \dots, 0) + \operatorname{superdiag}(1, \dots, 1),$$
    eliminating overflow and catastrophic cancellation (using the exact 2nd-order cumulant formula when $y_D - y_0 < 10^{-10}$).
- **`"quadrature"`:** Tensor-product quadrature in log-space (composite Gauss–Legendre per knot interval for `BSplineLinearBasis`, Gauss–Legendre for smooth bases, dyadic midpoints for `HaarBasis`/`WalshBasis`; falls back to `"mc"` if the tensor grid exceeds $65{,}536$ nodes).
- **`"sparse_grid"`:** Isotropic Smolyak sparse grid from nested 1D Clenshaw–Curtis rules, automatically falling back to `"laplace_mc"` if sharp peaks cause signed-weight cancellation.
- **`"laplace_mc"` (Mode-Aware Laplace-Preconditioned QMC):** Locates up to 6 surrogate modes via multi-start `L-BFGS-B` (filtered within 25 nats of the peak), forms $1.5\times$-inflated local Laplace Gaussians mixed with a Uniform$([0, 1]^D)$ defensive component ($\beta = 0.15$), and evaluates importance-weighted Sobol QMC points strictly inside $[0, 1]^D$.
- **`"mc"`:** Uniform Sobol QMC in log-space ($\operatorname{logsumexp}_q \tilde{L}(u_q) - \log Q$).
- **`"geometric"`:** Overflow-safe Aitchison expansion $\log \tilde{Z} \approx \alpha_0 + \log\!\big(\cosh(r) + \frac{1}{6}\sum_{i,j,k \ge 1} T_{ijk}\alpha_i\alpha_j\alpha_k\big)$ for orthonormal bases with $r = \|\alpha_{1:}\|_2$ (skips $T_{ijk}$ for $J > 250$).
- **Fubini Connected-Component Factorization (`_compute_log_evidence_factored`):** Automatically invoked for unit-constant-zero orthonormal bases (`FourierBasis`, `LegendreBasis`, `MixedOrthonormalBasis`, `HaarBasis`, `WalshBasis`) in $D \ge 4$. Decomposes nonzero coefficients into independent variable components $C_1, \dots, C_K$:
  $$\log \tilde{Z} = \alpha_0 + \sum_{k=1}^K \log \int_{[0, 1]^{|C_k|}} \exp\!\Big(\sum_{j \in \mathcal{I}_{C_k}} \alpha_j \Phi_j(u_{C_k})\Big)\,du_{C_k}.$$
  Unused axes contribute `0`; $|C_k| = 1$ uses batched exact 1D quadrature; $|C_k| \in \{2, 3\}$ uses exact 2D/3D tensor quadrature; $|C_k| \ge 4$ dispatches to `"laplace_mc"` or `"mc"` strictly inside $|C_k|$ dimensions.
- **1D-Tilted Active-Subspace QMC (`_compute_log_evidence_active_subspace`):** Automatically invoked for `ActiveSubspaceBasis`. Uses exact tensor Gauss–Legendre when $\le 3$ input coordinates are active; in $\ge 4$ active dimensions, computes a bounded exponential tilt $\eta = \operatorname{clip}(W_1(12 z_{\text{raw}}^*), -6, 6)$ toward the subspace mode and evaluates a defensive mixture ($15\%$ untilted $q^{(0)}$, $85\%$ tilted $q^{(\eta)}$) of exact 1D-factorized densities $q_d^{(\eta)}(u_d) \propto \exp(g_d(u_d) + \eta_d u_d)$ via 65-knot inverse CDFs—keeping $100\%$ of points inside $[0, 1]^D$ while canceling the $D$-dimensional additive residual analytically.
- **QMC Error Propagation (`return_err=True`):** Exact/deterministic quadrature paths return `log_z_err = 0.0`. QMC paths (`mc`, `laplace_mc`, high-$D$ `active_subspace`, coupled blocks $|C_k| \ge 4$) split the budget across `n_qmc_replicates` (default `8`) independent **Owen-scrambled Sobol replicates** and return $\log \tilde{Z} = \operatorname{logsumexp}(\{\log \tilde{Z}_r\}) - \log R$ and unbiased SE $\hat{\sigma}_{\text{QMC}} = \operatorname{std}(\{\log \tilde{Z}_r\}, \mathrm{ddof}=1) / \sqrt{R}$ (combined in quadrature across multiple coupled blocks).
- **`"auto"` Dispatch Order:** `SimplexLinearBasis` $\to$ `"exact"`; `ActiveSubspaceBasis` $\to$ `_compute_log_evidence_active_subspace`; 1D `BSpline`/`Haar`/`Walsh` $\to$ `"exact"`; $D \le 3$ $\to$ `"quadrature"`; unit-constant-zero orthonormal bases ($D \ge 4$) $\to$ `_compute_log_evidence_factored`; other smooth $D \ge 4$ surrogates $\to$ `"laplace_mc"` if $\max - P_{10} > 6.0$ on 256 Sobol probe points, else `"mc"`.

#### 1.6.2 Target Log-Evidence Debiasing & Diagnostics (`Sampler.estimate_evidence`)

#### Choosing an Evidence Estimator

| Estimator (`method`) | Extra Target Evals | Variance Guarantee | Best Use Case |
| :--- | :---: | :--- | :--- |
| `"ris"` (default) | `0` | Finite if Pareto $\hat{k} < 0.5$ | Fast default when surrogate closely matches bulk and tails |
| `"psis_ris"` | `0` | Stabilizes $0.5 \le \hat{k} < 0.7$ | Moderately heavy RIS weight tails, high $D$ (up to $D \ge 256$) |
| `"truncated_ris"` (`"thm"`) | `0` | **Always finite** (bounded weights) | Polynomial tail overshoot ($\hat{k} \ge 0.7$) with zero extra likelihood budget |
| `"bridge"` | `0` or $M_2$ | **Always finite** (bidirectional bounds) | Gold-standard low-MSE estimate; strongly recommended for `FlowSurrogate` or complex posteriors |
| `"forward_is"` | $M_2$ | Finite if Pareto $\hat{k} < 0.5$ | Unbiased importance sampling directly from `FlowSurrogate` defensive mixture (or custom proposals) |
| `"auto"` | `0` | Self-verifying | Evaluates `"psis_ris"`; automatically falls back to Voronoi-disjoint `"truncated_ris"` on $\hat{k} \ge 0.7$, low weight ESS, high QMC SE, non-finite estimates, $>3\sigma$ silent overshoot vs. T-RIS, or non-circular soft-flooring $D_{\text{KL}}$ risk |
| `"surrogate"` | `0` | Deterministic / QMC only | Fast approximation without target debiasing |

Given $M$ exact posterior evaluations $\{u_m, L(u_m)\}_{m=1}^M$ (from `sample_production()` or defaulting to `self.history[-1]`):

1. **Reverse Importance Sampling (`"ris"`):** Using the Gelfand–Dey identity $\tilde{Z}/Z = \mathbb{E}_{u \sim p(u \mid \mathcal{D})}[\exp(\tilde{L}(u) - L(u))]$ with log-weights $\log w_m = \tilde{L}(u_m) - L(u_m)$ (for pure `FlowSurrogate` without `residual_basis`, $\tilde{L} = \log q_\phi$ and $\log \tilde{Z}_{\text{base}} = 0$):
   $$\log \hat{Z}_{\text{RIS}} = \log \tilde{Z} - \Big(\operatorname{logsumexp}_{m=1}^M(\log w_m) - \log M\Big).$$
   Automatically estimates the Generalized Pareto tail index $\hat{k}$ and warns whenever $\hat{k} \ge 0.7$.
2. **Pareto-Smoothed RIS (`"psis_ris"`):** Applies Vehtari et al. (2024) PSIS with Zhang & Stephens (2009) empirical-Bayes GPD fitting to the $M_{\text{tail}} = \min(\lfloor 0.2M \rfloor, \lceil 3\sqrt{M} \rceil)$ largest RIS weights (when $M \ge 25$), replacing noisy extreme order statistics with expected GPD quantiles capped at $\max_m w_m$.
3. **Bounded Truncated RIS (`"truncated_ris"` / `"thm"`):** Following Robert & Wraith (2009), restricts the RIS numerator to an empirical HPD Mahalanobis ellipsoid $A_\alpha$ covering fraction $\alpha = \text{hpd\_fraction}$ (default `0.80`) of posterior mass:
   $$\frac{\tilde{Z}_{A_\alpha}}{Z} = \mathbb{E}_{u \sim p(u \mid \mathcal{D})}\!\left[\mathbf{1}_{A_\alpha}(u)\,e^{\tilde{L}(u) - L(u)}\right], \qquad \tilde{Z}_{A_\alpha} = \int_{A_\alpha} e^{\tilde{L}(u)}\,du.$$
   Because $A_\alpha$ lies inside the sampled bulk, weights are deterministically bounded and variance is unconditionally finite. For basis surrogates, $\tilde{Z}_{A_\alpha}$ is integrated via **Truncated-Gaussian Radial Importance Sampling** over $R = 8$ independent Owen-scrambled Sobol replicates (propagating `qmc_se` in quadrature into `log_z_err`). For `FlowSurrogate`, $\tilde{Z}_{A_\alpha}$ is integrated by direct flow sampling (falling back to radial-angular Sobol QMC); for basis surrogates with $K \ge 2$ detected modes, BASILAR automatically constructs **Voronoi-disjoint multi-ellipsoids** ($c^*(u) = \arg\min_c d_c^2(u)$) to prevent overlapping volume double-counting.
4. **Optimal Meng–Wong Bridge Sampling (`"bridge"`):** Combines $M_1$ posterior draws with $M_2$ draws from a normalized proposal $q(u)$ on $[0, 1]^D$, iterating Meng & Wong's (1996) log-space fixed point ($s_k = M_k / (M_1 + M_2)$, $\ell^{(i)} = L(u^{(i)}) - \log q(u^{(i)})$):
   $$\hat{r}^{(t+1)} = \operatorname{logsumexp}_{n=1}^{M_2}\!\Big(\ell_2^{(n)} - \log\big(s_1 e^{\ell_2^{(n)}} + s_2 e^{\hat{r}^{(t)}}\big)\Big) - \log M_2 - \operatorname{logsumexp}_{m=1}^{M_1}\!\Big(-\log\big(s_1 e^{\ell_1^{(m)}} + s_2 e^{\hat{r}^{(t)}}\big)\Big) + \log M_1.$$
   Supports zero-extra-eval reuse (`n_bridge_samples=0` using `history[0]`, or custom `proposal_samples`/`proposal_target_values`), a defensive $90\%$ flow + $10\%$ Uniform$([0, 1]^D)$ mixture for `FlowSurrogate`, or a calibrated $90\%$ logit-normal (automatically upgraded to an EM $K$-component **logit-space GMM** when $K \ge 2$ modes are detected on non-flow surrogates) + $10\%$ Uniform$([0, 1]^D)$ mixture.
   - **Out-of-Sample Proposal Fitting (`_split_evidence_folds`):** To prevent $\mathcal{O}(D / M_{\text{eff}})$ in-sample overfitting bias, both `truncated_ris` and logit-normal `bridge` prioritize disjoint production cross-fitting: external `fit_samples` $\to$ `cross_fit_blocks` (contiguous temporal halves per chain with a 10% middle guard band when production DE-MC was active) or `cross_fit_chains` (independent chain halves when DE-MC was inactive and `n_chains >= 2`) $\to$ adapted `history[-1]` (`iteration >= 1`, never uniform `iteration == 0`) $\to$ in-sample fallback (recorded in `diagnostics["fit_mode"]`).
   - **Silent Positive-Bias Overshoot & Non-Circular Soft-Floor Cross-Check (`method="auto"`):** When `"psis_ris"` passes $(\hat{k}, \mathrm{ESS}_w, \hat{\sigma}_{\mathrm{QMC}})$ on an unnormalized surrogate, `"auto"` performs a zero-extra-target-eval T-RIS cross-check. It sets `spurious_overshoot_detected=True` if $\log\hat{Z}_{\mathrm{PSIS}} - \log\hat{Z}_{\mathrm{T\text{-}RIS}} > 3\sqrt{\hat{\sigma}_{\mathrm{PSIS}}^2 + \hat{\sigma}_{\mathrm{T\text{-}RIS}}^2}$ (or $>2\sigma$ when integration nodes observed $\max \tilde{L} > y_{\max} + 5.0$), and sets `soft_floor_bias_risk=True` if soft-flooring was active with $\Delta_{\text{clip,eff}} < \max(0, y_{\max} - \log\hat{Z}_{\mathrm{T\text{-}RIS}}) + 8.0$ (using `lz_tris`, never `lz_psis`, to avoid circularity). If either flag fires and T-RIS is well-conditioned (finite, `ess_weights >= 20`, and $\hat{\sigma}_{\mathrm{T\text{-}RIS}} < \max(1.0, 5\,\hat{\sigma}_{\mathrm{PSIS}})$), `"auto"` returns the T-RIS estimate automatically.
5. **Forward Importance Sampling (`"forward_is"`):** Draws $M_2$ i.i.d. points from a defensive $90\%\,q_\phi + 10\%\,\text{Uniform}([0, 1]^D)$ mixture on `FlowSurrogate` (or uses custom proposal arrays), evaluates $L(u_n)$, and computes $\log \hat{Z}_{\text{FIS}} = \operatorname{logsumexp}_n(L(u_n) - \log q(u_n)) - \log M_2$ with Kish ESS and Pareto $\hat{k}$ monitoring (warning if $\hat{k} \ge 0.7$).
6. **Autocorrelation-Aware & QMC-Propagated Standard Errors:** Chain structure is preserved to compute $\hat{\tau}_w \ge 1$ (`utils.chain_aware_iact`), propagating Owen-scrambled QMC SE $\hat{\sigma}_{\text{QMC}}$ in quadrature for `ris`/`psis_ris`:
   $$\hat{\sigma}_{\log Z,\text{RIS}} = \sqrt{\frac{\hat{\tau}_w}{M}\,\operatorname{Var}(\tilde{w}) + \hat{\sigma}_{\text{QMC}}^2}, \qquad \hat{\sigma}_{\log Z,\text{bridge}} = \sqrt{\frac{\hat{\tau}_{f_1}}{M_1}\frac{\operatorname{Var}(f_1)}{\bar{f}_1^2} + \frac{1}{M_2}\frac{\operatorname{Var}(f_2)}{\bar{f}_2^2}}.$$

---

### 1.7 Compositional Data Analysis (CoDa) Transforms (`utils.py`)

For inference on the $D$-part Aitchison simplex $\Delta^D = \{x \in \mathbb{R}_{>0}^D : \sum_{d=1}^D x_d = 1\}$, `utils.py` provides invertible log-ratio maps between $\Delta^D$ and unconstrained Euclidean space (which can be composed directly inside `log_likelihood` or `Prior` transforms):
- **Closure (`closure`):** $\mathcal{C}(x)_i = x_i / \sum_{j=1}^D x_j$ (non-negative input with positive sum).
- **Additive Log-Ratio (`alr` / `alr_inv`):** $\operatorname{alr}(x)_i = \log(x_i / x_{\text{ref}}) \in \mathbb{R}^{D-1}$ relative to `ref_idx` (default `-1`).
- **Centered Log-Ratio (`clr` / `clr_inv`):** $\operatorname{clr}(x)_i = \log x_i - \frac{1}{D}\sum_{j=1}^D \log x_j \in \{y \in \mathbb{R}^D : \sum_i y_i = 0\}$.
- **Isometric Log-Ratio (`ilr` / `ilr_inv`):** $\operatorname{ilr}(x) = \operatorname{clr}(x)\,V \in \mathbb{R}^{D-1}$, where $V \in \mathbb{R}^{D \times (D-1)}$ satisfies $V^\top V = I_{D-1}$ and $\mathbf{1}_D^\top V = \mathbf{0}$ (defaulting to the Helmert contrast matrix `default_ilr_basis(D)`), preserving Aitchison inner products and distances isometrically.

---

## 2. Package Architecture

The package resides in `basilar/` across fourteen modules:

| Module | Responsibility |
| :--- | :--- |
| `__init__.py` | Public API exports (`__version__ = "0.1.0"`): CoDa transforms, 7 concrete bases + `OrthonormalBasis` + `ActiveSubspaceBasis`, sparse/subspace helpers, `Prior` & 1D inverse-CDFs, `BaseSurrogate`/`BasisSurrogate`/`Surrogate`/`FlowSurrogate`/`SubspaceFlowSurrogate`, boundary/leapfrog helpers, `Sampler`, and `postprocessing`. |
| `priors.py` | 1D analytical inverse-CDF & CDF transforms, tabulated 1D and coupled $D$-D Rosenblatt grid transforms, boundary normalization, and `Prior`. |
| `basis.py` | Multi-index generators (`total_degree`, `tensor_product`, `additive`, `hyperbolic_cross`, `custom`), `reduced_margin`, `OrthonormalBasis` sparse evaluation/contraction kernels, and 7 concrete basis implementations (`FourierBasis`, `LegendreBasis`, `HaarBasis`, `WalshBasis`, `BSplineLinearBasis`, `SimplexLinearBasis`, `MixedOrthonormalBasis`). |
| `sparse.py` | Pure-NumPy/SciPy Elastic-Net coordinate descent & FISTA solvers, LOO/EBIC/k-fold `lasso_path_select`, reusable `compute_blatman_sudret_loo`, Sobol sensitivities, anisotropy weights, and OMP reduced-margin candidate selection. |
| `subspace.py` | Active subspace discovery (`discover_active_subspace`: `sir_phd`, `fd_grad`, `local_linear`, `surrogate_grad`, `exact_grad`) and `ActiveSubspaceBasis`. |
| `surrogate.py` | `BaseSurrogate` ABC, `Surrogate` (`BasisSurrogate` alias), `_MultiFidelitySurrogate`, soft-flooring/bulk-weighting, Gram-regularized Ridge/LASSO fitting, basis expansion/pruning, Smolyak sparse grids, and all surrogate evidence integrators. |
| `flow.py` | Optional `FlowSurrogate` (`torch` + `glasflow` `Logit` + `CouplingNSF`, plus Circular RQS for periodic axes) and `SubspaceFlowSurrogate`, picklable snapshots with process-local cache, hybrid value-matched + KL training, and optional residual basis. |
| `proposal.py` | Boundary handling (`reflect_boundaries`, `apply_boundaries`), `boundary_reflecting_leapfrog`, `dense_boundary_reflecting_leapfrog`, `DualAveragingAdapter`, and `Proposal` (single-walker and batched `hmc`, `mala`, `imh`, `neutra_hmc`, `surrogate_nuts`, `neutra_nuts` kernels). |
| `parallel.py` | SLURM/cgroup-aware CPU discovery (`get_available_cpus`, `get_physical_cpu_count`), `create_mp_pool` (`forkserver`/`spawn`, eager warmup, single-threaded BLAS/`torch`), optional SPMD `MPICommPool`, executor adapters (`resolve_pool_size`, `pool_map`), and all 5 top-level picklable MP/MPI MCMC worker functions. |
| `adaptation.py` | Adaptation-phase helpers: `assess_multimodality`, `prune_uniform_pool`, `acquire_epistemic_anchors`, diagonal/dense mass-matrix adaptation with shrinkage, NUTS tree-depth & mass-type resolvers, and bulk-restricted fit metrics (`r2_bulk`, `sigma_r`). |
| `evidence.py` | Target marginal likelihood estimators & cross-fitting helpers (`split_evidence_folds`, `get_detected_modes`, `_fit_logit_gmm`, `estimate_evidence_truncated_ris`, `estimate_evidence_bridge`, `estimate_evidence_forward_is`, `estimate_evidence`). |
| `sampler.py` | Slimmed `Sampler` orchestrator (`__init__`, `parallel_pool`, `_de_mc_step`, `_run_production_ensemble_demc`, `fit_surrogate`, `sample_production`, `sample`, and thin delegators to `adaptation`, `evidence`, and `postprocessing`). |
| `utils.py` | CoDa transforms (`closure`, `alr`, `clr`, `ilr`), Vehtari et al. (2021) MCMC diagnostics (`autocovariance`, IACT, $\hat{R}$, split-$\hat{R}$, Bulk/Tail-ESS), and GPD/PSIS weight diagnostics. |
| `postprocessing.py` | Pickle serialization (`save_results`, `load_results`), `plot_results_1d`, and `Sampler` artifact-saving & diagnostic plotting helpers (`history.pkl`, `run_summary.json`, trajectories, corner plots). |

---

## 3. Module-by-Module Implementation Details

### 3.1 `priors.py` — Prior Transformations

- **Analytical 1D Transforms** (each with `*_inv(u, ...)` and `*_cdf(theta, ...)`): `uniform` (`a=0, b=1`), `normal` (`mu=0, sigma=1`), `beta` (`alpha=1, beta=1`), `gamma` (`shape=1, scale=1`), `lognormal` (`mu=0, sigma=1`), `exponential` (`lambd=1`).
- **`Prior(dim, names=None, prior_transforms=None, cdf_transforms=None, boundaries=None, joint_transform=None)`**:
  - Normalizes `boundaries` (`"reflective"`/`"reflect"`, `"periodic"`/`"wrap"`/`"wrapped"`, or booleans) into `self.boundaries` and boolean mask `self.is_periodic`.
  - `map_u_to_theta(u)` / `map_theta_to_u(theta)`: Accepts `(D,)` or `(M, D)` arrays; routes to `joint_transform` if present, per-axis callables if provided, or identity otherwise.
  - `sample(num_samples=1, seed=None)`: Draws uniform points on $[0, 1]^D$ and maps to $\Theta$.
  - `Prior.from_distributions(dist_configs, names=None, boundaries=None)`: Accepts dicts (with optional `"boundary"` or `"periodic"` keys) or tuples/lists; supports aliases `unif`, `norm`, `lognorm`, `expon`, `exp`, and inline 1D tabulated priors via `"custom"` / `"log_prior"` / `"tabulated"` (`log_prior`, `a`/`b` or `bounds`, `n_grid=2048`, `interp="linear"|"pchip"`).
  - `Prior.from_log_prior(log_prior, bounds, n_grid=None, interp="linear", names=None, boundaries=None, joint=False, max_grid_points=2_000_000)`: Builds picklable trapezoidal CDF/inverse-CDF interpolators (`_Tabulated1DInv`/`_Tabulated1DCdf` for separable 1D callables, default `n_grid=2048`; or `_JointGridPriorTransform` Rosenblatt conditional inversion when `joint=True` and $D > 1$, default `n_grid=128` in 2D / `64` in 3D+). Adds a `1e-12` uniform blend in `_trapezoidal_cdf_1d` to guarantee strict monotonicity over zero-density plateaus.

### 3.2 `basis.py` — Basis Function Spaces on $[0, 1]^D$

- **`generate_multi_indices(dimension, max_degree, index_type="total_degree", q_norm=0.5, anisotropy_weights=None, max_interaction=None, max_terms=None)`**: Deterministic canonical ordering $(\sum \nu_d, \boldsymbol{\nu})$. `"hyperbolic_cross"` uses non-recursive interaction-order-first branch-and-bound with a `200,000`-term guard when `max_terms=None`.
- **`reduced_margin(multi_indices, max_degree=None, max_interaction=None, active_dims=None)`**: Computes downward-closed admissible forward neighbors.
- **`OrthonormalBasis`**: Supports `multi_indices=...` (`index_type="custom"`), `set_multi_indices(...)`, `eval_1d_upto(x, max_deg)`, `evaluate(u, pool=None)`, `contract_gradient(u, alpha, pool=None)`, `gradient(u, pool=None)`, `get_gram_matrix()`, and `compute_interaction_tensor()`. Parallelizes `evaluate` when `M * J >= 250_000` and `gradient` when `M * J * D >= 500_000` (when `pool` is provided and `M > 1`).

| Class | 1D / Element Definition on $[0, 1]^D$ | Orthonormal ($G = I$) | Analytical Gradient | Exact 1D / Element Quadrature |
| :--- | :--- | :---: | :--- | :--- |
| `FourierBasis` | $\phi_0 = 1$; $\sqrt{2}\cos(2\pi k x)$ (odd), $\sqrt{2}\sin(2\pi k x)$ (even), $k = \lfloor(n+1)/2\rfloor$ | Yes | Exact | Periodic trapezoidal ($3p + 2$ pts) |
| `LegendreBasis` | $\phi_n(x) = \sqrt{2n+1}\,P_n(2x-1)$ (3-term recurrence) | Yes | Exact | Gauss–Legendre ($\lceil(3p+1)/2\rceil$ pts) |
| `MixedOrthonormalBasis` | Independent 1D orthonormal family per axis (`fourier`, `legendre`, `haar`, `walsh`); `from_boundaries(...)` factory | Yes | Exact (per-axis) | Per-axis exact 1D rule |
| `HaarBasis` | $\phi_0 = 1$; $\pm 2^{j/2}$ on dyadic half-intervals, $n = 2^j + k$ | Yes | `0` (piecewise constant) | Dyadic midpoints ($2^{\lfloor\log_2 p\rfloor + 1}$ pts) |
| `WalshBasis` | Paley/dyadic products of Rademacher functions | Yes | `0` (piecewise constant) | Dyadic midpoints ($2^{\operatorname{bit\_length}(p)}$ pts) |
| `BSplineLinearBasis` | $p + 1$ piecewise-linear hat functions at knots $x_i = i / p$ | No (tridiagonal $G_{\text{1D}}$) | Exact piecewise constant | Composite 2-pt Gauss–Legendre ($2p$ pts) |
| `SimplexLinearBasis` | Barycentric linear elements on `scipy.spatial.Delaunay` triangulation of $[0, 1]^D$ corners + dynamic nodes | No (exact simplex $G$) | Exact per-simplex constant | Analytical simplex integration for $G$, $T$, and $\log\tilde{Z}$ |

### 3.3 `sparse.py` — L1/Elastic-Net Solvers & Adaptive Sensitivities

- `coordinate_descent_elastic_net`: Warm-started active-set cyclic coordinate descent (precomputed Gram for $J \le 2000$; $O(M)$ residual updates for $J > 2000$).
- `fista_elastic_net_gram`: Nesterov accelerated proximal gradient with adaptive restart and power-iteration Lipschitz constant for non-diagonal $G$.
- `lasso_path_select`: Geometric $\lambda_1$ sweep with support deduplication, `"loo"` / `"ebic"` / `"kfold"` selection, and optional debiased weighted Ridge refit.
- `compute_blatman_sudret_loo`: Reusable weighted/unweighted Blatman & Sudret (2011) corrected Leave-One-Out error helper (returns `inf` when $P \ge M - 1$), used by the dynamic basis-expansion overfitting guard.
- `compute_coordinate_sensitivities` / `estimate_anisotropy_weights`: Sobol variance energies $E_d$ and hyperbolic-cross weights $w_d \in [w_{\min}, w_{\max}]$.
- `select_adaptive_candidates`: Combines Sobol energy and degree $1\dots 2$ marginal residual correlations, generates `reduced_margin` candidates, and ranks by OMP correlation.

### 3.4 `subspace.py` — Active Subspaces

- `discover_active_subspace`: Implements `"auto"`, `"sir_phd"`, `"fd_grad"`, `"local_linear"`, `"surrogate_grad"`, and `"exact_grad"`, returning `{"W1", "eigenvalues", "rank", "energy_captured", "method"}` with deterministic column signs.
- `ActiveSubspaceBasis`: QR-orthonormalizes $W_1 \in \mathbb{R}^{D \times r}$, supports `update_subspace(...)`, `map_to_subspace(u)` (`"probit"` or `"affine"`), `evaluate`, `contract_gradient`, `gradient`, and block-diagonal `get_gram_matrix()`.

### 3.5 `surrogate.py` — Base Interface & Linear Basis Surrogate

- **`BaseSurrogate` (ABC):** Defines `evaluate`, `gradient`, `fit_initial`, `fit_step`, `compute_log_evidence`, `get_snapshot`, `compute_evidence`, plus class flags `supports_basis_expansion` and `is_normalized_density`.
- **`Surrogate(basis)` (`BasisSurrogate` alias):**
  - Fitting: `fit_initial` (`project` / `fit_mcmc`), `fit_step`, `fit_ridge`, `fit_lasso` (all supporting `_apply_soft_floor_and_weights(..., return_info=False)` via `clip_range`, `soft_scale`, `bulk_weight_gamma`, `bulk_weight_floor` and recording `_last_soft_floor_active` / `_last_y_floor`).
  - Basis evolution: `update_basis` (multi-index coefficient transfer + cache invalidation), `expand_basis` (supports structured bases, `MixedOrthonormalBasis`, and `ActiveSubspaceBasis`; raises `TypeError` for `SimplexLinearBasis` and `"custom"`), `expand_basis_adaptive`, and `prune_basis`.
  - Integration: `compute_interaction_tensor`, `compute_log_evidence(..., return_err=False, n_qmc_replicates=8, qmc_seed=42)` (recording `_last_max_surr_val` across integration nodes at zero extra cost), and `compute_evidence`.
  - Multi-fidelity wrapper (`_MultiFidelitySurrogate` / `_MultiFidelitySnapshot`): forwards `_last_max_surr_val`, `_last_soft_floor_active`, and `_last_y_floor` from the wrapped residual surrogate.

### 3.6 `flow.py` — Normalizing Flow Surrogate (`basilar[flow]`)

- **`FlowSurrogate(BaseSurrogate)`:** Sets `supports_basis_expansion = False`, `is_normalized_density = True`.
  - Architecture: `Logit(eps)` + `CouplingNSF` (`StandardNormal` base, SiLU residual blocks, optional `"lu"`/`"permutation"`/`"svd"` linear mixing; `PiecewiseRationalQuadraticCDF` for $D = 1$).
  - Training: `fit_initial` (`epochs_init=60`) and `fit_step` (`epochs_step=25`, warm-started `AdamW`, gradient norm clip `5.0`) via `_train_flow`, followed by analytical calibration of $c$ and optional weighted Ridge fitting of `residual_surrogate` in $z_{\text{box}}$-space.
  - Evaluation & Sampling: `log_prob`, `evaluate`, `gradient`, `sample`, `sample_and_log_prob`, `u_to_latent`, `latent_to_u_and_log_prob`, `evaluate_residual`, `compute_log_evidence`, `set_seed`, and `get_snapshot`.
  - Compatibility properties: `basis` (returns `residual_basis`), `alpha` (`residual_surrogate.alpha` or `[c]`), `J` (`residual_surrogate.J` or `1`).
- **`_FlowSnapshot`:** Picklable CPU state-dict snapshot with a process-local cache (`_SNAPSHOT_FLOW_CACHE`, capacity 16), enforcing single-threaded PyTorch inference in workers and implementing pure-NumPy/SciPy `latent_surrogate_gradient(z_unc)` for NeuTra HMC.

### 3.7 `proposal.py` — Proposals & Step-Size Adaptation

- **Boundary Utilities:** `reflect_boundaries(u)`, `apply_boundaries(u, boundaries=None)`, `boundary_reflecting_leapfrog(...)`.
- **`DualAveragingAdapter`:** Nesterov Dual Averaging (Hoffman & Gelman, 2014) with `gamma=0.15`, `t0=10.0`, `kappa=0.75`, `min_step=1e-5`, `max_step=0.5`, and $\mu = \log(\max(\epsilon_0, \text{min\_step}))$, exposing `update(accept_prob)` and `final_step_size()`.
- **`Proposal`:** Static single-walker kernels (`propose_hmc`, `propose_mala`, `propose_imh`, `propose_neutra_hmc`) and vectorized batch kernels (`propose_hmc_batched`, `propose_mala_batched`, `propose_neutra_hmc_batched`, `propose_imh_batched`) used in serial adaptation.

### 3.8 `parallel.py` — Parallel Execution & Optional MPI Backend

- **CPU Discovery:** `get_available_cpus()` checks `SLURM_CPUS_PER_TASK` and `os.sched_getaffinity(0)` before `os.cpu_count()`; `get_physical_cpu_count()` checks `psutil` and `/proc/cpuinfo`.
- **Local Multiprocessing (`create_mp_pool`):** Selects `forkserver` (fallback `spawn`) on Linux/Unix and `spawn` on Windows/macOS after a pre-flight `pickle.dumps` check; enforces single-threaded BLAS/OpenMP (`OMP/OPENBLAS/MKL/BLIS/VECLIB/NUMEXPR_NUM_THREADS=1`, `threadpoolctl.threadpool_limits(1)`) and single-threaded `torch`; caches `(log_likelihood, prior)` in `_WORKER_STATE`; runs `_warmup_worker` when `warmup=True`.
- **MPI Backend (`MPICommPool`, `pip install basilar[mpi]`):** SPMD master-worker pool over `MPI.COMM_WORLD` (or custom `comm`) with `is_master()`, `wait()`, `bcast_state(log_likelihood, prior, basis, alpha, surrogate_snapshot)`, and dynamic `MPI.ANY_SOURCE` task scheduling in `map()`.
- **Adapters:** `resolve_pool_size(pool, n_jobs=1)` and `pool_map(pool, func, items)` support `multiprocessing.Pool`, `MPICommPool`, `concurrent.futures.Executor`, and `schwimmbad.MPIPool`.

### 3.9 `sampler.py` — Adaptive & Production Orchestrator

*(See [SAMPLER_ARCHITECTURE.md](SAMPLER_ARCHITECTURE.md) for the end-to-end execution flowchart.)*

- **`Sampler(log_likelihood, basis=None, prior=None, lmbda=1e-6, output_directory=None, seed=None, surrogate=None, vectorized=False, low_fidelity_log_likelihood=None, low_fidelity_grad=None)`**: Initializes surrogate (wrapped in `_MultiFidelitySurrogate` when `low_fidelity_log_likelihood` is supplied so the surrogate fits only the smooth discrepancy $\delta = L_{\text{high}} - L_{\text{low}}$ while MH/evidence always use exact $L_{\text{high}}$), isolated RNG, `Prior(dim=dimension)` default, and per-instance logger.
- **`parallel_pool(n_jobs=1, warmup=True, backend="multiprocessing", comm=None)`**: Reusable pool context manager with graceful serial fallback on pickling/spawn failures.
- **`fit_surrogate(...)`**: Runs Phases 1–2, populating `self.history` entries (`iteration`, `samples`, `target_values`, `coefficients`, `log_evidence`, `mse`, `r2`, `r2_bulk`, `sigma_r`, `sigma_r_all`, `acceptance_rate`, `uniform_pool_size`, `basis_size`, `nnz_coefficients`, `beta`, plus `de_jump` for $k \ge 1$) and updating `tuned_step_size`, `tuned_proposal_std`, and `tuned_mass_diag`.
- **`assess_multimodality(samples=None, n_probe=512, barrier_points=17)`**: Zero-target-eval multimodality diagnostic returning `is_multimodal`, `n_modes`, `k_eff`, `min_separation`, `barrier_depth`, `score`, `recommended_de_prob`, and `modes`.
- **`sample_production(...)`**: Freezes the surrogate snapshot, runs `n_chains` independent chains (or lock-step DE-MC ensemble when `de_jump_prob > 0` / `"auto"`), logs `mcmc_diagnostics` ($\hat{R}$, ESS, IACT) when `n_chains > 1`, and records chain metadata for `estimate_evidence`.
- **`sample(..., num_steps=None, ...)`**: Unified workflow splitting `seed` into `(fit_seed, prod_seed)` and sharing one `parallel_pool` across both phases. Returns `self.history` if `num_steps is None`, else `(samples, target_values)`.
- **Saved Artifacts** (when `output_directory` is set):
  - *Adaptation:* `logger.log`, `history.pkl`, `evidence_trajectory.dat`, `run_summary.json` (including `final_r2_bulk` and `final_sigma_r`), `adaptation_diagnostics.png`, `adaptation_sample_trajectories.png` (top 10 highest-variance coordinates plotted when $D > 12$).
  - *Production:* `posterior_samples.dat`, `posterior_target_values.dat`, `corner_plot.png`, `production_sample_trajectory.png` (top 10 variance coordinates when $D > 12$).

### 3.10 `utils.py` & `postprocessing.py`

- **`utils.py`:** CoDa maps (`closure`, `alr`/`alr_inv`, `clr`/`clr_inv`, `default_ilr_basis`, `ilr`/`ilr_inv`); MCMC diagnostics (`autocovariance`, `integrated_autocorrelation_time`, `chain_aware_iact`, `gelman_rubin`, `split_r_hat`, `effective_sample_size`, `bulk_ess`, `tail_ess`, `mcmc_diagnostics` returning `r_hat`, `iact`, `ess`, `r_hat_split`, `ess_bulk`, `ess_tail`); importance-weight diagnostics (`weight_ess`, `fit_gpd_zhang_stephens`, `psis_smooth_log_weights`). `_split_chain_ess_1d` follows Vehtari et al. (2021) exactly with zero-variance-guarded FFT autocovariance scaling (`var_m / ac[0]`), terminal lag term `+ max(0, rho_hat[2 * k_stop])`, and `tau >= 1 / log10(max(S, 10))`. `_split_chains` and `mcmc_diagnostics` emit a `UserWarning` via `_warn_if_flattened_2d` when a likely flattened 2D `(n_samples, dim)` array is passed instead of `(n_chains, n_steps, dim)`.
- **`postprocessing.py`:** `save_results(history, filepath)`, `load_results(filepath)`, and `plot_results_1d(history, sampler, target_func=None, filepath=None, production_samples=None)` (4-panel figure: log-density, normalized physical/unit density via `np.trapezoid` and `np.gradient`, $\log Z^{(k)}$, and $R^2$ / acceptance rate).

---

## 4. Configuration & Options Reference

### `Prior`, `Prior.from_distributions` & `Prior.from_log_prior`

| Parameter | Default | Description |
| :--- | :--- | :--- |
| `dim` | *required* (`Prior`) | Parameter-space dimension $D$. |
| `names` | `None` | Parameter names (defaults to `["theta_0", ..., "theta_{D-1}"]`). |
| `prior_transforms`, `cdf_transforms`, `joint_transform` | `None` | 1D inverse-CDF/CDF callables or coupled `_JointGridPriorTransform` (identity if all `None`). |
| `boundaries` | `None` | `"reflective"` (default), `"periodic"`, bool, or per-axis sequence (also settable via `"boundary"` / `"periodic"` keys in `from_distributions` dicts). |
| `dist_configs` | *required* (`from_distributions`) | List of dicts or tuples (`"uniform"`/`"unif"`, `"normal"`/`"norm"`, `"beta"`, `"gamma"`, `"lognormal"`/`"lognorm"`, `"exponential"`/`"expon"`/`"exp"`, `"custom"`/`"log_prior"`/`"tabulated"`). |
| `log_prior`, `bounds`, `n_grid`, `interp`, `joint`, `max_grid_points` | *required*, *required*, `None`, `"linear"`, `False`, `2_000_000` | (`from_log_prior`) Separable 1D callable(s) (`n_grid=2048`) or coupled $D$-D callable (`joint=True`, `n_grid=128` in 2D / `64` in 3D+), interpolated with `"linear"` or `"pchip"`. |

### Bases & Active Subspaces (`basis.py`, `subspace.py`)

| Class / Function & Parameters | Default | Description |
| :--- | :--- | :--- |
| `OrthonormalBasis(..., index_type, q_norm, anisotropy_weights, max_interaction, max_terms, multi_indices)` | `"total_degree"`, `0.5`, `None`, `None`, `None`, `None` | Multi-index type (`"total_degree"`, `"tensor_product"`, `"additive"`, `"hyperbolic_cross"`, or `"custom"` via `multi_indices`). |
| `MixedOrthonormalBasis(dimension, families, ...)` / `.from_boundaries(dimension, max_degree, boundaries, ...)` | — | Per-axis orthonormal family (`"fourier"`, `"legendre"`, `"haar"`, `"walsh"`); `from_boundaries` assigns Fourier to periodic axes and Legendre to reflective axes. |
| `ActiveSubspaceBasis(..., max_degree, sub_basis_cls, sub_index_type, sub_q_norm, coord_map, center, scale, additive_residual, residual_degree, residual_basis_cls)` | `3`, `LegendreBasis`, `"hyperbolic_cross"`, `0.7`, `"probit"`, `0.5`, $1/\sqrt{12}$, `False`, `2`, `None` | Low-rank projected basis on $[0, 1]^r$ (`coord_map="probit"|"affine"`) with optional $O(D)$ additive residual. |
| `discover_active_subspace(..., rank, energy_threshold, method, grad_func, func, surrogate, n_slices, k_neighbors, lmbda, max_rank, n_grad_probes, fd_eps)` | `None`, `0.95`, `"auto"`, `None`, `None`, `None`, `10`, `None`, `1e-4`, `16`, `None`, `1e-6` | Subspace discovery (`"auto"` resolves `exact_grad` $\to$ `fd_grad` $\to$ `surrogate_grad` $\to$ `sir_phd`). |

### `Surrogate` & `FlowSurrogate` (`surrogate.py`, `flow.py`)

| Method / Class & Parameters | Default | Description |
| :--- | :--- | :--- |
| `Surrogate.fit_ridge(..., lmbda, weights, clip_range, soft_scale, bulk_weight_gamma, bulk_weight_floor, pool)` | `1e-6`, `None`, `None`, `1.0`, `0.0`, `0.1`, `None` | Weighted Gram-regularized Ridge with optional soft lower floor and bulk weighting. |
| `Surrogate.fit_lasso(..., lmbda_l1, lmbda_l2, weights, selection, n_lambdas, min_lambda_ratio, refit_ridge, prune, prune_tol, penalty_weights, ebic_gamma, clip_range, soft_scale, bulk_weight_gamma, bulk_weight_floor, pool)` | `None`, `1e-6`, `None`, `"loo"`, `20`, `1e-4`, `True`, `False`, `1e-8`, `None`, `0.5`, `None`, `1.0`, `0.0`, `0.1`, `None` | Elastic-Net CD/FISTA path selection (`"loo"`, `"ebic"`, `"kfold"`), debiased Ridge refit, optional basis pruning. |
| `Surrogate.prune_basis(tol, max_terms, preserve_downward_closed)` | `1e-8`, `None`, `False` | Drops inactive multi-indices while preserving $\mathbf{0}$ (and downward-closed ancestors if requested). |
| `Surrogate.expand_basis_adaptive(u_points, residuals, max_add, max_degree, max_interaction, top_dims, pool)` | `20`, `None`, `2`, `12`, `None` | Adds top OMP-ranked `reduced_margin` candidates. |
| `Surrogate.compute_log_evidence(method, n_quad, n_mc, sparse_level, return_err, n_qmc_replicates, qmc_seed)` | `"auto"`, `None`, `16384`, `None`, `False`, `8`, `42` | Surrogate integration (`"auto"`, `"exact"`, `"quadrature"`, `"sparse_grid"`, `"laplace_mc"`, `"mc"`, `"geometric"`) with optional Owen-scrambled QMC SE. |
| `FlowSurrogate(..., num_threads, seed, boundaries)` | *req*, ..., `1`, `None`, `None` | `Logit` + `CouplingNSF` (or `_MixedCircularTransform` with Circular RQS + `Uniform` base when `boundaries` includes `"periodic"`). |
| `SubspaceFlowSurrogate(dimension, W1, coord_map, center, scale, additive_residual, residual_degree, residual_lmbda, ...)` | *req*, *req*, `"probit"`, `0.5`, $1/\sqrt{12}$, `True`, `2`, `1e-2` | Low-rank $r$-D `FlowSurrogate` on `A(W1^T u)` + optional zero-mean additive `LegendreBasis` residual and 1D-tilted QMC evidence. |

### `Sampler` Initialization, Adaptation, Production & Evidence (`sampler.py`)

| Parameter | Default | Scope & Description |
| :--- | :--- | :--- |
| `log_likelihood`, `basis`, `prior`, `lmbda`, `output_directory`, `seed`, `surrogate`, `vectorized` | *req*, `None`, `None`, `1e-6`, `None`, `None`, `None`, `False` | (`__init__`) Core sampler setup; `vectorized=True` passes `(M, D)` batches directly to `log_likelihood` in serial batch evaluations. |
| `num_samples`, `max_iters` | *req*, `100` | (`fit_surrogate`/`sample`) Adaptation walker count $N$ and max iterations. |
| `method` | `"auto"` | Proposal kernel: `"auto"` (`"hybrid_flow"` for non-periodic `FlowSurrogate`, else `"hmc"`), `"hmc"`, `"mala"`, `"imh"`, `"neutra_hmc"`, `"hybrid_flow"`, `"surrogate_nuts"`, `"neutra_nuts"`. |
| `max_tree_depth`, `mass_matrix_type` | `"auto"`, `"diagonal"` | (`fit_surrogate`/`sample_production`/`sample`) NUTS max tree depth (`"auto"` or int in `[1, 10]`) and mass matrix type (`"diagonal"` or `"dense"`, capped at $D \le 64$; diagonal enforced for reflective `surrogate_nuts`). |
| `proposal_std`, `hmc_steps`, `step_size`, `mass_diag` | `0.02`, `10`, `0.01`, `None` | Initial MALA scale, HMC leapfrog steps, HMC step size, and diagonal mass matrix (defaults to `tuned_mass_diag` or $\mathbf{1}_D$). |
| `adapt_mass_matrix`, `jitter_steps`, `surrogate_clip_range`, `bulk_weight_gamma` | `False`, `False`, `500.0`, `0.0` | (`fit_surrogate`/`sample`, plus `jitter_steps` in `sample_production`) Opt-in diagonal mass adaptation, HMC / NeuTra HMC step-count jittering across serial & parallel paths, soft lower-floor range, and bulk-weighting decay rate. |
| `adapt_mcmc_steps` | `None` | (`fit_surrogate`/`sample`) MH transitions per adaptation iteration (`None` $\to$ `3` for `FlowSurrogate` with $D \ge 8$, else `1`). |
| `tau_Z`, `tau_alpha`, `tau_R2`, `patience_window`, `expansion_patience` | `1e-3`, `1e-3`, `0.95`, `5`, `5` | Convergence tolerances, consecutive-hit window, and low-$R^2$ basis-expansion trigger. |
| `residual_std_tol`, `loo_overfit_guard` | `None`, `True` | (`fit_surrogate`/`sample`) Optional scale-free $\hat{\sigma}_r$ convergence threshold in nats, and Blatman–Sudret LOO expansion overfitting guard (`1.02` tol; rolls back and halts after 2 consecutive rejections or $J \ge M - 1$). |
| `resample_uniform`, `resample_fraction`, `max_uniform_samples`, `uniform_pool_strategy`, `leverage_fraction` | `True`, `0.05`, `None`, `"hybrid"`, `0.75` | Anchor-pool refresh and pruning (`"hybrid"`, `"leverage"`, `"fifo"`, `"unbounded"`; `max_uniform_samples` defaults to $N$). |
| `anchor_acquisition`, `acquisition_gamma` | `"uniform"`, `0.25` | (`fit_surrogate`/`sample`) Anchor refresh strategy: `"uniform"` (default) or `"epistemic"` (reserves 20% uniform defense + greedy diverse log-space acquisition $\gamma(\tilde{L} - \max\tilde{L}) + \tfrac{1}{2}\log u_{\text{epist}}$). |
| `low_fidelity_log_likelihood`, `low_fidelity_grad` | `None`, `None` | (`__init__`) Optional fast low-fidelity approximation $L_{\text{low}}(\theta)$ (and optional $u$-space gradient $\nabla_u L_{\text{low}}(T(u))$, else central FD) so the surrogate models strictly $\delta = L_{\text{high}} - L_{\text{low}}$. |
| `fit_method`, `lmbda_l1`, `lasso_selection`, `prune_basis`, `prune_tol` | `"ridge"`, `None`, `"loo"`, `False`, `1e-8` | Coefficient solver (`"ridge"`, `"lasso"`, `"elastic_net"`), L1 path selection (`"loo"`, `"ebic"`, `"kfold"`), and basis pruning. |
| `expansion_strategy`, `expansion_max_add`, `expansion_max_interaction`, `max_basis_degree` | `"auto"`, `20`, `2`, `None` | Basis growth (`"auto"`, `"degree"`, `"adaptive"`, `"anisotropic_hc"`) and caps. |
| `adapt_subspace`, `subspace_method`, `subspace_update_interval` | `False`, `"auto"`, `5` | Periodic $W_1$ re-estimation on `ActiveSubspaceBasis`. |
| `initial_beta`, `tempering_iters`, `de_jump_prob` | `1.0`, `0`, `0.0` | (`fit_surrogate`/`sample`) Geometric inverse-temperature ramp and adaptation Red–Black DE-MC jump probability. |
| `num_steps`, `initial_state`, `n_chains`, `burn_in`, `thinning`, `tune`, `return_chains` | `None`, `None`, `None`, `0`, `1`, `True`/`False`, `False` | Production settings (`tune=True` default in `sample()`, `False` in `sample_production()`; `n_chains` defaults to `max(1, n_jobs)`). |
| `de_jump_prob` (prod) / `prod_de_jump_prob` (`sample`) | `0.0` | Production Red–Black DE-MC probability: `0.0` (independent chains), float in `(0, 1]`, or `"auto"` (via `assess_multimodality()`, requires `n_chains >= 3`). |
| `n_jobs`, `pool`, `seed` | `1`, `None`, `None` | Worker count (`-1` $\to$ `get_available_cpus()`), pre-existing pool (`multiprocessing.Pool`, `MPICommPool`, or `concurrent.futures.Executor`), and RNG seed. |
| `parallel_pool(n_jobs, warmup, backend, comm)` | `1`, `True`, `"multiprocessing"`, `None` | Pool context manager supporting `"multiprocessing"` and `"mpi"` (`pip install basilar[mpi]`). |
| `estimate_evidence(samples, target_values, method, surrogate_method, return_diagnostics, hpd_fraction, n_bridge_samples, n_is_samples, proposal_samples, proposal_target_values, proposal_log_prob, n_jobs, seed, pool, n_qmc_replicates, qmc_seed)` | `None`, `None`, `"ris"`, `"auto"`, `False`, `0.80`, `None`, `None`, `None`, `None`, `None`, `1`, `None`, `None`, `8`, `42` | Target evidence estimation (`"ris"`, `"psis_ris"`, `"truncated_ris"`/`"thm"`, `"bridge"`, `"forward_is"`, `"surrogate"`, `"auto"`), returning `(log_z, log_z_err)` or `(log_z, log_z_err, diagnostics)`. |

---

## 5. Known Limitations & Edge Cases

1. **High-Dimensional Correlated Priors:** Separable 1D analytical and tabulated priors scale as $O(D \cdot n_{\text{grid}})$, whereas coupled Rosenblatt grid priors (`Prior.from_log_prior(..., joint=True)`) scale exponentially in grid size (guarded by `max_grid_points=2_000_000`) and are intended for low dimensions ($D \le 3\text{–}4$). Higher-dimensional correlated priors should be absorbed into `log_likelihood` or implemented via a custom joint transform.
2. **Piecewise-Constant Basis Gradients:** `HaarBasis` and `WalshBasis` have zero analytical gradients almost everywhere ($\nabla_u \tilde{L} \equiv 0$), reducing HMC/MALA proposals to random walks in momentum/noise. Use smooth bases (`LegendreBasis`, `FourierBasis`, `MixedOrthonormalBasis`, `BSplineLinearBasis`) or `FlowSurrogate` for gradient-informed proposals.
3. **High-Dimensional Quadrature, Interaction Tensors & Bridge Overlap:** Tensor quadrature scales as $O(n_{\text{quad}}^D)$ and automatically switches to Fubini factorization, `laplace_mc`, or Sobol QMC for $D \ge 4$ or grids $> 65{,}536$ nodes. Explicit 3rd-order interaction tensors in `method="geometric"` are skipped for $J > 250$ due to $O(J^3)$ memory. Generic logit-normal `"bridge"` proposals can suffer reduced overlap in $D \gg 16$ unless paired with a `FlowSurrogate` or custom `proposal_log_prob`, whereas `"psis_ris"` scales accurately to $D \ge 256$.
4. **Heavy-Tailed Surrogate Overshoot in Plain RIS:** Plain `method="ris"` can exhibit infinite variance if $\tilde{L}(u) \gg L(u)$ in posterior tails. BASILAR automatically estimates Pareto $\hat{k}$ and warns when $\hat{k} \ge 0.7$; switch to `"psis_ris"`, `"truncated_ris"` (guaranteed finite variance, 0 extra evals), or `"bridge"` (bidirectional bounded variance).
5. **Active Subspace Sample Complexity & Probit Clipping:** Gradient-free `"sir_phd"` is subject to random-matrix signal-to-noise thresholds $\Omega(\sqrt{D/M})$ on dense subspaces; when $M \sim O(D)$ in $D \gg 100$ with steep quadratic ridges, `"fd_grad"` or `"exact_grad"` provides exact recovery. `ActiveSubspaceBasis(..., coord_map="probit")` clips extreme probabilities to $[10^{-7}, 1 - 10^{-7}]$ (zeroing the clipped derivative) and is strongly preferred over `"affine"` for dense projections.
6. **Early LASSO Pruning & Support Size:** Enabling `prune_basis=True` early in adaptation ($k = 1$) on dense targets with small $N$ can drop weak genuine terms; reserve `prune_basis=True` for sparse targets or larger $N$. In `lasso_path_select`, `"loo"` strongly penalizes supports with $|\mathcal{S}| \ge M - 1$.
7. **Simplex Triangulation Scaling:** `SimplexLinearBasis` initializes with the $2^D$ hypercube corners and evaluates to `0.0` outside the convex hull (`find_simplex == -1`), limiting it to low-dimensional unstructured domains.
8. **Unbounded Anchor Pool Growth:** Selecting `uniform_pool_strategy="unbounded"` disables capping at `max_uniform_samples`, causing $U_{\text{init}}$ and regression cost to grow linearly across iterations.
9. **Multiprocessing, Pickling & MPI:** Both local multiprocessing (`forkserver`/`spawn`) and `MPICommPool` require picklable `log_likelihood` and `prior` callables (module-level functions, not local `lambda`s); `parallel_pool()` falls back cleanly to serial execution on local pickling/spawn errors. For best production scaling, pick `n_chains` as a multiple of `n_jobs`, avoid oversubscribing physical cores on CPU-bound targets, and use `vectorized=True` (serial) for sub-millisecond analytic likelihoods where IPC dominates. MPI execution (`backend="mpi"`) requires `pip install basilar[mpi]` and `mpirun`/`srun` with worker ranks calling `pool.wait()`.
10. **Normalizing Flow Surrogates (`FlowSurrogate`):** Requires `pip install basilar[flow]`. Periodic priors require `FlowSurrogate(boundaries=...)` matching `prior.boundaries` to enable `neutra_hmc`, `hybrid_flow`, and `neutra_nuts` (otherwise `method="auto"` routes to $u$-space `hmc`). Extreme corner anchors can depress unweighted all-point `r2` due to the `Logit` Jacobian and one-sided deep-tail Huber loss; inspect `r2_bulk` and `sigma_r` instead. In $D \ge 16$, prefer `method="bridge"` over `"psis_ris"` or `"forward_is"` if $\hat{k} \ge 0.7$.
11. **Deeply Separated Multimodal Targets:** On targets with deep low-density valleys, local HMC/MALA adaptation walkers can become trapped in a single mode; combine annealed tempering (`initial_beta < 1`, `tempering_iters > 0`) and Red–Black DE-MC (`de_jump_prob > 0`, e.g., `0.15`–`0.25`) during adaptation, and use `de_jump_prob="auto"` (or a positive float, with `n_chains >= 3`) in production.