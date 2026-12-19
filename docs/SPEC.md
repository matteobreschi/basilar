# BASILAR Technical & Scientific Specification

**BASILAR** (**B**ayesian-**A**itchisonian **S**ampler and **I**ntegrator with **L**og-surrogate **A**daptive **R**egression) is a Python package for gradient-free, exact Bayesian posterior sampling, marginal likelihood (evidence) estimation, and compositional data analysis (CoDa). It maps arbitrary parameter spaces onto the unit uniform hypercube $[0, 1]^N$ via inverse-CDF prior transforms, constructs an adaptive basis-function, active-subspace, or normalizing-flow (`FlowSurrogate`, optionally extended with a flow-warped $z$-space Hilbert-space residual basis) surrogate of the log-likelihood, and uses analytical surrogate gradients or latent normalizing-flow maps to drive exact Metropolis-Hastings HMC, MALA, Latent-Space NeuTra HMC, or Independent MH chains. Marginal likelihoods are computed by integrating the surrogate (via exact closed-form, quadrature, Smolyak sparse grids, Fubini component factorization, tilted/Laplace QMC, or normalized flow density) and debiasing against the exact target using Reverse Importance Sampling (RIS), Pareto-Smoothed RIS (PSIS-RIS), Bounded Truncated RIS, Forward Importance Sampling, or optimal Meng-Wong Bridge Sampling.

---

## 1. Mathematical & Scientific Methodology

### 1.1 Implicit-Prior Unit Hypercube Formulation

Consider a Bayesian inference problem with physical parameters $\theta \in \Theta \subseteq \mathbb{R}^N$, separable prior $\pi(\theta) = \prod_{d=1}^N \pi_d(\theta_d)$, and log-likelihood $\mathcal{L}(\theta) = \log p(D \mid \theta)$.

Through the probability integral transform, each marginal prior is mapped bijectively from a uniform coordinate $u_d \in [0, 1]$ via its inverse cumulative distribution function (quantile function) $T_d = F_d^{-1}$:
$$\theta_d = T_d(u_d), \qquad F_d(\theta_d) = \int_{-\infty}^{\theta_d} \pi_d(t)\,dt = u_d.$$

Differentiating gives the differential change of variables (Jacobian):
$$du_d = \pi_d(\theta_d)\,d\theta_d \implies d\theta_d = \left|\frac{dT_d}{du_d}\right| du_d = \frac{1}{\pi_d(\theta_d)}\,du_d.$$

Under this reparameterization $u = (u_1, \dots, u_N) \in [0, 1]^N$:
1. **Implicit Uniform Prior**: The induced prior on $[0, 1]^N$ is identically uniform, $\pi(u) = \prod_{d=1}^N \pi_d(T_d(u_d))\left|\frac{dT_d}{du_d}\right| = 1$, with unit domain volume $\int_{[0,1]^N} du = 1$.
2. **Posterior Density in $u$-Space**: Defining the pulled-back log-likelihood $L(u) \equiv \mathcal{L}(T(u))$, the target posterior in $u$-space is
   $$p(u \mid D) = \frac{1}{Z}\,\exp\big(L(u)\big)\,\mathbf{1}_{[0,1]^N}(u).$$
   Physical-space posterior samples are obtained directly by pushing forward $u$-samples through $T$: $\theta^{(m)} = T(u^{(m)})$. For 1D density visualization (`postprocessing.plot_results_1d`), the physical density is recovered without evaluating $\pi(\theta)$ explicitly via the numerical Jacobian:
   $$p(\theta \mid D) = \frac{p(u \mid D)}{\left|\frac{dT}{du}\right|}.$$
3. **Marginal Likelihood (Evidence)**:
   $$Z = \int_\Theta \pi(\theta)\,e^{\mathcal{L}(\theta)}\,d\theta = \int_{[0,1]^N} e^{L(u)}\,du.$$

Because the prior is absorbed into $T$, all surrogate fitting, MCMC proposals, and evidence integrals operate solely on the unit hypercube $[0, 1]^N$ without ever needing an explicit prior PDF.

---

### 1.2 Surrogate Log-Density Expansion & Basis Spaces

The surrogate approximates $L(u)$ on $[0, 1]^N$ as a finite linear expansion over $J$ multivariate basis functions $\{\Phi_i\}_{i=0}^{J-1}$:
$$\tilde{L}(u; \alpha) = \sum_{i=0}^{J-1} \alpha_i\,\Phi_i(u) = \Phi(u)^\top \alpha,$$
with analytical gradient:
$$\nabla_u \tilde{L}(u; \alpha) = \sum_{i=0}^{J-1} \alpha_i\,\nabla_u \Phi_i(u) = \big(\nabla_u \Phi(u)\big)^\top \alpha.$$

#### 1.2.1 Structured Product Bases & Multi-Index Sets
For structured bases (`FourierBasis`, `LegendreBasis`, `HaarBasis`, `WalshBasis`, `BSplineLinearBasis`), each multivariate basis function is a product of 1D functions indexed by a multi-index $\boldsymbol{\nu}_i = (\nu_{i,1}, \dots, \nu_{i,N}) \in \mathbb{N}_0^N$:
$$\Phi_i(u) = \prod_{d=1}^N \phi_{\nu_{i,d}}(u_d), \qquad \frac{\partial \Phi_i(u)}{\partial u_j} = \phi'_{\nu_{i,j}}(u_j) \prod_{d \neq j} \phi_{\nu_{i,d}}(u_d).$$
The active multi-index set $\mathcal{I} \subset \mathbb{N}_0^N$ for maximum per-axis degree $p \ge 0$ is controlled by `index_type`:

- **`"total_degree"` (default)**: $\mathcal{I}_{\text{TD}} = \big\{\boldsymbol{\nu} \in \mathbb{N}_0^N : \sum_{d=1}^N \nu_d \le p\big\}$ with $J = \binom{N+p}{p}$, capturing all interactions up to total degree $p$.
- **`"tensor_product"`**: $\mathcal{I}_{\text{TP}} = \{0, \dots, p\}^N$ with $J = (p+1)^N$, capturing all coordinate combinations up to degree $p$ along each axis. Essential for non-unit-zero bases such as `BSplineLinearBasis` in $N \ge 2$ when full corner support across $[0, 1]^N$ is required.
- **`"additive"`**: $\mathcal{I}_{\text{add}} = \big\{\boldsymbol{\nu} \in \mathbb{N}_0^N : \|\boldsymbol{\nu}\|_0 \le 1,\; \sum_{d=1}^N \nu_d \le p\big\}$ with $J = 1 + Np$, restricting $\mathcal{I}$ to the constant mode $\mathbf{0}$ and univariate terms along each axis ($\phi_0 \equiv 1$ elsewhere for orthonormal bases):
  $$\tilde{L}(u; \alpha) = \alpha_0 + \sum_{d=1}^N \sum_{k=1}^p \alpha_{d,k}\,\phi_k(u_d).$$
  This $O(N)$ basis size scales cleanly to high dimensions ($N \gg 10$): any unmodeled cross-dimension couplings remain exact in the Metropolis-Hastings acceptance step and in RIS/PSIS-RIS/bridge evidence correction.
- **`"hyperbolic_cross"` (Anisotropic Weighted $q$-Norm)**: Blatman–Sudret hyperbolic-cross index set controlled by `q_norm` $q \in (0, 1]$ (default `0.5`), positive per-coordinate `anisotropy_weights` $w \in \mathbb{R}_{>0}^N$ (default $\mathbf{1}$), optional `max_interaction` $s_{\max}$, and optional `max_terms`:
  $$\mathcal{I}_{\text{HC}} = \left\{\boldsymbol{\nu} \in \mathbb{N}_0^N : \left(\sum_{d=1}^N (w_d\,\nu_d)^q\right)^{1/q} \le p,\; \|\boldsymbol{\nu}\|_0 \le s_{\max}\right\}.$$
  Generated non-recursively via interaction-order-first branch-and-bound sorted by ascending $w_d$ (avoiding Python recursion limits for $N \gg 100$, with an automatic `200,000`-term guard when `max_terms=None`). Setting $q = 1, w = \mathbf{1}$ recovers `"total_degree"`; setting $s_{\max} = 1$ recovers `"additive"`. Decreasing $q$ prunes high-order cross-interactions while retaining high univariate degrees, and weights $w_d$ focus polynomial capacity on sensitive coordinates via Sobol variance energies $E_d = \sum_{j : \nu_{j,d}>0} \alpha_j^2$:
  $$w_d = w_{\max} - (w_{\max} - w_{\min})\,\sqrt{\frac{E_d}{\max_k E_k}}, \qquad w_d \in [0.5, 4.0].$$
- **`"custom"` (Adaptive Sparse & Reduced Margin)**: Arbitrary user- or solver-supplied multi-index matrix passed via `multi_indices=...` (validated, deduplicated, and canonically sorted). `reduced_margin` grows $\mathcal{I}$ greedily along downward-closed admissible forward neighbors:
  $$\mathcal{M}^+(\mathcal{I}) = \big\{\boldsymbol{\mu} = \boldsymbol{\nu} + e_d \notin \mathcal{I} : \boldsymbol{\nu} \in \mathcal{I},\; \|\boldsymbol{\mu}\|_0 \le s_{\max},\; \mu_d \le p_{\max},\; \forall d' \text{ with } \mu_{d'} > 0,\; \boldsymbol{\mu} - e_{d'} \in \mathcal{I}\big\}.$$
  Candidate coordinates are ranked by combining Sobol energy $E_d$ with $O(MN)$ vectorized marginal residual correlations $\max_{k \in \{1,2\}} |\langle \phi_k(u_{:,d}), r\rangle| / (\|\phi_k(u_{:,d})\|_2 \|r\|_2)$, and candidates in $\mathcal{M}^+(\mathcal{I})$ are ranked by orthogonal matching pursuit (OMP) correlation $|\langle \Phi_c, r\rangle| / (\|\Phi_c\|_2 \|r\|_2)$.

Multi-indices are canonically ordered deterministically by total degree then lexicographical tuple, $(\sum_{d=1}^N \nu_d,\, \boldsymbol{\nu})$, ensuring $\boldsymbol{\nu}_0 = (0, \dots, 0)$ is always first (for `"additive"`, degree $k = 1 \dots p$ iterates outer and reverse coordinate $d = N-1 \dots 0$ inner to match exact lexicographical order). For unit-constant-zero orthonormal bases (`LegendreBasis`, `FourierBasis`, `HaarBasis`, `WalshBasis` where $\phi_0 \equiv 1, \phi_0' \equiv 0$), `evaluate()` and `contract_gradient()` group nonzero terms by support size $s \in \{0, 1, 2, \dots\}$ and evaluate 1D functions only on active coordinates, achieving $O(M \cdot \operatorname{nnz}(\mathcal{I}))$ time and $O(MN)$ gradient memory without materializing $(M, J, N)$ tensors.

#### 1.2.2 Active Subspaces (`ActiveSubspaceBasis` & `discover_active_subspace`)
For problems in $N \gg 100$ governed by rotated or low-rank linear combinations of coordinates, `ActiveSubspaceBasis` (`index_type="active_subspace"`) pairs an orthonormal projection matrix $W_1 \in \mathbb{R}^{N \times r}$ ($W_1^\top W_1 = I_r$, $r \ll N$) with a low-dimensional `sub_basis` on $[0, 1]^r$ and an optional $O(N)$ additive residual (`additive_residual=True`, omitting the duplicate constant mode):
$$\tilde{L}(u; \alpha) = \sum_{j=0}^{J_{\text{sub}}-1} \alpha_j^{\text{sub}}\,\Phi_j^{\text{sub}}\!\big(A(W_1^\top u)\big) + \sum_{d=1}^N \sum_{k=1}^{p_{\text{res}}} \alpha_{d,k}^{\text{res}}\,\phi_k(u_d).$$
Two coordinate maps $A : \mathbb{R}^r \to [0, 1]^r$ are supported:
- **`coord_map="probit"` (default)**: Under $u \sim \mathcal{U}([0, 1]^N)$, the central limit theorem makes $w_k^\top (u - \mu)$ nearly Gaussian with mean $0$ and standard deviation $\sigma_k = 1/\sqrt{12}$. Setting
  $$A_k(u) = \operatorname{clip}\!\left(\Phi_{\mathcal{N}}\!\left(\frac{w_k^\top (u - \mu_k)}{\sigma_k}\right),\, 10^{-7},\, 1 - 10^{-7}\right)$$
  keeps $A(W_1^\top u)$ nearly uniform on $[0, 1]^r$ for any $N \ge 1$ and asymptotically preserves basis orthonormality ($G_{\text{sub}} \approx I$).
- **`coord_map="affine"`**: Maps $z_{\text{raw}, k} = w_k^\top u$ linearly between exact hypercube zonotope bounds $z_{\min,k} = \sum_d \min(W_{1,dk}, 0)$ and $z_{\max,k} = \sum_d \max(W_{1,dk}, 0)$: $A_k(u) = \operatorname{clip}\big((z_{\text{raw},k} - z_{\min,k})/(z_{\max,k} - z_{\min,k}), 0, 1\big)$. Recommended only for sparse/axis-aligned $W_1$ (for dense vectors in $N \gg 100$, zonotope width scales as $\|w_k\|_1 \sim \sqrt{N}$ while standard deviation remains $1/\sqrt{12}$, compressing mass into a narrow strip).

`discover_active_subspace` provides five estimators for $W_1$ and automatic rank selection ($r$ chosen either explicitly or as the smallest $r \le r_{\max}$ capturing `energy_threshold` of cumulative spectral energy):
1. **`"sir_phd"`** (default for `method="auto"` when only $(U, y)$ are given — *0 extra target calls*): Combines Sliced Inverse Regression (SIR, $M_{\text{SIR}} = 12\sum_{h=1}^H \frac{n_h}{M}(\bar{u}_h - \bar{u})(\bar{u}_h - \bar{u})^\top$, capturing odd/monotonic variation) with Principal Hessian Directions (PHD, $M_{\text{PHD}} = \frac{12}{M} X^\top \operatorname{diag}(y_z) X$, capturing even/quadratic ridges), weighted by excess above their Marchenko–Pastur noise edges ($\text{MP}_{\text{SIR}} = (\sqrt{H-1}+\sqrt{N})^2/M$, $\text{MP}_{\text{PHD}} = 2\sqrt{N/M} + N/M$). When $M < N$ or $N > 512$, an $O(M^2 N)$ QR projection onto the row-span of $X$ avoids $N \times N$ matrices.
2. **`"fd_grad"`** (auto-selected when scalar `func` is supplied): Computes forward finite-difference gradients `(func(u0 + eps * e_d) - func(u0)) / eps` at `n_grad_probes` points (at cost $n_{\text{probes}} \cdot (N + 1)$ target calls) and extracts top right singular vectors via SVD.
3. **`"local_linear"`** (*0 extra target calls*): Constantine's local linear regression gradient estimator on $k$-nearest neighbors around up to $256$ anchors, using the dual Woodbury solve $(X_{\text{loc}} X_{\text{loc}}^\top + \lambda I_k)^{-1} y_{\text{loc}}$ when $k < N$.
4. **`"surrogate_grad"`** (*0 extra target calls*): SVD of `surrogate.gradient(u_samples) / sqrt(M)`.
5. **`"exact_grad"`** (auto-selected when vectorized `grad_func` is supplied): SVD of `grad_func(u_samples) / sqrt(M)`.

#### 1.2.3 Unstructured Simplex Linear Basis (`SimplexLinearBasis`)
For `SimplexLinearBasis`, `index_type` is set to `"simplex"` and basis functions $\{\Phi_i\}_{i=0}^{J-1}$ are indexed by node IDs `np.arange(len(nodes))[:, None]` representing continuous piecewise-linear barycentric hat functions on a `scipy.spatial.Delaunay` triangulation of $[0, 1]^N$ initialized with the $2^N$ hypercube corners. Nodes can be added dynamically via `add_node()`/`add_nodes()`; points outside the convex hull evaluate to `0` (`find_simplex == -1`), gradients are piecewise constant inside each simplex, and both the Gram matrix $G$ and 3rd-order interaction tensor $T$ are integrated analytically over all simplices.

#### 1.2.4 Normalizing Flow Surrogate & Flow-Warped Residual Basis (`FlowSurrogate`)
For strongly coupled, curved, or multimodal targets, `FlowSurrogate` (`flow.py`, requiring optional `pip install basilar[flow]` with `torch` and `glasflow`) models the normalized posterior density $q_\phi(u) \approx p(u \mid D)$ directly on $(0, 1)^N$ in double precision (`float64` default):
- **Bijective Architecture**: Composes a `Logit(temperature=1.0, eps=1e-7)` boundary bijection $(0, 1)^N \leftrightarrow \mathbb{R}^N$ with `glasflow.flows.CouplingNSF` (`n_transforms=4`, `n_neurons=32`, `n_blocks_per_transform=2`, `num_bins=6`, `linear_transform="lu"`, `tail_type="linear"`, `tail_bound=5.0`, `StandardNormal` base; 1D uses `PiecewiseRationalQuadraticCDF` splines directly). Forward mapping $u \mapsto z_{\text{unc}} = f_{\text{flow}}(u) \in \mathbb{R}^N$ yields exact normalized log-density:
  $$\log q_\phi(u) = \log \mathcal{N}(z_{\text{unc}}; 0, I_N) + \log\left|\det \frac{\partial f_{\text{flow}}(u)}{\partial u}\right|, \qquad \int_{[0, 1]^N} q_\phi(u)\,du = 1.$$
- **Shift-Invariant Hybrid Training (`_train_flow`)**: Centers log-likelihood values around $y_{\text{ref}} = \max_m y_m$ via trainable scalar offset $c_\delta$ ($c = y_{\text{ref}} + c_\delta \approx \log Z$). On bulk points ($y_m - y_{\text{ref}} \ge -\text{tail\_clip\_nats}$, or top 15%), minimizes temperature-weighted Huber loss on $\log q_\phi(u) + c_\delta - y_{\text{cent}}$; on deep-tail points, enforces a one-sided excess penalty $\frac{1}{2}\operatorname{ReLU}(\text{pred} - \text{tail\_floor})^2$. Combined with gentle IS weighting at $k=0$ or filtered forward-KL MLE (`kl_weight=0.10`, `lr=5e-3`) on active MCMC draws, `c` is analytically calibrated over bulk residuals after each optimization stage.
- **Optional Flow-Warped $z$-Space Residual Basis (`residual_basis`)**: Pulling the target back into the flow's uniform latent hypercube $z_{\text{box}}(u) = \Phi_{\mathcal{N}}(z_{\text{unc}}(u)) \in (0, 1)^N$, an optional orthogonal `Basis` residual surrogate $\tilde{L}_{\text{res}}(z_{\text{box}}; \alpha)$ is fitted via weighted Ridge (`residual_lmbda=1.0`) to symmetrically clipped bulk discrepancies $[c_\delta - 6, c_\delta + 6]$ while anchoring out-of-bulk boundary/tail samples back to constant $c$:
  $$\tilde{L}(u) = \log q_\phi(u) + \tilde{L}_{\text{res}}\big(z_{\text{box}}(u)\big), \qquad \tilde{Z} = \int_{[0, 1]^N} e^{\tilde{L}(u)}\,du = \int_{[0, 1]^N} e^{\tilde{L}_{\text{res}}(z_{\text{box}})}\,dz_{\text{box}}.$$
  This retains deterministic 1D/Fubini evidence quadrature in warped $z_{\text{box}}$-space (`compute_log_evidence()`), while pure `FlowSurrogate` (`residual_basis=None`) has exact surrogate normalization $\log \tilde{Z} \equiv 0$ (and reports `c` as its adaptive convergence monitor).

---

### 1.3 Coefficient Estimation, Regularization & Informative Pool Pruning

Let $G \in \mathbb{R}^{J \times J}$ denote the exact $L^2([0, 1]^N)$ Gram matrix:
$$G_{ij} = \int_{[0, 1]^N} \Phi_i(u)\,\Phi_j(u)\,du.$$
For orthonormal bases, $G = I_J$; for `BSplineLinearBasis`, $G = \bigotimes_{d=1}^N G_{\text{1D}}$ is the tensor product of the tridiagonal 1D hat-function Gram matrix; for `SimplexLinearBasis`, $G$ is assembled analytically over all Delaunay simplices; for `ActiveSubspaceBasis`, $G = \operatorname{block\_diag}(G_{\text{sub}}, G_{\text{res}})$ (treating the probit-mapped subspace coordinates and additive residual blockwise).

#### Initial Projection (`Surrogate.project` / `fit_mcmc`)
At iteration $k=0$, given $N$ i.i.d. uniform samples $u_m \sim \mathcal{U}([0, 1]^N)$ and exact evaluations $y_m = L(u_m)$, the $L^2$ projection $\min_\alpha \int_{[0,1]^N} (L(u) - \Phi(u)^\top \alpha)^2\,du$ satisfies $\int \Phi_i(u)\,L(u)\,du = \sum_j G_{ij}\alpha_j$. Approximating the integral by Monte Carlo gives:
$$G\,\alpha^{(0)} = \frac{1}{N} \sum_{m=1}^N y_m\,\Phi(u_m).$$

#### Gram-Regularized Ridge Regression (`Surrogate.fit_ridge`)
During adaptation ($k \ge 1$), MCMC walkers concentrate in high-density modes while uniform anchor points cover the tails and boundaries. Given the combined design matrix $\Phi \in \mathbb{R}^{M \times J}$, target vector $y \in \mathbb{R}^M$, optional importance weights $W = \operatorname{diag}(w_1, \dots, w_M)$, and regularization $\lambda > 0$, `fit_ridge` minimizes the $L^2([0, 1]^N)$-regularized objective:
$$\min_{\alpha \in \mathbb{R}^J} \left\{ \sum_{m=1}^M w_m \big(y_m - \Phi(u_m)^\top \alpha\big)^2 + \lambda\,\alpha^\top G\,\alpha \right\},$$
whose unique solution satisfies the normal equations:
$$\big(\Phi^\top W \Phi + \lambda G\big)\,\alpha = \Phi^\top W y.$$
Using the Gram penalty $\lambda \alpha^\top G \alpha = \lambda \|\tilde{L}\|_{L^2([0,1]^N)}^2$ instead of $\lambda \|\alpha\|_2^2$ ensures coordinate-invariant regularization across both orthonormal and non-orthonormal bases.

#### Sparse L1 / Elastic-Net Fitting & Support Pruning (`Surrogate.fit_lasso` / `prune_basis`)
For high-dimensional or over-complete candidate sets ($J \gg M$), `fit_lasso` minimizes the Elastic-Net objective with unpenalized constant mode ($\mathcal{U} = \{j : \boldsymbol{\nu}_j = \mathbf{0}\}$, $\mathcal{P} = \{0,\dots,J-1\} \setminus \mathcal{U}$, $M_{\text{eff}} = \sum_m w_m$):
$$\min_{\alpha \in \mathbb{R}^J} \left\{ \frac{1}{2 M_{\text{eff}}} \sum_{m=1}^M w_m \big(y_m - \Phi(u_m)^\top \alpha\big)^2 + \lambda_1 \sum_{j \in \mathcal{P}} \gamma_j |\alpha_j| + \frac{\lambda_2}{2} \alpha_{\mathcal{P}}^\top G_{\mathcal{P}} \alpha_{\mathcal{P}} \right\},$$
dispatching automatically based on $G$:
- **Orthonormal / diagonal $G$ (`coordinate_descent_elastic_net`)**: Warm-started active-set cyclic coordinate descent (precomputing $\Phi^\top W \Phi / M_{\text{eff}}$ when $J \le 2000$ and maintaining residual updates in $O(M)$ per coordinate when $J > 2000$).
- **General non-diagonal $G$ (`fista_elastic_net_gram`)**: Nesterov accelerated proximal gradient (FISTA) with adaptive gradient restart and power-iteration Lipschitz step sizing (used e.g. for `BSplineLinearBasis`).

When `lmbda_l1=None`, a log-spaced path from $\lambda_{\max}$ down to `min_lambda_ratio * lambda_max` is swept, unique active supports $\mathcal{S} = \{j : |\alpha_j| > 10^{-12}\} \cup \mathcal{U}$ are deduplicated, and the best support is chosen using one of three criteria:
- **`"loo"` (default)**: Blatman–Sudret corrected analytical Leave-One-Out error on the debiased ridge refit over $\mathcal{S}$ ($P = |\mathcal{S}| < M - 1$, with leverage $h_m = w_m \Phi_{\mathcal{S},m}^\top (\Phi_{\mathcal{S}}^\top W \Phi_{\mathcal{S}} + \lambda_2 G_{\mathcal{S}})^{-1} \Phi_{\mathcal{S},m}$):
  $$\varepsilon_{\text{LOO}}^2 = \frac{1}{M_{\text{eff}}}\sum_{m=1}^M w_m \left(\frac{y_m - \hat{y}_m}{1 - \min(h_m, 0.999)}\right)^2 \cdot \frac{M}{M - P}\left(1 + \frac{P}{M}\right).$$
- **`"ebic"`**: Extended BIC $M\log(\max(\text{MSE}_w, 10^{-30})) + P(\log M + 2\gamma\log J)$ (consistent when $J \gg M$, controlled by `ebic_gamma=0.5`).
- **`"kfold"`**: Deterministic interleaved 5-fold cross-validation MSE on the debiased ridge refit.

By default (`refit_ridge=True`), coefficients on $\mathcal{S}$ are refitted via weighted Ridge regression (`_solve_weighted_ridge_subset`) to eliminate L1 shrinkage bias before computing gradients or RIS weights. Setting `prune=True` (or calling `prune_basis(tol=..., max_terms=..., preserve_downward_closed=...)`) removes zeroed terms ($|\alpha_j| \le \text{tol}$, always retaining $\mathbf{0}$) from `basis.multi_indices`.

#### Bounded Informative Uniform Pool (`Sampler._prune_uniform_pool`)
To prevent linear growth of the uniform anchor pool $(U_{\text{init}}, y_{\text{init}})$ while preserving global conditioning as MCMC walkers concentrate in modes, `fit_surrogate` caps `len(U_init)` at `max_uniform_samples` (default $N$, maintaining a $1:1$ uniform-to-MCMC ratio). After appending $m_{\text{new}} = \max(\lfloor N \cdot \text{resample\_fraction} \rfloor, 1)$ fresh uniform points at iteration $k$, `_prune_uniform_pool` applies one of four strategies (`uniform_pool_strategy`):

- **`"hybrid"` (default)** & **`"leverage"`**:
  1. Compute the combined-pool empirical Gram matrix (via `cho_factor`/`cho_solve`, falling back to `np.linalg.solve` or `pinv`):
     $$A = \Phi_{\text{init}}^\top \Phi_{\text{init}} + \Phi_{\text{mcmc}}^\top \Phi_{\text{mcmc}} + \lambda G.$$
  2. Compute the **combined-pool ridge leverage score** of each uniform candidate $u_m \in U_{\text{init}}$:
     $$h_m = \Phi(u_m)^\top A^{-1} \Phi(u_m) \in [0, 1).$$
     By the matrix determinant lemma, $\det(A - \phi_m\phi_m^\top) = \det(A)(1 - h_m)$, so retaining the highest-$h_m$ points is the first-order **D-optimal design** maximizing $\log\det(A)$.
  3. `"leverage"` keeps the `max_uniform_samples` points with highest $h_m$. `"hybrid"` reserves $n_{\text{lev}} = \operatorname{round}(\text{leverage\_fraction} \cdot M_{\max})$ slots (default $75\%$) for top-$h_m$ points and allocates the remaining $M_{\max} - n_{\text{lev}}$ slots ($25\%$) to the candidates with largest absolute surrogate residuals $|y_m - \Phi(u_m)^\top \alpha^{(k-1)}|$.
- **`"fifo"`**: Sliding window retaining the most recent `max_uniform_samples` uniform draws.
- **`"unbounded"`**: Retains all accumulated uniform points without pruning (legacy behavior).

---

### 1.4 Exact Surrogate-Driven MCMC Kernels

Because the Metropolis-Hastings (MH) acceptance step always evaluates the **exact** target $L(u')$, surrogate errors only affect proposal efficiency (acceptance rate), never the stationary distribution $p(u \mid D) \propto e^{L(u)}$.

#### Boundary-Aware Hamiltonian Monte Carlo (`method="hmc"`)
Each parameter dimension $d \in \{1, \dots, N\}$ carries a boundary condition specified on the `Prior` (`boundaries` argument or `"boundary": "reflective" | "periodic"` / `"periodic": True | False` in `Prior.from_distributions` dictionaries), defaulting to `"reflective"`.

Define the surrogate Hamiltonian on phase space $(u, p) \in [0, 1]^N \times \mathbb{R}^N$ with diagonal mass matrix $M = \operatorname{diag}(m_1, \dots, m_N)$:
$$H(u, p) = U(u) + K(p), \qquad U(u) = -\tilde{L}(u; \alpha), \qquad K(p) = \frac{1}{2}\sum_{d=1}^N \frac{p_d^2}{m_d}.$$
Given current state $u$, a proposal $(u', p')$ is generated by:
1. Sampling momentum $p \sim \mathcal{N}(0, M)$ and computing $K_{\text{curr}} = K(p)$.
2. Executing $L_{\text{hmc}}$ leapfrog steps of size $\epsilon$ (`boundary_reflecting_leapfrog`):
   - Initial half-kick: $p \leftarrow p + \frac{\epsilon}{2} \nabla_u \tilde{L}(u)$.
   - For $s = 1, \dots, L_{\text{hmc}}$:
     - Drift: $u \leftarrow u + \epsilon\,M^{-1} p$.
     - Per-dimension boundary handling on $[0, 1]^N$:
       - **Reflective**: while $u_d < 0$ or $u_d > 1$, reflect $u_d \leftarrow -u_d$ (if $u_d < 0$) or $u_d \leftarrow 2 - u_d$ (if $u_d > 1$) and negate momentum $p_d \leftarrow -p_d$.
       - **Periodic**: wrap on the unit circle $u_d \leftarrow u_d \bmod 1$ while preserving momentum $p_d$ unchanged.
     - If $s < L_{\text{hmc}}$, full kick: $p \leftarrow p + \epsilon \nabla_u \tilde{L}(u)$.
   - Final half-kick: $p' \leftarrow p + \frac{\epsilon}{2} \nabla_u \tilde{L}(u')$.
3. Because leapfrog with specular reflection and/or torus wrapping is symplectic (Jacobian determinant $= 1$) and time-reversible under $(u, p) \mapsto (u', -p')$, the exact MH acceptance probability for the true target $L$ is:
   $$\alpha_{\text{MH}}(u \to u') = \min\!\Big(1, \exp\!\big[(L(u') - L(u)) - (K(p') - K_{\text{curr}})\big]\Big).$$

#### Boundary-Aware MALA (`method="mala"`)
With step variance $2\tau = \sigma_{\text{prop}}^2$, the surrogate-preconditioned Langevin proposal is:
$$\tilde{u}' = u + \tau\,\nabla_u \tilde{L}(u) + \sqrt{2\tau}\,\xi, \qquad \xi \sim \mathcal{N}(0, I_N).$$
- If any **reflective** coordinate leaves $[0, 1]$, the proposal is rejected immediately ($\log q(u \mid u') = -\infty$, skipping likelihood evaluation), preserving exact detailed balance without boundary pile-up.
- Each **periodic** coordinate wraps modulo $1$: $u'_d = \tilde{u}'_d \bmod 1$, and contributes the truncated wrapped-normal log-transition density $\log \sum_{k = -k_{\max}}^{k_{\max}} \exp\!\big(-(\delta_d + k)^2 / (4\tau)\big)$ with $k_{\max} = \max(3, \lceil 6\sqrt{2\tau}\rceil)$ and $\delta_d = ((b_d - a_d - \tau g_d(a) + \tfrac{1}{2}) \bmod 1) - \tfrac{1}{2}$, while reflective coordinates contribute $-\frac{1}{4\tau}(b_d - a_d - \tau g_d(a))^2$.
- The exact MH acceptance probability is:
  $$\alpha_{\text{MH}}(u \to u') = \min\!\Big(1, \exp\!\big[(L(u') - L(u)) + \log q(u \mid u') - \log q(u' \mid u)\big]\Big).$$

#### Flow-Specific Kernels (`imh`, `neutra_hmc`, `hybrid_flow`)
When `surrogate` is a `FlowSurrogate`:
- **Independent Metropolis-Hastings (`method="imh"`)**: Draws global proposals $u' \sim q_\phi$ via `sample_and_log_prob`, enabling direct jumps between disconnected modes with exact MH ratio:
  $$\alpha_{\text{MH}}(u \to u') = \min\!\Big(1, \exp\!\big[(L(u') - \log q_\phi(u')) - (L(u) - \log q_\phi(u))\big]\Big).$$
- **Latent-Space NeuTra HMC (`method="neutra_hmc"`)**: Maps $u \mapsto z_{\text{unc}} = f_{\text{flow}}(u) \in \mathbb{R}^N$ and integrates Hamiltonian leapfrog trajectories in unconstrained Gaussian latent space with zero PyTorch autograd calls inside the leapfrog loop, using the exact pure-NumPy/SciPy surrogate gradient:
  $$\nabla_{z_{\text{unc}}} \tilde{L}_Z(z_{\text{unc}}) = -z_{\text{unc}} + \phi_{\mathcal{N}}(z_{\text{unc}}) \odot \nabla_{z_{\text{box}}} \tilde{L}_{\text{res}}\big(\Phi_{\mathcal{N}}(z_{\text{unc}})\big).$$
  After $L_{\text{hmc}}$ steps, $z'_{\text{unc}}$ is mapped back via $u' = f_{\text{flow}}^{-1}(z'_{\text{unc}})$ and accepted with exact MH ratio incorporating the base density $p_0(z_{\text{unc}}) = \mathcal{N}(z_{\text{unc}}; 0, I_N)$ and flow Jacobian:
  $$\alpha_{\text{MH}} = \min\!\Big(1, \exp\!\big[(L(u') - \log q_\phi(u') + \log p_0(z'_{\text{unc}})) - (L(u) - \log q_\phi(u) + \log p_0(z_{\text{unc}})) - (K(p') - K(p))\big]\Big).$$
  (Requires non-periodic priors; raises `ValueError` if `prior.is_periodic` is `True`.)
- **Hybrid Flow Kernel (`method="hybrid_flow"`, default for `method="auto"` on non-periodic `FlowSurrogate`)**: Randomly mixes $80\%$ `neutra_hmc` local geometry-straightened trajectories with $20\%$ `imh` global mode-hopping proposals. On periodic priors, `method="auto"` selects $u$-space `hmc`.
- **Batched Adaptation Proposals**: During serial `fit_surrogate` (`n_jobs=1`), `FlowSurrogate` uses `propose_hmc_batched`, `propose_neutra_hmc_batched`, and `propose_imh_batched` to amortize PyTorch calls across all $N$ walkers.

---

### 1.5 Adaptive Surrogate Sampler (`Sampler.fit_surrogate` & `sample_production`)

The end-to-end sampler workflow proceeds in two phases:

1. **Initialization ($k = 0$)**:
   - Draw $U^{(0)} \sim \mathcal{U}([0, 1]^N)^{N \times d}$ and evaluate $y^{(0)} = L(U^{(0)})$.
   - Set $U_{\text{init}} = U^{(0)}$, $y_{\text{init}} = y^{(0)}$, and project $\alpha^{(0)}$ via `surrogate.project(U^{(0)}, y^{(0)})`.
2. **Adaptation Loop ($k = 1, \dots, k_{\max}$)**:
   - **Step 1 (MCMC Evolution & Optional Global Exploration)**: At each iteration $k$, optionally compute a geometric inverse temperature $\beta_k = \beta_0^{1 - (k-1)/K_{\mathrm{temp}}}$ when `tempering_iters > 0` and $k \le K_{\mathrm{temp}}$ (else $\beta_k = 1.0$). With probability `de_jump_prob` (when $N \ge 3$), replace the local step with a symmetric Differential-Evolution MCMC (DE-MC) global mode-jumping step (`Sampler._de_mc_step`, alternating stretch jumps $\gamma = 2.38/\sqrt{2d}$ and full mode swaps $\gamma = 1.0$, Ter Braak 2006) respecting reflective/periodic boundaries and exact (tempered) MH acceptance. Otherwise, advance each of the $N$ walkers $u_m^{(k-1)} \to u_m^{(k)}$ by `adapt_mcmc_steps` MH steps (default `1`; defaults to `3` when `is_normalized_density=True` and $N \ge 8$), scaling surrogate gradients and MH target differences by $\beta_k$ while always storing untempered exact $y_m = L(u_m)$ for regression and reusing $y_m^{(k-1)}$.
   - **Step 2 (Uniform Refresh & Pruning)**: If `resample_uniform=True`, draw $m_{\text{new}}$ fresh uniform points, evaluate $L$, append to $(U_{\text{init}}, y_{\text{init}})$, and prune via `_prune_uniform_pool` (maximin-coverage + residual pruning when `is_normalized_density=True`, or leverage + residual for basis surrogates).
   - **Step 3 (Optional Active Subspace Update & Surrogate Fit)**:
     - If `adapt_subspace=True` on an `ActiveSubspaceBasis`, `k % subspace_update_interval == 0`, and `patience_counter == 0`, re-estimate $W_1$ from $(U_{\text{combined}}, y_{\text{combined}})$ via `discover_active_subspace` and call `update_subspace`.
     - Fit the surrogate via `fit_step(..., mcmc_samples=U, mcmc_target_values=y)` (for `FlowSurrogate`), `fit_ridge`, or `fit_lasso` (for `BasisSurrogate`).
   - **Step 4 (Proposal Tuning)**: Compute acceptance rate $\bar{a}^{(k)}$ across the $N$ walkers and update $\epsilon$ (target $a^* = 0.65$ for HMC / NeuTra HMC / `hybrid_flow`) or $\sigma_{\text{prop}}$ (target $a^* = 0.50$ for MALA; skipped for pure `imh` and on DE-MC jump iterations so HMC/MALA step size is never distorted):
     $$\epsilon^{(k)} = \operatorname{clip}\!\Big(\epsilon^{(k-1)} \cdot \operatorname{clip}\!\big(e^{\bar{a}^{(k)} - a^*},\, 0.8,\, 1.25\big),\, 10^{-5},\, 0.5\Big).$$
   - **Step 5 (Convergence & Basis Expansion)**: Compute $\Delta Z_{\text{rel}} = |\log \tilde{Z}^{(k)} - \log \tilde{Z}^{(k-1)}|$, $\Delta \alpha_{\text{rel}}$, and $R^2$ on $U^{(k)}$:
     $$R^2 = 1 - \frac{\sum_{m=1}^N \big(y_m^{(k)} - \tilde{L}(u_m^{(k)})\big)^2}{\sum_{m=1}^N \big(y_m^{(k)} - \bar{y}^{(k)}\big)^2}.$$
     For multi-index bases, $\Delta \alpha_{\text{rel}}$ is computed by exact multi-index tuple union matching across expansions and pruning (zero-padding if shapes differ without multi-indices, or using relative prediction norm change $\|\tilde{L}^{(k)}(U) - \tilde{L}^{(k-1)}(U)\|_2 / \|\tilde{L}^{(k-1)}(U)\|_2$ when `supports_basis_expansion=False` or when `ActiveSubspaceBasis` rotates $W_1$).
     - Stop if $\beta_k = 1.0$ (tempering complete) and $\Delta Z_{\text{rel}} < \tau_Z$, $\Delta \alpha_{\text{rel}} < \tau_\alpha$, and $R^2 > \tau_{R^2}$ for `patience_window` consecutive iterations.
     - Otherwise, if $R^2 < \tau_{R^2}$ for `expansion_patience` consecutive iterations, expand according to `expansion_strategy`:
       - `"auto"`: selects `"adaptive"` when `basis.index_type in ("hyperbolic_cross", "custom")` and `"degree"` otherwise.
       - `"degree"`: calls `surrogate.expand_basis()` (`max_degree += 1`, capped by `max_basis_degree`).
       - `"adaptive"`: calls `surrogate.expand_basis_adaptive` on the reduced margin using combined-pool residuals (`expansion_max_add`, `expansion_max_interaction`, `max_basis_degree`).
       - `"anisotropic_hc"`: recomputes `estimate_anisotropy_weights` from current Sobol energies and rebuilds a hyperbolic-cross basis at `min(max_degree + 1, max_basis_degree)`.
3. **Production Phase (`sample_production` & `assess_multimodality`)**:
   - Freeze $\alpha$ and the tuned step size, warm-start `n_chains` independent chains (sampled from `history[-1]["samples"]` if `initial_state=None`), optionally run per-chain windowed warmup tuning (`burn_in`, `tune=True`, adjusting every `min(50, burn_in // 2)` steps when `burn_in >= 10` with factor clipped to `[0.5, 2.0]`), and collect thinned exact posterior samples.
   - Optionally enable **production-phase DE-MC** via `de_jump_prob="auto"` or a float in `(0, 1]` (default `0.0` for backward compatibility; requires `n_chains >= 3`). In `"auto"` mode, `Sampler.assess_multimodality()` probes the **frozen** surrogate once before step 0 (**zero extra target evaluations**) to compute effective mode count $K_{\mathrm{eff}} = \exp(-\sum_k w_k \log w_k)$, inter-mode separation $s_{\mathrm{sep}}$, and surrogate barrier depth $\Delta L_{\mathrm{barrier}}$, calibrating $p_{\mathrm{DE}} = 0$ if unimodal / $\Delta L_{\mathrm{barrier}} < 1.5$ else $\operatorname{clip}(0.10 + 0.30\,f_K\,f_B,\,0.10,\,0.35)$ with $f_K = 1 - 1/K_{\mathrm{eff}}$ and $f_B = \Delta L_{\mathrm{barrier}}/(\Delta L_{\mathrm{barrier}} + 6)$. When active, the lock-step ensemble executes the time-homogeneous exact mixture kernel $P = (1 - p_{\mathrm{DE}})\,P_{\mathrm{local}} + p_{\mathrm{DE}}\,P_{\mathrm{DE\text{-}MC}}$ at $\beta = 1$.

---

### 1.6 Evidence Estimation

BASILAR provides two complementary levels of evidence estimation on $[0, 1]^N$: surrogate integration ($\log \tilde{Z}$) and asymptotically exact target de-biasing ($\log \hat{Z}$) with autocorrelation-aware uncertainty and Pareto tail diagnostics.

#### 1.6.1 Surrogate Log-Evidence $\log \tilde{Z} = \log \int_{[0, 1]^N} e^{\tilde{L}(u)}\,du$ (`Surrogate.compute_log_evidence`)

- **`"exact"` (Closed-Form Piecewise Integration)**:
  - **1D `BSplineLinearBasis`, `HaarBasis`, `WalshBasis`**: For 1D B-splines on uniform intervals $[i/p, (i+1)/p]$ with nodal values $y_i, y_{i+1}$:
    $$\int_{i/p}^{(i+1)/p} e^{\tilde{L}(u)}\,du = \frac{1}{p}\,\frac{e^{y_{i+1}} - e^{y_i}}{y_{i+1} - y_i},$$
    evaluated in log-space as $\log(1/p) + \max(y_i, y_{i+1}) + \log(1 - e^{-\Delta}) - \log \Delta$ (with Taylor expansion $\log(1 + \Delta^2/24)$ around the midpoint when $\Delta = |y_{i+1} - y_i| < 10^{-8}$). For 1D `HaarBasis`/`WalshBasis`, integrates exactly at dyadic interval midpoints.
  - **Arbitrary-$N$ `SimplexLinearBasis` (Hermite-Genocchi / Van Loan Identity)**: On each $N$-simplex $\Delta_s$ of volume $V_s = \frac{1}{N!|\det C_s|}$ with sorted vertex values $y_0 \le \dots \le y_N$, $\tilde{L}$ is affine in barycentric coordinates, so the exact integral equals the $N$-th exponential divided difference:
    $$\int_{\Delta_s} e^{\tilde{L}(u)}\,du = V_s\,N!\,\exp[y_0, \dots, y_N] = V_s\,N!\,e^{y_N}\,\big(\exp(B_s)\big)_{0, N},$$
    where $B_s = \operatorname{diag}(y_0 - y_N, \dots, 0) + \operatorname{superdiag}(1, \dots, 1)$ has non-positive diagonal entries (eliminating overflow and catastrophic cancellation; coalescent vertices $y_N - y_0 < 10^{-10}$ use the exact 2nd-order cumulant formula).
- **`"quadrature"` (Tensor-Product Quadrature)**: Log-space integration $\log\tilde{Z} = \operatorname{logsumexp}_q\big(\tilde{L}(u_q) + \log w_q\big)$ using composite Gauss-Legendre per knot interval for `BSplineLinearBasis`, Gauss-Legendre ($n_{\text{quad}} \ge 64$ in 1D–2D) for smooth bases, and dyadic midpoints for `HaarBasis`/`WalshBasis` (falling back to `"mc"` if the tensor grid exceeds $65{,}536$ nodes).
- **`"sparse_grid"` (Smolyak Quadrature)**: Isotropic Smolyak sparse grid built from nested 1D Clenshaw-Curtis rules on $[0, 1]^N$, reducing polynomial integration complexity from $O(n_{\text{1D}}^N)$ to $O\big(n_{\text{1D}}(\log n_{\text{1D}})^{N-1}\big)$ (with automatic fallback to `"laplace_mc"` if sharp peaks induce signed-weight cancellation).
- **`"laplace_mc"` (Mode-Aware Laplace-Preconditioned QMC)**: Avoids uniform QMC peak-missing in concentrated high-dimensional posteriors ($N \ge 4$). Multi-start `L-BFGS-B` optimization of $\tilde{L}$ locates up to 6 surrogate modes $\{u_c^*\}$, constructs inflated local Laplace Gaussians $\mathcal{N}(u_c^*, 1.5\,H_c^{-1})$ (filtering modes within 25 nats of the global peak), and forms a normalized defensive mixture on $\mathbb{R}^N$ with Uniform$([0, 1]^N)$ weight $\beta = 0.15$:
  $$q_{\text{def}}(u) = \beta\,\mathbf{1}_{[0,1]^N}(u) + \sum_c w_c\,\mathcal{N}(u;\,u_c^*, \Sigma_c), \qquad \log \tilde{Z} = \operatorname{logsumexp}_{u_q \in [0,1]^N}\!\big(\tilde{L}(u_q) - \log q_{\text{def}}(u_q)\big) - \log Q,$$
  evaluated on deterministic Sobol QMC points. Because $q_{\text{def}}$ is analytically normalized on $\mathbb{R}^N$ and $q_{\text{def}}(u) \ge \beta$ on $[0, 1]^N$, no truncated-Gaussian normalizing constants are required and importance weights are strictly bounded above.
- **`"mc"`**: Uniform Sobol QMC (`scipy.stats.qmc.Sobol`), $\log\tilde{Z} = \operatorname{logsumexp}_q \tilde{L}(u_q) - \log Q$ (deterministic unscrambled when `return_err=False` so convergence checks remain jitter-free).
- **QMC Error Estimation (`return_err=True`)**: Passing `return_err=True` to `compute_log_evidence(..., n_qmc_replicates=8, qmc_seed=42)` returns `(log_z, log_z_err)`. Exact/deterministic quadrature paths (`exact`, `quadrature`, `sparse_grid`, `geometric`, Fubini-factored blocks with $|C_k| \le 3$) return `log_z_err = 0.0`. For QMC paths (`mc`, `laplace_mc`, high-D `active_subspace`, coupled blocks $|C_k| \ge 4$), the same total budget `~n_mc` is split across $R = \text{n\_qmc\_replicates}$ independent **Owen-scrambled Sobol replicates** (`seed=qmc_seed + r`), returning $\log \tilde{Z} = \operatorname{logsumexp}(\{\log \tilde{Z}_r\}) - \log R$ and unbiased SE $\hat{\sigma}_{\mathrm{QMC}} = \operatorname{std}(\{\log \tilde{Z}_r\}, \mathrm{ddof}=1) / \sqrt{R}$ (propagated in quadrature across multiple coupled blocks).
- **`"geometric"`**: The Aitchison geometric expansion for orthonormal bases ($\Phi_0 \equiv 1$):
  $$\log \tilde{Z} \approx \alpha_0 + \log\!\left(\cosh(r) + \frac{1}{6}\sum_{i,j,k \ge 1} T_{ijk}\,\alpha_i \alpha_j \alpha_k\right), \quad r = \|\alpha_{1:}\|_2,$$
  where $T_{ijk} = \int_{[0,1]^N} \Phi_i \Phi_j \Phi_k\,du$, evaluated with overflow-safe $\log\cosh(r) = |r| + \log(1 + e^{-2|r|}) - \log 2$ (skipping $T_{ijk}$ when $J > 250$ and warning on non-orthonormal bases).
- **Fubini Connected-Component Factorization (`_compute_log_evidence_factored`)**: Used automatically for unit-constant-zero orthonormal bases (`LegendreBasis`, `FourierBasis`, `HaarBasis`, `WalshBasis`) in $N \ge 4$. Builds the variable interaction graph across nonzero coefficients $|\alpha_j| > 0$ and decomposes into connected components $C_1, \dots, C_K$:
  $$\log \tilde{Z} = \alpha_0 + \sum_{k=1}^K \log \int_{[0,1]^{|C_k|}} \exp\!\Big(\sum_{j \in \mathcal{I}_{C_k}} \alpha_j \Phi_j(u_{C_k})\Big)\,du_{C_k}.$$
  Unused dimensions contribute `0.0`; singleton components ($|C_k| = 1$) use batched exact 1D Gauss-Legendre (or exact dyadic 1D for Haar/Walsh); coupled components with $|C_k| \in \{2, 3\}$ use exact 2D/3D tensor quadrature; and components with $|C_k| \ge 4$ dispatch to `"laplace_mc"` or `"mc"` strictly inside $|C_k|$ dimensions.
- **1D-Tilted Active-Subspace QMC (`_compute_log_evidence_active_subspace`)**: Used automatically for `ActiveSubspaceBasis`. If $\le 3$ input coordinates appear in $W_1$ or nonzero residual coefficients, integrates via exact tensor Gauss-Legendre. For $\ge 4$ active coordinates $S$, locates the active-subspace mode $z^* \in [0, 1]^r$, computes a bounded exponential tilt $\eta = \operatorname{clip}(W_1 (12\,z_{\text{raw}}^*), -6, 6)$, constructs exact 1D-factorized densities $q_d^{(\eta)}(u_d) \propto \exp(g_d(u_d) + \eta_d u_d)$ with Gauss-Legendre normalizing constants $Z_d^{(\eta)}$ and 65-knot piecewise-linear inverse CDFs, and evaluates a defensive mixture ($15\%$ untitled $q^{(0)}$, $85\%$ tilted $q^{(\eta)}$) on Sobol QMC draws—keeping $100\%$ of quadrature points inside $[0, 1]^N$ and canceling the $N$-dimensional additive residual $g_d(u_d)$ analytically from the importance weights.
- **`"auto"` Dispatch**: Dispatches to `"exact"` for `SimplexLinearBasis` (any $N$) and 1D `BSplineLinearBasis`/`HaarBasis`/`WalshBasis`; `_compute_log_evidence_active_subspace` for `ActiveSubspaceBasis`; `"quadrature"` for $N \le 3$; `_compute_log_evidence_factored` for unit-constant-zero orthonormal bases in $N \ge 4$; and `"laplace_mc"` for other concentrated smooth surrogates in $N \ge 4$ (else `"mc"`).

#### 1.6.2 Target Log-Evidence $\log \hat{Z}$, Tail-Safe Alternatives & Diagnostics (`Sampler.estimate_evidence`)

Given $M$ exact posterior evaluations $\{u_m, L(u_m)\}_{m=1}^M$ (passed explicitly from `sample_production()` or defaulting to `self.history[-1]`), `Sampler.estimate_evidence` extracts $\log \tilde{Z}$ via `surrogate.compute_log_evidence(method=surrogate_method)` (or sets $\log \tilde{Z} = 0$ and uses exact `log_prob` for pure `FlowSurrogate` without `residual_basis`) and supports five target estimators alongside `method="surrogate"`:

1. **Plain Reverse Importance Sampling (`method="ris"`, default — *0 extra target calls*)**:
   - Treating the normalized surrogate $\tilde{p}(u) = e^{\tilde{L}(u)} / \tilde{Z}$ as the importance density in the Gelfand-Dey identity:
     $$\frac{\tilde{Z}}{Z} = \int_{[0,1]^N} \frac{e^{\tilde{L}(u)}}{e^{L(u)}}\,p(u \mid D)\,du = \mathbb{E}_{u \sim p(u \mid D)}\!\left[e^{\tilde{L}(u) - L(u)}\right].$$
   - With log-weights $\log w_m = \tilde{L}(u_m) - L(u_m)$, the estimator in log-space is:
     $$\log \bar{w} = \operatorname{logsumexp}_{m=1}^M(\log w_m) - \log M, \qquad \log \hat{Z}_{\text{RIS}} = \log \tilde{Z} - \log \bar{w}.$$
   - *Limitation*: If $\tilde{p}(u)$ is heavier-tailed than $p(u \mid D)$ or exhibits polynomial overshoot in low-density regions ($\tilde{L}(u) \gg L(u)$), $\operatorname{Var}_p[w(u)]$ can be infinite. BASILAR automatically computes the Generalized Pareto tail index $\hat{k}$ and emits a warning when $\hat{k} \ge 0.7$.
2. **PSIS-Regularized RIS (`method="psis_ris"` — *0 extra target calls*)**:
   - Applies **Pareto Smoothed Importance Sampling** (Vehtari et al., 2024; Zhang & Stephens, 2009 empirical-Bayes GPD fit) to the $M_{\text{tail}} = \min(\lfloor 0.2M \rfloor, \lceil 3\sqrt{M} \rceil)$ largest RIS weights, replacing noisy extreme order statistics with expected GPD quantiles truncated at $\max_m w_m$. Stabilizes finite-sample variance when $0.5 \le \hat{k} < 0.7$ while preserving exact shift invariance.
3. **Bounded Truncated RIS (`method="truncated_ris"` / `"thm"` — *0 extra target calls, guaranteed finite variance*)**:
   - Following Robert & Wraith (2009), restricts the RIS numerator density to an empirical posterior HPD Mahalanobis ellipsoid $A_\alpha = \{u \in [0,1]^N : (u - \hat{\mu})^\top \hat{\Sigma}^{-1}(u - \hat{\mu}) \le r_\alpha^2\}$ covering fraction $\alpha = \text{hpd\_fraction}$ (default `0.80`) of posterior draws:
     $$\frac{\tilde{Z}_{A_\alpha}}{Z} = \mathbb{E}_{u \sim p(u \mid D)}\!\left[\mathbf{1}_{A_\alpha}(u)\,e^{\tilde{L}(u) - L(u)}\right], \qquad \tilde{Z}_{A_\alpha} = \int_{A_\alpha} e^{\tilde{L}(u)}\,du,$$
     where $\log \tilde{Z}_{A_\alpha}$ is integrated via deterministic radial-angular Sobol QMC inside the ellipsoid. Because $A_\alpha$ lies strictly within the sampled high-density bulk, $e^{\tilde{L}(u) - L(u)}$ is deterministically bounded above and **asymptotic variance is guaranteed finite** even if the surrogate diverges in the tails.
4. **Optimal Meng-Wong Bridge Sampling (`method="bridge"` — *bidirectional minimum-MSE estimator*)**:
   - Combines $M_1$ posterior draws $u_m^{(1)} \sim p(u \mid D)$ with $M_2$ draws $u_n^{(2)} \sim q(u)$ from a known normalized proposal $q(u)$ on $[0, 1]^N$, solving Meng & Wong's (1996) self-consistent fixed-point equation in log-space ($s_k = M_k / (M_1 + M_2)$, $\ell^{(i)} = L(u^{(i)}) - \log q(u^{(i)})$):
     $$\hat{r}^{(t+1)} = \operatorname{logsumexp}_{n=1}^{M_2}\!\Big(\ell_2^{(n)} - \log\big(s_1 e^{\ell_2^{(n)}} + s_2 e^{\hat{r}^{(t)}}\big)\Big) - \log M_2 - \operatorname{logsumexp}_{m=1}^{M_1}\!\Big(-\log\big(s_1 e^{\ell_1^{(m)}} + s_2 e^{\hat{r}^{(t)}}\big)\Big) + \log M_1.$$
   - *Modes*: Setting `n_bridge_samples=0` (or passing `proposal_samples`, `proposal_target_values`) reuses existing uniform/proposal evaluations with **0 new likelihood calls**. Otherwise, BASILAR fits a calibrated logit-normal + $10\%$ defensive Uniform$([0,1]^N)$ mixture (or $90\%\,q_\phi + 10\%\,\text{Uniform}([0,1]^N)$ defensive flow mixture when `is_normalized_density=True`) and evaluates `n_bridge_samples` draws. Because bridge scores $f_1, f_2$ are bounded in both tails, variance is strictly finite under minimal overlap.
5. **Forward Importance Sampling (`method="forward_is"` — *for `FlowSurrogate`*)**:
   - Draws $M_2 = \text{n\_is\_samples}$ (default `min(max(256, M // 2), 1024)`) i.i.d. proposals $u_n \sim q_\phi$, evaluates exact target $L(u_n)$, and estimates:
     $$\hat{Z}_{\text{FIS}} = \frac{1}{M_2}\sum_{n=1}^{M_2} \exp\big(L(u_n) - \log q_\phi(u_n)\big),$$
     with Kish ESS and Pareto $\hat{k}$ tail monitoring (warning when $\hat{k} \ge 0.7$, recommending `method="bridge"`).
6. **Autocorrelation-Aware & QMC-Propagated Uncertainty & Diagnostics (`return_diagnostics=True`)**:
   - Rather than assuming i.i.d. posterior draws, BASILAR preserves Markov chain structure and scales the delta-method / Frühwirth-Schnatter (2004) standard error by the Integrated Autocorrelation Time $\hat{\tau}_w \ge 1$ (`utils.chain_aware_iact`), and for `ris`/`psis_ris` combines it in quadrature with the Owen-scrambled QMC surrogate integration SE $\hat{\sigma}_{\mathrm{QMC}}$ (`0.0` for exact/quadrature/pure-flow paths):
     $$\hat{\sigma}_{\log Z,\text{RIS}} = \sqrt{\frac{\hat{\tau}_w}{M}\,\operatorname{Var}(\tilde{w}) + \hat{\sigma}_{\mathrm{QMC}}^2}, \qquad \hat{\sigma}_{\log Z,\text{bridge}} = \sqrt{\frac{\hat{\tau}_{f_1}}{M_1}\frac{\operatorname{Var}(f_1)}{\bar{f}_1^2} + \frac{1}{M_2}\frac{\operatorname{Var}(f_2)}{\bar{f}_2^2}}.$$
   - Passing `return_diagnostics=True` returns `(log_z, log_z_err, diagnostics)` containing `method`, `surrogate_method`, `pareto_k`, Kish weight ESS (`ess_weights`), `iact_weights`, `log_z_surrogate`, `log_z_surrogate_err`, `log_z_mc_err` (for `ris`/`psis_ris`), `n_extra_evals` (and `hpd_fraction` for `truncated_ris`).

### 1.7 Compositional Data Analysis (CoDa) Transforms (`utils.py`)

For Bayesian inference on the $D$-part Aitchison simplex $\Delta^D = \{x \in \mathbb{R}_{>0}^D : \sum_{d=1}^D x_d = 1\}$, `utils.py` provides invertible log-ratio coordinate maps to unconstrained Euclidean space:
- **Closure**: $\mathcal{C}(x)_i = x_i / \sum_{j=1}^D x_j$ (`closure`, non-negative input with positive sum).
- **Additive Log-Ratio (`alr` / `alr_inv`)**: $\operatorname{alr}(x)_i = \log(x_i / x_{\text{ref}})$ mapping $\Delta^D \leftrightarrow \mathbb{R}^{D-1}$ relative to `ref_idx` (default `-1`).
- **Centered Log-Ratio (`clr` / `clr_inv`)**: $\operatorname{clr}(x)_i = \log x_i - \frac{1}{D}\sum_{j=1}^D \log x_j$ mapping $\Delta^D \leftrightarrow \{y \in \mathbb{R}^D : \sum_i y_i = 0\}$.
- **Isometric Log-Ratio (`ilr` / `ilr_inv`)**: $\operatorname{ilr}(x) = \operatorname{clr}(x)\,V \in \mathbb{R}^{D-1}$, where $V \in \mathbb{R}^{D \times (D-1)}$ satisfies $V^\top V = I_{D-1}$ and $\mathbf{1}_D^\top V = \mathbf{0}$ (defaulting to the orthonormal Helmert contrast matrix `default_ilr_basis(D)` with columns $V_{1:j, j-1} = \frac{1}{\sqrt{j(j+1)}}$, $V_{j, j-1} = \frac{-j}{\sqrt{j(j+1)}}$), preserving Aitchison inner products and distances isometrically.

---

## 2. Package Architecture

The source package resides in `basilar/` and is organized into twelve modules:

| Module | Responsibility |
| :--- | :--- |
| `__init__.py` | Public API exports (`closure`, `alr`/`clr`/`ilr`, basis classes, sparse/subspace helpers, `Prior`, `BaseSurrogate`, `BasisSurrogate`/`Surrogate`, `FlowSurrogate`, `Sampler`, `postprocessing`). |
| `priors.py` | Inverse-CDF and CDF functions; `Prior` class and boundary normalization for $[0, 1]^N \leftrightarrow \Theta$ mapping. |
| `basis.py` | Multi-index generators (`total_degree`, `tensor_product`, `additive`, `hyperbolic_cross`, `custom`), `reduced_margin`, `OrthonormalBasis` sparse evaluation/contraction kernels, and 6 concrete basis implementations. |
| `sparse.py` | Pure-NumPy/SciPy L1/Elastic-Net coordinate descent & FISTA solvers, LOO/EBIC/k-fold `lasso_path_select`, Sobol coordinate sensitivities, anisotropy weights, and OMP reduced-margin candidate selection. |
| `subspace.py` | Gradient-free & gradient-informed `discover_active_subspace` (`sir_phd`, `fd_grad`, `local_linear`, `surrogate_grad`, `exact_grad`) and `ActiveSubspaceBasis` (`probit`/`affine` maps + optional $O(N)$ additive residual). |
| `surrogate.py` | `BaseSurrogate` ABC and `Surrogate` (`BasisSurrogate`) model: `fit_initial`, `fit_step`, `get_snapshot`, `project`, `fit_mcmc`, `fit_ridge`, `fit_lasso`, `prune_basis`, adaptive/degree expansion, interaction tensors, and `compute_log_evidence`. |
| `flow.py` | Optional `FlowSurrogate` (`torch` + `glasflow` `Logit` + `StandardNormal` `CouplingNSF`), `_FlowSnapshot` picklable evaluator/sampler, hybrid value-matched + KL training, and optional $z$-space residual Hilbert basis. |
| `proposal.py` | `reflect_boundaries`, `apply_boundaries`, `boundary_reflecting_leapfrog`, `Proposal` (`hmc`, `mala`, `imh`, `neutra_hmc`, batched adaptation kernels), and multiprocessing proposal workers. |
| `parallel.py` | Cross-platform parallel execution (`create_mp_pool` using `forkserver`/`spawn` with eager warmup and single-threaded BLAS/`torch`), SLURM/cgroup CPU discovery (`get_available_cpus`, `get_physical_cpu_count`), optional SPMD `mpi4py` backend (`MPICommPool`), and external executor adapters (`resolve_pool_size`, `pool_map`). |
| `sampler.py` | `Sampler` orchestrator: `parallel_pool`, `fit_surrogate` (adaptation), `sample_production`, `sample` (unified), `estimate_evidence`, and artifact logging. |
| `utils.py` | Compositional Data Analysis (CoDa) transforms (`closure`, `alr`, `clr`, `ilr`), MCMC diagnostics (`autocovariance`, IACT, $\hat{R}$, ESS), and GPD/PSIS weight diagnostics. |
| `postprocessing.py` | Pickle serialization (`save_results`, `load_results`) and 1D diagnostic plotting (`plot_results_1d`). |

---

## 3. Module-by-Module Implementation Details

### 3.1 `priors.py` — Prior Transformations

- **Supported 1D Transforms** (each has `*_inv(u, ...)` and `*_cdf(theta, ...)`):
  - `uniform_inv` / `uniform_cdf` (`a=0.0, b=1.0`)
  - `normal_inv` / `normal_cdf` (`mu=0.0, sigma=1.0`)
  - `beta_inv` / `beta_cdf` (`alpha=1.0, beta=1.0`)
  - `gamma_inv` / `gamma_cdf` (`shape=1.0, scale=1.0`)
  - `lognormal_inv` / `lognormal_cdf` (`mu=0.0, sigma=1.0`)
  - `exponential_inv` / `exponential_cdf` (`lambd=1.0`)
- **`Prior(dim, names=None, prior_transforms=None, cdf_transforms=None, boundaries=None)`**:
  - `boundaries`: accepts `"reflective"` (default), `"periodic"`, booleans, or per-dimension lists; normalizes aliases (`"reflect"`, `"wrap"`, `"wrapped"`) and sets `self.is_periodic`.
  - `map_u_to_theta(u)` / `map_theta_to_u(theta)`: Accepts `(N,)` or `(M, N)` arrays; defaults to identity if transforms are `None`.
  - `sample(num_samples=1, seed=None)`: Draws uniform points in $[0, 1]^{\text{dim}}$ (using an isolated `default_rng(seed)` when provided) and maps to $\Theta$.
  - `Prior.from_distributions(dist_configs, names=None, boundaries=None)`: Factory accepting dicts (e.g., `{"type": "normal", "mu": 10.0, "sigma": 2.0, "boundary": "reflective"}` or `"periodic": True`, or `{"type": "custom", "log_prior": fn, "a": -5.0, "b": 5.0, "n_grid": 2048, "interp": "linear"}`) or tuples/lists (e.g., `("uniform", 0.0, 12.0)`). Supports aliases `unif`, `norm`, `lognorm`, `expon`, `exp`, `log_prior`, `tabulated`.
  - `Prior.from_log_prior(log_prior, bounds, n_grid=None, interp="linear", names=None, boundaries=None, joint=False, max_grid_points=2_000_000)`: Evaluates arbitrary user-defined `log_prior` callable(s) on a uniform grid, integrates the normalized CDF via trapezoidal quadrature, and constructs picklable forward and inverse transforms (`"linear"` via `np.interp` by default, or `"pchip"`). Accepts a list of $N$ 1D callables (separable $\mathcal{O}(N \cdot n_{\text{grid}})$ scaling) or a single coupled $N$-D callable with `joint=True` (vectorized Rosenblatt conditional grid inversion, guarded by `max_grid_points`).

### 3.2 `basis.py` — Basis Function Spaces on $[0, 1]^N$

- **`generate_multi_indices(dimension, max_degree, index_type="total_degree", q_norm=0.5, anisotropy_weights=None, max_interaction=None, max_terms=None)`**:
  - `"total_degree"` (default): Multi-indices with $\sum_{d=1}^N \nu_d \le p$, size $J = \binom{N+p}{p}$.
  - `"tensor_product"`: Full Cartesian grid $\{0, \dots, p\}^N$, size $J = (p+1)^N$.
  - `"additive"`: Constant index $\mathbf{0}$ plus univariate terms with $\|\boldsymbol{\nu}\|_0 = 1$ and $\nu_d \in \{1, \dots, p\}$, size $J = 1 + Np$.
  - `"hyperbolic_cross"`: Non-recursive branch-and-bound generator for weighted $q$-norm $\big(\sum_d (w_d \nu_d)^q\big)^{1/q} \le p$ with $\|\boldsymbol{\nu}\|_0 \le s_{\max}$ and optional `max_terms` truncation.
  - Sorted deterministically by $(\sum \nu_d, \boldsymbol{\nu})$ across all structured `index_type` modes.
- **`reduced_margin(multi_indices, max_degree=None, max_interaction=None, active_dims=None)`**: Generates downward-closed admissible forward neighbors for adaptive basis growth.
- **`OrthonormalBasis`**:
  - Supports `multi_indices=...` (`index_type="custom"`) and `set_multi_indices(multi_indices)` with automatic canonicalization and sparse cache rebuilds.
  - `eval_1d_upto(x, max_deg)`: Vectorized multi-degree evaluation (single-pass $O(p)$ recurrence on `LegendreBasis`; vectorized harmonics on `FourierBasis`).
  - `evaluate(u, pool=None)`, `contract_gradient(u, alpha, pool=None)`, and `gradient(u, pool=None)`: Support chunked parallel execution across `multiprocessing.Pool`, `MPICommPool`, or `concurrent.futures.Executor` (via `resolve_pool_size`/`pool_map` when `M > 1` and work exceeds `_PARALLEL_EVAL_MIN_WORK` = `250,000` or `_PARALLEL_GRAD_MIN_WORK` = `500,000`), and grouped sparse caching in $O(M \cdot \operatorname{nnz}(\mathcal{I}))$ time when `pool=None` on unit-constant-zero orthonormal bases.

- **Available Basis Classes**:

| Class | 1D / Element Definition on $[0, 1]^N$ | Orthonormal ($G=I$) | Analytical Gradient | Exact 1D / Element Quadrature |
| :--- | :--- | :--- | :--- | :--- |
| `FourierBasis` | $\phi_0=1$; $\sqrt{2}\cos(2\pi k x)$ (odd), $\sqrt{2}\sin(2\pi k x)$ (even), $k=\lfloor(n+1)/2\rfloor$ | Yes | Exact | Periodic trapezoidal ($3p+2$ pts) |
| `LegendreBasis` | $\phi_n(x) = \sqrt{2n+1}\,P_n(2x-1)$ via 3-term recurrence | Yes | Exact | Gauss-Legendre ($\lceil(3p+1)/2\rceil$ pts) |
| `HaarBasis` | $\phi_0=1$; $2^{j/2}$ on $[k2^{-j}, (k+\frac{1}{2})2^{-j})$, $-2^{j/2}$ on $[(k+\frac{1}{2})2^{-j}, (k+1)2^{-j})$, $n=2^j+k$ | Yes | `0` (piecewise constant) | Dyadic midpoints ($2^{\lfloor\log_2 p\rfloor+1}$ pts) |
| `WalshBasis` | Paley/dyadic product of Rademacher functions $r_k(x) = 1 - 2(\lfloor 2^k x \rfloor \bmod 2)$ | Yes | `0` (piecewise constant) | Dyadic midpoints ($2^{\operatorname{bit\_length}(p)}$ pts) |
| `BSplineLinearBasis` | $p+1$ piecewise-linear hat functions at knots $x_i = i/p$ | No (tridiagonal $G_{1\text{D}}$) | Exact piecewise constant | Composite 2-pt Gauss-Legendre ($2p$ pts) |
| `SimplexLinearBasis` | Unstructured barycentric linear elements on `scipy.spatial.Delaunay` triangulation of $[0, 1]^N$ corners + dynamic nodes | No (exact simplex $G$) | Exact per-simplex constant | Analytical simplex integration for $G$ and $T$ |

### 3.3 `sparse.py` — L1/Elastic-Net Solvers & Adaptive Sensitivities

- **`coordinate_descent_elastic_net(Phi, y, lmbda_l1, lmbda_l2=1e-6, ...)`**: Warm-started active-set cyclic coordinate descent; precomputes $\Phi^\top W \Phi / M_{\text{eff}}$ for $J \le 2000$ and uses $O(M)$ residual updates for $J > 2000$.
- **`fista_elastic_net_gram(Phi, y, G, lmbda_l1, lmbda_l2=1e-6, ...)`**: Nesterov accelerated proximal gradient with adaptive gradient restart and Lipschitz estimation via power iteration for non-diagonal Gram matrices $G$.
- **`lasso_path_select(Phi, y, G=None, lmbda_l1=None, lmbda_l2=1e-6, weights=None, selection="loo", n_lambdas=20, min_lambda_ratio=1e-4, refit_ridge=True, ...)`**: Geometric $\lambda_1$ path sweep with support deduplication, `"loo"` / `"ebic"` / `"kfold"` selection, and debiased weighted ridge refitting.
- **`compute_coordinate_sensitivities(basis, alpha)`** & **`estimate_anisotropy_weights(basis, alpha, min_weight=0.5, max_weight=4.0)`**: Per-coordinate Sobol variance energies $E_d = \sum_{j:\nu_{j,d}>0} \alpha_j^2$ and hyperbolic-cross weight mapping.
- **`select_adaptive_candidates(basis, alpha, u_points, residuals, max_add=20, max_degree=None, max_interaction=2, top_dims=12, pool=None)`**: Unions top `top_dims` by Sobol energy and vectorized marginal residual correlation, generates `reduced_margin` candidates, and ranks by OMP residual correlation.

### 3.4 `subspace.py` — Active Subspaces

- **`discover_active_subspace(u_samples, target_vals=None, rank=None, energy_threshold=0.95, method="auto", grad_func=None, func=None, surrogate=None, n_slices=10, k_neighbors=None, lmbda=1e-4, max_rank=16, n_grad_probes=None, fd_eps=1e-6)`**: Returns `{"W1", "eigenvalues", "rank", "energy_captured", "method"}` with deterministic column signs.
- **`ActiveSubspaceBasis(dimension, projection_matrix, sub_basis=None, max_degree=3, sub_basis_cls=LegendreBasis, sub_index_type="hyperbolic_cross", sub_q_norm=0.7, coord_map="probit", center=None, scale=None, additive_residual=False, residual_degree=2, residual_basis_cls=None)`**:
  - QR-orthonormalizes `projection_matrix` (`(N, r)`), supports `update_subspace(...)`, `map_to_subspace(u)`, `evaluate(u)`, `contract_gradient(u, alpha)`, `gradient(u)`, and block-diagonal `get_gram_matrix()`, and is picklable for `multiprocessing.Pool`.

### 3.5 `surrogate.py` — Surrogate Model & Evidence

- **`Surrogate(basis)`**: Stores `self.basis`, `self.dimension`, `self.J`, and `self.alpha` (initialized to zeros).
- **Fitting**: `project` / `fit_mcmc` (Monte Carlo $L^2$ projection), `fit_ridge` (weighted Gram-regularized normal equations), and `fit_lasso` (L1/Elastic-Net path selection, optional debiased Ridge refit, optional `prune=True`).
- **Basis Evolution**:
  - `update_basis(new_basis)`: Transfers existing coefficients by exact multi-index tuple matching, zero-initializing new terms, and invalidates cached interaction tensors.
  - `expand_basis(degree_increment=1)`: Increments `max_degree` while preserving `index_type` (and hyperbolic-cross or `ActiveSubspaceBasis` configuration; raises `TypeError` for `SimplexLinearBasis` and `"custom"`).
  - `expand_basis_adaptive(...)` & `prune_basis(...)`: Greedy OMP reduced-margin expansion and $| \alpha_j | \le \text{tol}$ pruning for multi-index bases.
- **`compute_interaction_tensor()`**: Caches and returns $T_{ijk} = \int \Phi_i \Phi_j \Phi_k\,du$ by factorizing over 1D exact quadratures (or analytical simplex integrals).
- **`compute_log_evidence(method="auto", n_quad=None, n_mc=16384, sparse_level=None)`** & **`compute_evidence(...)`**: Supports `"auto"`, `"exact"`, `"quadrature"`, `"sparse_grid"` (`_build_smolyak_grid`), `"laplace_mc"`, `"mc"`, and `"geometric"` (plus legacy `_compute_log_evidence_additive`, subsumed by `_compute_log_evidence_factored` under `"auto"`).

### 3.6 `proposal.py` — Boundary-Aware HMC & MALA Proposals

- **`reflect_boundaries(u)`** & **`apply_boundaries(u, boundaries=None)`**: Enforce reflective folding or per-dimension reflective/periodic wrapping into $[0, 1]^N$.
- **`boundary_reflecting_leapfrog(u_start, p_start, grad_fun, num_steps, step_size, mass_diag, boundaries=None)`**: Symplectic, time-reversible leapfrog integrator with diagonal mass preconditioning, specular reflections, and periodic torus wrapping.
- **`Proposal`**: Static methods `propose_hmc(...)` and `propose_mala(...)` (with isolated `rng` support) and `_proposal_evolution_worker` / `_surrogate_gradient_from_snapshot` (using `contract_gradient` when available).

### 3.7 `parallel.py` — Parallel Processing & Optional MPI Backend

- **`get_available_cpus()` & `get_physical_cpu_count()`**: Discovers worker quotas safely on Linux/HPC/containers by checking `SLURM_CPUS_PER_TASK` and `os.sched_getaffinity(0)` before falling back to `os.cpu_count()` (and detects physical cores via `psutil` or `/proc/cpuinfo`).
- **`create_mp_pool(n_jobs, log_likelihood, prior, warmup=True)`**:
  - Automatically selects the safest `multiprocessing` context (`forkserver` with fallback to `spawn` on Linux/Unix to avoid BLAS/OpenMP `fork()` mutex deadlocks; `spawn` on Windows/macOS) after a pre-flight `pickle.dumps` check.
  - Enforces single-threaded BLAS/OpenMP per worker via both thread-limit environment variables (`OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, `BLIS_NUM_THREADS`, `VECLIB_MAXIMUM_THREADS`, `NUMEXPR_NUM_THREADS` = `"1"`) and `threadpoolctl.threadpool_limits(limits=1)` (declared in core dependencies in `pyproject.toml`), while caching `(log_likelihood, prior)` in `_WORKER_STATE`.
  - When `warmup=True`, executes a lightweight `_warmup_worker` barrier at pool creation so worker interpreter startup and module import latency are paid once upfront rather than inside the first `fit_surrogate` iteration.
- **`MPICommPool(comm=None)`** (optional `pip install basilar[mpi]`, requiring `mpi4py>=3.1.0`):
  - Wraps `MPI.COMM_WORLD` (or a user-supplied communicator) for SPMD cluster execution (`mpirun -n K python script.py`), where rank `0` runs `Sampler` (`is_master() == True`) and ranks `1..K-1` enter `wait()`.
  - `bcast_state(log_likelihood=..., prior=..., basis=..., alpha=...)` broadcasts shared callables and updated surrogates once per update via `comm.bcast`, while `map(func, iterable)` dispatches tasks dynamically via `MPI.ANY_SOURCE` / `MPI.ANY_TAG` while preserving input order and propagating worker exceptions.
- **`resolve_pool_size(pool, n_jobs=1)` & `pool_map(pool, func, items)`**: Unified adapters supporting `multiprocessing.Pool`, `MPICommPool`, `concurrent.futures.Executor` (`ProcessPoolExecutor`, `MPIPoolExecutor`), and `schwimmbad.MPIPool`.

### 3.8 `sampler.py` — Adaptive & Production Sampler

*(See [SAMPLER_ARCHITECTURE.md](SAMPLER_ARCHITECTURE.md) for the unified end-to-end flowchart of classes, methods, and execution phases.)*

- **`Sampler(log_likelihood, basis=None, prior=None, lmbda=1e-6, output_directory=None, seed=None, surrogate=None)`**:
  - Accepts either an `OrthonormalBasis` (`basis`), a `BaseSurrogate` instance passed via `basis` or `surrogate` (e.g., `FlowSurrogate`).
  - `prior` defaults to `Prior(dim=self.dimension)` (identity on $[0, 1]^N$).
  - `_resolve_sampling_method(method)` resolves `method="auto"` to `"hybrid_flow"` for non-periodic `FlowSurrogate` and `"hmc"` for periodic `FlowSurrogate` or basis `Surrogate`, and rejects `"neutra_hmc"`/`"hybrid_flow"` on periodic priors.
  - Sets up a per-instance logger; if `output_directory` is set, logs to `logger.log` and saves artifacts.
- **Parallel Pool Management — `parallel_pool(n_jobs=1, warmup=True, backend="multiprocessing", comm=None)`**:
  - Context manager returning a reusable worker pool shared across `fit_surrogate`, `sample_production`, and `estimate_evidence` (automatically used by `sample()` when `n_jobs > 1` or `-1` and `pool=None`).
  - Uses `get_available_cpus()` for `n_jobs=-1`, supports local `multiprocessing` (`warmup=True` default) or SPMD `mpi4py` (`backend="mpi"`), and falls back gracefully to serial execution if local multiprocessing pickling/spawning fails.
- **Adaptation Phase — `fit_surrogate(...)`**:
  - Resets `self.history = []`. Each entry stores `iteration`, `samples`, `target_values`, `coefficients`, `log_evidence`, `mse`, `r2`, `acceptance_rate`, `uniform_pool_size`, `basis_size`, and `nnz_coefficients`.
  - Runs initialization ($k = 0$) and dynamic adaptation ($k \ge 1$) with chunked MH walker evolution (`_mcmc_adaptation_chunk_worker` in parallel, `Proposal.propose_*_batched` for serial `FlowSurrogate` to avoid per-walker PyTorch overhead, or `_mcmc_chain_worker` serially), optional uniform refresh + `_prune_uniform_pool`, optional `adapt_subspace` $W_1$ updates, `fit_step`/`fit_ridge`/`fit_lasso`, step-size tuning, convergence checking, and `expansion_strategy` dispatch. Under `MPICommPool`, broadcasts `(basis, alpha)` or `surrogate_snapshot` once per iteration via `bcast_state`.
- **Production Phase — `sample_production(...)`**:
  - Freezes the adapted surrogate (`(basis, alpha)` or `FlowSurrogate.get_snapshot()`) and runs `n_chains` independent MCMC chains (warm-started from `history[-1]["samples"]` if `initial_state=None`), with optional `burn_in`, `thinning`, `tune=True`, and `return_chains`.
  - Dispatches chains dynamically via `imap_unordered(..., chunksize=1)` (`_indexed_mcmc_chain_worker`, re-ordered deterministically by `chain_id`) on standard multiprocessing pools, broadcasts `(basis, alpha)` or `surrogate_snapshot` once via `bcast_state` on `MPICommPool`, or uses `pool_map` on external executors (`ProcessPoolExecutor`, `MPIPoolExecutor`).
  - Stores `_last_production_n_chains` and `_last_production_steps` so `estimate_evidence` can infer chain count from flattened production arrays, and logs `mcmc_diagnostics` ($\hat{R}$, ESS, IACT) when `n_chains > 1`.
- **Unified Entry Point — `sample(..., num_steps=None, ...)`**:
  - Splits any user `seed` into independent `fit_seed` and `prod_seed`, and reuses a single `parallel_pool(n_jobs)` across both phases when `pool=None` and `n_jobs > 1` or `-1`.
  - Runs `fit_surrogate(...)`. If `num_steps is None`, returns `self.history` (backward-compatible). Otherwise runs `sample_production(...)` using `self.tuned_step_size` / `self.tuned_proposal_std` and returns `(samples, target_values)`.
- **Saved Artifacts** (when `output_directory` is provided):
  - Adaptation: `history.pkl`, `evidence_trajectory.dat`, `run_summary.json`, `adaptation_diagnostics.png`, `adaptation_sample_trajectories.png` (top 10 highest-variance coordinates plotted when $N > 12$).
  - Production: `posterior_samples.dat`, `posterior_target_values.dat`, `corner_plot.png`, `production_sample_trajectory.png` (top 10 highest-variance coordinates plotted when $N > 12$).

### 3.9 `utils.py` & `postprocessing.py`

- **Compositional Data Analysis (`utils.py`)**: `closure(x)`, `alr(x, ref_idx=-1)` / `alr_inv`, `clr(x)` / `clr_inv`, `default_ilr_basis(d)`, `ilr(x, V=None)` / `ilr_inv`.
- **MCMC & Importance Weight Diagnostics (`utils.py`)**:
  - `autocovariance(x)`, `integrated_autocorrelation_time(x, c=5.0)`, `chain_aware_iact(values, n_chains=1)`, `gelman_rubin(chains)`, `effective_sample_size(chains)`, `mcmc_diagnostics(chains)`.
  - `weight_ess(log_weights)`, `fit_gpd_zhang_stephens(exceedances, prior_bs=True)`, `psis_smooth_log_weights(log_weights)`.
- **Postprocessing (`postprocessing.py`)**:
  - `save_results(history, filepath)` / `load_results(filepath)`: Pickle serialization.
  - `plot_results_1d(history, sampler, target_func=None, filepath=None, production_samples=None)`: 4-panel figure (log-density, normalized probability density via `np.trapezoid` and `np.gradient`, $\log Z^{(k)}$ trajectory, $R^2$ & acceptance rate).

---

## 4. Configuration & Options Reference

### `Prior` & `Prior.from_distributions`

| Parameter | Default | Description |
| :--- | :--- | :--- |
| `dim` | *required* (`Prior`) | Number of parameter dimensions $N$. |
| `names` | `None` | Parameter names (defaults to `["theta_0", ..., "theta_{N-1}"]`). |
| `prior_transforms` / `cdf_transforms` | `None` | Lists of 1D inverse-CDF / CDF callables (identity if `None`). |
| `boundaries` | `None` | `"reflective"` (default), `"periodic"`, bool, or per-dimension sequence (also settable via `"boundary"` / `"periodic"` keys in `from_distributions` dicts). |
| `dist_configs` | *required* (`from_distributions`) | List of dicts or tuples (`"uniform"`/`"unif"`, `"normal"`/`"norm"`, `"beta"`, `"gamma"`, `"lognormal"`/`"lognorm"`, `"exponential"`/`"expon"`/`"exp"`, `"custom"`/`"log_prior"`/`"tabulated"`). |
| `log_prior`, `bounds`, `joint` | *required* (`from_log_prior`), `False` | Separable 1D `log_prior` callable(s) or coupled $N$-D `log_prior` (`joint=True`) tabulated on uniform grids over finite `bounds` (`n_grid` points/axis, `interp="linear"` or `"pchip"`). |

### `OrthonormalBasis`, `ActiveSubspaceBasis` & `discover_active_subspace`

| Parameter / Method | Default | Description |
| :--- | :--- | :--- |
| `OrthonormalBasis(..., index_type="total_degree")` | `"total_degree"` | `"total_degree"`, `"tensor_product"`, `"additive"`, `"hyperbolic_cross"`, or `"custom"` (when `multi_indices` is supplied). |
| `q_norm`, `anisotropy_weights`, `max_interaction`, `max_terms` | `0.5`, `None`, `None`, `None` | Hyperbolic-cross quasi-norm exponent ($q \in (0, 1]$), positive per-axis weights, max interaction order, and optional term cap. |
| `ActiveSubspaceBasis(..., coord_map="probit")` | `"probit"` | Coordinate map (`"probit"` or `"affine"`), `sub_basis` / `sub_basis_cls=LegendreBasis`, `sub_index_type="hyperbolic_cross"`, `sub_q_norm=0.7`, `additive_residual=False`, `residual_degree=2`. |
| `discover_active_subspace(..., method="auto")` | `"auto"` | Subspace estimator: `"auto"` (`exact_grad` $\to$ `fd_grad` $\to$ `surrogate_grad` $\to$ `sir_phd`), `"sir_phd"`, `"fd_grad"`, `"local_linear"`, `"surrogate_grad"`, `"exact_grad"`; `rank` or `energy_threshold=0.95` (`max_rank=16`). |

### `Surrogate` Sparse & Evidence Methods

| Method / Parameter | Default | Description |
| :--- | :--- | :--- |
| `fit_ridge(..., lmbda=1e-6, weights=None, pool=None)` | `lmbda=1e-6` | Weighted Gram-regularized ridge regression. |
| `fit_lasso(..., lmbda_l1=None, lmbda_l2=1e-6, selection="loo", n_lambdas=20, min_lambda_ratio=1e-4, refit_ridge=True, prune=False, prune_tol=1e-8, ebic_gamma=0.5)` | `selection="loo"` | Elastic-Net CD/FISTA path selection (`"loo"`, `"ebic"`, `"kfold"`), debiased Ridge refit, and optional basis pruning. |
| `prune_basis(tol=1e-8, max_terms=None, preserve_downward_closed=False)` | `tol=1e-8` | Remove inactive multi-indices below threshold while keeping $\mathbf{0}$ (and ancestors if `preserve_downward_closed=True`). |
| `expand_basis_adaptive(u_points, residuals, max_add=20, max_degree=None, max_interaction=2, top_dims=12)` | `max_add=20` | Add top OMP-scored reduced-margin candidates along active/correlated dimensions. |
| `compute_log_evidence(method="auto", n_quad=None, n_mc=16384, sparse_level=None)` | `method="auto"` | Surrogate integration (`"auto"`, `"exact"`, `"quadrature"`, `"sparse_grid"`, `"laplace_mc"`, `"mc"`, `"geometric"`). |

### `FlowSurrogate` Parameters (`flow.py`, `pip install basilar[flow]`)

| Parameter | Default | Description |
| :--- | :--- | :--- |
| `dimension` | *required* | Parameter dimension $N$. |
| `n_transforms`, `n_neurons`, `n_blocks_per_transform`, `num_bins` | `4`, `32`, `2`, `6` | RQS `CouplingNSF` depth, hidden width, residual blocks per transform, and spline bins. |
| `linear_transform` | `"lu"` | Cross-dimension linear mixing before each coupling layer (`"lu"`, `"permutation"`, `"svd"`, or `None`; disabled for $N=1$). |
| `tail_type`, `tail_bound` | `"linear"`, `5.0` | Spline tail behavior outside `[-tail_bound, tail_bound]` in `Logit`-warped latent space. |
| `lr`, `weight_decay`, `batch_size` | `5e-3`, `1e-4`, `256` | `AdamW` learning rate, weight decay, and minibatch size. |
| `epochs_init`, `epochs_step` | `60`, `25` | Training epochs at $k=0$ and warm-started adaptation steps $k \ge 1$. |
| `tail_clip_nats`, `kl_weight` | `25.0`, `0.10` | Bulk threshold from $y_{\max}$ and forward-KL regularization weight on filtered MCMC samples. |
| `residual_basis`, `residual_lmbda` | `None`, `1.0` | Optional `Basis` fitted in $z_{\text{box}} = \Phi_{\mathcal{N}}(z_{\text{unc}})$ and its Ridge penalty. |
| `dtype`, `eps`, `num_threads`, `seed` | `"float64"`, `1e-7`, `1`, `None` | Precision, boundary safety margin, PyTorch CPU thread cap, and RNG seed. |

### `Sampler` Initialization, Adaptation & Production

| Method / Parameter | Default | Description |
| :--- | :--- | :--- |
| `Sampler(log_likelihood, basis=None, prior=None, lmbda=1e-6, output_directory=None, seed=None, surrogate=None, vectorized=False)` | `lmbda=1e-6` | Initializes sampler, isolated RNG, surrogate (`basis`, `BaseSurrogate`, or `surrogate=FlowSurrogate(...)`), optional vectorized serial batch evaluation (`vectorized=True` passes `(M, N)` batches directly to `log_likelihood`), and file/stream logger. |
| `num_samples` | *required* | Adaptation pool size $N$ (number of parallel walkers). |
| `max_iters` | `100` | Maximum adaptation iterations. |
| `method` | `"auto"` | Proposal kernel: `"auto"` (`"hybrid_flow"` for non-periodic `FlowSurrogate`, else `"hmc"`), `"hmc"`, `"mala"`, `"neutra_hmc"`, `"imh"`, or `"hybrid_flow"`. |
| `adapt_mcmc_steps` | `None` | MCMC transitions per adaptation iteration (`None` uses `3` when `is_normalized_density=True` and $N \ge 8$, else `1`). |
| `proposal_std` | `0.02` | Initial MALA step scale $\sigma_{\text{prop}}$. |
| `hmc_steps` | `10` | Leapfrog steps per HMC proposal. |
| `step_size` | `0.01` | Initial leapfrog step size $\epsilon$. |
| `mass_diag` | `None` | Diagonal mass matrix $M$ (defaults to $\mathbf{1}_N$). |
| `tau_Z` | `1e-3` | Convergence threshold on $|\log Z^{(k)} - \log Z^{(k-1)}|$. |
| `tau_alpha` | `1e-3` | Convergence threshold on $\Delta\alpha_{\text{rel}}$. |
| `tau_R2` | `0.95` | Minimum surrogate $R^2$ on current MCMC samples. |
| `patience_window` | `5` | Consecutive iterations satisfying all tolerances to stop. |
| `expansion_patience` | `5` | Consecutive low-$R^2$ iterations before basis expansion. |
| `n_jobs` | `1` | Worker processes (`-1` uses `get_available_cpus()`, respecting `SLURM_CPUS_PER_TASK` and `os.sched_getaffinity`). |
| `pool` | `None` | Optional reusable worker pool (`multiprocessing.Pool`, `MPICommPool`, or `concurrent.futures.Executor` such as `ProcessPoolExecutor`/`MPIPoolExecutor`). |
| `resample_uniform` | `True` | Append fresh uniform points each iteration to stabilize global fit. |
| `resample_fraction` | `0.05` | Fraction of $N$ resampled uniformly per iteration. |
| `max_uniform_samples` | `None` | Maximum size of `U_init` (defaults to `num_samples`; ignored when `uniform_pool_strategy="unbounded"`). |
| `uniform_pool_strategy` | `"hybrid"` | Pool pruning strategy: `"hybrid"` (leverage + residual), `"leverage"` (D-optimal), `"fifo"` (sliding window), or `"unbounded"`. |
| `leverage_fraction` | `0.75` | Fraction of `max_uniform_samples` reserved for top combined-pool leverage points in `"hybrid"` mode (`[0.0, 1.0]`). |
| `fit_method` | `"ridge"` | Coefficient solver: `"ridge"`, `"lasso"`, or `"elastic_net"` (with debiased Ridge refit). |
| `lmbda_l1` | `None` | Explicit L1 penalty strength; `None` selects automatically via `lasso_selection`. |
| `lasso_selection` | `"loo"` | Path selection criterion: `"loo"` (Blatman–Sudret corrected), `"ebic"`, or `"kfold"`. |
| `prune_basis` | `False` | Remove zeroed terms (`\|alpha\| <= prune_tol`) from multi-index bases after LASSO fit. |
| `prune_tol` | `1e-8` | Coefficient magnitude threshold for `prune_basis`. |
| `expansion_strategy` | `"auto"` | Basis growth strategy: `"auto"` (`"adaptive"` for `hyperbolic_cross`/`custom`, else `"degree"`), `"degree"`, `"adaptive"`, or `"anisotropic_hc"`. |
| `expansion_max_add` | `20` | Maximum terms added per `"adaptive"` reduced-margin expansion step. |
| `expansion_max_interaction` | `2` | Maximum interaction order for `"adaptive"` / `"anisotropic_hc"` expansion. |
| `max_basis_degree` | `None` | Optional upper cap on per-axis degree during automatic expansion. |
| `adapt_subspace` | `False` | Periodically update `W1` of `ActiveSubspaceBasis` via `discover_active_subspace`. |
| `subspace_method` | `"auto"` | Subspace estimator: `"auto"`, `"sir_phd"`, `"fd_grad"`, `"local_linear"`, or `"surrogate_grad"`. |
| `subspace_update_interval` | `5` | Adaptation iteration interval between `W1` updates when `adapt_subspace=True`. |
| `initial_beta` | `1.0` | Starting inverse temperature $\beta_0 \in (0, 1]$ for optional geometric annealing in `fit_surrogate` (`beta_k = initial_beta ** (1 - (k-1)/tempering_iters)`). |
| `tempering_iters` | `0` | Number of initial tempered adaptation iterations (convergence stopping is gated until $k > \text{tempering\_iters}$). |
| `de_jump_prob` | `0.0` | (`fit_surrogate`/`sample`) Per-iteration probability in $[0, 1]$ of running a DE-MC global mode-jumping step during adaptation (requires $N \ge 3$; skips HMC/MALA step-size tuning on jump iterations). |
| `de_jump_prob` (prod) / `prod_de_jump_prob` (`sample`) | `0.0` | (`sample_production` / `sample`) Production-phase DE-MC probability: `0.0` (default, independent chains), float in `(0, 1]`, or `"auto"` (calibrates $p_{\mathrm{DE}} \in [0.10, 0.35]$ via zero-eval `assess_multimodality()`, else `0.0` for unimodal targets). Requires `n_chains >= 3`. |
| `seed` | `None` | Per-call RNG seed override for reproducible adaptation and production runs. |
| `num_steps` | `None` | (`sample` / `sample_production`) Production steps per chain (`None` in `sample` skips production and returns `history`). |
| `initial_state`, `n_chains`, `burn_in`, `thinning`, `tune`, `return_chains` | `None`, `None`, `0`, `1`, `False`/`True`, `False` | Production chain initialization, count (defaults to `max(1, n_jobs)`), warmup, thinning, per-chain warmup tuning (`tune=True` default in `sample`, `False` in `sample_production`), and chain shape `(n_chains, num_steps, N)` vs flattened. |

### `Sampler.parallel_pool` & Parallel Backends

| Parameter / Option | Default | Description |
| :--- | :--- | :--- |
| `n_jobs` | `1` | Local worker count for `backend="multiprocessing"` (`-1` calls `get_available_cpus()`, `<= 1` yields `None` for serial execution). |
| `warmup` | `True` | Pay multiprocessing worker startup/import cost upfront via a `_warmup_worker` barrier inside `parallel_pool`. |
| `backend` | `"multiprocessing"` | `"multiprocessing"` (`forkserver`/`spawn` local pool with single-threaded BLAS) or `"mpi"` (`MPICommPool` via optional `mpi4py`, installed with `pip install basilar[mpi]`). |
| `comm` | `None` | Optional MPI communicator for `backend="mpi"` (defaults to `MPI.COMM_WORLD`). |

### Basis Multi-Index Selection (`index_type`)

| `index_type` | Basis Size $J$ | Cross-Dimension Terms | Gradient / Auto-Evidence Cost | Recommended Use |
| :--- | :--- | :--- | :--- | :--- |
| `"total_degree"` | $\binom{N+p}{p}$ | Total order $\sum_d \nu_d \le p$ | $O(M\operatorname{nnz}(\mathcal{I}))$ sparse kernel & `contract_gradient`; quadrature ($N \le 3$) or Fubini factored ($N \ge 4$) | Default for low-to-moderate dimensions ($N \lesssim 8$) with coordinate correlations |
| `"tensor_product"` | $(p+1)^N$ | Full interactions ($\max_d \nu_d \le p$) | $O(M\operatorname{nnz}(\mathcal{I}))$ sparse kernel (or $O(NJM)$ for B-spline); quadrature ($N \le 3$) or factored/`laplace_mc` ($N \ge 4$) | Very low dimensions ($N \le 3$) needing full axis-wise polynomial/spline grids |
| `"additive"` | $1 + Np$ | None (separable $\alpha_0 + \sum_d f_d(u_d)$) | $O(MNp)$ sparse fast path; exact 1D-factorized Gauss-Legendre evidence ($O(N n_{\text{1D}})$) | High dimensions ($N \gtrsim 16$) or coupled/multimodal targets paired with MH + RIS/PSIS-RIS/bridge correction |
| `"hyperbolic_cross"` | Weighted $q$-norm $\le p$ | Anisotropic interactions ($\|\boldsymbol{\nu}\|_0 \le s_{\max}$) | $O(M\operatorname{nnz}(\mathcal{I}))$ sparse kernel & `contract_gradient`; Fubini factored evidence | High dimensions ($N \gg 10$) with sparse/anisotropic couplings & LASSO/adaptive growth |
| `"custom"` | User / adaptive $J$ | Arbitrary downward-closed or pruned | $O(M\operatorname{nnz}(\mathcal{I}))$ sparse kernel & `contract_gradient`; Fubini factored evidence | Post-pruning or OMP reduced-margin adaptive multi-index sets |
| `"active_subspace"` | $J_{\text{sub}}(r,p) + N p_{\text{res}}$ | Low-rank rotated $W_1^\top u$ + optional additive | $O(M(Nr + \operatorname{nnz}(\mathcal{I}_{\text{sub}}) + N p_{\text{res}}))$; 1D-tilted QMC evidence | High dimensions ($N \gg 100$) with rotated ridges or low-rank correlation structure |
| `"simplex"` | `#nodes` ($\ge 2^N$) | Piecewise-linear simplex coupling | $O(M \cdot \text{triangulation})$ + per-simplex affine constants; exact Hermite-Genocchi evidence | `SimplexLinearBasis` only (set automatically; unstructured low-D adaptive refinement) |

### `Sampler.estimate_evidence` Reference

| Method / Option | Scope & Behavior |
| :--- | :--- |
| `estimate_evidence(..., method="ris")` | Default Gelfand-Dey RIS $\log \hat{Z}$ & IACT-adjusted SE (0 extra evals; warns if Pareto $\hat{k} \ge 0.7$). |
| `estimate_evidence(..., method="psis_ris")` | Pareto-smoothed RIS stabilizing moderately heavy weight tails ($0.5 \le \hat{k} < 0.7$, 0 extra evals). |
| `estimate_evidence(..., method="truncated_ris", hpd_fraction=0.80)` | HPD-ellipsoid truncated RIS with guaranteed finite variance (0 extra evals; alias `"thm"`). |
| `estimate_evidence(..., method="bridge", n_bridge_samples=None)` | Optimal Meng-Wong Bridge Sampling (0 extra evals if `n_bridge_samples=0` or custom `proposal_samples`/`proposal_target_values`; else calibrated logit-normal + uniform mixture, or defensive flow + uniform mixture for `FlowSurrogate`). |
| `estimate_evidence(..., method="forward_is", n_is_samples=None)` | Forward Importance Sampling for normalized `FlowSurrogate` models (draws `n_is_samples` i.i.d. flow samples; warns if Pareto $\hat{k} \ge 0.7$). |
| `estimate_evidence(..., method="surrogate")` | Pure surrogate log-evidence $\log \tilde{Z}$ via `surrogate_method` (0 extra evals; reports Owen-scrambled QMC SE when QMC is used, else `0.0`). |
| `estimate_evidence(..., n_qmc_replicates=8, qmc_seed=42)` | Controls Owen-scrambled Sobol replicate count and seed for QMC surrogate SE propagation in `ris`/`psis_ris`/`surrogate`. |
| `estimate_evidence(..., return_diagnostics=True)` | Appends diagnostics dict (`method`, `surrogate_method`, `pareto_k`, `ess_weights`, `iact_weights`, `log_z_surrogate`, `log_z_surrogate_err`, `n_extra_evals`; plus `log_z_mc_err` for `ris`/`psis_ris`). |

---

## 5. Known Limitations & Edge Cases

1. **Separable Priors**: `Prior` applies 1D marginal transforms independently per coordinate; correlated priors must be encoded inside `log_likelihood` or via a custom joint `map_u_to_theta` subclass.
2. **Piecewise-Constant Basis Gradients**: `HaarBasis` and `WalshBasis` have zero analytical gradients almost everywhere ($\nabla_u \tilde{L} \equiv 0$), so HMC/MALA proposals with these bases reduce to symmetric random walks in momentum/noise. Smooth bases (`LegendreBasis`, `FourierBasis`, `BSplineLinearBasis`) are recommended for gradient-informed proposals.
3. **High-Dimensional Quadrature, Tensor & Bridge Scaling**: Tensor-product quadrature scales exponentially as $O(n_{\text{quad}}^N)$ and automatically switches to Fubini component factorization, mode-aware `laplace_mc`, or uniform Sobol QMC for $N \ge 4$ or grids $> 65{,}536$ points. Explicit 3rd-order interaction tensors in `method="geometric"` are skipped for $J > 250$ due to $O(J^3)$ memory. Generic logit-normal `"bridge"` proposals also suffer poor sample overlap in $N \gg 16$ unless supplied with a tailored `proposal_log_prob`, whereas surrogate-guided `"psis_ris"` remains accurate to $N \ge 256$.
4. **Heavy-Tailed Surrogate Extrapolation in Plain RIS**: Plain `method="ris"` can suffer infinite variance if polynomial overshoot makes $\tilde{L}(u) \gg L(u)$ in posterior tails. BASILAR automatically monitors the GPD tail index $\hat{k}$ (`pareto_k >= 0.7` triggers a warning) and provides `method="psis_ris"`, `"truncated_ris"` (unconditionally bounded weights), and `"bridge"` (bidirectional bounded weights) to eliminate this failure mode.
5. **Active Subspace Sample Complexity & Coordinate Mapping**: Gradient-free `"sir_phd"` obeys random-matrix (BBP) signal-to-noise limits $\Omega(\sqrt{N/M})$ on dense high-dimensional subspaces; when $M \sim O(N)$ in $N \gg 100$ with steep symmetric ridges, `"fd_grad"` (costing $n_{\text{probes}} \cdot (N+1)$ calls) or `"exact_grad"` provides exact subspace recovery. On `ActiveSubspaceBasis`, `coord_map="probit"` clips extreme tail probabilities to $[10^{-7}, 1 - 10^{-7}]$ (zeroing the clipped derivative) and is strongly preferred over `"affine"` for dense projections.
6. **LASSO Pruning & Over-Parameterized Supports**: Enabling `prune_basis=True` during early adaptation ($k = 1$) on dense/all-active targets with small $N$ can prematurely drop genuine weak terms; reserve `prune_basis=True` for sparse targets or sufficiently large $N$. In `lasso_path_select`, `"loo"` strongly penalizes candidate supports with $|\mathcal{S}| \ge M - 1$.
7. **Simplex Convex Hull & Hypercube Corners**: `SimplexLinearBasis` initializes with the $2^N$ corners of $[0, 1]^N$ (scaling exponentially in $N$) and returns `0.0` outside the Delaunay convex hull (`find_simplex == -1`), restricting it to low-dimensional unstructured domains.
8. **Uniform Pool Growth in `"unbounded"` Mode**: By default `U_init` is capped at `max_uniform_samples = num_samples` via combined-pool leverage + residual pruning (`uniform_pool_strategy="hybrid"`). Explicitly selecting `uniform_pool_strategy="unbounded"` restores linear growth of `U_init` ($N + K \cdot m_{\text{new}}$), increasing `fit_ridge` / `fit_lasso` cost over long runs.
9. **Parallel Execution, Pickling & MPI**: Both local `multiprocessing` (`forkserver` on Linux/Unix, `spawn` on Windows/macOS) and MPI (`MPICommPool` / `MPIPoolExecutor`) require `log_likelihood` and `prior` callables to be picklable (module-level functions, not local `lambda`s); local `parallel_pool()` catches pickling/spawn failures and falls back cleanly to serial execution. For best multi-core scaling in `sample_production()`, choose `n_chains` as a multiple of `n_jobs` to avoid wave quantization, avoid oversubscribing beyond physical cores when using SMT threads with CPU-heavy targets, and note that very fast (<1 ms) analytic likelihoods are IPC-bound during multiprocessing `fit_surrogate` iterations (use `vectorized=True` for serial `(M, N)` batch evaluation on fast NumPy/JAX/PyTorch likelihoods). Using `backend="mpi"` requires installing the optional `mpi` extra (`pip install basilar[mpi]`) and launching scripts via `mpirun` / `srun` where non-root ranks invoke `pool.wait()`.
10. **Normalizing Flow Surrogates (`FlowSurrogate`)**: Requires `pip install basilar[flow]`. Periodic priors are incompatible with `neutra_hmc` / `hybrid_flow` and automatically route `method="auto"` to $u$-space `hmc`. When isolated uniform anchor points remain in extreme corners where $\log q_\phi(u)$ decays faster than $L(u)$ due to the `Logit` Jacobian, unweighted all-point $R^2$ on `U` can understate bulk fit accuracy (`mae` / `r2` on bulk samples remains high). In high dimensions ($N \ge 16$), 0-extra-eval `psis_ris` and `forward_is` can exhibit $\hat{k} \ge 0.7$; `method="bridge"` is recommended for bounded-variance evidence estimation.
11. **Deeply Separated Multimodal Targets & QMC Uncertainty**: On posteriors with modes separated by deep low-density valleys, local HMC/MALA adaptation walkers can miss isolated modes; opt into annealed tempering (`initial_beta < 1`, `tempering_iters > 0`) and Differential-Evolution global mode jumps (`de_jump_prob > 0`, e.g., `0.15`–`0.25`) to bridge barriers early in adaptation without biasing the frozen $\beta = 1$ production phase. For non-factorizable surrogates relying on QMC, `estimate_evidence` now automatically estimates and propagates Owen-scrambled Sobol replicate standard error (`log_z_surrogate_err`) in quadrature with the IACT-scaled Monte Carlo SE.
