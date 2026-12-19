<p align="center">
  <img src="https://raw.githubusercontent.com/matteobreschi/basilar/main/docs/basilar_logo.png"
       alt="BASILAR overview" width="330">
</p>

# BASILAR

### Bayesian-Aitchisonian Sampler and Integrator with Log-surrogate Adaptive Regression

[![Python Version](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

BASILAR is a Python package for Bayesian inference when evaluating the target
log-likelihood is expensive. It maps parameter spaces to the unit hypercube
$[0, 1]^N$ using prior transforms, fits an adaptive basis-function surrogate,
and uses its gradients to guide HMC or MALA proposals. Every proposal is
corrected against the exact target with Metropolis-Hastings, so surrogate error
affects sampling efficiency rather than the target distribution.

## Features

- **Prior transforms:** map uniform coordinates to uniform, normal, beta, gamma,
  lognormal, or exponential marginal priors with `Prior`.
- **Basis functions:** `LegendreBasis`, `FourierBasis`, `HaarBasis`,
  `WalshBasis`, `BSplineLinearBasis`, `SimplexLinearBasis`, and
  `ActiveSubspaceBasis` on $[0, 1]^N$.
- **Normalizing flow surrogates (`FlowSurrogate`):** `Logit`-warped Rational
  Quadratic Spline flows (`glasflow`) with an optional $z$-space Hilbert-space
  residual basis, Latent-Space NeuTra HMC, and Independent MH (`hybrid_flow`).
- **Adaptive surrogate fitting:** initial projection followed by regularized
  fitting, optional uniform-point refresh, proposal tuning, and basis expansion.
- **Exact posterior sampling:** surrogate-guided HMC, MALA, NeuTra HMC, and IMH
  with exact Metropolis-Hastings correction, plus parallel multiprocessing and
  MPI (`MPICommPool`) execution.
- **Evidence estimation:** integrate the surrogate or use RIS, PSIS-RIS,
  Truncated RIS, Meng–Wong Bridge Sampling, or Forward IS (`FlowSurrogate`) to
  debias against the exact target.
- **Compositional transforms:** closure and ALR, CLR, and ILR transformations.
- **Diagnostics and output:** serialization, 1D reconstruction plots, MCMC
  diagnostics, and optional sampler output artifacts.

## Installation

Install BASILAR from PyPI:

```bash
pip install basilar
```

Or, from the project directory, install in editable mode for development:

```bash
pip install -e .
```

Install the test dependencies with:

```bash
pip install -e ".[test]"
```

### Optional Backends: `[flow]` and `[mpi]`

- **Normalizing Flow surrogate (`[flow]`):** installs `torch>=2.0.0`
  and `glasflow>=0.4.0` for `FlowSurrogate`:

  ```bash
  pip install -e ".[flow]"
  ```

- **MPI cluster parallelization (`[mpi]`):** installs `mpi4py>=3.1.0` (requires a
  working system MPI implementation such as OpenMPI, MPICH, or MS-MPI):

  ```bash
  pip install -e ".[mpi]"
  ```

  Run SPMD scripts across $K$ ranks using `backend="mpi"`:

  ```bash
  mpirun -n 4 python my_inference_script.py
  ```

  Inside `my_inference_script.py`, wrap the sampler with `sampler.parallel_pool(backend="mpi")`
  so rank `0` drives `Sampler` while worker ranks enter `pool.wait()`.

  You can combine extras if needed:

  ```bash
  pip install -e ".[flow,mpi,test]"
  ```

## Quickstart

### Compositional data transforms

```python
import numpy as np
import basilar as bs

x = np.array([
    [0.1, 0.2, 0.7],
    [0.3, 0.3, 0.4],
])

y = bs.ilr(x)
x_reconstructed = bs.ilr_inv(y)
print("ILR coordinates:\n", y)
print("Round-trip:\n", x_reconstructed)
```

### Evaluate a basis and its gradient

```python
import numpy as np
import basilar as bs

basis = bs.LegendreBasis(
    dimension=2,
    max_degree=2,
    index_type="total_degree",
)
u = np.array([0.4, 0.6])

values = basis.evaluate(u)
gradients = basis.gradient(u)
print("Number of basis functions:", len(basis.multi_indices))
print("Constant basis value:", values[0])
print("Gradient of the second basis function:", gradients[1])
```

### Specify physical-space priors

`Sampler` evaluates the target at physical parameters after mapping each
unit-hypercube point through the supplied `Prior`. Without a prior, this map is
the identity.

```python
import basilar as bs

prior = bs.Prior.from_distributions(
    [
        {"type": "uniform", "a": -3.0, "b": 3.0},
        {"type": "uniform", "a": -2.0, "b": 6.0},
    ],
    names=["x", "y"],
)

def target_log_likelihood(theta):
    x, y = theta
    return -0.5 * (x**2 + y**2)

basis = bs.LegendreBasis(dimension=2, max_degree=3)
sampler = bs.Sampler(target_log_likelihood, basis, prior=prior)
```

`Prior.from_distributions` also supports `"normal"`, `"beta"`, `"gamma"`,
`"lognormal"`, and `"exponential"` distributions. Custom transforms can be
provided through `Prior(dim=..., prior_transforms=[...])`.

### Fit and use a surrogate

For direct surrogate fitting, provide training coordinates and target values in
the unit-hypercube coordinates:

```python
import numpy as np
import basilar as bs

basis = bs.LegendreBasis(dimension=2, max_degree=2)
surrogate = bs.Surrogate(basis)

def target_log_likelihood_u(u):
    return -0.5 * np.sum((u - 0.5) ** 2) / 0.15**2

rng = np.random.default_rng(42)
u_points = rng.uniform(0.0, 1.0, size=(100, 2))
target_values = np.array([target_log_likelihood_u(u) for u in u_points])

surrogate.fit_ridge(u_points, target_values, lmbda=1e-6)
print("Surrogate value:", surrogate.evaluate([0.5, 0.5]))
print("Surrogate evidence:", surrogate.compute_evidence())
```

`Surrogate.compute_evidence()` integrates the fitted surrogate (using
`method="auto"` by default); it is not, by itself, a bias-corrected estimate of
the exact target evidence. See the RIS example below for that estimate.

### Adapt the sampler and draw posterior samples

With the default prior, the target receives coordinates directly in
$[0, 1]^N$. This example first adapts the surrogate, then runs production
sampling using the frozen surrogate:

```python
import numpy as np
import basilar as bs

def target_log_likelihood_u(u):
    return -0.5 * np.sum((u - 0.5) ** 2) / 0.15**2

basis = bs.LegendreBasis(dimension=1, max_degree=2)
sampler = bs.Sampler(target_log_likelihood_u, basis)

# Adapt the surrogate and tune the proposal. This returns adaptation history.
history = sampler.sample(
    num_samples=100,
    max_iters=10,
    method="hmc",
    hmc_steps=5,
    step_size=0.02,
)

# Draw exact target samples using the adapted surrogate.
samples, target_values = sampler.sample_production(
    num_steps=1000,
    method="hmc",
    hmc_steps=5,
    step_size=0.02,
)
print("Final adaptation R²:", history[-1]["r2"])
print("Production sample shape:", samples.shape)
```

Use `method="mala"` for MALA proposals. `Sampler.sample(...)` also accepts
`num_steps`; when provided, it runs adaptation and production sampling in one
call and returns `(samples, target_values)`. When `output_directory` is set on
the sampler, BASILAR saves adaptation and production artifacts there, including
history, evidence trajectory, run summary, diagnostics, and sample trajectories.

### Estimate evidence and plot results

The sampler's default evidence estimator uses reverse importance sampling (RIS)
with exact target values from posterior samples. It returns `(log_evidence,
log_evidence_error)`:

```python
log_z, log_z_error = sampler.estimate_evidence(samples, target_values)
print(f"log Z = {log_z:.4f} ± {log_z_error:.4f}")

bs.save_results(history, "mcmc_history.pkl")
loaded_history = bs.load_results("mcmc_history.pkl")
bs.plot_results_1d(
    history=loaded_history,
    sampler=sampler,
    target_func=target_log_likelihood_u,
    filepath="reconstruction_diagnostics.png",
    production_samples=samples,
)
```

`plot_results_1d` is intended for one-dimensional targets. For surrogate
integration, `Surrogate.compute_log_evidence()` supports `auto`, `exact`,
`quadrature`, `mc`, and `geometric` methods. The geometric method is an
approximation; the default `auto` method selects a suitable integration
approach for the basis and dimension.

### Use a Normalizing Flow Surrogate (`FlowSurrogate`)

With `pip install -e ".[flow]"` installed, you can pass a `FlowSurrogate`
(optionally extended with a $z$-space Hilbert-space `residual_basis`) to
`Sampler`. By default, `method="auto"` selects `"hybrid_flow"` (80% Latent-Space
NeuTra HMC + 20% Independent MH) on non-periodic priors:

```python
import basilar as bs

res_basis = bs.LegendreBasis(dimension=4, max_degree=2, index_type="additive")
flow = bs.FlowSurrogate(dimension=4, residual_basis=res_basis, seed=42)
sampler = bs.Sampler(target_log_likelihood_u, surrogate=flow, seed=42)

samples, target_values = sampler.sample(
    num_samples=250,
    max_iters=8,
    num_steps=300,
    burn_in=100,
    n_chains=4,
    method="auto",
    step_size=0.25,
)
log_z, log_z_err = sampler.estimate_evidence(
    samples, target_values, method="bridge", n_bridge_samples=300
)
```

## Testing

Run the test suite from the project directory:

```bash
pytest -v
```

## License

This project is licensed under the MIT License.
