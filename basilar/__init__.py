"""
BASILAR: Bayesian-Aitchisonian Sampler and Integrator with Log-surrogate Adaptive Regression.

A Python package implementing adaptive orthogonal basis surrogate models, 
Aitchison log-ratio transformations for compositional data, prior transformations, 
and exact Metropolis-Hastings HMC/MALA samplers on uniform/simplex spaces.
"""

from .utils import (
    closure,
    alr,
    alr_inv,
    clr,
    clr_inv,
    default_ilr_basis,
    ilr,
    ilr_inv,
    split_r_hat,
    bulk_ess,
    tail_ess,
)

from .basis import (
    generate_multi_indices,
    reduced_margin,
    OrthonormalBasis,
    FourierBasis,
    LegendreBasis,
    MixedOrthonormalBasis,
    HaarBasis,
    WalshBasis,
    BSplineLinearBasis,
    SimplexLinearBasis,
)

from .sparse import (
    compute_coordinate_sensitivities,
    estimate_anisotropy_weights,
)

from .subspace import (
    discover_active_subspace,
    ActiveSubspaceBasis,
)

from .priors import (
    uniform_inv,
    normal_inv,
    beta_inv,
    gamma_inv,
    lognormal_inv,
    exponential_inv,
    Prior,
)

from .surrogate import BaseSurrogate, BasisSurrogate, Surrogate
from .flow import FlowSurrogate, SubspaceFlowSurrogate

from .proposal import (
    reflect_boundaries,
    apply_boundaries,
    boundary_reflecting_leapfrog,
)

from .sampler import (
    Sampler,
)

from .postprocessing import (
    save_results,
    load_results,
    plot_results_1d,
)

__version__ = "0.1.0"
__author__ = "BASILAR Developers"

__all__ = [
    # Transformations
    "closure",
    "alr",
    "alr_inv",
    "clr",
    "clr_inv",
    "default_ilr_basis",
    "ilr",
    "ilr_inv",
    "split_r_hat",
    "bulk_ess",
    "tail_ess",
    
    # Bases & Sparse/Subspace Extensions
    "generate_multi_indices",
    "reduced_margin",
    "OrthonormalBasis",
    "FourierBasis",
    "LegendreBasis",
    "MixedOrthonormalBasis",
    "HaarBasis",
    "WalshBasis",
    "BSplineLinearBasis",
    "SimplexLinearBasis",
    "compute_coordinate_sensitivities",
    "estimate_anisotropy_weights",
    "discover_active_subspace",
    "ActiveSubspaceBasis",
    
    # Priors
    "uniform_inv",
    "normal_inv",
    "beta_inv",
    "gamma_inv",
    "lognormal_inv",
    "exponential_inv",
    "Prior",
    
    # Surrogate
    "BaseSurrogate",
    "BasisSurrogate",
    "Surrogate",
    "FlowSurrogate",
    "SubspaceFlowSurrogate",
    
    # Sampler
    "reflect_boundaries",
    "apply_boundaries",
    "boundary_reflecting_leapfrog",
    "Sampler",
    
    # Post-processing / Visualization
    "save_results",
    "load_results",
    "plot_results_1d",
]
