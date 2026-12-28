# BASILAR Sampler Logic & Architecture

Unified end-to-end scheme of the `basilar` sampler (`basilar/sampler.py`) and its supporting modules. For full mathematical formulations, module-by-module details, and configuration references, see [SPEC.md](SPEC.md).

## Unified End-to-End Architecture & Execution Scheme

```mermaid
flowchart TD
    subgraph SETUP["0. Initialization & Core Components"]
        USER["User Inputs: log_likelihood(theta), prior (Prior), basis (OrthonormalBasis) or surrogate (BaseSurrogate)"]
        INIT["Sampler.__init__\nsets Prior, Surrogate or FlowSurrogate, RNG, logger\noptional vectorized=True for (M, N) batch calls"]
        SURR_TYPE{"Surrogate Type"}
        BASIS_MOD["Surrogate (surrogate.py)\n+ OrthonormalBasis (basis.py: Fourier, Legendre, Haar, Walsh, BSpline, Simplex)\n+ ActiveSubspaceBasis (subspace.py)"]
        FLOW_MOD["FlowSurrogate & SubspaceFlowSurrogate (flow.py)\nLogit + CouplingNSF | Circular RQS (boundaries='periodic')\n+ optional residual_basis / ActiveSubspace W1 + additive Legendre"]
        POOL_CTX["Sampler.parallel_pool (parallel.py)\ncreate_mp_pool (forkserver/spawn, _WORKER_STATE)\nor MPICommPool (SPMD bcast_state)"]

        USER --> INIT --> SURR_TYPE
        SURR_TYPE -- "Basis" --> BASIS_MOD
        SURR_TYPE -- "Normalized Flow" --> FLOW_MOD
        INIT --> POOL_CTX
    end

    subgraph ENTRY["Entry Point: Sampler.sample(...)"]
        SAMPLE_CALL["Sampler.sample(num_samples, num_steps, method='auto', ..., adapt_mass_matrix=False, jitter_steps=False, surrogate_clip_range=500.0, bulk_weight_gamma=0.0, max_tree_depth='auto', mass_matrix_type='diagonal')\n_resolve_sampling_method() -> hmc | mala | imh | neutra_hmc | hybrid_flow | surrogate_nuts | neutra_nuts\nsplits seed -> fit_seed, prod_seed"]
    end

    POOL_CTX --> SAMPLE_CALL

    subgraph PHASE1["Phase 1: Initialization (k = 0) in Sampler.fit_surrogate"]
        P1_U["Draw N uniform points U ~ Uniform([0, 1]^dim)"]
        P1_EVAL["Sampler._evaluate_target_batch(U)\nPrior.map_u_to_theta(u) -> log_likelihood(theta)\n(serial vectorized batch when vectorized=True)"]
        P1_FIT["surrogate.fit_initial(U, y)\nBasis: L2 project() | Flow: train CouplingNSF + offset c"]
        P1_HIST["Compute mse, r2, surrogate.compute_log_evidence()\nStore history[0] and anchor pool (U_init, y_init)"]

        P1_U --> P1_EVAL --> P1_FIT --> P1_HIST
    end

    SAMPLE_CALL --> P1_U

    subgraph PHASE2["Phase 2: Dynamic Adaptation Loop (k = 1 .. max_iters)"]
        P2_DISPATCH{"Execution Mode\n(beta_k ramp if tempering_iters > 0)"}
        P2_DEMC["DE-MC Global Mode Jump\nSampler._de_mc_step (prob=de_jump_prob)\ngamma in {2.38/sqrt(2d), 1.0}"]
        P2_POOL["_mcmc_adaptation_chunk_worker\n(parallel.py: MPICommPool or multiprocessing Pool)"]
        P2_BATCH["Batched Serial Flow\nProposal.propose_*_batched"]
        P2_SER["Serial Loop\n_mcmc_chain_worker (parallel.py)"]

        P2_PROP["Proposal Kernels (proposal.py)\n- hmc: boundary_reflecting_leapfrog (diag) | dense_boundary_reflecting_leapfrog (dense, M^-1-orthogonal)\n- surrogate_nuts / neutra_nuts: Betancourt (2017) multinomial NUTS + exact outer residual MH (<=1 eval/step)\n- mala: drift + wrapped/reflective check\n- imh: FlowSurrogate.sample_and_log_prob\n- neutra_hmc: leapfrog in latent z_unc\n- hybrid_flow: 20% imh + 80% neutra_hmc\n+ Exact MH acceptance against log_likelihood(Prior.map_u_to_theta(u'))"]

        P2_UNIF{"resample_uniform?"}
        P2_PRUNE["Draw uniform or epistemic active anchors -> evaluate -> Sampler._prune_uniform_pool (adaptation.py)\nuniform | epistemic (20% defense + leverage/uncertainty) ; hybrid | leverage | fifo | unbounded"]
        P2_COMB["U_combined = vstack(U_init, U), y_combined = concat(y_init, y)"]

        P2_SUB{"adapt_subspace & interval?"}
        P2_ROT["discover_active_subspace (subspace.py) -> update_subspace(W1)"]

        P2_REFIT{"Refit Surrogate"}
        P2_RIDGE["Surrogate.fit_ridge(U_combined, y_combined, lmbda)"]
        P2_LASSO["Surrogate.fit_lasso -> sparse.py\n(lasso_path_select / coordinate_descent_elastic_net / fista) + prune_basis"]
        P2_FLOWFIT["FlowSurrogate.fit_step(U_combined, y_combined, mcmc_samples=U)"]

        P2_METRICS["Compute log_Z, delta_Z_rel, delta_alpha_rel, r2, acc_rate\nGlobal step_size / proposal_std tuning (clip [0.8, 1.25])\nAppend history[k]"]

        P2_CONV{"beta_k == 1.0 &\ndelta_Z_rel < tau_Z &\ndelta_alpha_rel < tau_alpha &\nr2 > tau_R2 for patience_window?"}
        P2_EXP_CHK{"supports_basis_expansion &\nr2 < tau_R2 for expansion_patience?"}
        P2_EXP["Basis Expansion\n- degree: expand_basis()\n- adaptive: expand_basis_adaptive + reduced_margin\n- anisotropic_hc: estimate_anisotropy_weights"]

        P2_DISPATCH -- "de_jump_prob" --> P2_DEMC --> P2_UNIF
        P2_DISPATCH -- "pool != None" --> P2_POOL --> P2_PROP
        P2_DISPATCH -- "serial Flow" --> P2_BATCH --> P2_PROP
        P2_DISPATCH -- "serial Basis" --> P2_SER --> P2_PROP
        P2_PROP --> P2_UNIF
        P2_UNIF -- "Yes" --> P2_PRUNE --> P2_COMB
        P2_UNIF -- "No" --> P2_COMB
        P2_COMB --> P2_SUB
        P2_SUB -- "Yes" --> P2_ROT --> P2_REFIT
        P2_SUB -- "No" --> P2_REFIT
        P2_REFIT -- "ridge" --> P2_RIDGE --> P2_METRICS
        P2_REFIT -- "lasso / elastic_net" --> P2_LASSO --> P2_METRICS
        P2_REFIT -- "FlowSurrogate" --> P2_FLOWFIT --> P2_METRICS
        P2_METRICS --> P2_CONV
        P2_CONV -- "No" --> P2_EXP_CHK
        P2_EXP_CHK -- "Yes" --> P2_EXP --> P2_DISPATCH
        P2_EXP_CHK -- "No" --> P2_DISPATCH
    end

    P1_HIST --> P2_DISPATCH
    P2_CONV -- "Converged (or max_iters)" --> CHECK_PROD{"num_steps is None?"}
    CHECK_PROD -- "Yes" --> OUT_HIST["Return self.history"]

    subgraph PHASE3["Phase 3: Production Sampling in Sampler.sample_production"]
        P3_INIT["Init n_chains states:\ninitial_state | warm-start from history[-1] | uniform"]
        P3_SNAP["Freeze surrogate snapshot:\n(basis, alpha) or FlowSurrogate.get_snapshot()\noptional assess_multimodality() -> prod p_DE in [0.10, 0.35]"]
        P3_WORK["Run chains (independent or lock-step DE-MC if de_jump_prob > 0/'auto')\nvia MPICommPool | Pool.imap_unordered | lock-step batched serial basis (vectorized=True)\n- burn_in + per-step continuous Dual Averaging (tune=True)\n- thinning + optional jitter_steps"]
        P3_DIAG["utils.mcmc_diagnostics (R-hat, Split R-hat, ESS, Bulk/Tail ESS, IACT)\n_maybe_save_production_artifacts (postprocessing.py)"]
        P3_OUT["Return (samples, target_values)"]

        P3_INIT --> P3_SNAP --> P3_WORK --> P3_DIAG --> P3_OUT
    end

    CHECK_PROD -- "No (pass tuned_step_size / tuned_proposal_std)" --> P3_INIT

    subgraph PHASE4["Phase 4: Evidence Estimation in Sampler.estimate_evidence (evidence.py)"]
        P4_IN["Input: production (samples, target_values) or history[-1]"]
        P4_SURR["surrogate.compute_log_evidence(method, return_err=True)\nauto -> exact | quadrature | sparse_grid | laplace_mc | mc | active_subspace\n(Owen-scrambled Sobol replicates -> log_z_surrogate_err)"]
        P4_METHOD{"Debiasing Method"}
        P4_AUTO["auto (0 extra evals)\npsis_ris -> fallback to truncated_ris if k>=0.7, low ESS, or high QMC SE"]
        P4_RIS["ris / psis_ris\n0 extra evals; psis_smooth_log_weights\nSE = hypot(se_mc_iact, se_qmc)"]
        P4_TRIS["truncated_ris (thm)\n0 extra evals; HPD ellipsoid + Sobol QMC"]
        P4_BRIDGE["bridge (Meng-Wong 1996)\n0 extra evals (history[0]) or logit-normal/flow mixture"]
        P4_FIS["forward_is\nFlowSurrogate + 10% uniform mixture"]
        P4_OUT["Return (log_Z, log_Z_err, diagnostics)\nwith chain_aware_iact, weight_ess, pareto_k, log_z_surrogate_err"]

        P4_IN --> P4_SURR --> P4_METHOD
        P4_METHOD --> P4_AUTO --> P4_OUT
        P4_METHOD --> P4_RIS --> P4_OUT
        P4_METHOD --> P4_TRIS --> P4_OUT
        P4_METHOD --> P4_BRIDGE --> P4_OUT
        P4_METHOD --> P4_FIS --> P4_OUT
    end

    P3_OUT -. "optional" .-> P4_IN
    OUT_HIST -. "optional" .-> P4_IN
```
