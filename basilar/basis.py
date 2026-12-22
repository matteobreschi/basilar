import numpy as np
import itertools
import math
from .parallel import pool_map, resolve_pool_size

_PARALLEL_EVAL_MIN_WORK = 250_000
_PARALLEL_GRAD_MIN_WORK = 500_000


def _basis_evaluate_worker(args):
    basis, u_chunk = args
    return basis.evaluate(u_chunk, pool=None)


def _basis_gradient_worker(args):
    basis, u_chunk = args
    return basis.gradient(u_chunk, pool=None)


def _canonicalize_multi_indices(indices, dimension):
    """Validate, deduplicate, and deterministically sort a 2D multi-index array."""
    arr = np.asarray(indices, dtype=int)
    if arr.ndim != 2 or arr.shape[1] != dimension:
        raise ValueError(
            f"multi_indices must have shape (J, {dimension}), got {arr.shape}."
        )
    if len(arr) == 0:
        raise ValueError("multi_indices must contain at least one multi-index.")
    if np.any(arr < 0):
        raise ValueError("multi_indices entries must be non-negative integers.")

    unique_rows = {}
    for row in arr:
        key = tuple(int(v) for v in row)
        if key not in unique_rows:
            unique_rows[key] = key

    sorted_keys = sorted(unique_rows.keys(), key=lambda t: (sum(t), t))
    return np.array(sorted_keys, dtype=int)


def generate_multi_indices(
    dimension,
    max_degree,
    index_type="total_degree",
    q_norm=0.5,
    anisotropy_weights=None,
    max_interaction=None,
    max_terms=None,
):
    """
    Generate multi-indices for multivariate basis functions.

    Parameters:
        dimension (int): Number of dimensions (N).
        max_degree (int): Maximum degree/frequency (p).
        index_type (str): 'total_degree', 'tensor_product', 'additive', or 'hyperbolic_cross'.
        q_norm (float): Quasi-norm exponent in (0, 1] for 'hyperbolic_cross'.
        anisotropy_weights (array-like, optional): Positive per-dimension weights w_d
            for 'hyperbolic_cross' (smaller weight allows higher degree/interactions).
        max_interaction (int, optional): Maximum number of active dimensions per term
            for 'hyperbolic_cross'.
        max_terms (int, optional): Optional cap on returned terms for 'hyperbolic_cross'
            (retaining lowest weighted q-norm terms).

    Returns:
        numpy.ndarray: Array of shape (J, N) containing multi-indices.
    """
    if dimension <= 0:
        raise ValueError("Dimension must be positive.")
    if max_degree < 0:
        raise ValueError("Maximum degree must be non-negative.")

    if index_type == "total_degree":
        indices = []

        def recurse(current_index, remaining_sum):
            if len(current_index) == dimension:
                indices.append(tuple(current_index))
                return
            for val in range(remaining_sum + 1):
                recurse(current_index + [val], remaining_sum - val)

        recurse([], max_degree)
        indices.sort(key=lambda idx: (sum(idx), idx))
        return np.array(indices, dtype=int)

    elif index_type == "tensor_product":
        ranges = [range(max_degree + 1) for _ in range(dimension)]
        indices = list(itertools.product(*ranges))
        indices.sort(key=lambda idx: (sum(idx), idx))
        return np.array(indices, dtype=int)

    elif index_type == "additive":
        n_terms = 1 + dimension * max_degree
        indices = np.zeros((n_terms, dimension), dtype=int)
        row = 1
        for deg in range(1, max_degree + 1):
            for dim in range(dimension - 1, -1, -1):
                indices[row, dim] = deg
                row += 1
        return indices

    elif index_type == "hyperbolic_cross":
        q = float(q_norm)
        if not (0.0 < q <= 1.0) or not np.isfinite(q):
            raise ValueError("q_norm must be finite and in (0, 1].")

        if anisotropy_weights is None:
            weights = np.ones(dimension, dtype=float)
        else:
            weights = np.asarray(anisotropy_weights, dtype=float)
            if weights.shape != (dimension,):
                raise ValueError(
                    f"anisotropy_weights must have shape ({dimension},), got {weights.shape}."
                )
            if not np.all(np.isfinite(weights)) or np.any(weights <= 0.0):
                raise ValueError("anisotropy_weights must be strictly positive and finite.")

        if max_interaction is not None:
            max_inter = int(max_interaction)
            if max_inter < 0:
                raise ValueError("max_interaction must be non-negative.")
        else:
            max_inter = dimension

        if max_terms is not None:
            max_terms_int = int(max_terms)
            if max_terms_int < 1:
                raise ValueError("max_terms must be at least 1.")
        else:
            max_terms_int = None

        if max_degree == 0 or max_inter == 0 or max_terms_int == 1:
            return np.zeros((1, dimension), dtype=int)

        p = float(max_degree)
        tol = 1e-12
        budget_total = (p ** q) + tol

        active_dims = np.flatnonzero(weights <= p + tol)
        if len(active_dims) == 0:
            return np.zeros((1, dimension), dtype=int)

        order = np.argsort(weights[active_dims], kind="mergesort")
        sorted_dims = active_dims[order]
        sorted_w = weights[sorted_dims]
        sorted_wq = sorted_w ** q
        sorted_caps = np.floor(p / sorted_w + tol).astype(int)
        n_active = len(sorted_dims)
        s_cap = min(max_inter, n_active)

        hard_limit = (
            max(max_terms_int * 8, max_terms_int + 2000)
            if max_terms_int is not None
            else 200_000
        )

        sparse_entries = [(0.0, 0, ())]

        for s_target in range(1, s_cap + 1):
            stack = [(0, budget_total, (), 0, 0.0)]
            while stack:
                start_pos, rem_budget, chosen, sum_deg, q_acc = stack.pop()
                depth = len(chosen)
                needed = s_target - depth
                if needed == 0:
                    sparse_entries.append((q_acc, sum_deg, chosen))
                    if len(sparse_entries) > hard_limit:
                        if max_terms_int is None:
                            raise ValueError(
                                f"Hyperbolic cross generated more than {hard_limit} terms "
                                f"(dimension={dimension}, max_degree={max_degree}, q_norm={q_norm}). "
                                "Reduce max_degree/q_norm, increase anisotropy_weights, or set "
                                "max_interaction or max_terms."
                            )
                        break
                    continue

                max_pos = n_active - needed
                for pos in range(start_pos, max_pos + 1):
                    wq_pos = float(sorted_wq[pos])
                    if needed * wq_pos > rem_budget:
                        break
                    dim_idx = int(sorted_dims[pos])
                    w_pos = float(sorted_w[pos])
                    cap = int(sorted_caps[pos])
                    rem_after_min = rem_budget - (needed - 1) * wq_pos
                    if rem_after_min <= 0.0:
                        continue
                    v_max = min(
                        cap,
                        int(math.floor((rem_after_min ** (1.0 / q)) / w_pos + tol)),
                    )
                    if v_max < 1:
                        continue
                    for val in range(v_max, 0, -1):
                        cost = (w_pos * val) ** q
                        if cost <= rem_budget:
                            stack.append(
                                (
                                    pos + 1,
                                    rem_budget - cost,
                                    chosen + ((dim_idx, val),),
                                    sum_deg + val,
                                    q_acc + cost,
                                )
                            )
            if len(sparse_entries) > hard_limit and max_terms_int is not None:
                break

        if max_terms_int is not None and len(sparse_entries) > max_terms_int:
            sparse_entries.sort(
                key=lambda item: (
                    round(item[0], 12),
                    item[1],
                    tuple((-d, v) for d, v in sorted(item[2])),
                )
            )
            sparse_entries = sparse_entries[:max_terms_int]

        J = len(sparse_entries)
        indices = np.zeros((J, dimension), dtype=int)
        for row_idx, (_, _, chosen) in enumerate(sparse_entries):
            for d, v in chosen:
                indices[row_idx, d] = v

        if J * dimension <= 1_000_000:
            order_idx = sorted(
                range(J),
                key=lambda r: (int(sparse_entries[r][1]), tuple(indices[r].tolist())),
            )
            indices = indices[order_idx]
        else:
            def _dense_equiv_key(entry):
                _, s_deg, chosen = entry
                if not chosen:
                    return (0, ())
                chosen_sorted = sorted(chosen)
                return (s_deg, tuple((-d, v) for d, v in chosen_sorted))

            order_idx = sorted(
                range(J), key=lambda r: _dense_equiv_key(sparse_entries[r])
            )
            indices = indices[order_idx]

        return indices

    else:
        raise ValueError(
            "index_type must be 'total_degree', 'tensor_product', 'additive', or 'hyperbolic_cross'"
        )


def reduced_margin(
    multi_indices,
    max_degree=None,
    max_interaction=None,
    active_dims=None,
):
    """
    Compute the downward-closed reduced margin (admissible forward neighbors)
    of a multi-index set I:
        { mu = nu + e_d not in I : for all d' with mu_{d'} > 0, mu - e_{d'} in I }.

    Parameters:
        multi_indices (array-like): Current multi-indices of shape (J, N).
        max_degree (int, optional): Maximum allowed per-axis degree.
        max_interaction (int, optional): Maximum allowed active coordinates per term.
        active_dims (array-like, optional): Subset of coordinate indices to expand along.

    Returns:
        numpy.ndarray: Canonicalized array of shape (K, N) containing admissible candidates.
    """
    arr = np.asarray(multi_indices, dtype=int)
    if arr.ndim != 2 or len(arr) == 0:
        raise ValueError("multi_indices must be a non-empty 2D array.")
    _, dim = arr.shape

    if active_dims is None:
        cand_dims = list(range(dim))
    else:
        cand_dims = sorted({int(d) for d in active_dims if 0 <= int(d) < dim})

    if len(cand_dims) == 0:
        return np.zeros((0, dim), dtype=int)

    existing = set()
    sparse_list = []
    for row in arr:
        nz = tuple((int(d), int(row[d])) for d in np.flatnonzero(row))
        existing.add(nz)
        sparse_list.append(nz)

    candidates = set()
    for nz in sparse_list:
        nz_dict = dict(nz)
        for d in cand_dims:
            old_v = nz_dict.get(d, 0)
            new_v = old_v + 1
            if max_degree is not None and new_v > max_degree:
                continue
            if max_interaction is not None and (
                len(nz_dict) + (1 if old_v == 0 else 0)
            ) > max_interaction:
                continue

            new_dict = dict(nz_dict)
            new_dict[d] = new_v
            mu = tuple(sorted(new_dict.items()))
            if mu in existing or mu in candidates:
                continue

            admissible = True
            for d_sub, v_sub in mu:
                if d_sub == d:
                    continue
                b_dict = dict(new_dict)
                if v_sub == 1:
                    del b_dict[d_sub]
                else:
                    b_dict[d_sub] = v_sub - 1
                if tuple(sorted(b_dict.items())) not in existing:
                    admissible = False
                    break

            if admissible:
                candidates.add(mu)

    if not candidates:
        return np.zeros((0, dim), dtype=int)

    out = np.zeros((len(candidates), dim), dtype=int)
    cand_sorted = sorted(
        candidates,
        key=lambda mu: (
            sum(v for _, v in mu),
            tuple((-d, v) for d, v in mu),
        ),
    )
    for row_idx, mu in enumerate(cand_sorted):
        for d, v in mu:
            out[row_idx, d] = v
    return out


class OrthonormalBasis:
    """Base class for N-dimensional orthonormal basis functions on [0, 1]^N."""

    _is_unit_constant_zero = True

    def __init__(
        self,
        dimension,
        max_degree=None,
        index_type="total_degree",
        q_norm=0.5,
        anisotropy_weights=None,
        max_interaction=None,
        max_terms=None,
        multi_indices=None,
    ):
        self.dimension = int(dimension)
        if self.dimension <= 0:
            raise ValueError("Dimension must be positive.")

        self.q_norm = float(q_norm)
        self.anisotropy_weights = (
            None
            if anisotropy_weights is None
            else np.asarray(anisotropy_weights, dtype=float).copy()
        )
        self.max_interaction = (
            None if max_interaction is None else int(max_interaction)
        )
        self.max_terms = None if max_terms is None else int(max_terms)

        if multi_indices is not None:
            self.multi_indices = _canonicalize_multi_indices(
                multi_indices, self.dimension
            )
            self.index_type = (
                "custom" if index_type == "total_degree" else str(index_type)
            )
            self.max_degree = (
                int(np.max(self.multi_indices))
                if max_degree is None
                else int(max_degree)
            )
        else:
            if max_degree is None:
                raise ValueError(
                    "max_degree must be provided when multi_indices is None."
                )
            self.max_degree = int(max_degree)
            self.index_type = index_type
            self.multi_indices = generate_multi_indices(
                self.dimension,
                self.max_degree,
                index_type=index_type,
                q_norm=q_norm,
                anisotropy_weights=anisotropy_weights,
                max_interaction=max_interaction,
                max_terms=max_terms,
            )

        self._build_sparse_cache()

    def set_multi_indices(self, multi_indices):
        """Replace multi_indices with a canonicalized set and rebuild sparse caches."""
        self.multi_indices = _canonicalize_multi_indices(multi_indices, self.dimension)
        self.max_degree = (
            int(np.max(self.multi_indices)) if len(self.multi_indices) > 0 else 0
        )
        self._build_sparse_cache()

    def _build_sparse_cache(self):
        """Precompute sparse interaction structure for O(M * nnz) evaluation and contraction."""
        idx = np.asarray(self.multi_indices, dtype=int)
        J = len(idx)
        D = self.dimension
        self._cache_len = J

        if J == 0 or idx.ndim != 2 or idx.shape[1] != D:
            self._active_dims = np.zeros(0, dtype=int)
            self._dim_to_active_pos = {}
            self._max_deg_per_dim = np.zeros(D, dtype=int)
            self._global_max_deg = 0
            self._zero_rows = np.zeros(0, dtype=int)
            self._uni_rows = np.zeros(0, dtype=int)
            self._uni_pos = np.zeros(0, dtype=int)
            self._uni_dims = np.zeros(0, dtype=int)
            self._uni_degs = np.zeros(0, dtype=int)
            self._inter_groups = []
            return

        max_deg_per_dim = np.max(idx, axis=0)
        active_dims = np.flatnonzero(max_deg_per_dim > 0).astype(int)
        dim_to_pos = {int(d): pos for pos, d in enumerate(active_dims)}

        self._active_dims = active_dims
        self._dim_to_active_pos = dim_to_pos
        self._max_deg_per_dim = max_deg_per_dim
        self._global_max_deg = int(np.max(max_deg_per_dim))

        if not self._is_unit_constant_zero:
            self._zero_rows = np.zeros(0, dtype=int)
            self._uni_rows = np.zeros(0, dtype=int)
            self._uni_pos = np.zeros(0, dtype=int)
            self._uni_dims = np.zeros(0, dtype=int)
            self._uni_degs = np.zeros(0, dtype=int)
            self._inter_groups = []
            return

        nnz_per_row = np.count_nonzero(idx, axis=1)
        self._zero_rows = np.flatnonzero(nnz_per_row == 0).astype(int)

        uni_rows = np.flatnonzero(nnz_per_row == 1).astype(int)
        self._uni_rows = uni_rows
        if len(uni_rows) > 0:
            uni_sub = idx[uni_rows]
            r_pos, d_pos = np.nonzero(uni_sub)
            self._uni_dims = d_pos.astype(int)
            self._uni_degs = uni_sub[r_pos, d_pos].astype(int)
            self._uni_pos = np.array(
                [dim_to_pos[int(d)] for d in self._uni_dims], dtype=int
            )
        else:
            self._uni_dims = np.zeros(0, dtype=int)
            self._uni_degs = np.zeros(0, dtype=int)
            self._uni_pos = np.zeros(0, dtype=int)

        inter_groups = []
        inter_rows_all = np.flatnonzero(nnz_per_row >= 2).astype(int)
        if len(inter_rows_all) > 0:
            max_s = int(np.max(nnz_per_row[inter_rows_all]))
            for s in range(2, max_s + 1):
                rows_s = inter_rows_all[nnz_per_row[inter_rows_all] == s]
                if len(rows_s) == 0:
                    continue
                sub_s = idx[rows_s]
                r_nz, d_nz = np.nonzero(sub_s)
                dims_s = d_nz.reshape(len(rows_s), s).astype(int)
                degs_s = sub_s[r_nz, d_nz].reshape(len(rows_s), s).astype(int)
                pos_s = np.vectorize(dim_to_pos.__getitem__)(dims_s).astype(int)
                inter_groups.append((s, rows_s, dims_s, pos_s, degs_s))
        self._inter_groups = inter_groups

    def _ensure_sparse_cache(self):
        if getattr(self, "_cache_len", -1) != len(self.multi_indices):
            self._build_sparse_cache()

    def eval_1d_upto(self, x, max_deg):
        """
        Evaluate 1D basis functions and derivatives for degrees 0..max_deg simultaneously.

        Parameters:
            x (numpy.ndarray): Coordinates in [0, 1] of any shape.
            max_deg (int): Maximum degree >= 0.

        Returns:
            tuple: (vals, grads) each of shape (max_deg + 1, *x.shape).
        """
        x = np.asarray(x, dtype=float)
        vals = np.empty((max_deg + 1, *x.shape), dtype=float)
        grads = np.empty((max_deg + 1, *x.shape), dtype=float)
        for deg in range(max_deg + 1):
            v, g = self.eval_1d(x, deg)
            vals[deg] = v
            grads[deg] = g
        return vals, grads

    def _eval_1d_upto_active(self, u_act, max_d):
        """
        Evaluate 1D basis values and derivatives for active dimensions.
        Returns (vals_act, grads_act) each of shape (n_act, max_d + 1, M).
        """
        vals_act, grads_act = self.eval_1d_upto(u_act, max_d)
        return np.transpose(vals_act, (2, 0, 1)), np.transpose(grads_act, (2, 0, 1))

    def get_gram_matrix(self):
        r"""
        Return the Gram matrix G_ij = \int \Phi_i(u) \Phi_j(u) du.
        Since the basis is orthonormal, G is the identity matrix.
        Subclasses that are not orthonormal should override this.
        """
        return np.eye(len(self.multi_indices))

    def eval_1d(self, x, degree):
        """
        Evaluate the 1D basis function and its derivative at x.

        Must be overridden by subclasses.

        Parameters:
            x (numpy.ndarray): 1D array of coordinates in [0, 1].
            degree (int): Degree of the basis function.

        Returns:
            tuple: (val, grad) of 1D basis function values and derivatives.
        """
        raise NotImplementedError("Subclasses must implement eval_1d.")

    def _get_exact_1d_quadrature(self):
        """
        Return (nodes, weights) for 1D exact quadrature of the product of 3 basis functions.
        Must be overridden by subclasses to enable geometric evidence computation.
        """
        raise NotImplementedError(
            "Subclasses must implement _get_exact_1d_quadrature for tensorial evidence."
        )

    def compute_interaction_tensor(self):
        r"""
        Compute the 3D interaction tensor T_ijk = \int \Phi_i \Phi_j \Phi_k du
        exactly, by exploiting 1D factorization and basis-specific exact quadrature.

        Returns:
            numpy.ndarray: Tensor of shape (J, J, J) where J is the number of basis functions.
        """
        p = self.max_degree
        nodes, weights = self._get_exact_1d_quadrature()

        # 1. Compute 1D tensor t_abc for a,b,c in 0...max_degree
        t_1d = np.zeros((p + 1, p + 1, p + 1))
        # Pre-evaluate basis functions at quadrature nodes for speed
        phi_vals = np.zeros((p + 1, len(nodes)))
        for a in range(p + 1):
            val, _ = self.eval_1d(nodes, a)
            phi_vals[a] = val

        for a in range(p + 1):
            for b in range(p + 1):
                for c in range(p + 1):
                    t_1d[a, b, c] = np.sum(
                        weights * phi_vals[a] * phi_vals[b] * phi_vals[c]
                    )

        # Clean numerical noise
        t_1d[np.abs(t_1d) < 1e-12] = 0.0

        # 2. Build ND tensor T_IJK
        J = len(self.multi_indices)
        T_nd = np.zeros((J, J, J))

        for I in range(J):
            idx_I = self.multi_indices[I]
            for J_idx in range(J):
                idx_J = self.multi_indices[J_idx]
                for K in range(J):
                    idx_K = self.multi_indices[K]

                    val = 1.0
                    for d in range(self.dimension):
                        val *= t_1d[idx_I[d], idx_J[d], idx_K[d]]
                        if val == 0.0:  # Early termination for sparse tensors
                            break

                    T_nd[I, J_idx, K] = val

        return T_nd

    def evaluate(self, u, pool=None):
        """
        Evaluate the multidimensional basis functions at points u.

        Parameters:
            u (array-like): Input coordinates of shape (M, N) or (N,).
            pool (multiprocessing.Pool, optional): Pre-existing pool for parallel evaluation.

        Returns:
            numpy.ndarray: Design matrix of shape (M, J) where J is number of bases.
        """
        u = np.asarray(u, dtype=float)
        single_point = u.ndim == 1
        if single_point:
            u = u[np.newaxis, :]

        M, N = u.shape
        if N != self.dimension:
            raise ValueError(
                f"Input dimension {N} must match basis dimension {self.dimension}."
            )

        J_cnt = len(self.multi_indices)
        if pool is not None and M > 1 and (M * J_cnt) >= _PARALLEL_EVAL_MIN_WORK:
            n_processes = resolve_pool_size(pool, 2)
            n_chunks = min(M, n_processes)
            chunks = np.array_split(u, n_chunks, axis=0)
            args_list = [(self, chunk) for chunk in chunks]
            results = pool_map(pool, _basis_evaluate_worker, args_list)
            Phi = np.concatenate(results, axis=0)
        elif self._is_unit_constant_zero:
            self._ensure_sparse_cache()
            J = len(self.multi_indices)
            Phi = np.empty((M, J), dtype=float)
            if len(self._zero_rows) > 0:
                Phi[:, self._zero_rows] = 1.0

            n_act = len(self._active_dims)
            if n_act > 0:
                u_act = u[:, self._active_dims]  # (M, n_act)
                max_d = self._global_max_deg
                vals_act, _ = self._eval_1d_upto_active(u_act, max_d)

                if len(self._uni_rows) > 0:
                    Phi[:, self._uni_rows] = vals_act[
                        self._uni_pos, self._uni_degs, :
                    ].T

                for s, rows_s, _, pos_s, degs_s in self._inter_groups:
                    prod = vals_act[pos_s[:, 0], degs_s[:, 0], :].copy()
                    for k_s in range(1, s):
                        prod *= vals_act[pos_s[:, k_s], degs_s[:, k_s], :]
                    Phi[:, rows_s] = prod.T
        else:
            max_deg = int(np.max(self.multi_indices))
            vals_arr = np.empty((N, max_deg + 1, M), dtype=float)
            for d in range(N):
                v_d, _ = self.eval_1d_upto(u[:, d], max_deg)
                vals_arr[d] = v_d

            J = len(self.multi_indices)
            indices = np.array(self.multi_indices)

            prod = np.ones((J, M), dtype=float)
            for d in range(N):
                prod *= vals_arr[d, indices[:, d], :]

            Phi = prod.T

        if single_point:
            return Phi[0]
        return Phi

    def contract_gradient(self, u, alpha, pool=None):
        """
        Compute the contracted surrogate gradient (nabla_u Phi(u))^T alpha directly
        in O(M * nnz(I)) time and O(M * N) memory without materializing (M, J, N).

        Parameters:
            u (array-like): Input coordinates of shape (M, N) or (N,).
            alpha (array-like): Surrogate coefficients of shape (J,).
            pool (multiprocessing.Pool, optional): Optional pool for fallback path.

        Returns:
            numpy.ndarray: Contracted gradient of shape (M, N) or (N,).
        """
        u = np.asarray(u, dtype=float)
        alpha = np.asarray(alpha, dtype=float)
        single_point = u.ndim == 1
        if single_point:
            u = u[np.newaxis, :]

        M, N = u.shape
        if N != self.dimension:
            raise ValueError(
                f"Input dimension {N} must match basis dimension {self.dimension}."
            )

        if pool is None and self._is_unit_constant_zero:
            self._ensure_sparse_cache()
            grad_T = np.zeros((N, M), dtype=float)
            n_act = len(self._active_dims)
            if n_act > 0:
                u_act = u[:, self._active_dims]  # (M, n_act)
                max_d = self._global_max_deg
                vals_act, grads_act = self._eval_1d_upto_active(u_act, max_d)

                if len(self._uni_rows) > 0:
                    c_uni = (
                        alpha[self._uni_rows, np.newaxis]
                        * grads_act[self._uni_pos, self._uni_degs, :]
                    )
                    np.add.at(grad_T, self._uni_dims, c_uni)

                for s, rows_s, dims_s, pos_s, degs_s in self._inter_groups:
                    J_s = len(rows_s)
                    a_s = alpha[rows_s, np.newaxis]
                    prefix = np.ones((s, J_s, M), dtype=float)
                    for k_s in range(1, s):
                        prefix[k_s] = (
                            prefix[k_s - 1]
                            * vals_act[pos_s[:, k_s - 1], degs_s[:, k_s - 1], :]
                        )
                    suffix = np.ones((J_s, M), dtype=float)
                    for k_s in range(s - 1, -1, -1):
                        contrib = (
                            a_s
                            * prefix[k_s]
                            * grads_act[pos_s[:, k_s], degs_s[:, k_s], :]
                            * suffix
                        )
                        np.add.at(grad_T, dims_s[:, k_s], contrib)
                        if k_s > 0:
                            suffix = (
                                suffix
                                * vals_act[pos_s[:, k_s], degs_s[:, k_s], :]
                            )

            res = grad_T.T
            return res[0] if single_point else res

        GradPhi = self.gradient(u, pool=pool)
        res = np.einsum("j,mjn->mn", alpha, GradPhi)
        return res[0] if single_point else res

    def gradient(self, u, pool=None):
        """
        Evaluate the analytical gradients of the multidimensional basis functions at points u.

        Parameters:
            u (array-like): Input coordinates of shape (M, N) or (N,).
            pool (multiprocessing.Pool, optional): Pre-existing pool for parallel evaluation.

        Returns:
            numpy.ndarray: Gradient tensor of shape (M, J, N) containing partial derivatives.
        """
        u = np.asarray(u, dtype=float)
        single_point = u.ndim == 1
        if single_point:
            u = u[np.newaxis, :]

        M, N = u.shape
        if N != self.dimension:
            raise ValueError(
                f"Input dimension {N} must match basis dimension {self.dimension}."
            )

        J_cnt = len(self.multi_indices)
        if pool is not None and M > 1 and (M * J_cnt * N) >= _PARALLEL_GRAD_MIN_WORK:
            n_processes = resolve_pool_size(pool, 2)
            n_chunks = min(M, n_processes)
            chunks = np.array_split(u, n_chunks, axis=0)
            args_list = [(self, chunk) for chunk in chunks]
            results = pool_map(pool, _basis_gradient_worker, args_list)
            GradPhi = np.concatenate(results, axis=0)
        else:
            if (
                self.index_type == "additive"
                and not isinstance(self, (BSplineLinearBasis, SimplexLinearBasis))
                and len(self.multi_indices) == 1 + N * self.max_degree
            ):
                GradPhi = np.zeros((M, 1 + N * self.max_degree, N), dtype=float)
                dim_idx = np.arange(N - 1, -1, -1)
                col_offsets = np.arange(N)
                for deg in range(1, self.max_degree + 1):
                    _, grad = self.eval_1d(u, deg)
                    col_start = 1 + (deg - 1) * N
                    GradPhi[:, col_start + col_offsets, dim_idx] = grad[:, ::-1]
            else:
                max_deg = int(np.max(self.multi_indices))

                # Precompute 1D values and derivatives in a single pass per axis
                vals_arr = np.empty((N, max_deg + 1, M), dtype=float)
                grads_arr = np.empty((N, max_deg + 1, M), dtype=float)
                for d in range(N):
                    v_d, g_d = self.eval_1d_upto(u[:, d], max_deg)
                    vals_arr[d] = v_d
                    grads_arr[d] = g_d

                # Compute multivariate basis gradients in O(N * J * M) via prefix/suffix products
                J = len(self.multi_indices)
                GradPhi = np.empty((M, J, N), dtype=float)
                indices = np.asarray(self.multi_indices, dtype=int)  # (J, N)

                prefix = np.ones((N, J, M), dtype=float)
                for j in range(1, N):
                    prefix[j] = prefix[j - 1] * vals_arr[j - 1, indices[:, j - 1], :]

                suffix = np.ones((J, M), dtype=float)
                for j in range(N - 1, -1, -1):
                    GradPhi[:, :, j] = (
                        prefix[j] * grads_arr[j, indices[:, j], :] * suffix
                    ).T
                    if j > 0:
                        suffix = suffix * vals_arr[j, indices[:, j], :]

        if single_point:
            return GradPhi[0]
        return GradPhi


class FourierBasis(OrthonormalBasis):
    """Real-valued Fourier basis orthonormal on [0, 1]^N."""

    def _get_exact_1d_quadrature(self):
        # Product of 3 Fourier basis functions of max degree p has max frequency 3p
        # Trapezoidal rule with N > 3p + 1 points is exact for periodic functions
        p = self.max_degree
        n_points = 3 * p + 2
        nodes = np.linspace(0.0, 1.0, n_points, endpoint=False)
        weights = np.full(n_points, 1.0 / n_points)
        return nodes, weights

    def eval_1d_upto(self, x, max_deg):
        x = np.asarray(x, dtype=float)
        vals = np.empty((max_deg + 1, *x.shape), dtype=float)
        grads = np.empty((max_deg + 1, *x.shape), dtype=float)
        vals[0] = 1.0
        grads[0] = 0.0
        if max_deg == 0:
            return vals, grads

        sqrt2 = np.sqrt(2.0)
        for deg in range(1, max_deg + 1):
            k = (deg + 1) // 2
            factor = 2.0 * np.pi * k
            angle = factor * x
            if deg % 2 == 1:
                vals[deg] = sqrt2 * np.cos(angle)
                grads[deg] = -factor * sqrt2 * np.sin(angle)
            else:
                vals[deg] = sqrt2 * np.sin(angle)
                grads[deg] = factor * sqrt2 * np.cos(angle)
        return vals, grads

    def eval_1d(self, x, degree):
        x = np.asarray(x, dtype=float)
        if degree == 0:
            return np.ones_like(x), np.zeros_like(x)

        k = (degree + 1) // 2
        factor = 2.0 * np.pi * k
        sqrt2 = np.sqrt(2.0)

        if degree % 2 == 1:
            # Cosine term
            val = sqrt2 * np.cos(factor * x)
            grad = -factor * sqrt2 * np.sin(factor * x)
        else:
            # Sine term
            val = sqrt2 * np.sin(factor * x)
            grad = factor * sqrt2 * np.cos(factor * x)

        return val, grad


from scipy.special import roots_legendre


class LegendreBasis(OrthonormalBasis):
    """Shifted Legendre basis orthonormal on [0, 1]^N."""

    def _get_exact_1d_quadrature(self):
        # Product of 3 Legendre polynomials of max degree p has max degree 3p
        # Gauss-Legendre quadrature with N > (3p)/2 points is exact
        p = self.max_degree
        n_points = int(np.ceil((3 * p + 1) / 2.0))
        # roots_legendre gives nodes on [-1, 1] and weights that sum to 2
        nodes_std, weights_std = roots_legendre(n_points)
        # Shift to [0, 1]
        nodes = (nodes_std + 1.0) / 2.0
        weights = weights_std / 2.0
        return nodes, weights

    def eval_1d_upto(self, x, max_deg):
        """Single-pass O(max_deg) 3-term recurrence for shifted Legendre polynomials."""
        x = np.asarray(x, dtype=float)
        t = 2.0 * x - 1.0
        vals = np.empty((max_deg + 1, *x.shape), dtype=float)
        grads = np.empty((max_deg + 1, *x.shape), dtype=float)

        vals[0] = 1.0
        grads[0] = 0.0
        if max_deg == 0:
            return vals, grads

        p_prev2 = np.ones_like(t)
        dp_prev2 = np.zeros_like(t)
        p_prev1 = t.copy()
        dp_prev1 = np.ones_like(t)

        sqrt3 = np.sqrt(3.0)
        vals[1] = sqrt3 * p_prev1
        grads[1] = 2.0 * sqrt3 * dp_prev1

        for k in range(2, max_deg + 1):
            p_curr = ((2 * k - 1) * t * p_prev1 - (k - 1) * p_prev2) / k
            dp_curr = (2 * k - 1) * p_prev1 + dp_prev2
            norm_factor = np.sqrt(2 * k + 1)
            vals[k] = norm_factor * p_curr
            grads[k] = 2.0 * norm_factor * dp_curr
            p_prev2, p_prev1 = p_prev1, p_curr
            dp_prev2, dp_prev1 = dp_prev1, dp_curr

        return vals, grads

    def eval_1d(self, x, degree):
        x = np.asarray(x, dtype=float)
        t = 2.0 * x - 1.0

        if degree == 0:
            return np.ones_like(x), np.zeros_like(x)

        shape = x.shape
        P = [np.ones(shape, dtype=float), t.copy()]
        dP = [np.zeros(shape, dtype=float), np.ones(shape, dtype=float)]

        for k in range(2, degree + 1):
            p_val = ((2 * k - 1) * t * P[-1] - (k - 1) * P[-2]) / k
            dp_val = (2 * k - 1) * P[-1] + dP[-2]
            P.append(p_val)
            dP.append(dp_val)

        norm_factor = np.sqrt(2 * degree + 1)
        val = norm_factor * P[degree]
        # Chain rule: d/dx P_n(2x-1) = P_n'(2x-1) * d/dx(2x-1) = 2 * P_n'(2x-1)
        grad = 2.0 * norm_factor * dP[degree]

        return val, grad


class HaarBasis(OrthonormalBasis):
    """Haar wavelet basis orthonormal on [0, 1]^N."""

    def _get_exact_1d_quadrature(self):
        # Product of 3 Haar wavelets of max degree p is piecewise constant
        # Smallest interval is 2^{-j_max-1} where j_max = floor(log2(p)) if p > 0
        p = self.max_degree
        if p == 0:
            return np.array([0.5]), np.array([1.0])

        j_max = int(np.floor(np.log2(p)))
        n_intervals = 2 ** (j_max + 1)
        # Midpoints of the intervals
        nodes = (np.arange(n_intervals) + 0.5) / n_intervals
        weights = np.full(n_intervals, 1.0 / n_intervals)
        return nodes, weights

    def eval_1d(self, x, degree):
        x = np.asarray(x, dtype=float)
        if degree == 0:
            return np.ones_like(x), np.zeros_like(x)

        # Find scale j and translation k such that degree = 2^j + k
        j = int(np.floor(np.log2(degree)))
        k = degree - (2**j)

        # Support of the Haar wavelet
        scale_factor = 2 ** (j / 2.0)
        t_start = k / (2.0**j)
        t_mid = (k + 0.5) / (2.0**j)
        t_end = (k + 1.0) / (2.0**j)

        val = np.zeros_like(x)
        # Piecewise definition:
        #   scale_factor in [t_start, t_mid)
        #   -scale_factor in [t_mid, t_end)
        #   0 otherwise.
        # Handling the rightmost boundary value x=1.0: if t_end == 1.0, include it.
        in_first_half = (x >= t_start) & (x < t_mid)
        if t_end >= 1.0 - 1e-12:
            in_second_half = (x >= t_mid) & (x <= t_end)
        else:
            in_second_half = (x >= t_mid) & (x < t_end)

        val[in_first_half] = scale_factor
        val[in_second_half] = -scale_factor

        # Haar wavelets are discontinuous step functions.
        # Their derivatives are 0 almost everywhere (except at delta function jumps).
        grad = np.zeros_like(x)

        return val, grad


class WalshBasis(OrthonormalBasis):
    """Walsh basis orthonormal on [0, 1]^N (Paley/dyadic ordering)."""

    def _get_exact_1d_quadrature(self):
        p = self.max_degree
        if p == 0:
            return np.array([0.5]), np.array([1.0])

        # Number of bits needed to represent max_degree
        b = int(p).bit_length()
        n_intervals = 2**b
        # Midpoints of the intervals
        nodes = (np.arange(n_intervals) + 0.5) / n_intervals
        weights = np.full(n_intervals, 1.0 / n_intervals)
        return nodes, weights

    def eval_1d(self, x, degree):
        x = np.asarray(x, dtype=float)
        if degree == 0:
            return np.ones_like(x), np.zeros_like(x)

        # Avoid out-of-bound issues at x=1.0 by mapping to 1.0 - epsilon
        x_mod = np.where(x >= 1.0, 1.0 - 1e-15, x)

        val = np.ones_like(x)
        temp = int(degree)
        i = 0
        while temp > 0:
            if temp & 1:
                k = i + 1
                exponent = np.floor(2**k * x_mod).astype(int) % 2
                r_k = 1.0 - 2.0 * exponent
                val *= r_k
            temp >>= 1
            i += 1

        grad = np.zeros_like(x)
        return val, grad


class BSplineLinearBasis(OrthonormalBasis):
    """
    1D/ND Linear B-spline basis on [0, 1]^N (non-orthonormal).
    For max_degree P, there are P+1 linear hat functions centered at x_i = i/P.
    """

    _is_unit_constant_zero = False

    def _get_exact_1d_quadrature(self):
        p = self.max_degree
        if p == 0:
            return np.array([0.5]), np.array([1.0])

        # We have p intervals: [i/p, (i+1)/p] for i in 0...p-1.
        # In each interval, we use a 2-point Gauss-Legendre quadrature (exact for degree 3).
        h = 1.0 / p
        nodes = []
        weights = []
        sqrt3 = np.sqrt(3.0)
        for i in range(p):
            x_mid = (i + 0.5) * h
            half_h = 0.5 * h
            nodes.append(x_mid - half_h / sqrt3)
            nodes.append(x_mid + half_h / sqrt3)
            weights.append(half_h)
            weights.append(half_h)
        return np.array(nodes), np.array(weights)

    def eval_1d(self, x, degree):
        x = np.asarray(x, dtype=float)
        p = self.max_degree
        if p == 0:
            if degree != 0:
                raise ValueError("Degree must be 0 when max_degree is 0.")
            return np.ones_like(x), np.zeros_like(x)

        if degree < 0 or degree > p:
            raise ValueError(f"Degree must be between 0 and {p}.")

        h = 1.0 / p
        x_i = degree * h

        val = np.zeros_like(x)
        grad = np.zeros_like(x)

        if degree == 0:
            # Only right half of the hat function (from 0 to h)
            mask = (x >= 0.0) & (x <= h)
            val[mask] = 1.0 - x[mask] / h
            grad[mask] = -1.0 / h
        elif degree == p:
            # Only left half of the hat function (from 1-h to 1)
            mask = (x >= 1.0 - h) & (x <= 1.0)
            val[mask] = (x[mask] - (1.0 - h)) / h
            grad[mask] = 1.0 / h
        else:
            # Both halves
            left_mask = (x >= x_i - h) & (x < x_i)
            right_mask = (x >= x_i) & (x <= x_i + h)

            val[left_mask] = (x[left_mask] - (x_i - h)) / h
            grad[left_mask] = 1.0 / h

            val[right_mask] = (x_i + h - x[right_mask]) / h
            grad[right_mask] = -1.0 / h

        return val, grad

    def _eval_1d_upto_active(self, u_act, max_d):
        """
        Evaluate 1D basis values and derivatives for active dimensions.
        Returns (vals_act, grads_act) each of shape (n_act, max_d + 1, M).
        """
        vals_act, grads_act = self.eval_1d_upto(u_act, max_d)
        return np.transpose(vals_act, (2, 0, 1)), np.transpose(grads_act, (2, 0, 1))

    def get_gram_matrix(self):
        """
        Compute the exact multi-dimensional Gram matrix G for B-spline linear basis.
        """
        p = self.max_degree
        if p == 0:
            return np.ones((len(self.multi_indices), len(self.multi_indices)))

        # 1D Gram matrix of size (p + 1, p + 1)
        g_1d = np.zeros((p + 1, p + 1))
        h = 1.0 / p
        for a in range(p + 1):
            for b in range(p + 1):
                if a == b:
                    if a == 0 or a == p:
                        g_1d[a, b] = h / 3.0
                    else:
                        g_1d[a, b] = 2.0 * h / 3.0
                elif np.abs(a - b) == 1:
                    g_1d[a, b] = h / 6.0

        # Build ND Gram matrix
        J = len(self.multi_indices)
        indices = np.array(self.multi_indices)  # (J, N)
        G = np.ones((J, J), dtype=float)
        for d in range(self.dimension):
            idx_d = indices[:, d]
            G *= g_1d[idx_d[:, None], idx_d[None, :]]
        return G


class SimplexLinearBasis(OrthonormalBasis):
    """
    N-dimensional unstructured linear basis defined on simplices (hyper-tetrahedrons)
    using a Delaunay triangulation. Supports dynamic addition of nodes.
    Overrides OrthonormalBasis integration methods to use exact analytical
    integration over simplices.
    """

    _is_unit_constant_zero = False

    def __init__(self, dimension):
        self.dimension = dimension
        self.max_degree = 1
        self.index_type = "simplex"
        self.q_norm = 0.5
        self.anisotropy_weights = None
        self.max_interaction = None
        self.max_terms = None
        
        # Initialize with corners of [0, 1]^N to define the bounding box
        from scipy.spatial import Delaunay

        corners = list(itertools.product([0.0, 1.0], repeat=dimension))
        self.nodes = np.array(corners, dtype=float)
        self.triangulation = Delaunay(self.nodes)
        
        # In this class, basis functions correspond directly to nodes
        self.multi_indices = np.arange(len(self.nodes))[:, np.newaxis]
        self._build_sparse_cache()

    def add_node(self, point):
        """Dynamically add a single node and update the triangulation."""
        from scipy.spatial import Delaunay

        point = np.asarray(point, dtype=float)
        if point.ndim == 1:
            point = point[np.newaxis, :]
        self.nodes = np.vstack([self.nodes, point])
        self.triangulation = Delaunay(self.nodes)
        self.multi_indices = np.arange(len(self.nodes))[:, np.newaxis]

    def add_nodes(self, points):
        """Dynamically add multiple nodes and update the triangulation."""
        from scipy.spatial import Delaunay

        points = np.asarray(points, dtype=float)
        self.nodes = np.vstack([self.nodes, points])
        self.triangulation = Delaunay(self.nodes)
        self.multi_indices = np.arange(len(self.nodes))[:, np.newaxis]

    def evaluate(self, u, pool=None):
        """
        Evaluate the basis functions at points u using barycentric coordinates
        on the underlying Delaunay simplices.
        """
        u = np.asarray(u, dtype=float)
        single_point = u.ndim == 1
        if single_point:
            u = u[np.newaxis, :]
            
        M, N = u.shape
        if N != self.dimension:
            raise ValueError(f"Input dimension {N} must match {self.dimension}")
            
        Phi = np.zeros((M, len(self.nodes)), dtype=float)
        simplices = self.triangulation.find_simplex(u)
        
        for m in range(M):
            s = simplices[m]
            if s == -1:
                # Point is outside the convex hull
                continue
                
            # Compute barycentric coordinates
            transform = self.triangulation.transform[s]
            c = transform[:N, :N]
            a = transform[N, :]
            
            # The first N barycentric coords
            b = np.empty(N + 1)
            b[:N] = c.dot(u[m] - a)
            b[N] = 1.0 - np.sum(b[:N])
            
            # Map back to node indices
            vertex_indices = self.triangulation.simplices[s]
            Phi[m, vertex_indices] = b
            
        if single_point:
            return Phi[0]
        return Phi

    def gradient(self, u, pool=None):
        """
        Evaluate the analytical gradients of the basis functions at points u.
        Gradients are constant inside each simplex.
        """
        u = np.asarray(u, dtype=float)
        single_point = u.ndim == 1
        if single_point:
            u = u[np.newaxis, :]
            
        M, N = u.shape
        if N != self.dimension:
            raise ValueError(f"Input dimension {N} must match {self.dimension}")
            
        GradPhi = np.zeros((M, len(self.nodes), N), dtype=float)
        simplices = self.triangulation.find_simplex(u)
        
        for m in range(M):
            s = simplices[m]
            if s == -1:
                continue
                
            transform = self.triangulation.transform[s]
            c = transform[:N, :N]
            
            # Gradient of the first N barycentric coordinates is exactly c
            vertex_indices = self.triangulation.simplices[s]
            for i in range(N):
                GradPhi[m, vertex_indices[i], :] = c[i, :]
                
            # Gradient of the last barycentric coordinate is -sum_i c[i, :]
            GradPhi[m, vertex_indices[N], :] = -np.sum(c, axis=0)
            
        if single_point:
            return GradPhi[0]
        return GradPhi
        
    def _eval_1d_upto_active(self, u_act, max_d):
        """
        Evaluate 1D basis values and derivatives for active dimensions.
        Returns (vals_act, grads_act) each of shape (n_act, max_d + 1, M).
        """
        vals_act, grads_act = self.eval_1d_upto(u_act, max_d)
        return np.transpose(vals_act, (2, 0, 1)), np.transpose(grads_act, (2, 0, 1))

    def get_gram_matrix(self):
        """
        Compute the exact multi-dimensional Gram matrix G.
        Calculated analytically by integrating over all simplices.
        """
        J = len(self.nodes)
        G = np.zeros((J, J), dtype=float)
        d = self.dimension
        
        # Integral formulas for product of two linear shape functions
        factor_eq = 2.0 / ((d + 1) * (d + 2))
        factor_neq = 1.0 / ((d + 1) * (d + 2))
        
        for s in range(len(self.triangulation.simplices)):
            v = self.triangulation.simplices[s]
            transform = self.triangulation.transform[s]
            c = transform[:d, :d]
            
            # Volume is 1 / (d! * |det(c)|)
            det_c = np.linalg.det(c)
            if abs(det_c) < 1e-12:
                continue
            vol = 1.0 / (math.factorial(d) * abs(det_c))
            
            for i in range(d + 1):
                for j in range(d + 1):
                    idx_i = v[i]
                    idx_j = v[j]
                    if i == j:
                        G[idx_i, idx_j] += vol * factor_eq
                    else:
                        G[idx_i, idx_j] += vol * factor_neq
        return G
        
    def compute_interaction_tensor(self):
        r"""
        Compute the 3D interaction tensor T_ijk = \int \Phi_i \Phi_j \Phi_k du.
        Calculated analytically by integrating over all simplices.
        """
        J = len(self.nodes)
        T_nd = np.zeros((J, J, J), dtype=float)
        d = self.dimension
        
        # Integral of \lambda_i \lambda_j \lambda_k on a simplex
        denom = (d + 1) * (d + 2) * (d + 3)
        
        for s in range(len(self.triangulation.simplices)):
            v = self.triangulation.simplices[s]
            transform = self.triangulation.transform[s]
            c = transform[:d, :d]
            det_c = np.linalg.det(c)
            if abs(det_c) < 1e-12:
                continue
            vol = 1.0 / (math.factorial(d) * abs(det_c))
            
            base_val = vol / denom
            
            # Iterate over all triplets (i, j, k) among the vertices
            for i in range(d + 1):
                idx_i = v[i]
                for j in range(d + 1):
                    idx_j = v[j]
                    for k in range(d + 1):
                        idx_k = v[k]
                        
                        if i == j and j == k:
                            val = base_val * 6.0
                        elif i == j or j == k or i == k:
                            val = base_val * 2.0
                        else:
                            val = base_val * 1.0
                            
                        T_nd[idx_i, idx_j, idx_k] += val
        return T_nd


class MixedOrthonormalBasis(OrthonormalBasis):
    """
    Multivariate product basis allowing a distinct 1D orthonormal family per axis
    (e.g., FourierBasis on periodic coordinates and LegendreBasis on reflective ones).

    Because every constituent 1D family is orthonormal on L^2([0, 1]) with
    phi_0 === 1 and phi_0' === 0, the resulting product basis remains strictly
    orthonormal (G = I_J) and reuses sparse O(M * nnz(I)) gradient contraction.
    """

    _FAMILY_MAP = {
        "fourier": FourierBasis,
        "legendre": LegendreBasis,
        "haar": HaarBasis,
        "walsh": WalshBasis,
    }

    def __init__(
        self,
        dimension,
        families,
        max_degree=None,
        index_type="total_degree",
        q_norm=0.5,
        anisotropy_weights=None,
        max_interaction=None,
        max_terms=None,
        multi_indices=None,
    ):
        dim = int(dimension)
        if len(families) != dim:
            raise ValueError(
                f"Length of families ({len(families)}) must match dimension ({dim})."
            )
        super().__init__(
            dimension=dim,
            max_degree=max_degree,
            index_type=index_type,
            q_norm=q_norm,
            anisotropy_weights=anisotropy_weights,
            max_interaction=max_interaction,
            max_terms=max_terms,
            multi_indices=multi_indices,
        )
        self.axis_bases = []
        self.family_names = []
        for f in families:
            if isinstance(f, OrthonormalBasis):
                cls = f.__class__
                name = cls.__name__.replace("Basis", "").lower()
            elif isinstance(f, type) and issubclass(f, OrthonormalBasis):
                cls = f
                name = cls.__name__.replace("Basis", "").lower()
            elif isinstance(f, str):
                key = f.strip().lower()
                if key not in self._FAMILY_MAP:
                    raise ValueError(
                        f"Unknown 1D basis family '{f}'. Choose from {tuple(self._FAMILY_MAP)}."
                    )
                cls = self._FAMILY_MAP[key]
                name = key
            else:
                raise TypeError(
                    f"Unsupported basis family spec {f!r}; expected name, class, or OrthonormalBasis."
                )
            self.axis_bases.append(cls(dimension=1, max_degree=self.max_degree))
            self.family_names.append(name)

    @classmethod
    def from_boundaries(
        cls,
        dimension,
        max_degree,
        boundaries,
        **kwargs,
    ):
        """
        Construct a MixedOrthonormalBasis assigning FourierBasis to periodic axes
        and LegendreBasis to reflective axes.
        """
        from .proposal import _parse_periodic_mask

        mask = _parse_periodic_mask(int(dimension), boundaries)
        families = ["fourier" if bool(m) else "legendre" for m in mask]
        return cls(
            dimension=dimension,
            families=families,
            max_degree=max_degree,
            **kwargs,
        )

    def _sync_axis_degrees(self, req_deg):
        req_deg = int(req_deg)
        for i, ab in enumerate(self.axis_bases):
            if ab.max_degree < req_deg:
                self.axis_bases[i] = ab.__class__(dimension=1, max_degree=req_deg)

    def eval_1d_axis(self, axis, x, degree):
        return self.axis_bases[int(axis)].eval_1d(x, degree)

    def eval_1d_upto_axis(self, axis, x, max_deg):
        return self.axis_bases[int(axis)].eval_1d_upto(x, max_deg)

    def eval_1d(self, x, degree):
        return self.eval_1d_axis(0, x, degree)

    def _eval_1d_upto_active(self, u_act, max_d):
        M, n_act = u_act.shape
        vals_act = np.empty((n_act, max_d + 1, M), dtype=float)
        grads_act = np.empty((n_act, max_d + 1, M), dtype=float)
        for pos, dim_idx in enumerate(self._active_dims):
            v_d, g_d = self.eval_1d_upto_axis(int(dim_idx), u_act[:, pos], max_d)
            vals_act[pos] = v_d
            grads_act[pos] = g_d
        return vals_act, grads_act

    def gradient(self, u, pool=None):
        """Evaluate exact per-axis partial derivatives for mixed families."""
        u = np.asarray(u, dtype=float)
        single_point = u.ndim == 1
        if single_point:
            u = u[np.newaxis, :]
        M, N = u.shape
        if N != self.dimension:
            raise ValueError(
                f"Input dimension {N} must match basis dimension {self.dimension}."
            )
        max_deg = int(np.max(self.multi_indices))
        vals_arr = np.empty((N, max_deg + 1, M), dtype=float)
        grads_arr = np.empty((N, max_deg + 1, M), dtype=float)
        for d in range(N):
            v_d, g_d = self.eval_1d_upto_axis(d, u[:, d], max_deg)
            vals_arr[d] = v_d
            grads_arr[d] = g_d

        J = len(self.multi_indices)
        GradPhi = np.empty((M, J, N), dtype=float)
        indices = np.asarray(self.multi_indices, dtype=int)

        prefix = np.ones((N, J, M), dtype=float)
        for j in range(1, N):
            prefix[j] = prefix[j - 1] * vals_arr[j - 1, indices[:, j - 1], :]

        suffix = np.ones((J, M), dtype=float)
        for j in range(N - 1, -1, -1):
            GradPhi[:, :, j] = (
                prefix[j] * grads_arr[j, indices[:, j], :] * suffix
            ).T
            if j > 0:
                suffix = suffix * vals_arr[j, indices[:, j], :]

        return GradPhi[0] if single_point else GradPhi

    def compute_interaction_tensor(self):
        """
        Compute exact 3D interaction tensor T_IJK = int Phi_I Phi_J Phi_K du
        using each axis's exact 1D quadrature rule.
        """
        p = self.max_degree
        self._sync_axis_degrees(p)
        t_1d_axes = []
        for d in range(self.dimension):
            ab = self.axis_bases[d]
            nodes, weights = ab._get_exact_1d_quadrature()
            phi_vals, _ = ab.eval_1d_upto(nodes, p)
            t_d = np.einsum("n,an,bn,cn->abc", weights, phi_vals, phi_vals, phi_vals)
            t_d[np.abs(t_d) < 1e-12] = 0.0
            t_1d_axes.append(t_d)

        J = len(self.multi_indices)
        idx = np.asarray(self.multi_indices, dtype=int)
        T_nd = np.zeros((J, J, J), dtype=float)
        for I in range(J):
            idx_I = idx[I]
            for J_idx in range(J):
                idx_J = idx[J_idx]
                for K in range(J):
                    idx_K = idx[K]
                    val = 1.0
                    for d in range(self.dimension):
                        val *= t_1d_axes[d][idx_I[d], idx_J[d], idx_K[d]]
                        if val == 0.0:
                            break
                    T_nd[I, J_idx, K] = val
        return T_nd
