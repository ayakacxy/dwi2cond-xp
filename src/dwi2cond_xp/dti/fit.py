"""FSL-compatible weighted least-squares diffusion tensor fitting."""

from __future__ import annotations

import math

import numpy as np
from numba import njit, prange


@njit(cache=True, inline="always", fastmath=False)
def _cholesky7_factor(a: np.ndarray, l: np.ndarray) -> bool:
    """Factorize symmetric 7x7 matrix ``a = L L^T``; return False if non-PD."""

    max_diag = 0.0
    for i in range(7):
        d = abs(a[i, i])
        if not math.isfinite(d):
            return False
        if d > max_diag:
            max_diag = d
    tol = 1e-14 * (max_diag if max_diag > 1.0 else 1.0)
    for i in range(7):
        for j in range(i + 1):
            s = a[i, j]
            for k in range(j):
                s -= l[i, k] * l[j, k]
            if i == j:
                if not math.isfinite(s) or s <= tol:
                    return False
                l[i, j] = math.sqrt(s)
            else:
                l[i, j] = s / l[j, j]
    return True


@njit(cache=True, inline="always", fastmath=False)
def _cholesky7_solve(l: np.ndarray, rhs: np.ndarray, out: np.ndarray) -> None:
    """Solve ``L L^T out = rhs`` using precomputed 7x7 lower-triangular ``l``."""

    for i in range(7):
        s = rhs[i]
        for k in range(i):
            s -= l[i, k] * out[k]
        out[i] = s / l[i, i]
    for i in range(6, -1, -1):
        s = out[i]
        for k in range(i + 1, 7):
            s -= l[k, i] * out[k]
        out[i] = s / l[i, i]


@njit(cache=True, inline="always", fastmath=False)
def _lu7_factor(lu: np.ndarray, piv: np.ndarray) -> bool:
    """In-place 7x7 Gaussian elimination with partial pivoting."""

    for i in range(7):
        piv[i] = i
    for k in range(7):
        max_row = k
        max_val = abs(lu[k, k])
        for i in range(k + 1, 7):
            v = abs(lu[i, k])
            if v > max_val:
                max_val = v
                max_row = i
        if not math.isfinite(max_val) or max_val <= 1e-15:
            return False
        if max_row != k:
            tmp_p = piv[k]
            piv[k] = piv[max_row]
            piv[max_row] = tmp_p
            for j in range(7):
                tmp_v = lu[k, j]
                lu[k, j] = lu[max_row, j]
                lu[max_row, j] = tmp_v
        inv_p = 1.0 / lu[k, k]
        for i in range(k + 1, 7):
            f = lu[i, k] * inv_p
            lu[i, k] = f
            for j in range(k + 1, 7):
                lu[i, j] -= f * lu[k, j]
    return True


@njit(cache=True, inline="always", fastmath=False)
def _lu7_solve(
    lu: np.ndarray, piv: np.ndarray, rhs: np.ndarray, out: np.ndarray
) -> None:
    """Solve ``A out = rhs`` reusing the 7x7 LU factorization."""

    for i in range(7):
        s = rhs[piv[i]]
        for k in range(i):
            s -= lu[i, k] * out[k]
        out[i] = s
    for i in range(6, -1, -1):
        s = out[i]
        for k in range(i + 1, 7):
            s -= lu[i, k] * out[k]
        out[i] = s / lu[i, i]


@njit(cache=True, nogil=True, parallel=True, fastmath=False)
def _fit_tensor_wls_kernel(
    signals: np.ndarray,
    bvals: np.ndarray,
    bvecs_unit: np.ndarray,
    design_2d: np.ndarray,
    grad_dev: np.ndarray,
    has_grad_dev: bool,
    strict_fsl: bool,
    compute_sse: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Single-pass register-level WLS DTI fit reusing one 7x7 factorization."""

    n_vox = signals.shape[0]
    n_vol = signals.shape[1]
    inv_nvol = 1.0 / float(n_vol)
    max_log = 23.0 if strict_fsl else math.log(1.7976931348623157e308)

    tensor_out = np.zeros((n_vox, 6), dtype=np.float64)
    s0_out = np.zeros(n_vox, dtype=np.float64)
    sse_out = np.zeros(n_vox, dtype=np.float64)
    singular_count = 0

    for v in prange(n_vox):
        normal = np.zeros((7, 7), dtype=np.float64)
        l_mat = np.zeros((7, 7), dtype=np.float64)
        rhs1 = np.zeros(7, dtype=np.float64)
        rhs2 = np.zeros(7, dtype=np.float64)
        initial = np.zeros(7, dtype=np.float64)
        fitted = np.zeros(7, dtype=np.float64)
        d = np.empty(7, dtype=np.float64)
        piv = np.empty(7, dtype=np.int64)

        t00 = t01 = t02 = 0.0
        t10 = t11 = t12 = 0.0
        t20 = t21 = t22 = 0.0
        if has_grad_dev:
            t00 = 1.0 + np.float64(grad_dev[v, 0])
            t01 = np.float64(grad_dev[v, 3])
            t02 = np.float64(grad_dev[v, 6])
            t10 = np.float64(grad_dev[v, 1])
            t11 = 1.0 + np.float64(grad_dev[v, 4])
            t12 = np.float64(grad_dev[v, 7])
            t20 = np.float64(grad_dev[v, 2])
            t21 = np.float64(grad_dev[v, 5])
            t22 = 1.0 + np.float64(grad_dev[v, 8])

        max_signal = 0.0
        sum_signal = 0.0
        for n in range(n_vol):
            s = np.float64(signals[v, n])
            sum_signal += s
            if not math.isnan(s):
                abs_s = abs(s)
                if abs_s > max_signal:
                    max_signal = abs_s
            if s > 0.0:
                w = s * s
                ls = math.log(s)
            else:
                w = 1.0
                ls = 0.0
            if has_grad_dev:
                bx = bvecs_unit[n, 0]
                by = bvecs_unit[n, 1]
                bz = bvecs_unit[n, 2]
                hx = t00 * bx + t01 * by + t02 * bz
                hy = t10 * bx + t11 * by + t12 * bz
                hz = t20 * bx + t21 * by + t22 * bz
                bn = bvals[n]
                d[0] = bn * hx * hx
                d[1] = 2.0 * bn * hx * hy
                d[2] = 2.0 * bn * hx * hz
                d[3] = bn * hy * hy
                d[4] = 2.0 * bn * hy * hz
                d[5] = bn * hz * hz
                d[6] = 1.0
            else:
                d[0] = design_2d[n, 0]
                d[1] = design_2d[n, 1]
                d[2] = design_2d[n, 2]
                d[3] = design_2d[n, 3]
                d[4] = design_2d[n, 4]
                d[5] = design_2d[n, 5]
                d[6] = design_2d[n, 6]
            w_ls = w * ls
            for r in range(7):
                w_dr = w * d[r]
                rhs1[r] -= w_ls * d[r]
                for c in range(r, 7):
                    normal[r, c] += w_dr * d[c]

        for r in range(7):
            for c in range(r):
                normal[r, c] = normal[c, r]

        use_chol = _cholesky7_factor(normal, l_mat)
        if use_chol:
            _cholesky7_solve(l_mat, rhs1, initial)
        else:
            if not _lu7_factor(normal, piv):
                singular_count += 1
                continue
            _lu7_solve(normal, piv, rhs1, initial)

        mean_signal = sum_signal * inv_nvol
        s0 = max_signal
        if initial[6] > -max_log:
            neg_i6 = -initial[6]
            s0 = math.exp(neg_i6) if neg_i6 <= 709.782712893384 else math.inf
        if s0 < mean_signal:
            s0 = max_signal
        floor = 0.01 * s0
        floor_log = math.log(floor) if floor > 0.0 else (-math.inf if floor == 0.0 else math.nan)

        for n in range(n_vol):
            s = np.float64(signals[v, n])
            if s > 0.0:
                w = s * s
                rlog = math.log(s) if (s / s0) > 0.01 else floor_log
            else:
                w = 1.0
                rlog = floor_log
            if has_grad_dev:
                bx = bvecs_unit[n, 0]
                by = bvecs_unit[n, 1]
                bz = bvecs_unit[n, 2]
                hx = t00 * bx + t01 * by + t02 * bz
                hy = t10 * bx + t11 * by + t12 * bz
                hz = t20 * bx + t21 * by + t22 * bz
                bn = bvals[n]
                d[0] = bn * hx * hx
                d[1] = 2.0 * bn * hx * hy
                d[2] = 2.0 * bn * hx * hz
                d[3] = bn * hy * hy
                d[4] = 2.0 * bn * hy * hz
                d[5] = bn * hz * hz
                d[6] = 1.0
            else:
                d[0] = design_2d[n, 0]
                d[1] = design_2d[n, 1]
                d[2] = design_2d[n, 2]
                d[3] = design_2d[n, 3]
                d[4] = design_2d[n, 4]
                d[5] = design_2d[n, 5]
                d[6] = design_2d[n, 6]
            w_rlog = w * rlog
            for r in range(7):
                rhs2[r] -= w_rlog * d[r]

        if use_chol:
            _cholesky7_solve(l_mat, rhs2, fitted)
        else:
            _lu7_solve(normal, piv, rhs2, fitted)

        tensor_out[v, 0] = fitted[0]
        tensor_out[v, 1] = fitted[1]
        tensor_out[v, 2] = fitted[2]
        tensor_out[v, 3] = fitted[3]
        tensor_out[v, 4] = fitted[4]
        tensor_out[v, 5] = fitted[5]

        if compute_sse:
            sse = 0.0
            for n in range(n_vol):
                s = np.float64(signals[v, n])
                rlog = math.log(s) if (s > 0.0 and (s / s0) > 0.01) else floor_log
                if has_grad_dev:
                    bx = bvecs_unit[n, 0]
                    by = bvecs_unit[n, 1]
                    bz = bvecs_unit[n, 2]
                    hx = t00 * bx + t01 * by + t02 * bz
                    hy = t10 * bx + t11 * by + t12 * bz
                    hz = t20 * bx + t21 * by + t22 * bz
                    bn = bvals[n]
                    d0 = bn * hx * hx
                    d1 = 2.0 * bn * hx * hy
                    d2 = 2.0 * bn * hx * hz
                    d3 = bn * hy * hy
                    d4 = 2.0 * bn * hy * hz
                    d5 = bn * hz * hz
                    d6 = 1.0
                else:
                    d0 = design_2d[n, 0]
                    d1 = design_2d[n, 1]
                    d2 = design_2d[n, 2]
                    d3 = design_2d[n, 3]
                    d4 = design_2d[n, 4]
                    d5 = design_2d[n, 5]
                    d6 = design_2d[n, 6]
                res = (
                    d0 * fitted[0]
                    + d1 * fitted[1]
                    + d2 * fitted[2]
                    + d3 * fitted[3]
                    + d4 * fitted[4]
                    + d5 * fitted[5]
                    + d6 * fitted[6]
                    + rlog
                )
                sse += res * res
            sse_out[v] = sse
            if strict_fsl:
                neg_f6 = -fitted[6]
                f_s0 = math.exp(neg_f6) if neg_f6 <= 709.782712893384 else math.inf
            else:
                arg = -fitted[6]
                if arg < -max_log:
                    arg = -max_log
                elif arg > max_log:
                    arg = max_log
                f_s0 = math.exp(arg)
            if f_s0 < mean_signal:
                f_s0 = mean_signal
            s0_out[v] = f_s0

    return tensor_out, s0_out, sse_out, singular_count


def _validate_gradients(bvals: np.ndarray, bvecs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    bvals = np.asarray(bvals, dtype=np.float64).reshape(-1)
    bvecs = np.asarray(bvecs, dtype=np.float64)
    if bvecs.shape != (bvals.size, 3):
        raise ValueError("bvecs must be Nx3 and N must match bvals")
    return bvals, bvecs


def _normalize_bvecs_fsl(bvecs: np.ndarray) -> np.ndarray:
    """Normalize all nonzero b-vectors in the order used by ``dtifit`` when reading them."""

    vectors = np.asarray(bvecs, dtype=np.float64).copy()
    norms = np.linalg.norm(vectors, axis=1)
    nonzero = norms != 0.0
    vectors[nonzero] /= norms[nonzero, None]
    return vectors


def _gradient_transform(grad_dev: np.ndarray) -> np.ndarray:
    """Construct I+L using the FSL grad_nonlin nine-component order."""
    grad_dev = np.asarray(grad_dev, dtype=np.float64)
    if grad_dev.ndim != 2 or grad_dev.shape[1] != 9:
        raise ValueError("grad_dev must be Vx9")
    transform = np.broadcast_to(np.eye(3), (grad_dev.shape[0], 3, 3)).copy()
    transform[:, 0, 0] += grad_dev[:, 0]
    transform[:, 0, 1] += grad_dev[:, 3]
    transform[:, 0, 2] += grad_dev[:, 6]
    transform[:, 1, 0] += grad_dev[:, 1]
    transform[:, 1, 1] += grad_dev[:, 4]
    transform[:, 1, 2] += grad_dev[:, 7]
    transform[:, 2, 0] += grad_dev[:, 2]
    transform[:, 2, 1] += grad_dev[:, 5]
    transform[:, 2, 2] += grad_dev[:, 8]
    return transform


def form_design_matrix(
    bvals: np.ndarray,
    bvecs: np.ndarray,
    grad_dev: np.ndarray | None = None,
) -> np.ndarray:
    """Construct the seven-column design matrix used by FSL dtifit.

    The first six columns are ``Dxx,Dxy,Dxz,Dyy,Dyz,Dzz`` and the final
    column is ``-log(S0)``. Returns ``VxNx7`` with ``grad_dev`` and ``Nx7``
    otherwise.
    """
    bvals, bvecs = _validate_gradients(bvals, bvecs)
    bvecs = _normalize_bvecs_fsl(bvecs)
    if grad_dev is None:
        h = bvecs
        design = np.empty((bvals.size, 7), dtype=np.float64)
        scaled = bvals[:, None]
        design[:, 0] = scaled[:, 0] * h[:, 0] * h[:, 0]
        design[:, 1] = 2.0 * scaled[:, 0] * h[:, 0] * h[:, 1]
        design[:, 2] = 2.0 * scaled[:, 0] * h[:, 0] * h[:, 2]
        design[:, 3] = scaled[:, 0] * h[:, 1] * h[:, 1]
        design[:, 4] = 2.0 * scaled[:, 0] * h[:, 1] * h[:, 2]
        design[:, 5] = scaled[:, 0] * h[:, 2] * h[:, 2]
        design[:, 6] = 1.0
        return design

    transform = _gradient_transform(grad_dev)
    # Normalize the original directions as dtifit does; gradient nonlinearity naturally preserves the magnitude through b*g*g.
    h = np.einsum("vij,nj->vni", transform, bvecs, optimize=True)
    scaled = bvals[None, :]
    design = np.empty((grad_dev.shape[0], bvals.size, 7), dtype=np.float64)
    design[:, :, 0] = scaled * h[:, :, 0] * h[:, :, 0]
    design[:, :, 1] = 2.0 * scaled * h[:, :, 0] * h[:, :, 1]
    design[:, :, 2] = 2.0 * scaled * h[:, :, 0] * h[:, :, 2]
    design[:, :, 3] = scaled * h[:, :, 1] * h[:, :, 1]
    design[:, :, 4] = 2.0 * scaled * h[:, :, 1] * h[:, :, 2]
    design[:, :, 5] = scaled * h[:, :, 2] * h[:, :, 2]
    design[:, :, 6] = 1.0
    return design


def _normal_equations(
    design: np.ndarray,
    weights: np.ndarray,
    log_signal: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Build float64 WLS normal equations via batched matrix multiplication."""
    if design.ndim == 2:
        transposed = design.T
    elif design.ndim == 3:
        transposed = design.swapaxes(-1, -2)
    else:
        raise ValueError("The design matrix must be Nx7 or VxNx7")
    normal = np.matmul(transposed, design * weights[..., None])
    return normal, _weighted_rhs(design, weights, log_signal)


def _weighted_rhs(
    design: np.ndarray,
    weights: np.ndarray,
    log_signal: np.ndarray,
) -> np.ndarray:
    """Compute the weighted RHS for log signals when reusing the normal matrix."""

    transposed = design.T if design.ndim == 2 else design.swapaxes(-1, -2)
    return -np.matmul(transposed, (weights * log_signal)[..., None])[..., 0]


def _solve_normal(normal: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """Solve the normal equations and raise explicitly on singular design matrices."""

    try:
        # Add an explicit trailing axis for NumPy 2 batched vector solves.
        return np.linalg.solve(normal, rhs[..., None])[..., 0]
    except np.linalg.LinAlgError as exc:
        raise ValueError("The DTI design matrix is singular; no fitting fallback is allowed") from exc


def _signal_floor_log(
    signals: np.ndarray,
    positive: np.ndarray,
    initial: np.ndarray,
    compatibility_mode: str,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute S0, floored log signals, and signal means using the active contract."""

    if compatibility_mode == "strict-fsl":
        # FSL ignores NaN for max(|signal|) while propagating NaN in the sum.
        finite = np.isfinite(signals)
        max_signal = np.max(np.where(finite, np.abs(signals), 0.0), axis=1)
        mean_signal = np.sum(signals, axis=1) / float(signals.shape[1])
    else:
        max_signal = np.max(np.abs(signals), axis=1)
        mean_signal = np.mean(signals, axis=1)
    max_log = 23.0 if compatibility_mode == "strict-fsl" else np.log(
        np.finfo(np.float64).max
    )
    s0 = max_signal.copy()
    valid_s0 = initial[:, 6] > -max_log
    s0[valid_s0] = np.exp(-initial[valid_s0, 6])
    s0 = np.where(s0 < mean_signal, max_signal, s0)
    floor = 0.01 * s0[:, None]
    use_signal = positive & ((signals / s0[:, None]) > 0.01)
    robust_signal = np.where(use_signal, signals, floor)
    return np.log(robust_signal), mean_signal, max_log


def fit_tensor_wls(
    signals: np.ndarray,
    bvals: np.ndarray,
    bvecs: np.ndarray,
    grad_dev: np.ndarray | None = None,
    *,
    compatibility_mode: str = "strict-fsl",
    return_sse: bool = False,
    return_metrics: bool = False,
) -> (
    np.ndarray
    | tuple[np.ndarray, np.ndarray]
    | tuple[np.ndarray, np.ndarray, np.ndarray]
):
    """Fit diffusion tensors in batches using FSL 6.0.4 ``dtifit --wls`` semantics.

    ``signals`` is ``VxN``. The output order is fixed as
    ``Dxx,Dxy,Dxz,Dyy,Dyz,Dzz``. Computation uses float64; callers may cast to
    float32 when writing NIfTI to match the FSL file contract.
    """
    if signals.dtype not in (np.float32, np.float64):
        signals = np.asarray(signals, dtype=np.float64)
    else:
        signals = np.ascontiguousarray(signals)
    if compatibility_mode not in {"strict-fsl", "robust"}:
        raise ValueError("compatibility_mode must be strict-fsl or robust")
    if signals.ndim != 2:
        raise ValueError("signals must be VxN")
    bvals, bvecs = _validate_gradients(bvals, bvecs)
    if signals.shape[1] != bvals.size:
        raise ValueError("The signal-volume count does not match bvals/bvecs")
    grad_arr = None
    if grad_dev is not None:
        grad_arr = np.ascontiguousarray(grad_dev)
        if grad_arr.shape != (signals.shape[0], 9):
            raise ValueError("grad_dev must contain the same number of voxels as signals")
        if grad_arr.dtype not in (np.float32, np.float64):
            grad_arr = grad_arr.astype(np.float64)
    if compatibility_mode == "strict-fsl":
        if np.any(np.isinf(signals)):
            raise ValueError("strict-fsl rejects Inf because FSL dtifit aborts")
    elif not np.all(np.isfinite(signals)):
        raise ValueError("robust fitting requires finite signals")
    if compatibility_mode == "robust" and np.any(np.max(signals, axis=1) <= 0):
        raise ValueError("At least one fitted voxel has no positive signal")

    if signals.shape[0] == 0:
        empty_t = np.empty((0, 6), dtype=np.float64)
        empty_1 = np.empty(0, dtype=np.float64)
        if return_metrics:
            return empty_t, empty_1, empty_1
        if return_sse:
            return empty_t, empty_1
        return empty_t

    bvecs_unit = np.ascontiguousarray(_normalize_bvecs_fsl(bvecs), dtype=np.float64)
    bvals_c = np.ascontiguousarray(bvals, dtype=np.float64)
    if grad_arr is None:
        design_2d = np.ascontiguousarray(form_design_matrix(bvals_c, bvecs_unit), dtype=np.float64)
        grad_arg = np.empty((1, 9), dtype=np.float64)
        has_grad = False
    else:
        design_2d = np.empty((1, 7), dtype=np.float64)
        grad_arg = grad_arr
        has_grad = True
    tensor, fitted_s0, sse, singular_count = _fit_tensor_wls_kernel(
        signals,
        bvals_c,
        bvecs_unit,
        design_2d,
        grad_arg,
        has_grad,
        compatibility_mode == "strict-fsl",
        bool(return_sse or return_metrics),
    )
    if singular_count > 0:
        raise ValueError("The DTI design matrix is singular; no fitting fallback is allowed")
    if not return_sse and not return_metrics:
        return tensor
    if return_metrics:
        return tensor, fitted_s0, sse
    return tensor, sse
