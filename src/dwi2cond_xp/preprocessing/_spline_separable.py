"""Separable 3D B-spline contraction, expansion, and adjoint kernels.

All kernels enforce strict IEEE-754 float64 accumulation with ``fastmath=False``
and exploit full 8-fold tensor-product axis symmetry when left and right spline
bases match.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit, prange
from scipy.sparse import csc_matrix, csr_matrix


@dataclass(frozen=True)
class AxisOverlapPairs:
    """Precomputed overlapping 1D spline basis pairs along one spatial axis."""

    left_index: np.ndarray
    right_index: np.ndarray
    start: np.ndarray
    stop: np.ndarray
    product: np.ndarray
    left_count: int
    right_count: int
    max_span: int
    symmetric: bool


def build_axis_overlap_pairs(
    left_basis: np.ndarray,
    right_basis: np.ndarray,
    *,
    symmetric: bool = False,
) -> AxisOverlapPairs:
    """Build compact overlapping 1D spline basis pairs with cached products.

    Parameters
    ----------
    left_basis, right_basis
        1D design matrices of shape ``(n_coeff, n_voxels)`` in float64.
    symmetric
        When True, require ``left_count == right_count`` and retain only
        ``left_index >= right_index``.
    """

    left = np.ascontiguousarray(left_basis, dtype=np.float64)
    right = np.ascontiguousarray(right_basis, dtype=np.float64)
    if left.ndim != 2 or right.ndim != 2 or left.shape[1] != right.shape[1]:
        raise ValueError("left_basis and right_basis must share voxel axis length")
    left_count, voxel_count = left.shape
    right_count = right.shape[0]
    if symmetric and left_count != right_count:
        raise ValueError("symmetric overlap pairs require matching coefficient counts")

    left_bounds = np.zeros((left_count, 2), dtype=np.int64)
    for coeff in range(left_count):
        nz = np.flatnonzero(left[coeff] != 0.0)
        if nz.size:
            left_bounds[coeff, 0] = int(nz[0])
            left_bounds[coeff, 1] = int(nz[-1]) + 1
    right_bounds = np.zeros((right_count, 2), dtype=np.int64)
    for coeff in range(right_count):
        nz = np.flatnonzero(right[coeff] != 0.0)
        if nz.size:
            right_bounds[coeff, 0] = int(nz[0])
            right_bounds[coeff, 1] = int(nz[-1]) + 1

    pairs: list[tuple[int, int, int, int]] = []
    max_span = 0
    for a in range(left_count):
        b_stop = a + 1 if symmetric else right_count
        a0, a1 = int(left_bounds[a, 0]), int(left_bounds[a, 1])
        if a0 >= a1:
            continue
        for b in range(b_stop):
            b0, b1 = int(right_bounds[b, 0]), int(right_bounds[b, 1])
            s0 = a0 if a0 >= b0 else b0
            s1 = a1 if a1 <= b1 else b1
            if s0 < s1:
                pairs.append((a, b, s0, s1))
                span = s1 - s0
                if span > max_span:
                    max_span = span

    pair_count = len(pairs)
    left_idx = np.empty(pair_count, dtype=np.int64)
    right_idx = np.empty(pair_count, dtype=np.int64)
    starts = np.empty(pair_count, dtype=np.int64)
    stops = np.empty(pair_count, dtype=np.int64)
    product = np.zeros((pair_count, max(max_span, 1)), dtype=np.float64)
    for index, (a, b, s0, s1) in enumerate(pairs):
        left_idx[index] = a
        right_idx[index] = b
        starts[index] = s0
        stops[index] = s1
        product[index, : s1 - s0] = left[a, s0:s1] * right[b, s0:s1]
    return AxisOverlapPairs(
        left_index=left_idx,
        right_index=right_idx,
        start=starts,
        stop=stops,
        product=product,
        left_count=left_count,
        right_count=right_count,
        max_span=max_span,
        symmetric=symmetric,
    )


@njit(cache=True, nogil=True, parallel=True, fastmath=False)
def _separable_jtj_kernel(
    weights_xyzk: np.ndarray,
    px_start: np.ndarray,
    px_stop: np.ndarray,
    px_prod: np.ndarray,
    py_start: np.ndarray,
    py_stop: np.ndarray,
    py_prod: np.ndarray,
    pz_start: np.ndarray,
    pz_stop: np.ndarray,
    pz_prod: np.ndarray,
) -> np.ndarray:
    """Contract ``J^T W_k J`` along X -> Y -> Z with C-order contiguous innermost axes.

    Returns array of shape ``(n_px, n_py, n_pz, n_blocks)`` in float64.
    """

    ny = weights_xyzk.shape[1]
    nz = weights_xyzk.shape[2]
    nb = weights_xyzk.shape[3]
    npx = px_start.size
    npy = py_start.size
    npz = pz_start.size
    result = np.empty((npx, npy, npz, nb), dtype=np.float64)
    for ipx in prange(npx):
        x0 = px_start[ipx]
        x1 = px_stop[ipx]
        tx = np.zeros((ny, nz, nb), dtype=np.float64)
        for x in range(x0, x1):
            wx = px_prod[ipx, x - x0]
            for y in range(ny):
                for z in range(nz):
                    for b in range(nb):
                        tx[y, z, b] += wx * float(weights_xyzk[x, y, z, b])
        txy = np.zeros((nz, nb), dtype=np.float64)
        for ipy in range(npy):
            y0 = py_start[ipy]
            y1 = py_stop[ipy]
            for z in range(nz):
                for b in range(nb):
                    txy[z, b] = 0.0
            for y in range(y0, y1):
                wy = py_prod[ipy, y - y0]
                for z in range(nz):
                    for b in range(nb):
                        txy[z, b] += wy * tx[y, z, b]
            for ipz in range(npz):
                z0 = pz_start[ipz]
                z1 = pz_stop[ipz]
                if nb == 6:
                    s0 = 0.0
                    s1 = 0.0
                    s2 = 0.0
                    s3 = 0.0
                    s4 = 0.0
                    s5 = 0.0
                    for z in range(z0, z1):
                        wz = pz_prod[ipz, z - z0]
                        s0 += wz * txy[z, 0]
                        s1 += wz * txy[z, 1]
                        s2 += wz * txy[z, 2]
                        s3 += wz * txy[z, 3]
                        s4 += wz * txy[z, 4]
                        s5 += wz * txy[z, 5]
                    result[ipx, ipy, ipz, 0] = s0
                    result[ipx, ipy, ipz, 1] = s1
                    result[ipx, ipy, ipz, 2] = s2
                    result[ipx, ipy, ipz, 3] = s3
                    result[ipx, ipy, ipz, 4] = s4
                    result[ipx, ipy, ipz, 5] = s5
                elif nb == 3:
                    s0 = 0.0
                    s1 = 0.0
                    s2 = 0.0
                    for z in range(z0, z1):
                        wz = pz_prod[ipz, z - z0]
                        s0 += wz * txy[z, 0]
                        s1 += wz * txy[z, 1]
                        s2 += wz * txy[z, 2]
                    result[ipx, ipy, ipz, 0] = s0
                    result[ipx, ipy, ipz, 1] = s1
                    result[ipx, ipy, ipz, 2] = s2
                elif nb == 1:
                    s0 = 0.0
                    for z in range(z0, z1):
                        s0 += pz_prod[ipz, z - z0] * txy[z, 0]
                    result[ipx, ipy, ipz, 0] = s0
                else:
                    for b in range(nb):
                        result[ipx, ipy, ipz, b] = 0.0
                    for z in range(z0, z1):
                        wz = pz_prod[ipz, z - z0]
                        for b in range(nb):
                            result[ipx, ipy, ipz, b] += wz * txy[z, b]
    return result


@dataclass(frozen=True)
class TopupPhaseOverlapPairs:
    """Unified union-support overlap pairs along TOPUP's phase-encoding axis."""

    left_index: np.ndarray
    right_index: np.ndarray
    start: np.ndarray
    stop: np.ndarray
    prod_bb: np.ndarray
    prod_bd: np.ndarray
    prod_db: np.ndarray
    prod_dd: np.ndarray
    count: int


def build_topup_phase_overlap_pairs(
    basis: np.ndarray,
    deriv: np.ndarray,
) -> TopupPhaseOverlapPairs:
    """Build symmetric ``a >= b`` overlap pairs over the union support of B and D."""

    b = np.ascontiguousarray(basis, dtype=np.float64)
    d = np.ascontiguousarray(deriv, dtype=np.float64)
    if b.shape != d.shape or b.ndim != 2:
        raise ValueError("basis and deriv must share 2D shape (n_coeff, n_voxels)")
    n_coeff = b.shape[0]
    bounds = np.zeros((n_coeff, 2), dtype=np.int64)
    for coeff in range(n_coeff):
        nz = np.flatnonzero((b[coeff] != 0.0) | (d[coeff] != 0.0))
        if nz.size:
            bounds[coeff, 0] = int(nz[0])
            bounds[coeff, 1] = int(nz[-1]) + 1

    pairs: list[tuple[int, int, int, int]] = []
    max_span = 0
    for a in range(n_coeff):
        a0, a1 = int(bounds[a, 0]), int(bounds[a, 1])
        if a0 >= a1:
            continue
        for c in range(a + 1):
            c0, c1 = int(bounds[c, 0]), int(bounds[c, 1])
            s0 = a0 if a0 >= c0 else c0
            s1 = a1 if a1 <= c1 else c1
            if s0 < s1:
                pairs.append((a, c, s0, s1))
                span = s1 - s0
                if span > max_span:
                    max_span = span

    pair_count = len(pairs)
    left_idx = np.empty(pair_count, dtype=np.int64)
    right_idx = np.empty(pair_count, dtype=np.int64)
    starts = np.empty(pair_count, dtype=np.int64)
    stops = np.empty(pair_count, dtype=np.int64)
    width = max(max_span, 1)
    prod_bb = np.zeros((pair_count, width), dtype=np.float64)
    prod_bd = np.zeros((pair_count, width), dtype=np.float64)
    prod_db = np.zeros((pair_count, width), dtype=np.float64)
    prod_dd = np.zeros((pair_count, width), dtype=np.float64)
    for idx, (a, c, s0, s1) in enumerate(pairs):
        left_idx[idx] = a
        right_idx[idx] = c
        starts[idx] = s0
        stops[idx] = s1
        span = s1 - s0
        ba, bc = b[a, s0:s1], b[c, s0:s1]
        da, dc = d[a, s0:s1], d[c, s0:s1]
        prod_bb[idx, :span] = ba * bc
        prod_bd[idx, :span] = ba * dc
        prod_db[idx, :span] = da * bc
        prod_dd[idx, :span] = da * dc
    return TopupPhaseOverlapPairs(
        left_index=left_idx,
        right_index=right_idx,
        start=starts,
        stop=stops,
        prod_bb=prod_bb,
        prod_bd=prod_bd,
        prod_db=prod_db,
        prod_dd=prod_dd,
        count=n_coeff,
    )


@njit(cache=True, nogil=True, parallel=True, fastmath=False)
def _separable_topup_jtj_kernel(
    w_bb: np.ndarray,
    w_bd: np.ndarray,
    w_dd: np.ndarray,
    phase_axis: int,
    px_start: np.ndarray,
    px_stop: np.ndarray,
    px_bb: np.ndarray,
    px_bd: np.ndarray,
    px_db: np.ndarray,
    px_dd: np.ndarray,
    py_start: np.ndarray,
    py_stop: np.ndarray,
    py_bb: np.ndarray,
    py_bd: np.ndarray,
    py_db: np.ndarray,
    py_dd: np.ndarray,
    pz_start: np.ndarray,
    pz_stop: np.ndarray,
    pz_prod: np.ndarray,
) -> np.ndarray:
    """Contract TOPUP's 4-term symmetric Hessian using 8-fold axis symmetry.

    ``phase_axis`` must be 0 (x) or 1 (y). Returns shape ``(n_px, n_py, n_pz)``.
    """

    ny = w_bb.shape[1]
    nz = w_bb.shape[2]
    npx = px_start.size
    npy = py_start.size
    npz = pz_start.size
    result = np.empty((npx, npy, npz), dtype=np.float64)
    for ipx in prange(npx):
        x0 = px_start[ipx]
        x1 = px_stop[ipx]
        if phase_axis == 0:
            t = np.zeros((ny, nz), dtype=np.float64)
            for x in range(x0, x1):
                ox = x - x0
                w0 = px_bb[ipx, ox]
                w12 = px_bd[ipx, ox] + px_db[ipx, ox]
                w3 = px_dd[ipx, ox]
                for y in range(ny):
                    for z in range(nz):
                        t[y, z] += (
                            w0 * float(w_bb[x, y, z])
                            + w12 * float(w_bd[x, y, z])
                            + w3 * float(w_dd[x, y, z])
                        )
            txy = np.zeros(nz, dtype=np.float64)
            for ipy in range(npy):
                y0 = py_start[ipy]
                y1 = py_stop[ipy]
                for z in range(nz):
                    txy[z] = 0.0
                for y in range(y0, y1):
                    wy = py_bb[ipy, y - y0]
                    for z in range(nz):
                        txy[z] += wy * t[y, z]
                for ipz in range(npz):
                    z0 = pz_start[ipz]
                    z1 = pz_stop[ipz]
                    total = 0.0
                    for z in range(z0, z1):
                        total += pz_prod[ipz, z - z0] * txy[z]
                    result[ipx, ipy, ipz] = total
        else:
            tb = np.zeros((ny, nz), dtype=np.float64)
            tbd = np.zeros((ny, nz), dtype=np.float64)
            td = np.zeros((ny, nz), dtype=np.float64)
            for x in range(x0, x1):
                wx = px_bb[ipx, x - x0]
                for y in range(ny):
                    for z in range(nz):
                        tb[y, z] += wx * float(w_bb[x, y, z])
                        tbd[y, z] += wx * float(w_bd[x, y, z])
                        td[y, z] += wx * float(w_dd[x, y, z])
            txy = np.zeros(nz, dtype=np.float64)
            for ipy in range(npy):
                y0 = py_start[ipy]
                y1 = py_stop[ipy]
                for z in range(nz):
                    txy[z] = 0.0
                for y in range(y0, y1):
                    oy = y - y0
                    w0 = py_bb[ipy, oy]
                    w12 = py_bd[ipy, oy] + py_db[ipy, oy]
                    w3 = py_dd[ipy, oy]
                    for z in range(nz):
                        txy[z] += w0 * tb[y, z] + w12 * tbd[y, z] + w3 * td[y, z]
                for ipz in range(npz):
                    z0 = pz_start[ipz]
                    z1 = pz_stop[ipz]
                    total = 0.0
                    for z in range(z0, z1):
                        total += pz_prod[ipz, z - z0] * txy[z]
                    result[ipx, ipy, ipz] = total
    return result


@njit(cache=True, nogil=True, fastmath=False)
def _build_symmetric_csr_mapping(
    px_a: np.ndarray, px_b: np.ndarray,
    py_a: np.ndarray, py_b: np.ndarray,
    pz_a: np.ndarray, pz_b: np.ndarray,
    lx: int, ly: int, lz: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build sorted CSR structure and flat write offsets for 8-fold symmetric blocks."""

    npx = px_a.size
    npy = py_a.size
    npz = pz_a.size
    n_coeff = lx * ly * lz
    row_counts = np.zeros(n_coeff, dtype=np.int64)
    for ipx in range(npx):
        ax, bx = px_a[ipx], px_b[ipx]
        mx = 1 if ax == bx else 2
        for ipy in range(npy):
            ay, by = py_a[ipy], py_b[ipy]
            my = 1 if ay == by else 2
            for ipz in range(npz):
                az, bz = pz_a[ipz], pz_b[ipz]
                mz = 1 if az == bz else 2
                for ix in range(mx):
                    rx = ax if ix == 0 else bx
                    for iy in range(my):
                        ry = ay if iy == 0 else by
                        for iz in range(mz):
                            rz = az if iz == 0 else bz
                            row_counts[(rz * ly + ry) * lx + rx] += 1

    indptr = np.zeros(n_coeff + 1, dtype=np.int64)
    for r in range(n_coeff):
        indptr[r + 1] = indptr[r] + row_counts[r]
    nnz = indptr[n_coeff]
    indices = np.empty(nnz, dtype=np.int32)
    cursor = indptr[:-1].copy()

    # Record (row, col) -> position in the flat pair value table (up to 8x).
    pair_ids = np.empty(nnz, dtype=np.int32)
    for ipx in range(npx):
        ax, bx = px_a[ipx], px_b[ipx]
        mx = 1 if ax == bx else 2
        for ipy in range(npy):
            ay, by = py_a[ipy], py_b[ipy]
            my = 1 if ay == by else 2
            for ipz in range(npz):
                az, bz = pz_a[ipz], pz_b[ipz]
                mz = 1 if az == bz else 2
                pid = (ipx * npy + ipy) * npz + ipz
                for ix in range(mx):
                    rx = ax if ix == 0 else bx
                    cx = bx if ix == 0 else ax
                    for iy in range(my):
                        ry = ay if iy == 0 else by
                        cy = by if iy == 0 else ay
                        for iz in range(mz):
                            rz = az if iz == 0 else bz
                            cz = bz if iz == 0 else az
                            row = (rz * ly + ry) * lx + rx
                            col = (cz * ly + cy) * lx + cx
                            pos = cursor[row]
                            indices[pos] = col
                            pair_ids[pos] = pid
                            cursor[row] = pos + 1

    # Sort each row by column index so CSR indices are canonical.
    for r in range(n_coeff):
        start = indptr[r]
        stop = indptr[r + 1]
        if stop - start > 1:
            order = np.argsort(indices[start:stop])
            sorted_cols = indices[start:stop][order].copy()
            sorted_pids = pair_ids[start:stop][order].copy()
            indices[start:stop] = sorted_cols
            pair_ids[start:stop] = sorted_pids
    return indptr, indices, pair_ids, row_counts


@njit(cache=True, nogil=True, fastmath=False)
def _build_asymmetric_csr_mapping(
    px_a: np.ndarray, px_b: np.ndarray,
    py_a: np.ndarray, py_b: np.ndarray,
    pz_a: np.ndarray, pz_b: np.ndarray,
    lx: int, ly: int, lz: int,
    rx_count: int, ry_count: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build sorted CSR structure and pair-value index map for rectangular J^T W J."""

    npx = px_a.size
    npy = py_a.size
    npz = pz_a.size
    n_rows = lx * ly * lz
    row_counts = np.zeros(n_rows, dtype=np.int64)
    for ipx in range(npx):
        ax = px_a[ipx]
        for ipy in range(npy):
            ay = py_a[ipy]
            for ipz in range(npz):
                az = pz_a[ipz]
                row_counts[(az * ly + ay) * lx + ax] += 1

    indptr = np.zeros(n_rows + 1, dtype=np.int64)
    for r in range(n_rows):
        indptr[r + 1] = indptr[r] + row_counts[r]
    nnz = indptr[n_rows]
    indices = np.empty(nnz, dtype=np.int32)
    pair_ids = np.empty(nnz, dtype=np.int32)
    cursor = indptr[:-1].copy()

    for ipx in range(npx):
        ax, bx = px_a[ipx], px_b[ipx]
        for ipy in range(npy):
            ay, by = py_a[ipy], py_b[ipy]
            for ipz in range(npz):
                az, bz = pz_a[ipz], pz_b[ipz]
                row = (az * ly + ay) * lx + ax
                col = (bz * ry_count + by) * rx_count + bx
                pos = cursor[row]
                indices[pos] = col
                pair_ids[pos] = (ipx * npy + ipy) * npz + ipz
                cursor[row] = pos + 1

    for r in range(n_rows):
        start = indptr[r]
        stop = indptr[r + 1]
        if stop - start > 1:
            order = np.argsort(indices[start:stop])
            sorted_cols = indices[start:stop][order].copy()
            sorted_pids = pair_ids[start:stop][order].copy()
            indices[start:stop] = sorted_cols
            pair_ids[start:stop] = sorted_pids
    return indptr, indices, pair_ids


def _indptr_dtype(nnz: int):
    """Return int32 when all CSR/CSC pointers fit, avoiding SciPy upcasts."""

    return np.int32 if nnz <= 2_147_483_647 else np.int64


@njit(cache=True, nogil=True, fastmath=False)
def _csr_to_csc_mapping(
    indptr: np.ndarray,
    indices: np.ndarray,
    pair_ids: np.ndarray,
    n_cols: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert sorted CSR topology and pair lookup into sorted CSC order."""

    n_rows = indptr.size - 1
    col_counts = np.zeros(n_cols, dtype=np.int64)
    for idx in range(indices.size):
        col_counts[indices[idx]] += 1
    csc_indptr = np.zeros(n_cols + 1, dtype=np.int64)
    for c in range(n_cols):
        csc_indptr[c + 1] = csc_indptr[c] + col_counts[c]
    nnz = csc_indptr[n_cols]
    csc_indices = np.empty(nnz, dtype=np.int32)
    csc_pair_ids = np.empty(nnz, dtype=np.int32)
    cursor = csc_indptr[:-1].copy()
    # Iterating rows in ascending order yields sorted row indices in every column.
    for r in range(n_rows):
        start = indptr[r]
        stop = indptr[r + 1]
        for pos in range(start, stop):
            c = indices[pos]
            dst = cursor[c]
            csc_indices[dst] = r
            csc_pair_ids[dst] = pair_ids[pos]
            cursor[c] = dst + 1
    return csc_indptr, csc_indices, csc_pair_ids


@njit(cache=True, nogil=True, parallel=True, fastmath=False)
def _gather_csr_values(
    pair_values_flat: np.ndarray, pair_ids: np.ndarray
) -> np.ndarray:
    """Gather CSR/CSC values for all blocks in parallel using precomputed pair IDs."""

    nb = pair_values_flat.shape[1]
    nnz = pair_ids.size
    out = np.empty((nb, nnz), dtype=np.float64)
    for idx in prange(nnz):
        pid = pair_ids[idx]
        for b in range(nb):
            out[b, idx] = pair_values_flat[pid, b]
    return out


@njit(cache=True, nogil=True, parallel=True, fastmath=False)
def _pack_selected_weights_xyzk_1(
    sel_zyx: np.ndarray, z_offsets: np.ndarray, w0: np.ndarray, out: np.ndarray
) -> None:
    nx = sel_zyx.shape[2]
    ny = sel_zyx.shape[1]
    nz = sel_zyx.shape[0]
    for z in prange(nz):
        cursor = z_offsets[z]
        for y in range(ny):
            for x in range(nx):
                if sel_zyx[z, y, x]:
                    out[x, y, z, 0] = w0[cursor]
                    cursor += 1
                else:
                    out[x, y, z, 0] = 0.0


@njit(cache=True, nogil=True, parallel=True, fastmath=False)
def _pack_selected_weights_xyzk_3(
    sel_zyx: np.ndarray,
    z_offsets: np.ndarray,
    w0: np.ndarray,
    w1: np.ndarray,
    w2: np.ndarray,
    out: np.ndarray,
) -> None:
    nx = sel_zyx.shape[2]
    ny = sel_zyx.shape[1]
    nz = sel_zyx.shape[0]
    for z in prange(nz):
        cursor = z_offsets[z]
        for y in range(ny):
            for x in range(nx):
                if sel_zyx[z, y, x]:
                    out[x, y, z, 0] = w0[cursor]
                    out[x, y, z, 1] = w1[cursor]
                    out[x, y, z, 2] = w2[cursor]
                    cursor += 1
                else:
                    out[x, y, z, 0] = 0.0
                    out[x, y, z, 1] = 0.0
                    out[x, y, z, 2] = 0.0


@njit(cache=True, nogil=True, parallel=True, fastmath=False)
def _pack_selected_weights_xyzk_6(
    sel_zyx: np.ndarray,
    z_offsets: np.ndarray,
    w0: np.ndarray,
    w1: np.ndarray,
    w2: np.ndarray,
    w3: np.ndarray,
    w4: np.ndarray,
    w5: np.ndarray,
    out: np.ndarray,
) -> None:
    nx = sel_zyx.shape[2]
    ny = sel_zyx.shape[1]
    nz = sel_zyx.shape[0]
    for z in prange(nz):
        cursor = z_offsets[z]
        for y in range(ny):
            for x in range(nx):
                if sel_zyx[z, y, x]:
                    out[x, y, z, 0] = w0[cursor]
                    out[x, y, z, 1] = w1[cursor]
                    out[x, y, z, 2] = w2[cursor]
                    out[x, y, z, 3] = w3[cursor]
                    out[x, y, z, 4] = w4[cursor]
                    out[x, y, z, 5] = w5[cursor]
                    cursor += 1
                else:
                    out[x, y, z, 0] = 0.0
                    out[x, y, z, 1] = 0.0
                    out[x, y, z, 2] = 0.0
                    out[x, y, z, 3] = 0.0
                    out[x, y, z, 4] = 0.0
                    out[x, y, z, 5] = 0.0


@njit(cache=True, nogil=True, parallel=True, fastmath=False)
def _pack_selected_weights_xyzk_n(
    sel_zyx: np.ndarray,
    z_offsets: np.ndarray,
    weights_2d: np.ndarray,
    out: np.ndarray,
) -> None:
    nx = sel_zyx.shape[2]
    ny = sel_zyx.shape[1]
    nz = sel_zyx.shape[0]
    nb = weights_2d.shape[0]
    for z in prange(nz):
        cursor = z_offsets[z]
        for y in range(ny):
            for x in range(nx):
                if sel_zyx[z, y, x]:
                    for b in range(nb):
                        out[x, y, z, b] = weights_2d[b, cursor]
                    cursor += 1
                else:
                    for b in range(nb):
                        out[x, y, z, b] = 0.0


def pack_selected_weights_xyzk(
    field_shape: tuple[int, int, int],
    selection: np.ndarray,
    voxel_weights: tuple[np.ndarray, ...],
) -> np.ndarray:
    """Pack Fortran-ordered masked voxel weights directly into C-order (nx, ny, nz, nb)."""

    nx, ny, nz = (int(v) for v in field_shape)
    nb = len(voxel_weights)
    sel_bool = np.ascontiguousarray(selection, dtype=np.bool_)
    sel_zyx = sel_bool.reshape((nz, ny, nx))
    z_counts = np.count_nonzero(sel_zyx, axis=(1, 2))
    z_offsets = np.empty(nz + 1, dtype=np.int64)
    z_offsets[0] = 0
    np.cumsum(z_counts, out=z_offsets[1:])
    selected_count = int(z_offsets[nz])

    prepared = []
    for weight in voxel_weights:
        arr = np.ascontiguousarray(weight, dtype=np.float64)
        if arr.shape != (selected_count,):
            raise ValueError("selected voxel weights must match the basis rows")
        prepared.append(arr)

    out = np.empty((nx, ny, nz, nb), dtype=np.float64)
    if nb == 1:
        _pack_selected_weights_xyzk_1(sel_zyx, z_offsets, prepared[0], out)
    elif nb == 3:
        _pack_selected_weights_xyzk_3(
            sel_zyx, z_offsets, prepared[0], prepared[1], prepared[2], out
        )
    elif nb == 6:
        _pack_selected_weights_xyzk_6(
            sel_zyx,
            z_offsets,
            prepared[0],
            prepared[1],
            prepared[2],
            prepared[3],
            prepared[4],
            prepared[5],
            out,
        )
    else:
        weights_2d = np.vstack(prepared)
        _pack_selected_weights_xyzk_n(sel_zyx, z_offsets, weights_2d, out)
    return out


def _build_canonical_sparse_blocks(
    gathered: np.ndarray,
    indices: np.ndarray,
    indptr: np.ndarray,
    shape: tuple[int, int],
    *,
    as_csc: bool,
) -> tuple[csc_matrix | csr_matrix, ...]:
    """Wrap pre-sorted canonical CSR/CSC arrays without SciPy validation or transpose."""

    cls = csc_matrix if as_csc else csr_matrix
    blocks = []
    for b in range(gathered.shape[0]):
        matrix = cls(shape, dtype=np.float64)
        matrix.data = gathered[b]
        matrix.indices = indices
        matrix.indptr = indptr
        matrix.has_sorted_indices = True
        matrix.has_canonical_format = True
        blocks.append(matrix)
    return tuple(blocks)


@dataclass(frozen=True)
class SeparableJtjPattern:
    """Cached CSR and CSC topology and pair lookup tables for separable ``J^T W J``."""

    px: AxisOverlapPairs
    py: AxisOverlapPairs
    pz: AxisOverlapPairs
    indptr: np.ndarray
    indices: np.ndarray
    pair_ids: np.ndarray
    csc_indptr: np.ndarray
    csc_indices: np.ndarray
    csc_pair_ids: np.ndarray
    matrix_shape: tuple[int, int]
    symmetric: bool


def build_separable_jtj_pattern(
    left_axes: tuple[np.ndarray, np.ndarray, np.ndarray],
    right_axes: tuple[np.ndarray, np.ndarray, np.ndarray],
    *,
    symmetric: bool,
) -> SeparableJtjPattern:
    """Build cached 1D overlap pairs and sorted CSR/CSC mappings for 3D ``J^T W J``."""

    px = build_axis_overlap_pairs(left_axes[0], right_axes[0], symmetric=symmetric)
    py = build_axis_overlap_pairs(left_axes[1], right_axes[1], symmetric=symmetric)
    pz = build_axis_overlap_pairs(left_axes[2], right_axes[2], symmetric=symmetric)
    lx, ly, lz = px.left_count, py.left_count, pz.left_count
    rx, ry, rz = px.right_count, py.right_count, pz.right_count
    n_cols = rx * ry * rz
    if symmetric:
        indptr, indices, pair_ids, _ = _build_symmetric_csr_mapping(
            px.left_index, px.right_index,
            py.left_index, py.right_index,
            pz.left_index, pz.right_index,
            lx, ly, lz,
        )
        ptr_dt = _indptr_dtype(int(indices.size))
        indptr = indptr.astype(ptr_dt, copy=False)
        indices = indices.astype(ptr_dt, copy=False)
        # Sorted symmetric CSR is byte-for-byte identical to sorted CSC.
        csc_indptr = indptr
        csc_indices = indices
        csc_pair_ids = pair_ids
    else:
        indptr, indices, pair_ids = _build_asymmetric_csr_mapping(
            px.left_index, px.right_index,
            py.left_index, py.right_index,
            pz.left_index, pz.right_index,
            lx, ly, lz, rx, ry,
        )
        csc_indptr, csc_indices, csc_pair_ids = _csr_to_csc_mapping(
            indptr, indices, pair_ids, n_cols
        )
        ptr_dt = _indptr_dtype(int(indices.size))
        indptr = indptr.astype(ptr_dt, copy=False)
        indices = indices.astype(ptr_dt, copy=False)
        csc_indptr = csc_indptr.astype(ptr_dt, copy=False)
        csc_indices = csc_indices.astype(ptr_dt, copy=False)
    for arr in (indptr, indices, csc_indptr, csc_indices, pair_ids, csc_pair_ids):
        arr.setflags(write=False)
    return SeparableJtjPattern(
        px=px,
        py=py,
        pz=pz,
        indptr=indptr,
        indices=indices,
        pair_ids=pair_ids,
        csc_indptr=csc_indptr,
        csc_indices=csc_indices,
        csc_pair_ids=csc_pair_ids,
        matrix_shape=(lx * ly * lz, n_cols),
        symmetric=symmetric,
    )


def separable_jtj_pair_values(
    weights_xyzk: np.ndarray,
    pattern: SeparableJtjPattern,
) -> np.ndarray:
    """Compute unique ``(n_pairs, n_blocks)`` values via X -> Y -> Z contraction."""

    raw = _separable_jtj_kernel(
        np.ascontiguousarray(weights_xyzk),
        pattern.px.start, pattern.px.stop, pattern.px.product,
        pattern.py.start, pattern.py.stop, pattern.py.product,
        pattern.pz.start, pattern.pz.stop, pattern.pz.product,
    )
    return raw.reshape(-1, raw.shape[-1])


def separable_jtj_csr_blocks(
    weights_xyzk: np.ndarray,
    pattern: SeparableJtjPattern,
    *,
    as_csc: bool = False,
) -> tuple[csr_matrix | csc_matrix, ...]:
    """Assemble canonical sparse ``J^T W_k J`` blocks via X -> Y -> Z contraction."""

    flat = separable_jtj_pair_values(weights_xyzk, pattern)
    if as_csc:
        gathered = _gather_csr_values(flat, pattern.csc_pair_ids)
        return _build_canonical_sparse_blocks(
            gathered, pattern.csc_indices, pattern.csc_indptr, pattern.matrix_shape, as_csc=True
        )
    gathered = _gather_csr_values(flat, pattern.pair_ids)
    return _build_canonical_sparse_blocks(
        gathered, pattern.indices, pattern.indptr, pattern.matrix_shape, as_csc=False
    )


@dataclass(frozen=True)
class SeparableTopupPattern:
    """Cached union-support CSR topology for TOPUP's 4-term symmetric Hessian."""

    phase_axis: int
    phase_pairs: TopupPhaseOverlapPairs
    px: AxisOverlapPairs | None
    py: AxisOverlapPairs | None
    pz: AxisOverlapPairs
    indptr: np.ndarray
    indices: np.ndarray
    pair_ids: np.ndarray
    matrix_shape: tuple[int, int]


def build_separable_topup_pattern(
    basis_axes: tuple[np.ndarray, np.ndarray, np.ndarray],
    deriv_axes: tuple[np.ndarray, np.ndarray, np.ndarray],
    phase_axis: int,
) -> SeparableTopupPattern:
    """Build union-support CSR mapping for TOPUP's symmetric 4-term Hessian."""

    if phase_axis not in (0, 1):
        raise ValueError("TOPUP phase_axis must be 0 or 1")
    phase_pairs = build_topup_phase_overlap_pairs(
        basis_axes[phase_axis].T, deriv_axes[phase_axis].T
    )
    pz = build_axis_overlap_pairs(basis_axes[2].T, basis_axes[2].T, symmetric=True)
    if phase_axis == 0:
        px = None
        py = build_axis_overlap_pairs(basis_axes[1].T, basis_axes[1].T, symmetric=True)
        px_a, px_b = phase_pairs.left_index, phase_pairs.right_index
        py_a, py_b = py.left_index, py.right_index
        lx, ly = phase_pairs.count, py.left_count
    else:
        px = build_axis_overlap_pairs(basis_axes[0].T, basis_axes[0].T, symmetric=True)
        py = None
        px_a, px_b = px.left_index, px.right_index
        py_a, py_b = phase_pairs.left_index, phase_pairs.right_index
        lx, ly = px.left_count, phase_pairs.count
    lz = pz.left_count
    indptr, indices, pair_ids, _ = _build_symmetric_csr_mapping(
        px_a, px_b, py_a, py_b, pz.left_index, pz.right_index, lx, ly, lz
    )
    ptr_dt = _indptr_dtype(int(indices.size))
    indptr = indptr.astype(ptr_dt, copy=False)
    indices = indices.astype(ptr_dt, copy=False)
    return SeparableTopupPattern(
        phase_axis=phase_axis,
        phase_pairs=phase_pairs,
        px=px,
        py=py,
        pz=pz,
        indptr=indptr,
        indices=indices,
        pair_ids=pair_ids,
        matrix_shape=(lx * ly * lz, lx * ly * lz),
    )


def separable_topup_hessian_csr(
    alpha_squared: np.ndarray,
    alpha_axis: np.ndarray,
    axis_squared: np.ndarray,
    pattern: SeparableTopupPattern,
) -> csr_matrix:
    """Assemble TOPUP's sparse symmetric 4-term Hessian via 8-fold separable contraction."""

    pp = pattern.phase_pairs
    pz = pattern.pz
    dummy = np.zeros((1, 1), dtype=np.float64)
    if pattern.phase_axis == 0:
        assert pattern.py is not None
        py = pattern.py
        px_start, px_stop = pp.start, pp.stop
        px_bb, px_bd, px_db, px_dd = pp.prod_bb, pp.prod_bd, pp.prod_db, pp.prod_dd
        py_start, py_stop = py.start, py.stop
        py_bb, py_bd, py_db, py_dd = py.product, dummy, dummy, dummy
    else:
        assert pattern.px is not None
        px = pattern.px
        px_start, px_stop = px.start, px.stop
        px_bb, px_bd, px_db, px_dd = px.product, dummy, dummy, dummy
        py_start, py_stop = pp.start, pp.stop
        py_bb, py_bd, py_db, py_dd = pp.prod_bb, pp.prod_bd, pp.prod_db, pp.prod_dd
    values = _separable_topup_jtj_kernel(
        np.ascontiguousarray(alpha_squared),
        np.ascontiguousarray(alpha_axis),
        np.ascontiguousarray(axis_squared),
        pattern.phase_axis,
        px_start, px_stop, px_bb, px_bd, px_db, px_dd,
        py_start, py_stop, py_bb, py_bd, py_db, py_dd,
        pz.start, pz.stop, pz.product,
    )
    flat = values.reshape(-1, 1)
    gathered = _gather_csr_values(flat, pattern.pair_ids)
    return _build_canonical_sparse_blocks(
        gathered, pattern.indices, pattern.indptr, pattern.matrix_shape, as_csc=False
    )[0]


@njit(cache=True, nogil=True, fastmath=False)
def _pack_1d_support(
    basis: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pack nonzero entries per voxel row for a 1D basis matrix ``(n_vox, n_coeff)``."""

    n_vox, n_coeff = basis.shape
    counts = np.zeros(n_vox, dtype=np.int64)
    max_nnz = 1
    for v in range(n_vox):
        c = 0
        for k in range(n_coeff):
            if basis[v, k] != 0.0:
                c += 1
        counts[v] = c
        if c > max_nnz:
            max_nnz = c
    indices = np.zeros((n_vox, max_nnz), dtype=np.int64)
    values = np.zeros((n_vox, max_nnz), dtype=np.float64)
    for v in range(n_vox):
        pos = 0
        for k in range(n_coeff):
            val = basis[v, k]
            if val != 0.0:
                indices[v, pos] = k
                values[v, pos] = val
                pos += 1
    return indices, values, counts


@njit(cache=True, nogil=True, parallel=True, fastmath=False)
def _expand_vector_3d_separable(
    coefficients: np.ndarray,
    x_idx: np.ndarray, x_val: np.ndarray, x_cnt: np.ndarray,
    y_idx: np.ndarray, y_val: np.ndarray, y_cnt: np.ndarray,
    z_idx: np.ndarray, z_val: np.ndarray, z_cnt: np.ndarray,
) -> np.ndarray:
    """Separable 3-pass value-only expansion for ``(cx, cy, cz, 3)`` fields."""

    cx, cy, cz, nc = coefficients.shape
    nx, ny, nz = x_cnt.size, y_cnt.size, z_cnt.size
    tmp_z = np.empty((cx, cy, nz, nc), dtype=np.float64)
    for ix in prange(cx):
        for iy in range(cy):
            for z in range(nz):
                zc = z_cnt[z]
                s0 = 0.0
                s1 = 0.0
                s2 = 0.0
                for p in range(zc):
                    kz = z_idx[z, p]
                    wz = z_val[z, p]
                    s0 += coefficients[ix, iy, kz, 0] * wz
                    s1 += coefficients[ix, iy, kz, 1] * wz
                    s2 += coefficients[ix, iy, kz, 2] * wz
                tmp_z[ix, iy, z, 0] = s0
                tmp_z[ix, iy, z, 1] = s1
                tmp_z[ix, iy, z, 2] = s2
    tmp_yz = np.empty((cx, ny, nz, nc), dtype=np.float64)
    for ix in prange(cx):
        for y in range(ny):
            yc = y_cnt[y]
            for z in range(nz):
                s0 = 0.0
                s1 = 0.0
                s2 = 0.0
                for p in range(yc):
                    ky = y_idx[y, p]
                    wy = y_val[y, p]
                    s0 += tmp_z[ix, ky, z, 0] * wy
                    s1 += tmp_z[ix, ky, z, 1] * wy
                    s2 += tmp_z[ix, ky, z, 2] * wy
                tmp_yz[ix, y, z, 0] = s0
                tmp_yz[ix, y, z, 1] = s1
                tmp_yz[ix, y, z, 2] = s2
    out = np.empty((nx, ny, nz, nc), dtype=np.float64)
    for x in prange(nx):
        xc = x_cnt[x]
        for y in range(ny):
            for z in range(nz):
                s0 = 0.0
                s1 = 0.0
                s2 = 0.0
                for p in range(xc):
                    kx = x_idx[x, p]
                    wx = x_val[x, p]
                    s0 += tmp_yz[kx, y, z, 0] * wx
                    s1 += tmp_yz[kx, y, z, 1] * wx
                    s2 += tmp_yz[kx, y, z, 2] * wx
                out[x, y, z, 0] = s0
                out[x, y, z, 1] = s1
                out[x, y, z, 2] = s2
    return out


def separable_expand_displacement(
    coefficients: np.ndarray,
    basis_x: np.ndarray,
    basis_y: np.ndarray,
    basis_z: np.ndarray,
) -> np.ndarray:
    """Expand a 3-component spline coefficient grid via 3 separable 1D passes."""

    coeffs = np.ascontiguousarray(coefficients, dtype=np.float64)
    xi, xv, xc = _pack_1d_support(np.ascontiguousarray(basis_x, dtype=np.float64))
    yi, yv, yc = _pack_1d_support(np.ascontiguousarray(basis_y, dtype=np.float64))
    zi, zv, zc = _pack_1d_support(np.ascontiguousarray(basis_z, dtype=np.float64))
    return _expand_vector_3d_separable(coeffs, xi, xv, xc, yi, yv, yc, zi, zv, zc)


@njit(cache=True, nogil=True, parallel=True, fastmath=False)
def _separable_jte_kernel(
    images_xyzk: np.ndarray,
    bx_start: np.ndarray, bx_stop: np.ndarray, bx_t: np.ndarray,
    by_start: np.ndarray, by_stop: np.ndarray, by_t: np.ndarray,
    bz_start: np.ndarray, bz_stop: np.ndarray, bz_t: np.ndarray,
) -> np.ndarray:
    """Separable 3-pass adjoint projection ``J^T v_k`` returning ``(cx, cy, cz, nb)``."""

    ny = images_xyzk.shape[1]
    nz = images_xyzk.shape[2]
    nb = images_xyzk.shape[3]
    cx = bx_start.size
    cy = by_start.size
    cz = bz_start.size
    tmp_x = np.zeros((cx, ny, nz, nb), dtype=np.float64)
    for ix in prange(cx):
        x0 = bx_start[ix]
        x1 = bx_stop[ix]
        for x in range(x0, x1):
            wx = bx_t[ix, x]
            for y in range(ny):
                for z in range(nz):
                    for b in range(nb):
                        tmp_x[ix, y, z, b] += wx * float(images_xyzk[x, y, z, b])
    tmp_xy = np.zeros((cx, cy, nz, nb), dtype=np.float64)
    for ix in prange(cx):
        for iy in range(cy):
            y0 = by_start[iy]
            y1 = by_stop[iy]
            for y in range(y0, y1):
                wy = by_t[iy, y]
                for z in range(nz):
                    for b in range(nb):
                        tmp_xy[ix, iy, z, b] += wy * tmp_x[ix, y, z, b]
    out = np.zeros((cx, cy, cz, nb), dtype=np.float64)
    for ix in prange(cx):
        for iy in range(cy):
            for iz in range(cz):
                z0 = bz_start[iz]
                z1 = bz_stop[iz]
                for z in range(z0, z1):
                    wz = bz_t[iz, z]
                    for b in range(nb):
                        out[ix, iy, iz, b] += wz * tmp_xy[ix, iy, z, b]
    return out


def _axis_bounds_transposed(basis_t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n_coeff = basis_t.shape[0]
    starts = np.zeros(n_coeff, dtype=np.int64)
    stops = np.zeros(n_coeff, dtype=np.int64)
    for coeff in range(n_coeff):
        nz = np.flatnonzero(basis_t[coeff] != 0.0)
        if nz.size:
            starts[coeff] = int(nz[0])
            stops[coeff] = int(nz[-1]) + 1
    return starts, stops


def separable_jte_many(
    images_xyzk: np.ndarray,
    basis_x: np.ndarray,
    basis_y: np.ndarray,
    basis_z: np.ndarray,
) -> np.ndarray:
    """Project multiple 3D weight fields ``(nx, ny, nz, k)`` to ``(cx, cy, cz, k)``."""

    bxt = np.ascontiguousarray(basis_x.T, dtype=np.float64)
    byt = np.ascontiguousarray(basis_y.T, dtype=np.float64)
    bzt = np.ascontiguousarray(basis_z.T, dtype=np.float64)
    xs0, xs1 = _axis_bounds_transposed(bxt)
    ys0, ys1 = _axis_bounds_transposed(byt)
    zs0, zs1 = _axis_bounds_transposed(bzt)
    return _separable_jte_kernel(
        np.ascontiguousarray(images_xyzk),
        xs0, xs1, bxt,
        ys0, ys1, byt,
        zs0, zs1, bzt,
    )


def separable_expand_displacement_and_jacobian(
    coefficients: np.ndarray,
    basis_x: np.ndarray,
    basis_y: np.ndarray,
    basis_z: np.ndarray,
    deriv_x: np.ndarray,
    deriv_y: np.ndarray,
    deriv_z: np.ndarray,
    *,
    voxel_sizes_mm: tuple[float, float, float] | None = None,
    flip_x: bool = False,
    return_jacobian_matrices: bool = True,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    """Expand displacement and Jacobian sharing the first two separable 1D passes.

    When ``return_jacobian_matrices=False``, the 3x3 Jacobian determinant is
    evaluated slab-by-slab without allocating a full 5D Jacobian tensor.
    """

    coeffs = np.ascontiguousarray(coefficients, dtype=np.float64)
    bx = np.ascontiguousarray(basis_x, dtype=np.float64)
    by = np.ascontiguousarray(basis_y, dtype=np.float64)
    bz = np.ascontiguousarray(basis_z, dtype=np.float64)
    dx = np.ascontiguousarray(deriv_x, dtype=np.float64)
    dy = np.ascontiguousarray(deriv_y, dtype=np.float64)
    dz = np.ascontiguousarray(deriv_z, dtype=np.float64)

    nx, ny, nz = bx.shape[0], by.shape[0], bz.shape[0]
    cx, cy, cz, _ = coeffs.shape

    # Pass Z (shared across value, dx, dy) and Pass dZ (for dz).
    c_flat = coeffs.reshape(cx * cy, cz, 3)
    tz = np.empty((cx, cy, nz, 3), dtype=np.float64)
    tdz = np.empty((cx, cy, nz, 3), dtype=np.float64)
    for comp in range(3):
        tz[..., comp] = (c_flat[..., comp] @ bz.T).reshape(cx, cy, nz)
        tdz[..., comp] = (c_flat[..., comp] @ dz.T).reshape(cx, cy, nz)

    # Pass Y (shared across value, dx, dz) and Pass dY (for dy).
    tyz = np.empty((cx, ny, nz, 3), dtype=np.float64)
    tdy = np.empty((cx, ny, nz, 3), dtype=np.float64)
    tdz_y = np.empty((cx, ny, nz, 3), dtype=np.float64)
    for comp in range(3):
        tyz[..., comp] = np.tensordot(tz[..., comp], by, axes=([1], [1])).transpose(0, 2, 1)
        tdy[..., comp] = np.tensordot(tz[..., comp], dy, axes=([1], [1])).transpose(0, 2, 1)
        tdz_y[..., comp] = np.tensordot(tdz[..., comp], by, axes=([1], [1])).transpose(0, 2, 1)
    del tz, tdz

    inv_vxs = (
        np.ones(3, dtype=np.float64)
        if voxel_sizes_mm is None
        else 1.0 / np.asarray(voxel_sizes_mm, dtype=np.float64)
    )
    add_eye = voxel_sizes_mm is not None

    # Pass X: compute field and optional Jacobian/determinant.
    field = np.empty((nx, ny, nz, 3), dtype=np.float64)
    for comp in range(3):
        field[..., comp] = np.tensordot(tyz[..., comp], bx, axes=([0], [1])).transpose(2, 0, 1)
    if flip_x:
        field = np.flip(field, axis=0).copy()

    if return_jacobian_matrices:
        gradient = np.empty((nx, ny, nz, 3, 3), dtype=np.float64)
        for comp in range(3):
            gradient[..., comp, 0] = np.tensordot(tyz[..., comp], dx, axes=([0], [1])).transpose(2, 0, 1)
            gradient[..., comp, 1] = np.tensordot(tdy[..., comp], bx, axes=([0], [1])).transpose(2, 0, 1)
            gradient[..., comp, 2] = np.tensordot(tdz_y[..., comp], bx, axes=([0], [1])).transpose(2, 0, 1)
        if flip_x:
            gradient = np.flip(gradient, axis=0).copy()
        if add_eye:
            gradient *= inv_vxs
            gradient[..., 0, 0] += 1.0
            gradient[..., 1, 1] += 1.0
            gradient[..., 2, 2] += 1.0
        det_out = np.linalg.det(gradient)
        return field, gradient, det_out

    # Compute scalar determinant in x-slabs to avoid allocating a 5D Jacobian.
    det_out = np.empty((nx, ny, nz), dtype=np.float64)
    tyz_m = tyz.reshape(cx, ny * nz * 3)
    tdy_m = tdy.reshape(cx, ny * nz * 3)
    tdz_m = tdz_y.reshape(cx, ny * nz * 3)
    slab_size = 16
    for x0 in range(0, nx, slab_size):
        x1 = min(x0 + slab_size, nx)
        gx = (dx[x0:x1] @ tyz_m).reshape(x1 - x0, ny, nz, 3)
        gy = (bx[x0:x1] @ tdy_m).reshape(x1 - x0, ny, nz, 3)
        gz = (bx[x0:x1] @ tdz_m).reshape(x1 - x0, ny, nz, 3)
        if add_eye:
            gx *= inv_vxs[0]
            gy *= inv_vxs[1]
            gz *= inv_vxs[2]
            gx[..., 0] += 1.0
            gy[..., 1] += 1.0
            gz[..., 2] += 1.0
        det_out[x0:x1] = (
            gx[..., 0] * (gy[..., 1] * gz[..., 2] - gz[..., 1] * gy[..., 2])
            - gy[..., 0] * (gx[..., 1] * gz[..., 2] - gz[..., 1] * gx[..., 2])
            + gz[..., 0] * (gx[..., 1] * gy[..., 2] - gy[..., 1] * gx[..., 2])
        )
    if flip_x:
        det_out = np.flip(det_out, axis=0).copy()
    return field, None, det_out


@njit(cache=True, nogil=True, fastmath=False)
def _csr_diag_offsets_i32(indices: np.ndarray, indptr: np.ndarray) -> np.ndarray:
    """Locate each diagonal entry offset inside a CSR/CSC matrix."""

    n = indptr.size - 1
    offsets = np.full(n, -1, dtype=np.int32)
    for row in range(n):
        start = indptr[row]
        stop = indptr[row + 1]
        for pos in range(start, stop):
            if indices[pos] == row:
                offsets[row] = pos
                break
    return offsets


@njit(cache=True, nogil=True, parallel=True, fastmath=False)
def _fnirt_block_spmv_cpu(
    x: np.ndarray,
    y: np.ndarray,
    n_d: int,
    n_b: int,
    n_g: int,
    disp_vals: np.ndarray,
    indptr_d: np.ndarray,
    indices_d: np.ndarray,
    reg_d_data: np.ndarray,
    reg_d_indptr: np.ndarray,
    reg_d_indices: np.ndarray,
    has_intensity: bool,
    bias_vals: np.ndarray,
    indptr_b: np.ndarray,
    indices_b: np.ndarray,
    reg_b_data: np.ndarray,
    reg_b_indptr: np.ndarray,
    reg_b_indices: np.ndarray,
    cross_csr_vals: np.ndarray,
    indptr_db: np.ndarray,
    indices_db: np.ndarray,
    cross_csc_vals: np.ndarray,
    csc_indptr_db: np.ndarray,
    csc_indices_db: np.ndarray,
    local_global: np.ndarray,
    global_hessian: np.ndarray,
    global_cross: np.ndarray,
    base_diag: np.ndarray,
    diag_shift: float,
) -> None:
    """Evaluate block-structured FNIRT Hessian matvec reading shared indices once."""

    n_d2 = 2 * n_d
    n_d3 = 3 * n_d
    n_db = n_d3 + n_b

    for r in prange(n_d):
        s0 = 0.0
        s1 = 0.0
        s2 = 0.0
        p0 = indptr_d[r]
        p1 = indptr_d[r + 1]
        for pos in range(p0, p1):
            c = indices_d[pos]
            vx0 = x[c]
            vx1 = x[n_d + c]
            vx2 = x[n_d2 + c]
            h00 = disp_vals[0, pos]
            h01 = disp_vals[1, pos]
            h02 = disp_vals[2, pos]
            h11 = disp_vals[3, pos]
            h12 = disp_vals[4, pos]
            h22 = disp_vals[5, pos]
            s0 += h00 * vx0 + h01 * vx1 + h02 * vx2
            s1 += h01 * vx0 + h11 * vx1 + h12 * vx2
            s2 += h02 * vx0 + h12 * vx1 + h22 * vx2
        rp0 = reg_d_indptr[r]
        rp1 = reg_d_indptr[r + 1]
        for pos in range(rp0, rp1):
            c = reg_d_indices[pos]
            rv = reg_d_data[pos]
            s0 += rv * x[c]
            s1 += rv * x[n_d + c]
            s2 += rv * x[n_d2 + c]
        if has_intensity:
            cp0 = indptr_db[r]
            cp1 = indptr_db[r + 1]
            for pos in range(cp0, cp1):
                xb = x[n_d3 + indices_db[pos]]
                s0 += cross_csr_vals[0, pos] * xb
                s1 += cross_csr_vals[1, pos] * xb
                s2 += cross_csr_vals[2, pos] * xb
            for o in range(n_g):
                xg = x[n_db + o]
                s0 += global_cross[0, r, o] * xg
                s1 += global_cross[1, r, o] * xg
                s2 += global_cross[2, r, o] * xg
        y[r] = s0 + diag_shift * base_diag[r] * x[r]
        y[n_d + r] = s1 + diag_shift * base_diag[n_d + r] * x[n_d + r]
        y[n_d2 + r] = s2 + diag_shift * base_diag[n_d2 + r] * x[n_d2 + r]

    if has_intensity:
        for r in prange(n_b):
            sb = 0.0
            p0 = indptr_b[r]
            p1 = indptr_b[r + 1]
            for pos in range(p0, p1):
                sb += bias_vals[0, pos] * x[n_d3 + indices_b[pos]]
            rp0 = reg_b_indptr[r]
            rp1 = reg_b_indptr[r + 1]
            for pos in range(rp0, rp1):
                sb += reg_b_data[pos] * x[n_d3 + reg_b_indices[pos]]
            tp0 = csc_indptr_db[r]
            tp1 = csc_indptr_db[r + 1]
            for pos in range(tp0, tp1):
                c = csc_indices_db[pos]
                sb += (
                    cross_csc_vals[0, pos] * x[c]
                    + cross_csc_vals[1, pos] * x[n_d + c]
                    + cross_csc_vals[2, pos] * x[n_d2 + c]
                )
            for o in range(n_g):
                sb += local_global[r, o] * x[n_db + o]
            idx = n_d3 + r
            y[idx] = sb + diag_shift * base_diag[idx] * x[idx]

        for o in prange(n_g):
            sg = 0.0
            for r in range(n_d):
                sg += (
                    global_cross[0, r, o] * x[r]
                    + global_cross[1, r, o] * x[n_d + r]
                    + global_cross[2, r, o] * x[n_d2 + r]
                )
            for r in range(n_b):
                sg += local_global[r, o] * x[n_d3 + r]
            for o2 in range(n_g):
                sg += global_hessian[o, o2] * x[n_db + o2]
            idx = n_db + o
            y[idx] = sg + diag_shift * base_diag[idx] * x[idx]


@njit(cache=True, nogil=True, parallel=True, fastmath=False)
def _fnirt_block_pcg_cpu(
    rhs: np.ndarray,
    n_d: int,
    n_b: int,
    n_g: int,
    disp_vals: np.ndarray,
    indptr_d: np.ndarray,
    indices_d: np.ndarray,
    reg_d_data: np.ndarray,
    reg_d_indptr: np.ndarray,
    reg_d_indices: np.ndarray,
    has_intensity: bool,
    bias_vals: np.ndarray,
    indptr_b: np.ndarray,
    indices_b: np.ndarray,
    reg_b_data: np.ndarray,
    reg_b_indptr: np.ndarray,
    reg_b_indices: np.ndarray,
    cross_csr_vals: np.ndarray,
    indptr_db: np.ndarray,
    indices_db: np.ndarray,
    cross_csc_vals: np.ndarray,
    csc_indptr_db: np.ndarray,
    csc_indices_db: np.ndarray,
    local_global: np.ndarray,
    global_hessian: np.ndarray,
    global_cross: np.ndarray,
    base_diag: np.ndarray,
    diag_scale: float,
    tolerance: float,
    max_iterations: int,
) -> tuple[np.ndarray, int, float, bool]:
    """Run diagonal PCG directly over the shared-index block FNIRT operator."""

    n = rhs.size
    diag_shift = diag_scale - 1.0
    inv_diag = np.empty(n, dtype=np.float64)
    for i in range(n):
        inv_diag[i] = 1.0 / (base_diag[i] * diag_scale)

    solution = np.zeros(n, dtype=np.float64)
    residual = rhs.copy()
    norm_sq = 0.0
    for i in range(n):
        v = rhs[i]
        norm_sq += v * v
    norm_rhs = np.sqrt(norm_sq)
    if norm_rhs == 0.0:
        norm_rhs = 1.0
    rel_res = np.sqrt(norm_sq) / norm_rhs
    if rel_res <= tolerance:
        return solution, 0, rel_res, True

    direction = np.empty(n, dtype=np.float64)
    precond = np.empty(n, dtype=np.float64)
    product = np.empty(n, dtype=np.float64)
    prev_rho = 0.0
    for iteration in range(1, max_iterations + 1):
        rho = 0.0
        for i in range(n):
            p = residual[i] * inv_diag[i]
            precond[i] = p
            rho += residual[i] * p
        if iteration == 1:
            for i in range(n):
                direction[i] = precond[i]
        else:
            beta = rho / prev_rho
            for i in range(n):
                direction[i] = direction[i] * beta + precond[i]
        _fnirt_block_spmv_cpu(
            direction, product, n_d, n_b, n_g,
            disp_vals, indptr_d, indices_d, reg_d_data, reg_d_indptr, reg_d_indices,
            has_intensity, bias_vals, indptr_b, indices_b, reg_b_data, reg_b_indptr, reg_b_indices,
            cross_csr_vals, indptr_db, indices_db, cross_csc_vals, csc_indptr_db, csc_indices_db,
            local_global, global_hessian, global_cross, base_diag, diag_shift,
        )
        denom = 0.0
        for i in range(n):
            denom += direction[i] * product[i]
        if denom == 0.0 or not np.isfinite(denom):
            return solution, -iteration, float("nan"), False
        alpha = rho / denom
        res_sq = 0.0
        for i in range(n):
            solution[i] += alpha * direction[i]
            r_val = residual[i] - alpha * product[i]
            residual[i] = r_val
            res_sq += r_val * r_val
        rel_res = np.sqrt(res_sq) / norm_rhs
        if rel_res <= tolerance:
            return solution, iteration, rel_res, True
        prev_rho = rho
    return solution, max_iterations, rel_res, False


class FnirtBlockHessianCpu:
    """Shared-index block FNIRT Hessian operator avoiding bmat and CSC/CSR copies."""

    def __init__(
        self,
        *,
        n_d: int,
        disp_vals: np.ndarray,
        indptr_d: np.ndarray,
        indices_d: np.ndarray,
        reg_d: csr_matrix,
        bias_vals: np.ndarray | None = None,
        indptr_b: np.ndarray | None = None,
        indices_b: np.ndarray | None = None,
        reg_b: csr_matrix | None = None,
        cross_csr_vals: np.ndarray | None = None,
        indptr_db: np.ndarray | None = None,
        indices_db: np.ndarray | None = None,
        cross_csc_vals: np.ndarray | None = None,
        csc_indptr_db: np.ndarray | None = None,
        csc_indices_db: np.ndarray | None = None,
        local_global: np.ndarray | None = None,
        global_hessian: np.ndarray | None = None,
        global_cross: np.ndarray | None = None,
        workers: int = 1,
    ) -> None:
        self.n_d = int(n_d)
        self.disp_vals = np.ascontiguousarray(disp_vals, dtype=np.float64)
        self.indptr_d = np.ascontiguousarray(indptr_d, dtype=np.int32)
        self.indices_d = np.ascontiguousarray(indices_d, dtype=np.int32)
        self.reg_d_data = np.ascontiguousarray(reg_d.data, dtype=np.float64)
        self.reg_d_indptr = np.ascontiguousarray(reg_d.indptr, dtype=np.int32)
        self.reg_d_indices = np.ascontiguousarray(reg_d.indices, dtype=np.int32)
        self.has_intensity = bias_vals is not None
        self.workers = int(workers)
        if self.has_intensity:
            assert indptr_b is not None and indices_b is not None and reg_b is not None
            assert cross_csr_vals is not None and indptr_db is not None and indices_db is not None
            assert cross_csc_vals is not None and csc_indptr_db is not None and csc_indices_db is not None
            assert local_global is not None and global_hessian is not None and global_cross is not None
            self.n_b = int(indptr_b.size - 1)
            self.n_g = int(global_hessian.shape[0])
            self.bias_vals = np.ascontiguousarray(bias_vals, dtype=np.float64)
            self.indptr_b = np.ascontiguousarray(indptr_b, dtype=np.int32)
            self.indices_b = np.ascontiguousarray(indices_b, dtype=np.int32)
            self.reg_b_data = np.ascontiguousarray(reg_b.data, dtype=np.float64)
            self.reg_b_indptr = np.ascontiguousarray(reg_b.indptr, dtype=np.int32)
            self.reg_b_indices = np.ascontiguousarray(reg_b.indices, dtype=np.int32)
            self.cross_csr_vals = np.ascontiguousarray(cross_csr_vals, dtype=np.float64)
            self.indptr_db = np.ascontiguousarray(indptr_db, dtype=np.int32)
            self.indices_db = np.ascontiguousarray(indices_db, dtype=np.int32)
            self.cross_csc_vals = np.ascontiguousarray(cross_csc_vals, dtype=np.float64)
            self.csc_indptr_db = np.ascontiguousarray(csc_indptr_db, dtype=np.int32)
            self.csc_indices_db = np.ascontiguousarray(csc_indices_db, dtype=np.int32)
            self.local_global = np.ascontiguousarray(local_global, dtype=np.float64)
            self.global_hessian = np.ascontiguousarray(global_hessian, dtype=np.float64)
            self.global_cross = np.ascontiguousarray(global_cross, dtype=np.float64)
        else:
            self.n_b = 0
            self.n_g = 0
            d1 = np.empty((1, 0), dtype=np.float64)
            i1 = np.empty(0, dtype=np.int32)
            self.bias_vals = d1
            self.indptr_b = np.zeros(1, dtype=np.int32)
            self.indices_b = i1
            self.reg_b_data = np.empty(0, dtype=np.float64)
            self.reg_b_indptr = np.zeros(1, dtype=np.int32)
            self.reg_b_indices = i1
            self.cross_csr_vals = np.empty((3, 0), dtype=np.float64)
            self.indptr_db = np.zeros(1, dtype=np.int32)
            self.indices_db = i1
            self.cross_csc_vals = np.empty((3, 0), dtype=np.float64)
            self.csc_indptr_db = np.zeros(1, dtype=np.int32)
            self.csc_indices_db = i1
            self.local_global = np.empty((0, 0), dtype=np.float64)
            self.global_hessian = np.empty((0, 0), dtype=np.float64)
            self.global_cross = np.empty((3, 0, 0), dtype=np.float64)

        total = 3 * self.n_d + self.n_b + self.n_g
        self.shape = (total, total)
        base_diag = np.zeros(total, dtype=np.float64)
        disp_off = _csr_diag_offsets_i32(self.indices_d, self.indptr_d)
        reg_off = _csr_diag_offsets_i32(self.reg_d_indices, self.reg_d_indptr)
        has_disp_off = disp_off >= 0
        has_reg_off = reg_off >= 0
        for comp, blk in ((0, 0), (1, 3), (2, 5)):
            sl = slice(comp * self.n_d, (comp + 1) * self.n_d)
            if np.any(has_disp_off):
                base_diag[sl][has_disp_off] += self.disp_vals[blk, disp_off[has_disp_off]]
            if np.any(has_reg_off):
                base_diag[sl][has_reg_off] += self.reg_d_data[reg_off[has_reg_off]]
        if self.has_intensity:
            b_off = _csr_diag_offsets_i32(self.indices_b, self.indptr_b)
            rb_off = _csr_diag_offsets_i32(self.reg_b_indices, self.reg_b_indptr)
            hb = b_off >= 0
            hrb = rb_off >= 0
            sl_b = slice(3 * self.n_d, 3 * self.n_d + self.n_b)
            if np.any(hb):
                base_diag[sl_b][hb] += self.bias_vals[0, b_off[hb]]
            if np.any(hrb):
                base_diag[sl_b][hrb] += self.reg_b_data[rb_off[hrb]]
            base_diag[3 * self.n_d + self.n_b :] = np.diag(self.global_hessian)
        if not np.all(np.isfinite(base_diag)):
            raise ValueError("Hessian contains non-finite diagonal values")
        self._base_diag = base_diag
        self._diag_scale = 1.0

    def scale_diagonal(self, factor: float) -> None:
        self._diag_scale *= float(factor)

    def diagonal(self) -> np.ndarray:
        return self._base_diag * self._diag_scale

    def matvec(self, vector: np.ndarray) -> np.ndarray:
        x = np.ascontiguousarray(vector, dtype=np.float64)
        y = np.empty_like(x)
        _fnirt_block_spmv_cpu(
            x, y, self.n_d, self.n_b, self.n_g,
            self.disp_vals, self.indptr_d, self.indices_d,
            self.reg_d_data, self.reg_d_indptr, self.reg_d_indices,
            self.has_intensity, self.bias_vals, self.indptr_b, self.indices_b,
            self.reg_b_data, self.reg_b_indptr, self.reg_b_indices,
            self.cross_csr_vals, self.indptr_db, self.indices_db,
            self.cross_csc_vals, self.csc_indptr_db, self.csc_indices_db,
            self.local_global, self.global_hessian, self.global_cross,
            self._base_diag, self._diag_scale - 1.0,
        )
        return y

    def solve_pcg(
        self,
        right_hand_side: np.ndarray,
        *,
        tolerance: float = 1.0e-3,
        max_iterations: int = 500,
        progress=None,
    ):
        from .distortion.topup_optimizer import PcgResult

        rhs = np.ascontiguousarray(right_hand_side, dtype=np.float64)
        if np.any(self._base_diag == 0.0):
            raise np.linalg.LinAlgError("diagonal preconditioner contains a zero")
        solution, iterations, rel_res, converged = _fnirt_block_pcg_cpu(
            rhs, self.n_d, self.n_b, self.n_g,
            self.disp_vals, self.indptr_d, self.indices_d,
            self.reg_d_data, self.reg_d_indptr, self.reg_d_indices,
            self.has_intensity, self.bias_vals, self.indptr_b, self.indices_b,
            self.reg_b_data, self.reg_b_indptr, self.reg_b_indices,
            self.cross_csr_vals, self.indptr_db, self.indices_db,
            self.cross_csc_vals, self.csc_indptr_db, self.csc_indices_db,
            self.local_global, self.global_hessian, self.global_cross,
            self._base_diag, self._diag_scale, float(tolerance), int(max_iterations),
        )
        if iterations < 0:
            raise np.linalg.LinAlgError("PCG encountered a singular search direction")
        if progress is not None:
            progress(0, max_iterations, 1.0)
            if iterations > 0:
                progress(iterations, max_iterations, float(rel_res))
        return PcgResult(solution, int(iterations), float(rel_res), bool(converged))
