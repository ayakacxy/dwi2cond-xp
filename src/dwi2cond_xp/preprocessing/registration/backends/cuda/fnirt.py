"""Optional CUDA FP64 separable 3D B-spline Hessian backend for FNIRT.

Uses three coalesced 1D contraction kernels (X -> Y -> Z) with strict
IEEE-754 ``fastmath=False`` semantics and level-scoped persistent device buffers.
"""

from __future__ import annotations

import numpy as np
from numba import cuda
from scipy.sparse import csc_matrix, csr_matrix

from ... import fnirt
from dwi2cond_xp.core.runtime import numba_threads
from ...._spline_separable import (
    _build_canonical_sparse_blocks,
    _gather_csr_values,
    build_separable_jtj_pattern,
    pack_selected_weights_xyzk,
)


@cuda.jit(cache=True, fastmath=False)
def _stage_x_kernel(
    weights_xyzk,
    px_start,
    px_stop,
    px_prod,
    batch_offset,
    batch_count,
    ny,
    nz,
    nb,
    tx_out,
):
    """Contract along X for a batch of x-pairs with coalesced (z, b) threads."""

    total_z_b = nz * nb
    tid = cuda.grid(1)
    if tid >= batch_count * ny * total_z_b:
        return
    rem = tid
    zb = rem % total_z_b
    rem //= total_z_b
    y = rem % ny
    local_px = rem // ny
    ipx = batch_offset + local_px
    z = zb // nb
    b = zb % nb
    x0 = px_start[ipx]
    x1 = px_stop[ipx]
    acc = 0.0
    for x in range(x0, x1):
        acc += px_prod[ipx, x - x0] * weights_xyzk[x, y, z, b]
    tx_out[local_px, y, z, b] = acc


@cuda.jit(cache=True, fastmath=False)
def _stage_y_kernel(
    tx_in,
    py_start,
    py_stop,
    py_prod,
    batch_count,
    npy,
    nz,
    nb,
    txy_out,
):
    """Contract along Y for a batch of x-pairs with coalesced (z, b) threads."""

    total_z_b = nz * nb
    tid = cuda.grid(1)
    if tid >= batch_count * npy * total_z_b:
        return
    rem = tid
    zb = rem % total_z_b
    rem //= total_z_b
    ipy = rem % npy
    local_px = rem // npy
    z = zb // nb
    b = zb % nb
    y0 = py_start[ipy]
    y1 = py_stop[ipy]
    acc = 0.0
    for y in range(y0, y1):
        acc += py_prod[ipy, y - y0] * tx_in[local_px, y, z, b]
    txy_out[local_px, ipy, z, b] = acc


@cuda.jit(cache=True, fastmath=False)
def _stage_z_kernel(
    txy_in,
    pz_start,
    pz_stop,
    pz_prod,
    batch_offset,
    batch_count,
    npy,
    npz,
    nb,
    pair_values_out,
):
    """Contract along Z and emit unique (pair_id, block) FP64 Hessian entries."""

    tid = cuda.grid(1)
    total = batch_count * npy * npz * nb
    if tid >= total:
        return
    rem = tid
    b = rem % nb
    rem //= nb
    ipz = rem % npz
    rem //= npz
    ipy = rem % npy
    local_px = rem // npy
    ipx = batch_offset + local_px
    z0 = pz_start[ipz]
    z1 = pz_stop[ipz]
    acc = 0.0
    for z in range(z0, z1):
        acc += pz_prod[ipz, z - z0] * txy_in[local_px, ipy, z, b]
    pair_id = (ipx * npy + ipy) * npz + ipz
    pair_values_out[pair_id, b] = acc


class CudaHessianBackend:
    """Level-scoped separable CUDA FP64 Hessian assembler without CPU fallback."""

    def __init__(self, *, x_batch_size: int = 16) -> None:
        self._workspaces: dict = {}
        self._field_shape: tuple[int, int, int] | None = None
        self._x_batch_size = max(1, int(x_batch_size))

    def __call__(
        self,
        field_shape: tuple[int, int, int],
        left_spacing: tuple[int, int, int],
        right_spacing: tuple[int, int, int],
        selected: np.ndarray,
        voxel_weights: tuple[np.ndarray, ...],
        workers: int,
        *,
        symmetric: bool = False,
        as_csc: bool = True,
    ) -> tuple[csc_matrix | csr_matrix, ...]:
        """Assemble J^T W J blocks on GPU via separable X -> Y -> Z contractions."""

        if not isinstance(workers, (int, np.integer)) or workers < 1:
            raise ValueError("workers must be a positive integer")
        if len(voxel_weights) not in (1, 3, 6):
            raise ValueError("CUDA Hessian supports 1, 3 or 6 weight blocks")
        for name, values in (
            ("field_shape", field_shape),
            ("left_spacing", left_spacing),
            ("right_spacing", right_spacing),
        ):
            if len(values) != 3 or any(
                not isinstance(value, (int, np.integer))
                or isinstance(value, bool)
                or int(value) < 1
                for value in values
            ):
                raise ValueError(f"{name} must contain three positive integers")
        field_shape = tuple(int(v) for v in field_shape)
        left_spacing = tuple(int(v) for v in left_spacing)
        right_spacing = tuple(int(v) for v in right_spacing)
        if symmetric and left_spacing != right_spacing:
            raise ValueError("symmetric spline products require matching knot spacing")
        selection = np.asarray(selected, dtype=bool)
        voxel_count = int(np.prod(field_shape))
        if selection.shape != (voxel_count,):
            raise ValueError("selected mask must match the flattened field")
        selected_count = int(np.count_nonzero(selection))
        block_count = len(voxel_weights)
        nx, ny, nz = field_shape

        # Pack Fortran-ordered masked weights directly into C-order (nx, ny, nz, nb).
        with numba_threads(workers):
            weights_xyzk = pack_selected_weights_xyzk(
                field_shape, selection, voxel_weights
            )

        key = (field_shape, left_spacing, right_spacing, symmetric)
        if field_shape != self._field_shape:
            self._workspaces.clear()
            self._field_shape = field_shape
        has_pinned = hasattr(cuda, "pinned_array")
        try:
            if key not in self._workspaces:
                if not cuda.is_available():
                    raise RuntimeError("CUDA is unavailable")
                if len(self._workspaces) >= 3:
                    self._workspaces.clear()
                left_axes = tuple(
                    fnirt._spline_axis_support(size, spacing)[0]
                    for size, spacing in zip(field_shape, left_spacing, strict=True)
                )
                right_axes = tuple(
                    fnirt._spline_axis_support(size, spacing)[0]
                    for size, spacing in zip(field_shape, right_spacing, strict=True)
                )
                pattern = build_separable_jtj_pattern(
                    left_axes, right_axes, symmetric=symmetric
                )
                device_pairs = tuple(
                    cuda.to_device(arr)
                    for arr in (
                        pattern.px.start,
                        pattern.px.stop,
                        pattern.px.product,
                        pattern.py.start,
                        pattern.py.stop,
                        pattern.py.product,
                        pattern.pz.start,
                        pattern.pz.stop,
                        pattern.pz.product,
                    )
                )
                self._workspaces[key] = [pattern, device_pairs, {}]
            entry = self._workspaces[key]
            pattern, device_pairs, scratch_map = entry
            npx = pattern.px.start.size
            npy = pattern.py.start.size
            npz = pattern.pz.start.size
            batch = min(self._x_batch_size, max(npx, 1))
            if block_count not in scratch_map:
                d_weights = cuda.device_array(
                    (nx, ny, nz, block_count), dtype=np.float64
                )
                d_tx = cuda.device_array(
                    (batch, ny, nz, block_count), dtype=np.float64
                )
                d_txy = cuda.device_array(
                    (batch, npy, nz, block_count), dtype=np.float64
                )
                d_pair_values = cuda.device_array(
                    (npx * npy * npz, block_count), dtype=np.float64
                )
                h_pair_values = (
                    cuda.pinned_array((npx * npy * npz, block_count), dtype=np.float64)
                    if has_pinned
                    else None
                )
                scratch_map[block_count] = (
                    d_weights,
                    d_tx,
                    d_txy,
                    d_pair_values,
                    h_pair_values,
                )
            d_weights, d_tx, d_txy, d_pair_values, h_pair_values = scratch_map[
                block_count
            ]
            d_weights.copy_to_device(weights_xyzk)
            threads = 128
            for offset in range(0, npx, batch):
                count = min(batch, npx - offset)
                n_x = count * ny * nz * block_count
                _stage_x_kernel[(n_x + threads - 1) // threads, threads](
                    d_weights,
                    device_pairs[0],
                    device_pairs[1],
                    device_pairs[2],
                    offset,
                    count,
                    ny,
                    nz,
                    block_count,
                    d_tx,
                )
                n_y = count * npy * nz * block_count
                _stage_y_kernel[(n_y + threads - 1) // threads, threads](
                    d_tx,
                    device_pairs[3],
                    device_pairs[4],
                    device_pairs[5],
                    count,
                    npy,
                    nz,
                    block_count,
                    d_txy,
                )
                n_z = count * npy * npz * block_count
                _stage_z_kernel[(n_z + threads - 1) // threads, threads](
                    d_txy,
                    device_pairs[6],
                    device_pairs[7],
                    device_pairs[8],
                    offset,
                    count,
                    npy,
                    npz,
                    block_count,
                    d_pair_values,
                )
            if h_pair_values is not None:
                d_pair_values.copy_to_host(ary=h_pair_values)
                pair_values = h_pair_values
            else:
                pair_values = d_pair_values.copy_to_host()
        except Exception as error:
            raise RuntimeError(
                "CUDA Hessian initialization, allocation or execution failed; no CPU fallback"
            ) from error
        if selected_count == 0:
            cls = csc_matrix if as_csc else csr_matrix
            return tuple(cls(pattern.matrix_shape, dtype=np.float64) for _ in range(block_count))
        with numba_threads(workers):
            if as_csc:
                gathered = _gather_csr_values(pair_values, pattern.csc_pair_ids)
                return _build_canonical_sparse_blocks(
                    gathered,
                    pattern.csc_indices,
                    pattern.csc_indptr,
                    pattern.matrix_shape,
                    as_csc=True,
                )
            gathered = _gather_csr_values(pair_values, pattern.pair_ids)
            return _build_canonical_sparse_blocks(
                gathered,
                pattern.indices,
                pattern.indptr,
                pattern.matrix_shape,
                as_csc=False,
            )

    def _ensure_gpu_pattern(
        self,
        field_shape: tuple[int, int, int],
        left_spacing: tuple[int, int, int],
        right_spacing: tuple[int, int, int],
        symmetric: bool,
    ):
        """Cache separable 1D pair tables and CSR/CSC topology arrays on device."""

        import cupy as cp

        key = (field_shape, left_spacing, right_spacing, symmetric)
        if field_shape != self._field_shape:
            self._workspaces.clear()
            self._field_shape = field_shape
        if not hasattr(self, "_gpu_topology"):
            self._gpu_topology: dict = {}
            self._gpu_reg_cache: dict = {}
        if key not in self._workspaces:
            if not cuda.is_available():
                raise RuntimeError("CUDA is unavailable")
            if len(self._workspaces) >= 3:
                self._workspaces.clear()
                self._gpu_topology.clear()
            left_axes = tuple(
                fnirt._spline_axis_support(size, spacing)[0]
                for size, spacing in zip(field_shape, left_spacing, strict=True)
            )
            right_axes = tuple(
                fnirt._spline_axis_support(size, spacing)[0]
                for size, spacing in zip(field_shape, right_spacing, strict=True)
            )
            pattern = build_separable_jtj_pattern(
                left_axes, right_axes, symmetric=symmetric
            )
            device_pairs = tuple(
                cuda.to_device(arr)
                for arr in (
                    pattern.px.start,
                    pattern.px.stop,
                    pattern.px.product,
                    pattern.py.start,
                    pattern.py.stop,
                    pattern.py.product,
                    pattern.pz.start,
                    pattern.pz.stop,
                    pattern.pz.product,
                )
            )
            self._workspaces[key] = [pattern, device_pairs, {}]
        if key not in self._gpu_topology:
            pattern = self._workspaces[key][0]
            self._gpu_topology[key] = (
                cp.ascontiguousarray(cp.asarray(pattern.indptr.astype(np.int32, copy=False))),
                cp.ascontiguousarray(cp.asarray(pattern.indices.astype(np.int32, copy=False))),
                cp.ascontiguousarray(cp.asarray(pattern.pair_ids.astype(np.int32, copy=False))),
                cp.ascontiguousarray(cp.asarray(pattern.csc_indptr.astype(np.int32, copy=False))),
                cp.ascontiguousarray(cp.asarray(pattern.csc_indices.astype(np.int32, copy=False))),
                cp.ascontiguousarray(cp.asarray(pattern.csc_pair_ids.astype(np.int32, copy=False))),
            )
        return self._workspaces[key], self._gpu_topology[key]

    def _compute_gathered_device(
        self,
        field_shape: tuple[int, int, int],
        left_spacing: tuple[int, int, int],
        right_spacing: tuple[int, int, int],
        selected: np.ndarray,
        voxel_weights: tuple[np.ndarray, ...],
        workers: int,
        *,
        symmetric: bool,
        scale: float,
        gather_csc: bool = False,
    ):
        """Contract on GPU and gather CSR (and optional CSC) values on GPU with zero D2H."""

        import cupy as cp

        nx, ny, nz = (int(v) for v in field_shape)
        block_count = len(voxel_weights)
        with numba_threads(workers):
            weights_xyzk = pack_selected_weights_xyzk(
                field_shape, selected, voxel_weights
            )
        entry, topo = self._ensure_gpu_pattern(
            (nx, ny, nz),
            tuple(int(v) for v in left_spacing),
            tuple(int(v) for v in right_spacing),
            symmetric,
        )
        pattern, device_pairs, scratch_map = entry
        d_indptr, d_indices, d_pair_ids, d_csc_indptr, d_csc_indices, d_csc_pair_ids = topo
        npx = pattern.px.start.size
        npy = pattern.py.start.size
        npz = pattern.pz.start.size
        batch = min(self._x_batch_size, max(npx, 1))
        if block_count not in scratch_map:
            d_weights = cuda.device_array((nx, ny, nz, block_count), dtype=np.float64)
            d_tx = cuda.device_array((batch, ny, nz, block_count), dtype=np.float64)
            d_txy = cuda.device_array((batch, npy, nz, block_count), dtype=np.float64)
            d_pair_values = cuda.device_array(
                (npx * npy * npz, block_count), dtype=np.float64
            )
            h_pair_values = (
                cuda.pinned_array((npx * npy * npz, block_count), dtype=np.float64)
                if hasattr(cuda, "pinned_array")
                else None
            )
            scratch_map[block_count] = (
                d_weights, d_tx, d_txy, d_pair_values, h_pair_values
            )
        d_weights, d_tx, d_txy, d_pair_values, _ = scratch_map[block_count]
        d_weights.copy_to_device(weights_xyzk)
        threads = 128
        for offset in range(0, npx, batch):
            count = min(batch, npx - offset)
            n_x = count * ny * nz * block_count
            _stage_x_kernel[(n_x + threads - 1) // threads, threads](
                d_weights, device_pairs[0], device_pairs[1], device_pairs[2],
                offset, count, ny, nz, block_count, d_tx,
            )
            n_y = count * npy * nz * block_count
            _stage_y_kernel[(n_y + threads - 1) // threads, threads](
                d_tx, device_pairs[3], device_pairs[4], device_pairs[5],
                count, npy, nz, block_count, d_txy,
            )
            n_z = count * npy * npz * block_count
            _stage_z_kernel[(n_z + threads - 1) // threads, threads](
                d_txy, device_pairs[6], device_pairs[7], device_pairs[8],
                offset, count, npy, npz, block_count, d_pair_values,
            )
        nnz = int(d_indices.size)
        d_csr_vals = cp.empty((block_count, nnz), dtype=np.float64)
        if nnz > 0:
            _gather_csr_cuda_kernel[(nnz + threads - 1) // threads, threads](
                d_pair_values,
                cuda.as_cuda_array(d_pair_ids),
                float(scale),
                int(block_count),
                int(nnz),
                cuda.as_cuda_array(d_csr_vals),
            )
        d_csc_vals = None
        if gather_csc:
            d_csc_vals = cp.empty((block_count, nnz), dtype=np.float64)
            if nnz > 0:
                _gather_csr_cuda_kernel[(nnz + threads - 1) // threads, threads](
                    d_pair_values,
                    cuda.as_cuda_array(d_csc_pair_ids),
                    float(scale),
                    int(block_count),
                    int(nnz),
                    cuda.as_cuda_array(d_csc_vals),
                )
        return d_csr_vals, d_indptr, d_indices, d_csc_vals, d_csc_indptr, d_csc_indices

    def build_block_operator(
        self,
        *,
        field_shape: tuple[int, int, int],
        disp_spacing: tuple[int, int, int],
        selected: np.ndarray,
        disp_weights: tuple[np.ndarray, ...],
        reg_d: csr_matrix,
        scale: float,
        reg_scale: float,
        workers: int,
        bias_spacing: tuple[int, int, int] | None = None,
        bias_weights: tuple[np.ndarray, ...] | None = None,
        reg_b: csr_matrix | None = None,
        reg_b_scale: float = 0.0,
        cross_weights: tuple[np.ndarray, ...] | None = None,
        local_global: np.ndarray | None = None,
        global_hessian: np.ndarray | None = None,
        global_cross: np.ndarray | None = None,
    ) -> FnirtBlockHessianCuda:
        """Assemble a GPU-resident shared-index block FNIRT operator without 25M-nnz D2H."""

        import cupy as cp

        try:
            selection = np.asarray(selected, dtype=bool)
            d_disp_vals, d_indptr_d, d_indices_d, _, _, _ = self._compute_gathered_device(
                field_shape, disp_spacing, disp_spacing, selection, disp_weights,
                workers, symmetric=True, scale=scale, gather_csc=False,
            )
            reg_d_key = ("d", field_shape, disp_spacing)
            if reg_d_key not in self._gpu_reg_cache:
                self._gpu_reg_cache[reg_d_key] = (
                    cp.ascontiguousarray(cp.asarray(reg_d.data, dtype=np.float64)),
                    cp.ascontiguousarray(cp.asarray(reg_d.indptr.astype(np.int32, copy=False))),
                    cp.ascontiguousarray(cp.asarray(reg_d.indices.astype(np.int32, copy=False))),
                )
            d_reg_d_data, d_reg_d_indptr, d_reg_d_indices = self._gpu_reg_cache[reg_d_key]
            d_bias_vals = d_indptr_b = d_indices_b = None
            d_reg_b_data = d_reg_b_indptr = d_reg_b_indices = None
            d_cross_csr_vals = d_indptr_db = d_indices_db = None
            d_cross_csc_vals = d_csc_indptr_db = d_csc_indices_db = None
            d_lg = d_gh = d_gc = None
            if bias_spacing is not None:
                assert bias_weights is not None and reg_b is not None
                assert cross_weights is not None and local_global is not None
                assert global_hessian is not None and global_cross is not None
                d_bias_vals, d_indptr_b, d_indices_b, _, _, _ = self._compute_gathered_device(
                    field_shape, bias_spacing, bias_spacing, selection, bias_weights,
                    workers, symmetric=True, scale=scale, gather_csc=False,
                )
                d_cross_csr_vals, d_indptr_db, d_indices_db, d_cross_csc_vals, d_csc_indptr_db, d_csc_indices_db = (
                    self._compute_gathered_device(
                        field_shape, disp_spacing, bias_spacing, selection, cross_weights,
                        workers, symmetric=False, scale=-scale, gather_csc=True,
                    )
                )
                reg_b_key = ("b", field_shape, bias_spacing)
                if reg_b_key not in self._gpu_reg_cache:
                    self._gpu_reg_cache[reg_b_key] = (
                        cp.ascontiguousarray(cp.asarray(reg_b.data, dtype=np.float64)),
                        cp.ascontiguousarray(cp.asarray(reg_b.indptr.astype(np.int32, copy=False))),
                        cp.ascontiguousarray(cp.asarray(reg_b.indices.astype(np.int32, copy=False))),
                    )
                d_reg_b_data, d_reg_b_indptr, d_reg_b_indices = self._gpu_reg_cache[reg_b_key]
                d_lg = cp.ascontiguousarray(cp.asarray(local_global, dtype=np.float64))
                d_gh = cp.ascontiguousarray(cp.asarray(global_hessian, dtype=np.float64))
                d_gc = cp.ascontiguousarray(cp.asarray(global_cross, dtype=np.float64))
            return FnirtBlockHessianCuda(
                n_d=int(d_indptr_d.size - 1),
                d_disp_vals=d_disp_vals,
                d_indptr_d=d_indptr_d,
                d_indices_d=d_indices_d,
                d_reg_d_data=d_reg_d_data,
                d_reg_d_indptr=d_reg_d_indptr,
                d_reg_d_indices=d_reg_d_indices,
                reg_scale=float(reg_scale),
                d_bias_vals=d_bias_vals,
                d_indptr_b=d_indptr_b,
                d_indices_b=d_indices_b,
                d_reg_b_data=d_reg_b_data,
                d_reg_b_indptr=d_reg_b_indptr,
                d_reg_b_indices=d_reg_b_indices,
                reg_b_scale=float(reg_b_scale),
                d_cross_csr_vals=d_cross_csr_vals,
                d_indptr_db=d_indptr_db,
                d_indices_db=d_indices_db,
                d_cross_csc_vals=d_cross_csc_vals,
                d_csc_indptr_db=d_csc_indptr_db,
                d_csc_indices_db=d_csc_indices_db,
                d_local_global=d_lg,
                d_global_hessian=d_gh,
                d_global_cross=d_gc,
            )
        except Exception as error:
            raise RuntimeError(
                "CUDA block Hessian assembly failed; no CPU fallback"
            ) from error


@cuda.jit(cache=True, fastmath=False)
def _gather_csr_cuda_kernel(pair_values, pair_ids, scale, nb, nnz, out):
    """Gather unique separable pair values into coalesced (nb, nnz) device arrays."""

    tid = cuda.grid(1)
    if tid >= nnz:
        return
    pid = pair_ids[tid]
    for b in range(nb):
        out[b, tid] = pair_values[pid, b] * scale


@cuda.jit(cache=True, fastmath=False)
def _fnirt_extract_diag_cuda_kernel(
    n_d,
    disp_vals,
    indptr_d,
    indices_d,
    reg_d_data,
    reg_d_indptr,
    reg_d_indices,
    reg_scale,
    has_intensity,
    n_b,
    bias_vals,
    indptr_b,
    indices_b,
    reg_b_data,
    reg_b_indptr,
    reg_b_indices,
    reg_b_scale,
    base_diag,
):
    """Extract exact diagonal of block FNIRT Hessian directly on device."""

    tid = cuda.grid(1)
    if tid < n_d:
        r = tid
        d0 = 0.0
        d1 = 0.0
        d2 = 0.0
        p0 = indptr_d[r]
        p1 = indptr_d[r + 1]
        for pos in range(p0, p1):
            if indices_d[pos] == r:
                d0 += disp_vals[0, pos]
                d1 += disp_vals[3, pos]
                d2 += disp_vals[5, pos]
                break
        rp0 = reg_d_indptr[r]
        rp1 = reg_d_indptr[r + 1]
        for pos in range(rp0, rp1):
            if reg_d_indices[pos] == r:
                rv = reg_d_data[pos] * reg_scale
                d0 += rv
                d1 += rv
                d2 += rv
                break
        base_diag[r] = d0
        base_diag[n_d + r] = d1
        base_diag[2 * n_d + r] = d2
    if has_intensity and tid < n_b:
        r = tid
        db = 0.0
        p0 = indptr_b[r]
        p1 = indptr_b[r + 1]
        for pos in range(p0, p1):
            if indices_b[pos] == r:
                db += bias_vals[0, pos]
                break
        rp0 = reg_b_indptr[r]
        rp1 = reg_b_indptr[r + 1]
        for pos in range(rp0, rp1):
            if reg_b_indices[pos] == r:
                db += reg_b_data[pos] * reg_b_scale
                break
        base_diag[3 * n_d + r] = db


@cuda.jit(cache=True, fastmath=False)
def _fnirt_disp_spmv_cuda_kernel(
    x,
    y,
    n_d,
    disp_vals,
    indptr_d,
    indices_d,
    reg_d_data,
    reg_d_indptr,
    reg_d_indices,
    reg_scale,
    has_intensity,
    n_b,
    n_g,
    cross_csr_vals,
    indptr_db,
    indices_db,
    global_cross,
    base_diag,
    diag_shift,
):
    """Warp-per-row coalesced shared-index SpMV for the 3x3 displacement Hessian."""

    tx = cuda.threadIdx.x
    warp_id = tx >> 5
    lane = tx & 31
    r = (cuda.blockIdx.x << 2) + warp_id
    s0_sh = cuda.shared.array(128, dtype=np.float64)
    s1_sh = cuda.shared.array(128, dtype=np.float64)
    s2_sh = cuda.shared.array(128, dtype=np.float64)

    s0 = 0.0
    s1 = 0.0
    s2 = 0.0
    if r < n_d:
        n_d2 = 2 * n_d
        n_d3 = 3 * n_d
        p0 = indptr_d[r]
        p1 = indptr_d[r + 1]
        for pos in range(p0 + lane, p1, 32):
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
        for pos in range(rp0 + lane, rp1, 32):
            c = reg_d_indices[pos]
            rv = reg_d_data[pos] * reg_scale
            s0 += rv * x[c]
            s1 += rv * x[n_d + c]
            s2 += rv * x[n_d2 + c]
        if has_intensity:
            cp0 = indptr_db[r]
            cp1 = indptr_db[r + 1]
            for pos in range(cp0 + lane, cp1, 32):
                xb = x[n_d3 + indices_db[pos]]
                s0 += cross_csr_vals[0, pos] * xb
                s1 += cross_csr_vals[1, pos] * xb
                s2 += cross_csr_vals[2, pos] * xb

    s0_sh[tx] = s0
    s1_sh[tx] = s1
    s2_sh[tx] = s2
    cuda.syncthreads()
    if lane < 16:
        s0_sh[tx] += s0_sh[tx + 16]
        s1_sh[tx] += s1_sh[tx + 16]
        s2_sh[tx] += s2_sh[tx + 16]
    cuda.syncthreads()
    if lane < 8:
        s0_sh[tx] += s0_sh[tx + 8]
        s1_sh[tx] += s1_sh[tx + 8]
        s2_sh[tx] += s2_sh[tx + 8]
    cuda.syncthreads()
    if lane < 4:
        s0_sh[tx] += s0_sh[tx + 4]
        s1_sh[tx] += s1_sh[tx + 4]
        s2_sh[tx] += s2_sh[tx + 4]
    cuda.syncthreads()
    if lane < 2:
        s0_sh[tx] += s0_sh[tx + 2]
        s1_sh[tx] += s1_sh[tx + 2]
        s2_sh[tx] += s2_sh[tx + 2]
    cuda.syncthreads()
    if lane == 0 and r < n_d:
        n_d2 = 2 * n_d
        n_db = 3 * n_d + n_b
        y0 = s0_sh[tx] + s0_sh[tx + 1]
        y1 = s1_sh[tx] + s1_sh[tx + 1]
        y2 = s2_sh[tx] + s2_sh[tx + 1]
        if has_intensity:
            for o in range(n_g):
                xg = x[n_db + o]
                y0 += global_cross[0, r, o] * xg
                y1 += global_cross[1, r, o] * xg
                y2 += global_cross[2, r, o] * xg
        y[r] = y0 + diag_shift * base_diag[r] * x[r]
        y[n_d + r] = y1 + diag_shift * base_diag[n_d + r] * x[n_d + r]
        y[n_d2 + r] = y2 + diag_shift * base_diag[n_d2 + r] * x[n_d2 + r]


@cuda.jit(cache=True, fastmath=False)
def _fnirt_bias_spmv_cuda_kernel(
    x,
    y,
    n_d,
    n_b,
    n_g,
    bias_vals,
    indptr_b,
    indices_b,
    reg_b_data,
    reg_b_indptr,
    reg_b_indices,
    reg_b_scale,
    cross_csc_vals,
    csc_indptr_db,
    csc_indices_db,
    local_global,
    base_diag,
    diag_shift,
):
    """Warp-per-row coalesced SpMV for the bias-field block and cross transpose."""

    tx = cuda.threadIdx.x
    warp_id = tx >> 5
    lane = tx & 31
    r = (cuda.blockIdx.x << 2) + warp_id
    sb_sh = cuda.shared.array(128, dtype=np.float64)

    sb = 0.0
    if r < n_b:
        n_d2 = 2 * n_d
        n_d3 = 3 * n_d
        p0 = indptr_b[r]
        p1 = indptr_b[r + 1]
        for pos in range(p0 + lane, p1, 32):
            sb += bias_vals[0, pos] * x[n_d3 + indices_b[pos]]
        rp0 = reg_b_indptr[r]
        rp1 = reg_b_indptr[r + 1]
        for pos in range(rp0 + lane, rp1, 32):
            sb += reg_b_data[pos] * reg_b_scale * x[n_d3 + reg_b_indices[pos]]
        tp0 = csc_indptr_db[r]
        tp1 = csc_indptr_db[r + 1]
        for pos in range(tp0 + lane, tp1, 32):
            c = csc_indices_db[pos]
            sb += (
                cross_csc_vals[0, pos] * x[c]
                + cross_csc_vals[1, pos] * x[n_d + c]
                + cross_csc_vals[2, pos] * x[n_d2 + c]
            )
    sb_sh[tx] = sb
    cuda.syncthreads()
    if lane < 16:
        sb_sh[tx] += sb_sh[tx + 16]
    cuda.syncthreads()
    if lane < 8:
        sb_sh[tx] += sb_sh[tx + 8]
    cuda.syncthreads()
    if lane < 4:
        sb_sh[tx] += sb_sh[tx + 4]
    cuda.syncthreads()
    if lane < 2:
        sb_sh[tx] += sb_sh[tx + 2]
    cuda.syncthreads()
    if lane == 0 and r < n_b:
        n_db = 3 * n_d + n_b
        val = sb_sh[tx] + sb_sh[tx + 1]
        for o in range(n_g):
            val += local_global[r, o] * x[n_db + o]
        idx = 3 * n_d + r
        y[idx] = val + diag_shift * base_diag[idx] * x[idx]


class FnirtBlockHessianCuda:
    """GPU-resident shared-index block FNIRT Hessian running PCG entirely on device."""

    def __init__(
        self,
        *,
        n_d: int,
        d_disp_vals,
        d_indptr_d,
        d_indices_d,
        d_reg_d_data,
        d_reg_d_indptr,
        d_reg_d_indices,
        reg_scale: float,
        d_bias_vals=None,
        d_indptr_b=None,
        d_indices_b=None,
        d_reg_b_data=None,
        d_reg_b_indptr=None,
        d_reg_b_indices=None,
        reg_b_scale: float = 0.0,
        d_cross_csr_vals=None,
        d_indptr_db=None,
        d_indices_db=None,
        d_cross_csc_vals=None,
        d_csc_indptr_db=None,
        d_csc_indices_db=None,
        d_local_global=None,
        d_global_hessian=None,
        d_global_cross=None,
    ) -> None:
        import cupy as cp

        self.n_d = int(n_d)
        self.d_disp_vals = d_disp_vals
        self.d_indptr_d = d_indptr_d
        self.d_indices_d = d_indices_d
        self.d_reg_d_data = d_reg_d_data
        self.d_reg_d_indptr = d_reg_d_indptr
        self.d_reg_d_indices = d_reg_d_indices
        self.reg_scale = float(reg_scale)
        self.has_intensity = d_bias_vals is not None
        if self.has_intensity:
            self.n_b = int(d_indptr_b.size - 1)
            self.n_g = int(d_global_hessian.shape[0])
            self.d_bias_vals = d_bias_vals
            self.d_indptr_b = d_indptr_b
            self.d_indices_b = d_indices_b
            self.d_reg_b_data = d_reg_b_data
            self.d_reg_b_indptr = d_reg_b_indptr
            self.d_reg_b_indices = d_reg_b_indices
            self.reg_b_scale = float(reg_b_scale)
            self.d_cross_csr_vals = d_cross_csr_vals
            self.d_indptr_db = d_indptr_db
            self.d_indices_db = d_indices_db
            self.d_cross_csc_vals = d_cross_csc_vals
            self.d_csc_indptr_db = d_csc_indptr_db
            self.d_csc_indices_db = d_csc_indices_db
            self.d_local_global = d_local_global
            self.d_global_hessian = d_global_hessian
            self.d_global_cross = d_global_cross
        else:
            self.n_b = 0
            self.n_g = 0
            self.reg_b_scale = 0.0
            d1 = cp.empty((1, 0), dtype=cp.float64)
            i1 = cp.empty(0, dtype=cp.int32)
            self.d_bias_vals = d1
            self.d_indptr_b = cp.zeros(1, dtype=cp.int32)
            self.d_indices_b = i1
            self.d_reg_b_data = cp.empty(0, dtype=cp.float64)
            self.d_reg_b_indptr = cp.zeros(1, dtype=cp.int32)
            self.d_reg_b_indices = i1
            self.d_cross_csr_vals = cp.empty((3, 0), dtype=cp.float64)
            self.d_indptr_db = cp.zeros(1, dtype=cp.int32)
            self.d_indices_db = i1
            self.d_cross_csc_vals = cp.empty((3, 0), dtype=cp.float64)
            self.d_csc_indptr_db = cp.zeros(1, dtype=cp.int32)
            self.d_csc_indices_db = i1
            self.d_local_global = cp.empty((0, 0), dtype=cp.float64)
            self.d_global_hessian = cp.empty((0, 0), dtype=cp.float64)
            self.d_global_cross = cp.empty((3, 0, 0), dtype=cp.float64)

        total = 3 * self.n_d + self.n_b + self.n_g
        self.shape = (total, total)
        self._d_base_diag = cp.zeros(total, dtype=cp.float64)
        max_rows = max(self.n_d, self.n_b, 1)
        threads = 128
        _fnirt_extract_diag_cuda_kernel[(max_rows + threads - 1) // threads, threads](
            self.n_d,
            cuda.as_cuda_array(self.d_disp_vals),
            cuda.as_cuda_array(self.d_indptr_d),
            cuda.as_cuda_array(self.d_indices_d),
            cuda.as_cuda_array(self.d_reg_d_data),
            cuda.as_cuda_array(self.d_reg_d_indptr),
            cuda.as_cuda_array(self.d_reg_d_indices),
            self.reg_scale,
            self.has_intensity,
            self.n_b,
            cuda.as_cuda_array(self.d_bias_vals),
            cuda.as_cuda_array(self.d_indptr_b),
            cuda.as_cuda_array(self.d_indices_b),
            cuda.as_cuda_array(self.d_reg_b_data),
            cuda.as_cuda_array(self.d_reg_b_indptr),
            cuda.as_cuda_array(self.d_reg_b_indices),
            self.reg_b_scale,
            cuda.as_cuda_array(self._d_base_diag),
        )
        if self.has_intensity and self.n_g > 0:
            self._d_base_diag[3 * self.n_d + self.n_b :] = cp.diag(self.d_global_hessian)
        if not bool(cp.all(cp.isfinite(self._d_base_diag))):
            raise ValueError("Hessian contains non-finite diagonal values")
        self._diag_scale = 1.0

    def scale_diagonal(self, factor: float) -> None:
        self._diag_scale *= float(factor)

    def diagonal(self) -> np.ndarray:
        import cupy as cp

        return cp.asnumpy(self._d_base_diag * self._diag_scale)

    def _spmv_device(self, d_x, d_y) -> None:
        import cupy as cp

        diag_shift = self._diag_scale - 1.0
        disp_blocks = (self.n_d + 3) // 4
        _fnirt_disp_spmv_cuda_kernel[disp_blocks, 128](
            cuda.as_cuda_array(d_x),
            cuda.as_cuda_array(d_y),
            self.n_d,
            cuda.as_cuda_array(self.d_disp_vals),
            cuda.as_cuda_array(self.d_indptr_d),
            cuda.as_cuda_array(self.d_indices_d),
            cuda.as_cuda_array(self.d_reg_d_data),
            cuda.as_cuda_array(self.d_reg_d_indptr),
            cuda.as_cuda_array(self.d_reg_d_indices),
            self.reg_scale,
            self.has_intensity,
            self.n_b,
            self.n_g,
            cuda.as_cuda_array(self.d_cross_csr_vals),
            cuda.as_cuda_array(self.d_indptr_db),
            cuda.as_cuda_array(self.d_indices_db),
            cuda.as_cuda_array(self.d_global_cross),
            cuda.as_cuda_array(self._d_base_diag),
            diag_shift,
        )
        if self.has_intensity:
            bias_blocks = (self.n_b + 3) // 4
            _fnirt_bias_spmv_cuda_kernel[bias_blocks, 128](
                cuda.as_cuda_array(d_x),
                cuda.as_cuda_array(d_y),
                self.n_d,
                self.n_b,
                self.n_g,
                cuda.as_cuda_array(self.d_bias_vals),
                cuda.as_cuda_array(self.d_indptr_b),
                cuda.as_cuda_array(self.d_indices_b),
                cuda.as_cuda_array(self.d_reg_b_data),
                cuda.as_cuda_array(self.d_reg_b_indptr),
                cuda.as_cuda_array(self.d_reg_b_indices),
                self.reg_b_scale,
                cuda.as_cuda_array(self.d_cross_csc_vals),
                cuda.as_cuda_array(self.d_csc_indptr_db),
                cuda.as_cuda_array(self.d_csc_indices_db),
                cuda.as_cuda_array(self.d_local_global),
                cuda.as_cuda_array(self._d_base_diag),
                diag_shift,
            )
            n_d3 = 3 * self.n_d
            n_db = n_d3 + self.n_b
            x_d = d_x[:n_d3].reshape(3, self.n_d)
            sg = cp.einsum("kro,kr->o", self.d_global_cross, x_d)
            sg += self.d_local_global.T @ d_x[n_d3:n_db]
            sg += self.d_global_hessian @ d_x[n_db:]
            d_y[n_db:] = sg + diag_shift * self._d_base_diag[n_db:] * d_x[n_db:]

    def matvec(self, vector: np.ndarray) -> np.ndarray:
        import cupy as cp

        d_x = cp.ascontiguousarray(cp.asarray(vector, dtype=np.float64))
        d_y = cp.empty_like(d_x)
        self._spmv_device(d_x, d_y)
        return cp.asnumpy(d_y)

    def solve_pcg(
        self,
        right_hand_side: np.ndarray,
        *,
        tolerance: float = 1.0e-3,
        max_iterations: int = 500,
        progress=None,
    ):
        import cupy as cp
        from ....distortion.topup_optimizer import PcgResult

        try:
            d_rhs = cp.ascontiguousarray(cp.asarray(right_hand_side, dtype=np.float64))
            if bool(cp.any(self._d_base_diag == 0.0)):
                raise np.linalg.LinAlgError("diagonal preconditioner contains a zero")
            d_inv_diag = 1.0 / (self._d_base_diag * self._diag_scale)
            d_sol = cp.zeros_like(d_rhs)
            d_res = d_rhs.copy()
            norm_rhs = float(cp.linalg.norm(d_rhs))
            if norm_rhs == 0.0:
                norm_rhs = 1.0
            rel_res = float(cp.linalg.norm(d_res)) / norm_rhs
            if progress is not None:
                progress(0, max_iterations, 1.0)
            if rel_res <= tolerance:
                if progress is not None:
                    progress(0, max_iterations, rel_res)
                return PcgResult(cp.asnumpy(d_sol), 0, rel_res, True)

            d_dir = cp.empty_like(d_rhs)
            d_pre = cp.empty_like(d_rhs)
            d_prod = cp.empty_like(d_rhs)
            prev_rho = 0.0
            for iteration in range(1, max_iterations + 1):
                d_pre = d_res * d_inv_diag
                rho = float(cp.dot(d_res, d_pre))
                if iteration == 1:
                    d_dir[:] = d_pre
                else:
                    d_dir *= rho / prev_rho
                    d_dir += d_pre
                self._spmv_device(d_dir, d_prod)
                denom = float(cp.dot(d_dir, d_prod))
                if denom == 0.0 or not np.isfinite(denom):
                    raise np.linalg.LinAlgError("PCG encountered a singular search direction")
                alpha = rho / denom
                d_sol += alpha * d_dir
                d_res -= alpha * d_prod
                rel_res = float(cp.linalg.norm(d_res)) / norm_rhs
                if rel_res <= tolerance:
                    if progress is not None:
                        progress(iteration, max_iterations, rel_res)
                    return PcgResult(cp.asnumpy(d_sol), iteration, rel_res, True)
                prev_rho = rho
            if progress is not None:
                progress(max_iterations, max_iterations, rel_res)
            return PcgResult(cp.asnumpy(d_sol), max_iterations, rel_res, False)
        except np.linalg.LinAlgError:
            raise
        except Exception as error:
            raise RuntimeError("CUDA PCG execution failed; no CPU fallback") from error
