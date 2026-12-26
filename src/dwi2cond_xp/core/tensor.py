"""Symmetric 3x3 / 6-component diffusion tensor primitives and eigendecomposition."""

from __future__ import annotations

import math

import numpy as np
from numba import njit, prange

from .runtime import numba_threads


_SYMMETRIC_PAIRS = ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))


def tensor6_to_matrix(tensor: np.ndarray) -> np.ndarray:
    """Convert the FSL six-component order to symmetric 3x3 tensors."""
    tensor = np.asarray(tensor)
    if tensor.shape[-1] != 6:
        raise ValueError("The final tensor axis must contain six components")
    matrix = np.empty(tensor.shape[:-1] + (3, 3), dtype=tensor.dtype)
    matrix[..., 0, 0] = tensor[..., 0]
    matrix[..., 0, 1] = matrix[..., 1, 0] = tensor[..., 1]
    matrix[..., 0, 2] = matrix[..., 2, 0] = tensor[..., 2]
    matrix[..., 1, 1] = tensor[..., 3]
    matrix[..., 1, 2] = matrix[..., 2, 1] = tensor[..., 4]
    matrix[..., 2, 2] = tensor[..., 5]
    return matrix


def matrix_to_tensor6(matrix: np.ndarray) -> np.ndarray:
    """Convert symmetric 3x3 tensors to the FSL six-component order."""
    matrix = np.asarray(matrix)
    if matrix.shape[-2:] != (3, 3):
        raise ValueError("The final two matrix axes must be 3x3")
    return np.stack(
        (
            matrix[..., 0, 0],
            matrix[..., 0, 1],
            matrix[..., 0, 2],
            matrix[..., 1, 1],
            matrix[..., 1, 2],
            matrix[..., 2, 2],
        ),
        axis=-1,
    )


def polar_rotation(linear: np.ndarray) -> np.ndarray:
    """Extract the affine linear part's orthogonal polar factor, matching vecreg."""
    linear = np.asarray(linear, dtype=np.float64)
    if linear.shape != (3, 3) or not np.all(np.isfinite(linear)):
        raise ValueError("The affine linear part must be a finite 3x3 matrix")
    if abs(np.linalg.det(linear)) < 1e-12:
        raise ValueError("The affine linear part is singular; tensor reorientation is undefined")
    u, _, vt = np.linalg.svd(linear)
    return u @ vt


def _tensor_rotation_matrix_6x6(rotation: np.ndarray) -> np.ndarray:
    """Build the exact 6x6 matrix mapping vec6(D) -> vec6(R D R^T) in float64."""

    r = np.asarray(rotation, dtype=np.float64)
    matrix = np.empty((6, 6), dtype=np.float64)
    for row, (i, j) in enumerate(_SYMMETRIC_PAIRS):
        for col, (p, q) in enumerate(_SYMMETRIC_PAIRS):
            if p == q:
                matrix[row, col] = r[i, p] * r[j, p]
            else:
                matrix[row, col] = r[i, p] * r[j, q] + r[i, q] * r[j, p]
    return matrix


@njit(cache=True, nogil=True, parallel=True, fastmath=False)
def _apply_tensor_rotation_6x6_f64(
    flat_tensor: np.ndarray, rot6: np.ndarray
) -> np.ndarray:
    """Apply ``R D R^T`` via exact 6x6 matrix multiplication in float64 registers."""

    n = flat_tensor.shape[0]
    out = np.empty((n, 6), dtype=np.float64)
    r00, r01, r02, r03, r04, r05 = rot6[0, 0], rot6[0, 1], rot6[0, 2], rot6[0, 3], rot6[0, 4], rot6[0, 5]
    r10, r11, r12, r13, r14, r15 = rot6[1, 0], rot6[1, 1], rot6[1, 2], rot6[1, 3], rot6[1, 4], rot6[1, 5]
    r20, r21, r22, r23, r24, r25 = rot6[2, 0], rot6[2, 1], rot6[2, 2], rot6[2, 3], rot6[2, 4], rot6[2, 5]
    r30, r31, r32, r33, r34, r35 = rot6[3, 0], rot6[3, 1], rot6[3, 2], rot6[3, 3], rot6[3, 4], rot6[3, 5]
    r40, r41, r42, r43, r44, r45 = rot6[4, 0], rot6[4, 1], rot6[4, 2], rot6[4, 3], rot6[4, 4], rot6[4, 5]
    r50, r51, r52, r53, r54, r55 = rot6[5, 0], rot6[5, 1], rot6[5, 2], rot6[5, 3], rot6[5, 4], rot6[5, 5]
    for i in prange(n):
        d0 = float(flat_tensor[i, 0])
        d1 = float(flat_tensor[i, 1])
        d2 = float(flat_tensor[i, 2])
        d3 = float(flat_tensor[i, 3])
        d4 = float(flat_tensor[i, 4])
        d5 = float(flat_tensor[i, 5])
        out[i, 0] = r00 * d0 + r01 * d1 + r02 * d2 + r03 * d3 + r04 * d4 + r05 * d5
        out[i, 1] = r10 * d0 + r11 * d1 + r12 * d2 + r13 * d3 + r14 * d4 + r15 * d5
        out[i, 2] = r20 * d0 + r21 * d1 + r22 * d2 + r23 * d3 + r24 * d4 + r25 * d5
        out[i, 3] = r30 * d0 + r31 * d1 + r32 * d2 + r33 * d3 + r34 * d4 + r35 * d5
        out[i, 4] = r40 * d0 + r41 * d1 + r42 * d2 + r43 * d3 + r44 * d4 + r45 * d5
        out[i, 5] = r50 * d0 + r51 * d1 + r52 * d2 + r53 * d3 + r54 * d4 + r55 * d5
    return out


@njit(cache=True, nogil=True, parallel=True, fastmath=False)
def _apply_tensor_rotation_6x6_f32_inplace(
    sampled: np.ndarray,
    rot6: np.ndarray,
    source_mask: np.ndarray,
    has_mask: bool,
) -> None:
    """Rotate nonzero masked float32 tensors in place via float64 6x6 registers."""

    nx, ny, nz = sampled.shape[0], sampled.shape[1], sampled.shape[2]
    r00, r01, r02, r03, r04, r05 = rot6[0, 0], rot6[0, 1], rot6[0, 2], rot6[0, 3], rot6[0, 4], rot6[0, 5]
    r10, r11, r12, r13, r14, r15 = rot6[1, 0], rot6[1, 1], rot6[1, 2], rot6[1, 3], rot6[1, 4], rot6[1, 5]
    r20, r21, r22, r23, r24, r25 = rot6[2, 0], rot6[2, 1], rot6[2, 2], rot6[2, 3], rot6[2, 4], rot6[2, 5]
    r30, r31, r32, r33, r34, r35 = rot6[3, 0], rot6[3, 1], rot6[3, 2], rot6[3, 3], rot6[3, 4], rot6[3, 5]
    r40, r41, r42, r43, r44, r45 = rot6[4, 0], rot6[4, 1], rot6[4, 2], rot6[4, 3], rot6[4, 4], rot6[4, 5]
    r50, r51, r52, r53, r54, r55 = rot6[5, 0], rot6[5, 1], rot6[5, 2], rot6[5, 3], rot6[5, 4], rot6[5, 5]
    for x in prange(nx):
        for y in range(ny):
            for z in range(nz):
                if has_mask and not source_mask[x, y, z]:
                    continue
                d0 = float(sampled[x, y, z, 0])
                d1 = float(sampled[x, y, z, 1])
                d2 = float(sampled[x, y, z, 2])
                d3 = float(sampled[x, y, z, 3])
                d4 = float(sampled[x, y, z, 4])
                d5 = float(sampled[x, y, z, 5])
                if d0 == 0.0 and d1 == 0.0 and d2 == 0.0 and d3 == 0.0 and d4 == 0.0 and d5 == 0.0:
                    continue
                sampled[x, y, z, 0] = np.float32(r00 * d0 + r01 * d1 + r02 * d2 + r03 * d3 + r04 * d4 + r05 * d5)
                sampled[x, y, z, 1] = np.float32(r10 * d0 + r11 * d1 + r12 * d2 + r13 * d3 + r14 * d4 + r15 * d5)
                sampled[x, y, z, 2] = np.float32(r20 * d0 + r21 * d1 + r22 * d2 + r23 * d3 + r24 * d4 + r25 * d5)
                sampled[x, y, z, 3] = np.float32(r30 * d0 + r31 * d1 + r32 * d2 + r33 * d3 + r34 * d4 + r35 * d5)
                sampled[x, y, z, 4] = np.float32(r40 * d0 + r41 * d1 + r42 * d2 + r43 * d3 + r44 * d4 + r45 * d5)
                sampled[x, y, z, 5] = np.float32(r50 * d0 + r51 * d1 + r52 * d2 + r53 * d3 + r54 * d4 + r55 * d5)


def reorient_affine_tensor(tensor: np.ndarray, world_transform: np.ndarray) -> np.ndarray:
    """Apply ``R D R^T`` using the affine rotation component."""
    transform = np.asarray(world_transform, dtype=np.float64)
    if transform.shape != (4, 4):
        raise ValueError("world_transform must be 4x4")
    arr = np.asarray(tensor)
    if arr.ndim < 1 or arr.shape[-1] != 6:
        raise ValueError("The final tensor axis must contain six components")
    if arr.dtype not in (np.float32, np.float64):
        arr = arr.astype(np.float64)
    else:
        arr = np.ascontiguousarray(arr)
    rot6 = _tensor_rotation_matrix_6x6(polar_rotation(transform[:3, :3]))
    rotated = _apply_tensor_rotation_6x6_f64(arr.reshape(-1, 6), rot6)
    return rotated.reshape(arr.shape)


@njit(cache=True, inline="always", fastmath=False)
def _eigh3_jacobi_f64(
    d00: float, d01: float, d02: float,
    d11: float, d12: float, d22: float,
) -> tuple[
    float, float, float,
    float, float, float,
    float, float, float,
    float, float, float,
]:
    """Compute sorted eigenvalues (l0 <= l1 <= l2) and eigenvectors of a symmetric 3x3 matrix."""

    scale = abs(d00)
    if abs(d01) > scale:
        scale = abs(d01)
    if abs(d02) > scale:
        scale = abs(d02)
    if abs(d11) > scale:
        scale = abs(d11)
    if abs(d12) > scale:
        scale = abs(d12)
    if abs(d22) > scale:
        scale = abs(d22)

    if scale == 0.0:
        return 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0

    inv_scale = 1.0 / scale
    a00 = d00 * inv_scale
    a01 = d01 * inv_scale
    a02 = d02 * inv_scale
    a11 = d11 * inv_scale
    a12 = d12 * inv_scale
    a22 = d22 * inv_scale

    v00, v10, v20 = 1.0, 0.0, 0.0
    v01, v11, v21 = 0.0, 1.0, 0.0
    v02, v12, v22 = 0.0, 0.0, 1.0

    for _sweep in range(15):
        if abs(a01) + abs(a02) + abs(a12) <= 1e-15:
            break
        if abs(a01) > 1e-16:
            tau = (a11 - a00) / (2.0 * a01)
            if abs(tau) > 1e8:
                t = 0.5 / tau
            elif tau >= 0.0:
                t = 1.0 / (tau + math.sqrt(1.0 + tau * tau))
            else:
                t = -1.0 / (-tau + math.sqrt(1.0 + tau * tau))
            c = 1.0 / math.sqrt(1.0 + t * t)
            s = t * c
            t_apq = t * a01
            a00 -= t_apq
            a11 += t_apq
            a01 = 0.0
            na02 = c * a02 - s * a12
            na12 = s * a02 + c * a12
            a02, a12 = na02, na12
            nv00, nv01 = c * v00 - s * v01, s * v00 + c * v01
            nv10, nv11 = c * v10 - s * v11, s * v10 + c * v11
            nv20, nv21 = c * v20 - s * v21, s * v20 + c * v21
            v00, v01 = nv00, nv01
            v10, v11 = nv10, nv11
            v20, v21 = nv20, nv21
        if abs(a02) > 1e-16:
            tau = (a22 - a00) / (2.0 * a02)
            if abs(tau) > 1e8:
                t = 0.5 / tau
            elif tau >= 0.0:
                t = 1.0 / (tau + math.sqrt(1.0 + tau * tau))
            else:
                t = -1.0 / (-tau + math.sqrt(1.0 + tau * tau))
            c = 1.0 / math.sqrt(1.0 + t * t)
            s = t * c
            t_apq = t * a02
            a00 -= t_apq
            a22 += t_apq
            a02 = 0.0
            na01 = c * a01 - s * a12
            na12 = s * a01 + c * a12
            a01, a12 = na01, na12
            nv00, nv02 = c * v00 - s * v02, s * v00 + c * v02
            nv10, nv12 = c * v10 - s * v12, s * v10 + c * v12
            nv20, nv22 = c * v20 - s * v22, s * v20 + c * v22
            v00, v02 = nv00, nv02
            v10, v12 = nv10, nv12
            v20, v22 = nv20, nv22
        if abs(a12) > 1e-16:
            tau = (a22 - a11) / (2.0 * a12)
            if abs(tau) > 1e8:
                t = 0.5 / tau
            elif tau >= 0.0:
                t = 1.0 / (tau + math.sqrt(1.0 + tau * tau))
            else:
                t = -1.0 / (-tau + math.sqrt(1.0 + tau * tau))
            c = 1.0 / math.sqrt(1.0 + t * t)
            s = t * c
            t_apq = t * a12
            a11 -= t_apq
            a22 += t_apq
            a12 = 0.0
            na01 = c * a01 - s * a02
            na02 = s * a01 + c * a02
            a01, a02 = na01, na02
            nv01, nv02 = c * v01 - s * v02, s * v01 + c * v02
            nv11, nv12 = c * v11 - s * v12, s * v11 + c * v12
            nv21, nv22 = c * v21 - s * v22, s * v21 + c * v22
            v01, v02 = nv01, nv02
            v11, v12 = nv11, nv12
            v21, v22 = nv21, nv22

    l0 = a00 * scale
    l1 = a11 * scale
    l2 = a22 * scale
    if l0 > l1:
        l0, l1 = l1, l0
        v00, v01 = v01, v00
        v10, v11 = v11, v10
        v20, v21 = v21, v20
    if l1 > l2:
        l1, l2 = l2, l1
        v01, v02 = v02, v01
        v11, v12 = v12, v11
        v21, v22 = v22, v21
    if l0 > l1:
        l0, l1 = l1, l0
        v00, v01 = v01, v00
        v10, v11 = v11, v10
        v20, v21 = v21, v20
    return l0, l1, l2, v00, v10, v20, v01, v11, v21, v02, v12, v22


@njit(cache=True, nogil=True, parallel=True, fastmath=False)
def _eigh_tensor6_jacobi_kernel(
    components: np.ndarray, principal_only: bool
) -> tuple[np.ndarray, np.ndarray]:
    """Decompose 6-component symmetric tensors in parallel using float64 cyclic Jacobi."""

    count = components.shape[0]
    eigenvalues = np.empty((count, 3), dtype=np.float64)
    if principal_only:
        eigenvectors = np.empty((count, 3, 1), dtype=np.float64)
    else:
        eigenvectors = np.empty((count, 3, 3), dtype=np.float64)
    for i in prange(count):
        l0, l1, l2, v00, v10, v20, v01, v11, v21, v02, v12, v22 = (
            _eigh3_jacobi_f64(
                np.float64(components[i, 0]),
                np.float64(components[i, 1]),
                np.float64(components[i, 2]),
                np.float64(components[i, 3]),
                np.float64(components[i, 4]),
                np.float64(components[i, 5]),
            )
        )
        eigenvalues[i, 0] = l0
        eigenvalues[i, 1] = l1
        eigenvalues[i, 2] = l2
        if principal_only:
            eigenvectors[i, 0, 0] = v02
            eigenvectors[i, 1, 0] = v12
            eigenvectors[i, 2, 0] = v22
        else:
            eigenvectors[i, 0, 0] = v00
            eigenvectors[i, 1, 0] = v10
            eigenvectors[i, 2, 0] = v20
            eigenvectors[i, 0, 1] = v01
            eigenvectors[i, 1, 1] = v11
            eigenvectors[i, 2, 1] = v21
            eigenvectors[i, 0, 2] = v02
            eigenvectors[i, 1, 2] = v12
            eigenvectors[i, 2, 2] = v22
    return eigenvalues, eigenvectors


def _eigh_tensor6_batched(
    components: np.ndarray, workers: int = 1, *, principal_only: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Decompose ``(N, 6)`` symmetric tensors via parallel float64 cyclic Jacobi."""

    if not isinstance(workers, (int, np.integer)) or workers < 1:
        raise ValueError("workers must be a positive integer")
    arr = np.ascontiguousarray(components)
    if arr.dtype not in (np.float32, np.float64):
        arr = arr.astype(np.float64)
    if arr.shape[0] == 0:
        vec_shape = (0, 3) if principal_only else (0, 3, 3)
        return np.empty((0, 3), dtype=np.float64), np.empty(vec_shape, dtype=np.float64)
    with numba_threads(workers):
        values, vectors = _eigh_tensor6_jacobi_kernel(arr, bool(principal_only))
    if principal_only:
        return values, np.ascontiguousarray(vectors[:, :, 0])
    return values, vectors


def decompose_tensor6(
    tensor: np.ndarray,
    valid: np.ndarray | None = None,
    *,
    semantics: str = "fslmaths",
    requested: tuple[str, ...] | None = None,
    return_eigenvalue_range: bool = False,
    workers: int = 1,
) -> dict[str, np.ndarray] | tuple[dict[str, np.ndarray], tuple[float | None, float | None]]:
    """Decompose a six-component tensor according to ``fslmaths`` or ``dtifit`` semantics."""

    values = np.asarray(tensor)
    if values.ndim < 1 or values.shape[-1] != 6:
        raise ValueError("The final tensor axis must contain six components")
    spatial_shape = values.shape[:-1]
    selected = np.ones(spatial_shape, dtype=bool) if valid is None else np.asarray(valid, dtype=bool)
    if selected.shape != spatial_shape:
        raise ValueError("The tensor validity mask must match the spatial shape")
    if semantics not in {"fslmaths", "dtifit"}:
        raise ValueError("semantics must be fslmaths or dtifit")
    available = {
        "FA", "MD", "MO", "L1", "L2", "L3", "V1", "V2", "V3"
    }
    wanted = available if requested is None else set(requested)
    unknown = wanted - available
    if unknown:
        raise ValueError(f"Unknown tensor decomposition outputs: {sorted(unknown)}")
    flat = values[selected]
    if not np.all(np.isfinite(flat)):
        raise ValueError("Selected tensor components contain NaN or Inf")
    principal_only = not wanted.intersection({"V2", "V3"})
    eigenvalues, eigenvectors = _eigh_tensor6_batched(
        flat, workers, principal_only=principal_only,
    )
    eigenvalues = eigenvalues[:, ::-1]
    if not principal_only:
        eigenvectors = eigenvectors[:, :, ::-1]
    # fslmaths gates on the largest eigenvalue; dtifit writes fitted voxels inside the mask unconditionally.
    write_values = (
        eigenvalues[:, 0] > 0
        if semantics == "fslmaths"
        else np.ones(eigenvalues.shape[0], dtype=bool)
    )

    mean = (
        np.mean(eigenvalues, axis=1)
        if wanted.intersection({"FA", "MD", "MO"}) else None
    )
    scalar_values: dict[str, np.ndarray] = {}
    if "FA" in wanted:
        denominator = np.sum(eigenvalues * eigenvalues, axis=1)
        numerator = 1.5 * np.sum((eigenvalues - mean[:, None]) ** 2, axis=1)
        fa_denominator_threshold = 0.0 if semantics == "fslmaths" else 1e-10
        scalar_values["FA"] = np.sqrt(
            np.divide(
                numerator,
                denominator,
                out=np.zeros_like(numerator),
                where=denominator > fa_denominator_threshold,
            )
        )
    if "MD" in wanted:
        scalar_values["MD"] = mean
    outputs: dict[str, np.ndarray] = {}
    if "MO" in wanted:
        centered = eigenvalues - mean[:, None]
        e1, e2, e3 = centered[:, 0], centered[:, 1], centered[:, 2]
        mode_numerator = (
            (e1 + e2 - 2 * e3)
            * (2 * e1 - e2 - e3)
            * (e1 - 2 * e2 + e3)
        )
        mode_root = np.sqrt(
            np.maximum(
                e1 * e1 + e2 * e2 + e3 * e3 - e1 * e2 - e2 * e3 - e1 * e3,
                0.0,
            )
        )
        mode_denominator = 2.0 * mode_root**3
        scalar_values["MO"] = np.clip(
            np.divide(
                mode_numerator,
                mode_denominator,
                out=np.zeros_like(mode_numerator),
                where=mode_denominator != 0,
            ),
            -1.0,
            1.0,
        )
    for suffix, selected_values in scalar_values.items():
        output = np.zeros(spatial_shape, dtype=np.float32)
        output[selected] = np.where(write_values, selected_values, 0.0)
        outputs[suffix] = output
    for index in range(3):
        scalar_name = f"L{index + 1}"
        vector_name = f"V{index + 1}"
        if scalar_name in wanted:
            scalar = np.zeros(spatial_shape, dtype=np.float32)
            scalar[selected] = np.where(write_values, eigenvalues[:, index], 0.0)
            outputs[scalar_name] = scalar
        if vector_name in wanted:
            vector = np.zeros(spatial_shape + (3,), dtype=np.float32)
            vector[selected] = np.where(
                write_values[:, None],
                eigenvectors if principal_only else eigenvectors[:, :, index], 0.0,
            )
            outputs[vector_name] = vector
    if not return_eigenvalue_range:
        return outputs
    value_range = (
        (None, None)
        if eigenvalues.size == 0
        else (float(eigenvalues.min()), float(eigenvalues.max()))
    )
    return outputs, value_range
