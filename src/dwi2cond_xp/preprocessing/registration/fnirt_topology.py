"""Apply FNIRT Jacobian topology constraints using IEEE-754 float64 arithmetic."""

from __future__ import annotations

import numpy as np
from numba import njit, prange
from scipy import fft


_GOOD_FFT_SIZES = (
    4, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32, 40, 48, 56, 60, 64, 75, 80,
    90, 98, 100, 104, 108, 112, 117, 121, 125, 128, 135, 144, 145, 150, 153,
    160, 162, 169, 175, 180, 189, 192, 196, 200, 208, 216, 225, 240, 245,
    250, 256, 270, 272, 275, 288, 289, 294, 300, 304, 315, 320, 325, 336,
    338, 343, 350, 360, 363, 375, 384, 392, 400, 405, 416, 420, 432, 441,
    448, 450, 459, 475, 480, 484, 490, 500, 504, 507, 512, 525, 550, 600,
    650, 700, 750, 800, 850, 900, 950, 1000, 1024, 1280, 1536, 1792, 2048,
    2560, 3072, 3584, 4096, 5120, 6144, 7168, 8192,
)

_JACOBIAN_COLUMN_OFFSETS = np.asarray(
    [
        [[0, 0, 0], [0, 0, 0], [0, 0, 0]],
        [[0, 0, 0], [1, 0, 0], [1, 0, 0]],
        [[0, 1, 0], [0, 0, 0], [0, 1, 0]],
        [[0, 0, 1], [0, 0, 1], [0, 0, 0]],
        [[0, 1, 1], [0, 0, 1], [0, 1, 0]],
        [[0, 0, 1], [1, 0, 1], [1, 0, 0]],
        [[0, 1, 0], [1, 0, 0], [1, 1, 0]],
        [[0, 1, 1], [1, 0, 1], [1, 1, 0]],
    ],
    dtype=np.int64,
)


def fsl_good_fft_size(size: int) -> int:
    """Return the first usable size selected by ``fnirt_CF::good_fft_size``."""

    if not isinstance(size, (int, np.integer)) or size < 1:
        raise ValueError("FFT size must be a positive integer")
    for candidate in _GOOD_FFT_SIZES:
        if candidate >= size:
            return candidate
    return int(size)


@njit(cache=True, fastmath=False)
def _determinant_scalars(
    m00: float, m01: float, m02: float,
    m10: float, m11: float, m12: float,
    m20: float, m21: float, m22: float,
) -> float:
    """Compute a 3x3 determinant in NEWMAT expansion order."""

    return (
        m00 * (m11 * m22 - m12 * m21)
        - m01 * (m10 * m22 - m12 * m20)
        + m02 * (m10 * m21 - m11 * m20)
    )


@njit(cache=True, parallel=True, fastmath=False)
def _jacobian_check(
    warp: np.ndarray,
    voxel_sizes_mm: np.ndarray,
    minimum: float,
    maximum: float,
    store_volume: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute corner Jacobians and summary statistics in parallel."""

    nx, ny, nz, _ = warp.shape
    jacobians = (
        np.zeros((nx, ny, nz, 8), dtype=np.float64)
        if store_volume
        else np.zeros((1, 1, 1, 1), dtype=np.float64)
    )
    slice_count = max(nz - 1, 0)
    slice_min = np.ones(slice_count, dtype=np.float64)
    slice_max = np.ones(slice_count, dtype=np.float64)
    slice_low = np.zeros(slice_count, dtype=np.float64)
    slice_high = np.zeros(slice_count, dtype=np.float64)
    inv_sx = 1.0 / float(voxel_sizes_mm[0])
    inv_sy = 1.0 / float(voxel_sizes_mm[1])
    inv_sz = 1.0 / float(voxel_sizes_mm[2])
    for z in prange(slice_count):
        local_min = 1.0
        local_max = 1.0
        local_low = 0.0
        local_high = 0.0
        for y in range(ny - 1):
            for x in range(nx - 1):
                for corner in range(8):
                    bx0 = x + _JACOBIAN_COLUMN_OFFSETS[corner, 0, 0]
                    by0 = y + _JACOBIAN_COLUMN_OFFSETS[corner, 0, 1]
                    bz0 = z + _JACOBIAN_COLUMN_OFFSETS[corner, 0, 2]
                    bx1 = x + _JACOBIAN_COLUMN_OFFSETS[corner, 1, 0]
                    by1 = y + _JACOBIAN_COLUMN_OFFSETS[corner, 1, 1]
                    bz1 = z + _JACOBIAN_COLUMN_OFFSETS[corner, 1, 2]
                    bx2 = x + _JACOBIAN_COLUMN_OFFSETS[corner, 2, 0]
                    by2 = y + _JACOBIAN_COLUMN_OFFSETS[corner, 2, 1]
                    bz2 = z + _JACOBIAN_COLUMN_OFFSETS[corner, 2, 2]
                    m00 = (float(warp[bx0 + 1, by0, bz0, 0]) - float(warp[bx0, by0, bz0, 0])) * inv_sx
                    m10 = (float(warp[bx0 + 1, by0, bz0, 1]) - float(warp[bx0, by0, bz0, 1])) * inv_sy
                    m20 = (float(warp[bx0 + 1, by0, bz0, 2]) - float(warp[bx0, by0, bz0, 2])) * inv_sz
                    m01 = (float(warp[bx1, by1 + 1, bz1, 0]) - float(warp[bx1, by1, bz1, 0])) * inv_sx
                    m11 = (float(warp[bx1, by1 + 1, bz1, 1]) - float(warp[bx1, by1, bz1, 1])) * inv_sy
                    m21 = (float(warp[bx1, by1 + 1, bz1, 2]) - float(warp[bx1, by1, bz1, 2])) * inv_sz
                    m02 = (float(warp[bx2, by2, bz2 + 1, 0]) - float(warp[bx2, by2, bz2, 0])) * inv_sx
                    m12 = (float(warp[bx2, by2, bz2 + 1, 1]) - float(warp[bx2, by2, bz2, 1])) * inv_sy
                    m22 = (float(warp[bx2, by2, bz2 + 1, 2]) - float(warp[bx2, by2, bz2, 2])) * inv_sz
                    determinant = _determinant_scalars(
                        m00, m01, m02, m10, m11, m12, m20, m21, m22
                    )
                    if determinant < local_min:
                        local_min = determinant
                    if determinant > local_max:
                        local_max = determinant
                    if determinant < minimum:
                        local_low += 1.0
                    if determinant > maximum:
                        local_high += 1.0
                    if store_volume:
                        jacobians[x, y, z, corner] = determinant
        slice_min[z] = local_min
        slice_max[z] = local_max
        slice_low[z] = local_low
        slice_high[z] = local_high
    statistics = np.asarray([1.0, 1.0, 0.0, 0.0], dtype=np.float64)
    for z in range(slice_count):
        if slice_min[z] < statistics[0]:
            statistics[0] = slice_min[z]
        if slice_max[z] > statistics[1]:
            statistics[1] = slice_max[z]
        statistics[2] += slice_low[z]
        statistics[3] += slice_high[z]
    return jacobians, statistics


@njit(cache=True, parallel=True, fastmath=False)
def _gradient_calculation(
    warp: np.ndarray, voxel_sizes_mm: np.ndarray
) -> np.ndarray:
    """Compute periodic forward-difference gradients in float64."""

    nx, ny, nz, _ = warp.shape
    gradient = np.empty((nx, ny, nz, 3, 3), dtype=np.float64)
    inv_sx = 1.0 / float(voxel_sizes_mm[0])
    inv_sy = 1.0 / float(voxel_sizes_mm[1])
    inv_sz = 1.0 / float(voxel_sizes_mm[2])
    scales = (inv_sx, inv_sy, inv_sz)
    for z in prange(nz):
        z2 = 0 if z + 1 == nz else z + 1
        for y in range(ny):
            y2 = 0 if y + 1 == ny else y + 1
            for x in range(nx):
                x2 = 0 if x + 1 == nx else x + 1
                for component in range(3):
                    inv_scale = scales[component]
                    center = float(warp[x, y, z, component])
                    gradient[x, y, z, component, 0] = (
                        float(warp[x2, y, z, component]) - center
                    ) * inv_scale
                    gradient[x, y, z, component, 1] = (
                        float(warp[x, y2, z, component]) - center
                    ) * inv_scale
                    gradient[x, y, z, component, 2] = (
                        float(warp[x, y, z2, component]) - center
                    ) * inv_scale
    return gradient


@njit(cache=True, fastmath=False)
def _limit_gradient(
    gradient: np.ndarray,
    jacobians: np.ndarray,
    minimum: float,
    maximum: float,
) -> None:
    """Pull out-of-range Jacobian corners toward identity in-place."""

    nx, ny, nz = gradient.shape[:3]
    matrix = np.empty((3, 3), dtype=np.float64)
    candidate = np.empty((3, 3), dtype=np.float64)
    for z in range(nz - 1):
        for y in range(ny - 1):
            for x in range(nx - 1):
                for corner in range(8):
                    stored_determinant = float(jacobians[x, y, z, corner])
                    if (
                        stored_determinant >= minimum
                        and stored_determinant <= maximum
                    ):
                        continue
                    for column in range(3):
                        ox = x + _JACOBIAN_COLUMN_OFFSETS[corner, column, 0]
                        oy = y + _JACOBIAN_COLUMN_OFFSETS[corner, column, 1]
                        oz = z + _JACOBIAN_COLUMN_OFFSETS[corner, column, 2]
                        for component in range(3):
                            matrix[component, column] = gradient[
                                ox, oy, oz, component, column
                            ]
                    determinant = _determinant_scalars(
                        matrix[0, 0], matrix[0, 1], matrix[0, 2],
                        matrix[1, 0], matrix[1, 1], matrix[1, 2],
                        matrix[2, 0], matrix[2, 1], matrix[2, 2],
                    )
                    alpha = 0.0
                    steps = 0
                    while (determinant > maximum or determinant < minimum) and steps < 10:
                        steps += 1
                        alpha = min(1.0, alpha + 0.1)
                        one_minus = 1.0 - alpha
                        for row in range(3):
                            for column in range(3):
                                identity = 1.0 if row == column else 0.0
                                candidate[row, column] = (
                                    one_minus * matrix[row, column] + alpha * identity
                                )
                        determinant = _determinant_scalars(
                            candidate[0, 0], candidate[0, 1], candidate[0, 2],
                            candidate[1, 0], candidate[1, 1], candidate[1, 2],
                            candidate[2, 0], candidate[2, 1], candidate[2, 2],
                        )
                    alpha = min(1.0, alpha + 0.1)
                    one_minus = 1.0 - alpha
                    for column in range(3):
                        ox = x + _JACOBIAN_COLUMN_OFFSETS[corner, column, 0]
                        oy = y + _JACOBIAN_COLUMN_OFFSETS[corner, column, 1]
                        oz = z + _JACOBIAN_COLUMN_OFFSETS[corner, column, 2]
                        for row in range(3):
                            identity = 1.0 if row == column else 0.0
                            gradient[ox, oy, oz, row, column] = (
                                one_minus * matrix[row, column] + alpha * identity
                            )


def _integrate_gradient_field(
    gradient: np.ndarray,
    voxel_sizes_mm: np.ndarray,
    means: np.ndarray,
    *,
    workers: int = 1,
) -> np.ndarray:
    """Project gradients onto an integrable field via real-valued 3D FFTs."""

    nx, ny, nz = gradient.shape[:3]
    rz = nz // 2 + 1
    two_pi = 2.0 * np.pi
    cosx = np.cos(two_pi * np.arange(nx, dtype=np.float64) / nx)
    sinx = np.sin(two_pi * np.arange(nx, dtype=np.float64) / nx)
    cosy = np.cos(two_pi * np.arange(ny, dtype=np.float64) / ny)
    siny = np.sin(two_pi * np.arange(ny, dtype=np.float64) / ny)
    cosz = np.cos(two_pi * np.arange(rz, dtype=np.float64) / nz)
    sinz = np.sin(two_pi * np.arange(rz, dtype=np.float64) / nz)
    norm = (
        6.0
        - 2.0 * cosx[:, None, None]
        - 2.0 * cosy[None, :, None]
        - 2.0 * cosz[None, None, :]
    )
    nonzero = np.abs(norm) > 1.0e-12
    fx_c = (cosx - 1.0)[:, None, None]
    fx_s = sinx[:, None, None]
    fy_c = (cosy - 1.0)[None, :, None]
    fy_s = siny[None, :, None]
    fz_c = (cosz - 1.0)[None, None, :]
    fz_s = sinz[None, None, :]

    output = np.empty(gradient.shape[:3] + (3,), dtype=np.float32)
    for component in range(3):
        numerator = np.zeros(norm.shape, dtype=np.complex128)
        for axis, (fc, fs) in enumerate(((fx_c, fx_s), (fy_c, fy_s), (fz_c, fz_s))):
            spectrum = fft.rfftn(gradient[..., component, axis], workers=workers)
            numerator.real += spectrum.real * fc + spectrum.imag * fs
            numerator.imag += spectrum.imag * fc - spectrum.real * fs
        integrated_spectrum = np.zeros(norm.shape, dtype=np.complex128)
        integrated_spectrum[nonzero] = numerator[nonzero] / norm[nonzero]
        spatial = fft.irfftn(
            integrated_spectrum, s=(nx, ny, nz), workers=workers
        )
        output[..., component] = (
            spatial * float(voxel_sizes_mm[component]) + float(means[component])
        ).astype(np.float32)
    return output


def fsl_constrain_topology(
    absolute_warp: np.ndarray,
    voxel_sizes_mm: tuple[float, float, float],
    *,
    minimum_jacobian: float = 0.01,
    maximum_jacobian: float = 100.0,
    workers: int = 1,
) -> np.ndarray:
    """Run up to nine inner projection rounds from ``warpfns::constrain_topology``."""

    warp = np.asarray(absolute_warp, dtype=np.float32)
    voxel_sizes = np.asarray(voxel_sizes_mm, dtype=np.float64)
    if warp.ndim != 4 or warp.shape[-1] != 3 or not np.all(np.isfinite(warp)):
        raise ValueError("absolute warp must be finite with shape (x, y, z, 3)")
    if (
        voxel_sizes.shape != (3,)
        or not np.all(np.isfinite(voxel_sizes))
        or np.any(voxel_sizes <= 0.0)
    ):
        raise ValueError("three voxel sizes must be positive and finite")
    if (
        not np.isfinite(minimum_jacobian)
        or not np.isfinite(maximum_jacobian)
        or minimum_jacobian >= maximum_jacobian
    ):
        raise ValueError("Jacobian bounds must be finite and increasing")
    if not (minimum_jacobian <= 1.0 <= maximum_jacobian):
        raise ValueError("Jacobian bounds must bracket the identity determinant 1.0")
    result = warp.copy()
    # Compute Jacobian volume once on the first check to avoid a duplicate pass.
    jacobians, statistics = _jacobian_check(
        result, voxel_sizes, minimum_jacobian, maximum_jacobian, True
    )
    iteration = 1
    while iteration < 10 and (statistics[2] > 0.5 or statistics[3] > 0.5):
        iteration += 1
        means = np.array(
            [np.mean(result[..., component], dtype=np.float64) for component in range(3)],
            dtype=np.float64,
        )
        gradient = _gradient_calculation(result, voxel_sizes)
        _limit_gradient(gradient, jacobians, minimum_jacobian, maximum_jacobian)
        result = _integrate_gradient_field(
            gradient, voxel_sizes, means, workers=workers
        )
        need_volume = iteration < 10
        jacobians, statistics = _jacobian_check(
            result, voxel_sizes, minimum_jacobian, maximum_jacobian, need_volume
        )
    return result


def fsl_corner_jacobian_range(
    absolute_warp: np.ndarray,
    voxel_sizes_mm: tuple[float, float, float],
) -> tuple[float, float]:
    """Return the minimum and maximum corner-discretized Jacobians used by topology code."""

    warp = np.asarray(absolute_warp, dtype=np.float32)
    voxel_sizes = np.asarray(voxel_sizes_mm, dtype=np.float64)
    if warp.ndim != 4 or warp.shape[-1] != 3:
        raise ValueError("absolute warp must have shape (x, y, z, 3)")
    _, statistics = _jacobian_check(warp, voxel_sizes, -np.inf, np.inf, False)
    return float(statistics[0]), float(statistics[1])
