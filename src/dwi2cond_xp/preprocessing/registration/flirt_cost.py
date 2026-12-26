"""FSL FLIRT weighted mutual-information and correlation-ratio cost evaluation."""

from __future__ import annotations

from dataclasses import dataclass
import math
from threading import local

from numba import get_num_threads, njit, prange
import numpy as np

from dwi2cond_xp.core.runtime import numba_threads


def _finite_4x4(matrix: np.ndarray, name: str) -> np.ndarray:
    values = np.asarray(matrix, dtype=np.float64)
    if values.shape != (4, 4) or not np.all(np.isfinite(values)):
        raise ValueError(f"{name} must be a finite 4x4 matrix")
    if abs(np.linalg.det(values[:3, :3])) < 1e-12:
        raise ValueError(f"{name} must be invertible")
    return values


def _float_volume(volume: np.ndarray, name: str) -> np.ndarray:
    values = np.asarray(volume, dtype=np.float32)
    if values.ndim != 3 or min(values.shape) < 2:
        raise ValueError(f"{name} must be a three-dimensional array of size at least two")
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{name} must contain only finite values")
    # FSL volume memory uses x as the contiguous axis; Fortran order matches the
    # z/y/x traversal contract.
    return np.asfortranarray(values)


def _weight_x_ranges(weight: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return nonzero weight bounds per y/z row, using empty intervals for zero rows."""

    nonzero = weight != 0.0
    valid_rows = np.any(nonzero, axis=0)
    first = np.argmax(nonzero, axis=0).astype(np.int32)
    last = (weight.shape[0] - 1 - np.argmax(nonzero[::-1], axis=0)).astype(np.int32)
    first[~valid_rows] = 0
    last[~valid_rows] = -1
    return np.asfortranarray(first), np.asfortranarray(last)


def _ordered_weight_workset(
    weight: np.ndarray, reference_bins: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pack nonzero reference-weight voxels in FSL z/y/x order."""

    xsize = weight.shape[0]
    flattened_weight = weight.ravel(order="F")
    active_indices = np.flatnonzero(flattened_weight)
    row_counts = np.bincount(
        active_indices // xsize, minlength=weight.shape[1] * weight.shape[2]
    )
    row_offsets = np.empty(row_counts.size + 1, dtype=np.int64)
    row_offsets[0] = 0
    np.cumsum(row_counts, out=row_offsets[1:])
    return (
        row_offsets,
        np.asarray(active_indices % xsize, dtype=np.int32),
        np.asarray(flattened_weight[active_indices], dtype=np.float32),
        np.asarray(reference_bins.ravel(order="F")[active_indices], dtype=np.int32),
    )


@njit(cache=True, nogil=True, fastmath=False)
def _find_range_x(
    o1: float,
    o2: float,
    o3: float,
    a11: float,
    a21: float,
    a31: float,
    xb1: int,
    xb2: float,
    yb2: float,
    zb2: float,
) -> tuple[int, int]:
    """Find the valid reference x-index span with FSL endpoint shrinking."""

    xmin0 = 0.0
    xmax0 = float(xb1)
    origins = (float(o1), float(o2), float(o3))
    slopes = (float(a11), float(a21), float(a31))
    bounds = (float(xb2), float(yb2), float(zb2))
    for index in range(3):
        origin = origins[index]
        slope = slopes[index]
        bound = bounds[index]
        if abs(slope) < 1.0e-8:
            if 0.0 <= origin <= bound:
                x1 = -1.0e8
                x2 = 1.0e8
            else:
                x1 = -1.0e8
                x2 = -1.0e8
        else:
            x1 = -origin / slope
            x2 = (bound - origin) / slope
        xmin0 = max(xmin0, min(x1, x2))
        xmax0 = min(xmax0, max(x1, x2))
    if xmax0 < xmin0:
        return 1, 0
    xmin = int(math.ceil(xmin0))
    xmax = int(math.floor(xmax0))
    # Shrink endpoints against mapped floating-point drift (FSL costfns.cc:651-670).
    while xmin <= xmax:
        p1 = origins[0] + xmin * slopes[0]
        p2 = origins[1] + xmin * slopes[1]
        p3 = origins[2] + xmin * slopes[2]
        if (
            0.0 <= p1 <= bounds[0]
            and 0.0 <= p2 <= bounds[1]
            and 0.0 <= p3 <= bounds[2]
        ):
            break
        xmin += 1
    while xmax >= xmin:
        p1 = origins[0] + xmax * slopes[0]
        p2 = origins[1] + xmax * slopes[1]
        p3 = origins[2] + xmax * slopes[2]
        if (
            0.0 <= p1 <= bounds[0]
            and 0.0 <= p2 <= bounds[1]
            and 0.0 <= p3 <= bounds[2]
        ):
            break
        xmax -= 1
    return xmin, xmax


@njit(cache=True, inline="always", fastmath=False)
def _trilinear_flat_f64(
    volume_flat: np.ndarray,
    nx: int,
    nxy: int,
    x: float,
    y: float,
    z: float,
) -> float:
    """Inlined FP64 trilinear interpolation on a Fortran-ordered 1D view.

    Callers must ensure ``0.0 <= x < nx - 1``, ``0.0 <= y < ny - 1`` and
    ``0.0 <= z < nz - 1``.
    """

    ix = int(x)
    iy = int(y)
    iz = int(z)
    dx = x - ix
    dy = y - iy
    dz = z - iz
    base = ix + iy * nx + iz * nxy
    v000 = np.float64(volume_flat[base])
    v100 = np.float64(volume_flat[base + 1])
    v010 = np.float64(volume_flat[base + nx])
    v110 = np.float64(volume_flat[base + nx + 1])
    base2 = base + nxy
    v001 = np.float64(volume_flat[base2])
    v101 = np.float64(volume_flat[base2 + 1])
    v011 = np.float64(volume_flat[base2 + nx])
    v111 = np.float64(volume_flat[base2 + nx + 1])
    temp1 = (v100 - v000) * dx + v000
    temp2 = (v101 - v001) * dx + v001
    temp3 = (v110 - v010) * dx + v010
    temp4 = (v111 - v011) * dx + v011
    temp5 = (temp3 - temp1) * dy + temp1
    temp6 = (temp4 - temp2) * dy + temp2
    return (temp6 - temp5) * dz + temp5


@njit(cache=True, nogil=True, fastmath=False)
def _trilinear(volume: np.ndarray, x: float, y: float, z: float) -> float:
    """Bounds-guarded trilinear interpolation using IEEE-754 float64 arithmetic."""

    nx = volume.shape[0]
    ny = volume.shape[1]
    nz = volume.shape[2]
    xf = float(x)
    yf = float(y)
    zf = float(z)
    if xf < 0.0:
        xf = 0.0
    elif xf > nx - 1:
        xf = float(nx - 1)
    if yf < 0.0:
        yf = 0.0
    elif yf > ny - 1:
        yf = float(ny - 1)
    if zf < 0.0:
        zf = 0.0
    elif zf > nz - 1:
        zf = float(nz - 1)
    ix = int(xf)
    iy = int(yf)
    iz = int(zf)
    if ix >= nx - 1:
        ix = nx - 2
    if iy >= ny - 1:
        iy = ny - 2
    if iz >= nz - 1:
        iz = nz - 2
    dx = xf - ix
    dy = yf - iy
    dz = zf - iz
    v000 = np.float64(volume[ix, iy, iz])
    v001 = np.float64(volume[ix, iy, iz + 1])
    v010 = np.float64(volume[ix, iy + 1, iz])
    v011 = np.float64(volume[ix, iy + 1, iz + 1])
    v100 = np.float64(volume[ix + 1, iy, iz])
    v101 = np.float64(volume[ix + 1, iy, iz + 1])
    v110 = np.float64(volume[ix + 1, iy + 1, iz])
    v111 = np.float64(volume[ix + 1, iy + 1, iz + 1])
    temp1 = (v100 - v000) * dx + v000
    temp2 = (v101 - v001) * dx + v001
    temp3 = (v110 - v010) * dx + v010
    temp4 = (v111 - v011) * dx + v011
    temp5 = (temp3 - temp1) * dy + temp1
    temp6 = (temp4 - temp2) * dy + temp2
    return (temp6 - temp5) * dz + temp5


@njit(cache=True, nogil=True, fastmath=False)
def _voxel_intensity_cog(volume: np.ndarray) -> np.ndarray:
    minimum = float(volume.min())
    limit = max(int(math.sqrt(volume.size)), 1000)
    result = np.zeros(3, dtype=np.float64)
    subtotal = np.zeros(3, dtype=np.float64)
    total = 0.0
    partial_total = 0.0
    count = 0
    for zindex in range(volume.shape[2]):
        for yindex in range(volume.shape[1]):
            for xindex in range(volume.shape[0]):
                value = float(volume[xindex, yindex, zindex]) - minimum
                subtotal[0] += value * xindex
                subtotal[1] += value * yindex
                subtotal[2] += value * zindex
                partial_total += value
                count += 1
                if count > limit:
                    count = 0
                    total += partial_total
                    result += subtotal
                    partial_total = 0.0
                    subtotal[:] = 0.0
    total += partial_total
    result += subtotal
    if abs(total) < 1e-5:
        total = 1.0
    return result / total


def flirt_intensity_cog(volume: np.ndarray, sampling_matrix: np.ndarray) -> np.ndarray:
    """Return FSL NEWIMAGE's intensity center of gravity in scaled millimeters."""

    values = _float_volume(volume, "volume")
    sampling = _finite_4x4(sampling_matrix, "sampling_matrix")
    voxel_center = _voxel_intensity_cog(values)
    return (sampling @ np.r_[voxel_center, 1.0])[:3]


@njit(cache=True, nogil=True, fastmath=False)
def _weighted_mi_kernel(
    reference: np.ndarray,
    moving_flat: np.ndarray,
    moving_weight_flat: np.ndarray,
    nx_m: int,
    ny_m: int,
    nz_m: int,
    reference_weight: np.ndarray,
    unit_moving_weight: bool,
    reference_first_x: np.ndarray,
    reference_last_x: np.ndarray,
    reference_bins: np.ndarray,
    voxel_mapping: np.ndarray,
    moving_min: float,
    moving_max: float,
    moving_voxel_sizes: np.ndarray,
    bins: int,
    smooth_size: float,
    fuzzy_fraction: float,
) -> float:
    histogram = np.zeros((bins + 1, bins + 1), dtype=np.float64)
    reference_histogram = np.zeros(bins + 1, dtype=np.float64)
    moving_histogram = np.zeros(bins + 1, dtype=np.float64)
    xb1, yb1, zb1 = reference.shape[0] - 1, reference.shape[1] - 1, reference.shape[2] - 1
    xb2 = float(nx_m) - 1.0001
    yb2 = float(ny_m) - 1.0001
    zb2 = float(nz_m) - 1.0001
    nxy_m = nx_m * ny_m
    a11 = float(voxel_mapping[0, 0])
    a12 = float(voxel_mapping[0, 1])
    a13 = float(voxel_mapping[0, 2])
    a14 = float(voxel_mapping[0, 3])
    a21 = float(voxel_mapping[1, 0])
    a22 = float(voxel_mapping[1, 1])
    a23 = float(voxel_mapping[1, 2])
    a24 = float(voxel_mapping[1, 3])
    a31 = float(voxel_mapping[2, 0])
    a32 = float(voxel_mapping[2, 1])
    a33 = float(voxel_mapping[2, 2])
    a34 = float(voxel_mapping[2, 3])
    bin_scale = float(bins) / (moving_max - moving_min)
    bin_offset = -moving_min * bin_scale
    smoothx = smooth_size / float(moving_voxel_sizes[0])
    smoothy = smooth_size / float(moving_voxel_sizes[1])
    smoothz = smooth_size / float(moving_voxel_sizes[2])
    moving_max_x = nx_m - 1
    moving_max_y = ny_m - 1
    moving_max_z = nz_m - 1

    for zindex in range(zb1 + 1):
        zfloat = float(zindex)
        for yindex in range(yb1 + 1):
            first_weighted_x = reference_first_x[yindex, zindex]
            last_weighted_x = reference_last_x[yindex, zindex]
            if last_weighted_x < first_weighted_x:
                continue
            yfloat = float(yindex)
            o1 = yfloat * a12 + zfloat * a13 + a14
            o2 = yfloat * a22 + zfloat * a23 + a24
            o3 = yfloat * a32 + zfloat * a33 + a34
            xmin, xmax = _find_range_x(o1, o2, o3, a11, a21, a31, xb1, xb2, yb2, zb2)
            first_x = max(xmin, first_weighted_x)
            last_x = min(xmax, last_weighted_x)
            for xindex in range(first_x, last_x + 1):
                ref_w = np.float64(reference_weight[xindex, yindex, zindex])
                if ref_w == 0.0:
                    continue
                cx = o1 + float(xindex) * a11
                cy = o2 + float(xindex) * a21
                cz = o3 + float(xindex) * a31
                if (
                    0.0 <= cx < moving_max_x
                    and 0.0 <= cy < moving_max_y
                    and 0.0 <= cz < moving_max_z
                ):
                    value = _trilinear_flat_f64(moving_flat, nx_m, nxy_m, cx, cy, cz)
                    weight_value = (
                        1.0
                        if unit_moving_weight
                        else _trilinear_flat_f64(
                            moving_weight_flat, nx_m, nxy_m, cx, cy, cz
                        )
                    )
                    geometric_weight = weight_value * ref_w
                    if cx < smoothx:
                        geometric_weight *= cx / smoothx
                    elif xb2 - cx < smoothx:
                        geometric_weight *= (xb2 - cx) / smoothx
                    if cy < smoothy:
                        geometric_weight *= cy / smoothy
                    elif yb2 - cy < smoothy:
                        geometric_weight *= (yb2 - cy) / smoothy
                    if cz < smoothz:
                        geometric_weight *= cz / smoothz
                    elif zb2 - cz < smoothz:
                        geometric_weight *= (zb2 - cz) / smoothz
                    if geometric_weight < 0.0:
                        geometric_weight = 0.0

                    reference_bin = reference_bins[xindex, yindex, zindex]
                    moving_index = value * bin_scale + bin_offset
                    center = int(moving_index)
                    plus, minus = center + 1, center - 1
                    if center >= bins:
                        center, plus = bins - 1, bins - 1
                    if center < 0:
                        center, minus = 0, 0
                    if plus >= bins:
                        plus = bins - 1
                    if minus < 0:
                        minus = 0
                    fraction = abs(moving_index - float(int(moving_index)))
                    if fraction < fuzzy_fraction:
                        center_weight = 0.5 + 0.5 * (fraction / fuzzy_fraction)
                        minus_weight = 1.0 - center_weight
                        plus_weight = 0.0
                    elif fraction > 1.0 - fuzzy_fraction:
                        center_weight = 0.5 + 0.5 * ((1.0 - fraction) / fuzzy_fraction)
                        plus_weight = 1.0 - center_weight
                        minus_weight = 0.0
                    else:
                        center_weight, plus_weight, minus_weight = 1.0, 0.0, 0.0
                    center_value = geometric_weight * center_weight
                    plus_value = geometric_weight * plus_weight
                    minus_value = geometric_weight * minus_weight
                    histogram[reference_bin, center] += center_value
                    moving_histogram[center] += center_value
                    histogram[reference_bin, plus] += plus_value
                    moving_histogram[plus] += plus_value
                    histogram[reference_bin, minus] += minus_value
                    moving_histogram[minus] += minus_value
                    reference_histogram[reference_bin] += geometric_weight

    voxel_count = float(reference.size)
    joint_entropy = 0.0
    reference_entropy = 0.0
    moving_entropy = 0.0
    for first in range(bins + 1):
        for second in range(bins + 1):
            count = histogram[first, second]
            if count > 0.0:
                probability = count / voxel_count
                joint_entropy -= probability * math.log(probability)
    for index in range(bins + 1):
        count = reference_histogram[index]
        if count > 0.0:
            probability = count / voxel_count
            reference_entropy -= probability * math.log(probability)
    overlap = 0.0
    for index in range(bins + 1):
        count = moving_histogram[index]
        if count > 0.0:
            overlap += count
            probability = count / voxel_count
            moving_entropy -= probability * math.log(probability)
    if overlap > 0.0:
        ratio = voxel_count / overlap
        joint_entropy = ratio * joint_entropy - math.log(ratio)
        reference_entropy = ratio * reference_entropy - math.log(ratio)
        moving_entropy = ratio * moving_entropy - math.log(ratio)
    else:
        reference_entropy = math.log(float(bins))
        moving_entropy = reference_entropy
        joint_entropy = 2.0 * math.log(float(bins))
    return -(reference_entropy + moving_entropy - joint_entropy)


@njit(cache=True, nogil=True, parallel=True, fastmath=False)
def _weighted_mi_many_kernel(
    reference: np.ndarray,
    moving_flat: np.ndarray,
    moving_weight_flat: np.ndarray,
    nx_m: int,
    ny_m: int,
    nz_m: int,
    reference_weight: np.ndarray,
    unit_moving_weight: bool,
    reference_first_x: np.ndarray,
    reference_last_x: np.ndarray,
    reference_bins: np.ndarray,
    voxel_mappings: np.ndarray,
    moving_min: float,
    moving_max: float,
    moving_voxel_sizes: np.ndarray,
    bins: int,
    smooth_size: float,
    fuzzy_fraction: float,
) -> np.ndarray:
    """Evaluate candidate mutual-information costs independently in parallel."""

    results = np.empty(voxel_mappings.shape[0], dtype=np.float64)
    for index in prange(voxel_mappings.shape[0]):
        results[index] = _weighted_mi_kernel(
            reference,
            moving_flat,
            moving_weight_flat,
            nx_m,
            ny_m,
            nz_m,
            reference_weight,
            unit_moving_weight,
            reference_first_x,
            reference_last_x,
            reference_bins,
            voxel_mappings[index],
            moving_min,
            moving_max,
            moving_voxel_sizes,
            bins,
            smooth_size,
            fuzzy_fraction,
        )
    return results


@njit(cache=True, nogil=True, fastmath=False)
def _weighted_correlation_ratio_kernel(
    reference: np.ndarray,
    moving_flat: np.ndarray,
    moving_weight_flat: np.ndarray,
    nx_m: int,
    ny_m: int,
    nz_m: int,
    reference_weight: np.ndarray,
    unit_moving_weight: bool,
    reference_first_x: np.ndarray,
    reference_last_x: np.ndarray,
    reference_bins: np.ndarray,
    voxel_mapping: np.ndarray,
    moving_voxel_sizes: np.ndarray,
    bins: int,
    smooth_size: float,
) -> float:
    """Evaluate FSL fully weighted correlation ratio in float64 arithmetic."""

    counts = np.zeros(bins + 1, dtype=np.float64)
    sums = np.zeros(bins + 1, dtype=np.float64)
    square_sums = np.zeros(bins + 1, dtype=np.float64)
    xb1 = reference.shape[0] - 1
    yb1 = reference.shape[1] - 1
    zb1 = reference.shape[2] - 1
    xb2 = float(nx_m) - 1.0001
    yb2 = float(ny_m) - 1.0001
    zb2 = float(nz_m) - 1.0001
    nxy_m = nx_m * ny_m
    a11 = float(voxel_mapping[0, 0])
    a12 = float(voxel_mapping[0, 1])
    a13 = float(voxel_mapping[0, 2])
    a14 = float(voxel_mapping[0, 3])
    a21 = float(voxel_mapping[1, 0])
    a22 = float(voxel_mapping[1, 1])
    a23 = float(voxel_mapping[1, 2])
    a24 = float(voxel_mapping[1, 3])
    a31 = float(voxel_mapping[2, 0])
    a32 = float(voxel_mapping[2, 1])
    a33 = float(voxel_mapping[2, 2])
    a34 = float(voxel_mapping[2, 3])
    smoothx = smooth_size / float(moving_voxel_sizes[0])
    smoothy = smooth_size / float(moving_voxel_sizes[1])
    smoothz = smooth_size / float(moving_voxel_sizes[2])
    moving_max_x = nx_m - 1
    moving_max_y = ny_m - 1
    moving_max_z = nz_m - 1

    for zindex in range(zb1 + 1):
        zfloat = float(zindex)
        for yindex in range(yb1 + 1):
            first_weighted_x = reference_first_x[yindex, zindex]
            last_weighted_x = reference_last_x[yindex, zindex]
            if last_weighted_x < first_weighted_x:
                continue
            yfloat = float(yindex)
            o1 = yfloat * a12 + zfloat * a13 + a14
            o2 = yfloat * a22 + zfloat * a23 + a24
            o3 = yfloat * a32 + zfloat * a33 + a34
            xmin, xmax = _find_range_x(o1, o2, o3, a11, a21, a31, xb1, xb2, yb2, zb2)
            first_x = max(xmin, first_weighted_x)
            last_x = min(xmax, last_weighted_x)
            if last_x < first_x:
                continue
            if unit_moving_weight:
                for xindex in range(first_x, last_x + 1):
                    ref_w = np.float64(reference_weight[xindex, yindex, zindex])
                    if ref_w == 0.0:
                        continue
                    cx = o1 + float(xindex) * a11
                    cy = o2 + float(xindex) * a21
                    cz = o3 + float(xindex) * a31
                    if (
                        0.0 <= cx < moving_max_x
                        and 0.0 <= cy < moving_max_y
                        and 0.0 <= cz < moving_max_z
                    ):
                        value = _trilinear_flat_f64(moving_flat, nx_m, nxy_m, cx, cy, cz)
                        weight = ref_w
                        if cx < smoothx:
                            weight *= cx / smoothx
                        elif xb2 - cx < smoothx:
                            weight *= (xb2 - cx) / smoothx
                        if cy < smoothy:
                            weight *= cy / smoothy
                        elif yb2 - cy < smoothy:
                            weight *= (yb2 - cy) / smoothy
                        if cz < smoothz:
                            weight *= cz / smoothz
                        elif zb2 - cz < smoothz:
                            weight *= (zb2 - cz) / smoothz
                        if weight < 0.0:
                            weight = 0.0
                        bin_index = reference_bins[xindex, yindex, zindex]
                        weighted_value = weight * value
                        counts[bin_index] += weight
                        sums[bin_index] += weighted_value
                        square_sums[bin_index] += weighted_value * value
            else:
                for xindex in range(first_x, last_x + 1):
                    ref_w = np.float64(reference_weight[xindex, yindex, zindex])
                    if ref_w == 0.0:
                        continue
                    cx = o1 + float(xindex) * a11
                    cy = o2 + float(xindex) * a21
                    cz = o3 + float(xindex) * a31
                    if (
                        0.0 <= cx < moving_max_x
                        and 0.0 <= cy < moving_max_y
                        and 0.0 <= cz < moving_max_z
                    ):
                        value = _trilinear_flat_f64(moving_flat, nx_m, nxy_m, cx, cy, cz)
                        weight = (
                            _trilinear_flat_f64(
                                moving_weight_flat, nx_m, nxy_m, cx, cy, cz
                            )
                            * ref_w
                        )
                        if cx < smoothx:
                            weight *= cx / smoothx
                        elif xb2 - cx < smoothx:
                            weight *= (xb2 - cx) / smoothx
                        if cy < smoothy:
                            weight *= cy / smoothy
                        elif yb2 - cy < smoothy:
                            weight *= (yb2 - cy) / smoothy
                        if cz < smoothz:
                            weight *= cz / smoothz
                        elif zb2 - cz < smoothz:
                            weight *= (zb2 - cz) / smoothz
                        if weight < 0.0:
                            weight = 0.0
                        bin_index = reference_bins[xindex, yindex, zindex]
                        weighted_value = weight * value
                        counts[bin_index] += weight
                        sums[bin_index] += weighted_value
                        square_sums[bin_index] += weighted_value * value

    counts[bins - 1] += counts[bins]
    sums[bins - 1] += sums[bins]
    square_sums[bins - 1] += square_sums[bins]
    within_variance = 0.0
    total_sum = 0.0
    total_square_sum = 0.0
    total_count = 0.0
    variance = 0.0
    for bin_index in range(bins):
        count = counts[bin_index]
        if count > 2.0:
            total_count += count
            total_sum += sums[bin_index]
            total_square_sum += square_sums[bin_index]
            variance = (
                square_sums[bin_index] - sums[bin_index] * sums[bin_index] / count
            ) / (count - 1.0)
            within_variance += variance * count
    if total_count > 0.0:
        within_variance /= total_count
    if total_count > 1.0:
        variance = (total_square_sum - total_sum * total_sum / total_count) / (
            total_count - 1.0
        )
    if total_count <= 1.0 or variance <= 0.0:
        return 1.0
    return within_variance / variance


@njit(cache=True, nogil=True, parallel=True, fastmath=False)
def _weighted_correlation_ratio_many_kernel(
    reference: np.ndarray,
    moving_flat: np.ndarray,
    moving_weight_flat: np.ndarray,
    nx_m: int,
    ny_m: int,
    nz_m: int,
    reference_weight: np.ndarray,
    unit_moving_weight: bool,
    reference_first_x: np.ndarray,
    reference_last_x: np.ndarray,
    reference_bins: np.ndarray,
    voxel_mappings: np.ndarray,
    moving_voxel_sizes: np.ndarray,
    bins: int,
    smooth_size: float,
) -> np.ndarray:
    """Evaluate candidate correlation-ratio costs independently in parallel."""

    result = np.empty(voxel_mappings.shape[0], dtype=np.float64)
    for index in prange(voxel_mappings.shape[0]):
        result[index] = _weighted_correlation_ratio_kernel(
            reference,
            moving_flat,
            moving_weight_flat,
            nx_m,
            ny_m,
            nz_m,
            reference_weight,
            unit_moving_weight,
            reference_first_x,
            reference_last_x,
            reference_bins,
            voxel_mappings[index],
            moving_voxel_sizes,
            bins,
            smooth_size,
        )
    return result


@njit(cache=True, nogil=True, parallel=True, fastmath=False)
def _weighted_correlation_ratio_ordered_parallel_kernel(
    reference: np.ndarray,
    moving_flat: np.ndarray,
    moving_weight_flat: np.ndarray,
    nx_m: int,
    ny_m: int,
    nz_m: int,
    unit_moving_weight: bool,
    reference_first_x: np.ndarray,
    reference_last_x: np.ndarray,
    row_offsets: np.ndarray,
    active_x: np.ndarray,
    active_reference_weights: np.ndarray,
    active_reference_bins: np.ndarray,
    sampled_values: np.ndarray,
    sampled_weights: np.ndarray,
    voxel_mapping: np.ndarray,
    moving_voxel_sizes: np.ndarray,
    bins: int,
    smooth_size: float,
) -> float:
    """Compute interpolation in parallel, then reduce in deterministic z/y/x order."""

    xb1 = reference.shape[0] - 1
    yb1 = reference.shape[1] - 1
    zb1 = reference.shape[2] - 1
    xb2 = float(nx_m) - 1.0001
    yb2 = float(ny_m) - 1.0001
    zb2 = float(nz_m) - 1.0001
    nxy_m = nx_m * ny_m
    a11 = float(voxel_mapping[0, 0])
    a12 = float(voxel_mapping[0, 1])
    a13 = float(voxel_mapping[0, 2])
    a14 = float(voxel_mapping[0, 3])
    a21 = float(voxel_mapping[1, 0])
    a22 = float(voxel_mapping[1, 1])
    a23 = float(voxel_mapping[1, 2])
    a24 = float(voxel_mapping[1, 3])
    a31 = float(voxel_mapping[2, 0])
    a32 = float(voxel_mapping[2, 1])
    a33 = float(voxel_mapping[2, 2])
    a34 = float(voxel_mapping[2, 3])
    smoothx = smooth_size / float(moving_voxel_sizes[0])
    smoothy = smooth_size / float(moving_voxel_sizes[1])
    smoothz = smooth_size / float(moving_voxel_sizes[2])
    moving_max_x = nx_m - 1
    moving_max_y = ny_m - 1
    moving_max_z = nz_m - 1

    row_count = (yb1 + 1) * (zb1 + 1)
    for row_index in prange(row_count):
        zindex = row_index // (yb1 + 1)
        yindex = row_index - zindex * (yb1 + 1)
        first_weighted_x = reference_first_x[yindex, zindex]
        last_weighted_x = reference_last_x[yindex, zindex]
        if last_weighted_x < first_weighted_x:
            continue
        o1 = float(yindex) * a12 + float(zindex) * a13 + a14
        o2 = float(yindex) * a22 + float(zindex) * a23 + a24
        o3 = float(yindex) * a32 + float(zindex) * a33 + a34
        xmin, xmax = _find_range_x(o1, o2, o3, a11, a21, a31, xb1, xb2, yb2, zb2)
        first_x = max(xmin, first_weighted_x)
        last_x = min(xmax, last_weighted_x)
        if unit_moving_weight:
            for position in range(row_offsets[row_index], row_offsets[row_index + 1]):
                xindex = active_x[position]
                sampled_values[position] = 0.0
                sampled_weights[position] = 0.0
                if xindex < first_x or xindex > last_x:
                    continue
                cx = o1 + float(xindex) * a11
                cy = o2 + float(xindex) * a21
                cz = o3 + float(xindex) * a31
                if (
                    0.0 <= cx < moving_max_x
                    and 0.0 <= cy < moving_max_y
                    and 0.0 <= cz < moving_max_z
                ):
                    value = _trilinear_flat_f64(moving_flat, nx_m, nxy_m, cx, cy, cz)
                    weight = np.float64(active_reference_weights[position])
                    if cx < smoothx:
                        weight *= cx / smoothx
                    elif xb2 - cx < smoothx:
                        weight *= (xb2 - cx) / smoothx
                    if cy < smoothy:
                        weight *= cy / smoothy
                    elif yb2 - cy < smoothy:
                        weight *= (yb2 - cy) / smoothy
                    if cz < smoothz:
                        weight *= cz / smoothz
                    elif zb2 - cz < smoothz:
                        weight *= (zb2 - cz) / smoothz
                    if weight < 0.0:
                        weight = 0.0
                    sampled_values[position] = value
                    sampled_weights[position] = weight
        else:
            for position in range(row_offsets[row_index], row_offsets[row_index + 1]):
                xindex = active_x[position]
                sampled_values[position] = 0.0
                sampled_weights[position] = 0.0
                if xindex < first_x or xindex > last_x:
                    continue
                cx = o1 + float(xindex) * a11
                cy = o2 + float(xindex) * a21
                cz = o3 + float(xindex) * a31
                if (
                    0.0 <= cx < moving_max_x
                    and 0.0 <= cy < moving_max_y
                    and 0.0 <= cz < moving_max_z
                ):
                    value = _trilinear_flat_f64(moving_flat, nx_m, nxy_m, cx, cy, cz)
                    weight = (
                        _trilinear_flat_f64(
                            moving_weight_flat, nx_m, nxy_m, cx, cy, cz
                        )
                        * np.float64(active_reference_weights[position])
                    )
                    if cx < smoothx:
                        weight *= cx / smoothx
                    elif xb2 - cx < smoothx:
                        weight *= (xb2 - cx) / smoothx
                    if cy < smoothy:
                        weight *= cy / smoothy
                    elif yb2 - cy < smoothy:
                        weight *= (yb2 - cy) / smoothy
                    if cz < smoothz:
                        weight *= cz / smoothz
                    elif zb2 - cz < smoothz:
                        weight *= (zb2 - cz) / smoothz
                    if weight < 0.0:
                        weight = 0.0
                    sampled_values[position] = value
                    sampled_weights[position] = weight

    counts = np.zeros(bins + 1, dtype=np.float64)
    sums = np.zeros(bins + 1, dtype=np.float64)
    square_sums = np.zeros(bins + 1, dtype=np.float64)
    for position in range(active_x.size):
        weight = sampled_weights[position]
        value = sampled_values[position]
        bin_index = active_reference_bins[position]
        weighted_value = weight * value
        counts[bin_index] += weight
        sums[bin_index] += weighted_value
        square_sums[bin_index] += weighted_value * value

    counts[bins - 1] += counts[bins]
    sums[bins - 1] += sums[bins]
    square_sums[bins - 1] += square_sums[bins]
    within_variance = 0.0
    total_sum = 0.0
    total_square_sum = 0.0
    total_count = 0.0
    variance = 0.0
    for bin_index in range(bins):
        count = counts[bin_index]
        if count > 2.0:
            total_count += count
            total_sum += sums[bin_index]
            total_square_sum += square_sums[bin_index]
            variance = (
                square_sums[bin_index] - sums[bin_index] * sums[bin_index] / count
            ) / (count - 1.0)
            within_variance += variance * count
    if total_count > 0.0:
        within_variance /= total_count
    if total_count > 1.0:
        variance = (total_square_sum - total_sum * total_sum / total_count) / (
            total_count - 1.0
        )
    if total_count <= 1.0 or variance <= 0.0:
        return 1.0
    return within_variance / variance


@dataclass(frozen=True)
class FlirtWeightedMutualInformation:
    """Prepared FSL 6.0.4 fully weighted mutual-information evaluator."""

    reference: np.ndarray
    moving: np.ndarray
    reference_weight: np.ndarray
    moving_weight: np.ndarray
    reference_sampling: np.ndarray
    moving_sampling: np.ndarray
    bins: int = 256
    smooth_size: float = 1.0
    fuzzy_fraction: float = 0.5

    def __post_init__(self) -> None:
        reference = _float_volume(self.reference, "reference")
        moving = _float_volume(self.moving, "moving")
        reference_weight = _float_volume(self.reference_weight, "reference_weight")
        moving_weight = _float_volume(self.moving_weight, "moving_weight")
        if reference_weight.shape != reference.shape:
            raise ValueError("reference_weight must match reference")
        if moving_weight.shape != moving.shape:
            raise ValueError("moving_weight must match moving")
        if not isinstance(self.bins, (int, np.integer)) or self.bins < 2:
            raise ValueError("bins must be an integer of at least two")
        if not np.isfinite(self.smooth_size) or self.smooth_size <= 0:
            raise ValueError("smooth_size must be positive and finite")
        if not np.isfinite(self.fuzzy_fraction) or not 0 < self.fuzzy_fraction <= 0.5:
            raise ValueError("fuzzy_fraction must be in (0, 0.5]")
        reference_sampling = _finite_4x4(self.reference_sampling, "reference_sampling")
        moving_sampling = _finite_4x4(self.moving_sampling, "moving_sampling")
        moving_sizes = np.linalg.norm(moving_sampling[:3, :3], axis=0).astype(np.float64)
        reference_min = float(reference.min())
        reference_max = float(reference.max())
        if reference_max == reference_min:
            reference_max += 1.0
        scale = float(self.bins) / (reference_max - reference_min)
        offset = -reference_min * scale
        reference_bins = np.asarray(
            reference.astype(np.float64) * scale + offset, dtype=np.int32
        )
        np.clip(reference_bins, 0, self.bins - 1, out=reference_bins)
        moving_min = float(moving.min())
        moving_max = float(moving.max())
        if moving_max == moving_min:
            moving_max += 1.0
        object.__setattr__(self, "reference", reference)
        object.__setattr__(self, "moving", moving)
        object.__setattr__(self, "reference_weight", reference_weight)
        object.__setattr__(self, "moving_weight", moving_weight)
        object.__setattr__(self, "reference_sampling", reference_sampling)
        object.__setattr__(self, "moving_sampling", moving_sampling)
        object.__setattr__(self, "_inverse_moving_sampling", np.linalg.inv(moving_sampling))
        object.__setattr__(self, "_reference_bins", np.asfortranarray(reference_bins))
        object.__setattr__(self, "_moving_min", moving_min)
        object.__setattr__(self, "_moving_max", moving_max)
        object.__setattr__(self, "_moving_voxel_sizes", moving_sizes)
        first_x, last_x = _weight_x_ranges(reference_weight)
        object.__setattr__(self, "_reference_first_x", first_x)
        object.__setattr__(self, "_reference_last_x", last_x)
        object.__setattr__(self, "_moving_flat", moving.ravel(order="F"))
        object.__setattr__(self, "_moving_weight_flat", moving_weight.ravel(order="F"))
        object.__setattr__(
            self, "_unit_moving_weight", bool(np.all(moving_weight == 1.0))
        )

    def __call__(self, moving_to_reference: np.ndarray) -> float:
        """Return FSL's minimized cost for one scaled-mm affine matrix."""

        transform = _finite_4x4(moving_to_reference, "moving_to_reference")
        mapping = self._inverse_moving_sampling @ np.linalg.inv(transform) @ self.reference_sampling
        return float(
            _weighted_mi_kernel(
                self.reference,
                self._moving_flat,
                self._moving_weight_flat,
                self.moving.shape[0],
                self.moving.shape[1],
                self.moving.shape[2],
                self.reference_weight,
                self._unit_moving_weight,
                self._reference_first_x,
                self._reference_last_x,
                self._reference_bins,
                mapping,
                self._moving_min,
                self._moving_max,
                self._moving_voxel_sizes,
                int(self.bins),
                float(self.smooth_size),
                float(self.fuzzy_fraction),
            )
        )

    def evaluate_many(self, transforms: np.ndarray, workers: int = 8) -> np.ndarray:
        """Evaluate candidate matrices in input order using independent workers."""

        matrices = np.asarray(transforms, dtype=np.float64)
        if matrices.ndim != 3 or matrices.shape[1:] != (4, 4) or matrices.shape[0] == 0:
            raise ValueError("transforms must have shape (n, 4, 4) with n greater than zero")
        if not isinstance(workers, (int, np.integer)) or workers < 1:
            raise ValueError("workers must be a positive integer")
        if not np.all(np.isfinite(matrices)):
            raise ValueError("transform must be a finite 4x4 matrix")
        determinants = np.linalg.det(matrices[:, :3, :3])
        if np.any(np.abs(determinants) < 1e-12):
            raise ValueError("transform must be invertible")
        if len(matrices) == 1:
            return np.asarray([self(matrices[0])], dtype=np.float64)
        mappings = (
            self._inverse_moving_sampling
            @ np.linalg.inv(matrices)
            @ self.reference_sampling
        )
        with numba_threads(min(int(workers), len(matrices))):
            return _weighted_mi_many_kernel(
                self.reference,
                self._moving_flat,
                self._moving_weight_flat,
                self.moving.shape[0],
                self.moving.shape[1],
                self.moving.shape[2],
                self.reference_weight,
                self._unit_moving_weight,
                self._reference_first_x,
                self._reference_last_x,
                self._reference_bins,
                mappings,
                self._moving_min,
                self._moving_max,
                self._moving_voxel_sizes,
                int(self.bins),
                float(self.smooth_size),
                float(self.fuzzy_fraction),
            )


@dataclass(frozen=True)
class FlirtWeightedCorrelationRatio:
    """Prepared FSL 6.0.4 fully weighted correlation-ratio evaluator."""

    reference: np.ndarray
    moving: np.ndarray
    reference_weight: np.ndarray
    moving_weight: np.ndarray
    reference_sampling: np.ndarray
    moving_sampling: np.ndarray
    bins: int = 256
    smooth_size: float = 1.0

    def __post_init__(self) -> None:
        reference = _float_volume(self.reference, "reference")
        moving = _float_volume(self.moving, "moving")
        reference_weight = _float_volume(self.reference_weight, "reference_weight")
        moving_weight = _float_volume(self.moving_weight, "moving_weight")
        if reference_weight.shape != reference.shape:
            raise ValueError("reference_weight must match reference")
        if moving_weight.shape != moving.shape:
            raise ValueError("moving_weight must match moving")
        if not isinstance(self.bins, (int, np.integer)) or self.bins < 2:
            raise ValueError("bins must be an integer of at least two")
        if not np.isfinite(self.smooth_size) or self.smooth_size <= 0:
            raise ValueError("smooth_size must be positive and finite")
        reference_sampling = _finite_4x4(self.reference_sampling, "reference_sampling")
        moving_sampling = _finite_4x4(self.moving_sampling, "moving_sampling")
        moving_sizes = np.linalg.norm(moving_sampling[:3, :3], axis=0).astype(np.float64)
        reference_min = float(reference.min())
        reference_max = float(reference.max())
        if reference_max == reference_min:
            reference_max += 1.0
        scale = float(self.bins) / (reference_max - reference_min)
        offset = -reference_min * scale
        reference_bins = np.asarray(
            reference.astype(np.float64) * scale + offset, dtype=np.int32
        )
        np.clip(reference_bins, 0, self.bins - 1, out=reference_bins)
        object.__setattr__(self, "reference", reference)
        object.__setattr__(self, "moving", moving)
        object.__setattr__(self, "reference_weight", reference_weight)
        object.__setattr__(self, "moving_weight", moving_weight)
        object.__setattr__(self, "reference_sampling", reference_sampling)
        object.__setattr__(self, "moving_sampling", moving_sampling)
        object.__setattr__(self, "_inverse_moving_sampling", np.linalg.inv(moving_sampling))
        object.__setattr__(self, "_reference_bins", np.asfortranarray(reference_bins))
        object.__setattr__(self, "_moving_voxel_sizes", moving_sizes)
        first_x, last_x = _weight_x_ranges(reference_weight)
        object.__setattr__(self, "_reference_first_x", first_x)
        object.__setattr__(self, "_reference_last_x", last_x)
        object.__setattr__(self, "_moving_flat", moving.ravel(order="F"))
        object.__setattr__(self, "_moving_weight_flat", moving_weight.ravel(order="F"))
        # Build ordered weight workset lazily so FlirtBlockedCorrelationRatio avoids ~200 MiB allocation.
        object.__setattr__(self, "_ordered_workset_cache", None)
        object.__setattr__(self, "_parallel_workspace", local())
        object.__setattr__(
            self, "_unit_moving_weight", bool(np.all(moving_weight == 1.0))
        )

    def _ensure_ordered_workset(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        cached = self._ordered_workset_cache
        if cached is None:
            cached = _ordered_weight_workset(self.reference_weight, self._reference_bins)
            object.__setattr__(self, "_ordered_workset_cache", cached)
        return cached

    def __call__(self, moving_to_reference: np.ndarray) -> float:
        """Return FSL's minimized weighted correlation-ratio cost."""

        transform = _finite_4x4(moving_to_reference, "moving_to_reference")
        mapping = (
            self._inverse_moving_sampling
            @ np.linalg.inv(transform)
            @ self.reference_sampling
        )
        return float(
            _weighted_correlation_ratio_kernel(
                self.reference,
                self._moving_flat,
                self._moving_weight_flat,
                self.moving.shape[0],
                self.moving.shape[1],
                self.moving.shape[2],
                self.reference_weight,
                self._unit_moving_weight,
                self._reference_first_x,
                self._reference_last_x,
                self._reference_bins,
                mapping,
                self._moving_voxel_sizes,
                int(self.bins),
                float(self.smooth_size),
            )
        )

    def evaluate_ordered_parallel(self, moving_to_reference: np.ndarray) -> float:
        """Parallelize interpolation while retaining deterministic z/y/x reduction order."""

        transform = _finite_4x4(moving_to_reference, "moving_to_reference")
        mapping = (
            self._inverse_moving_sampling
            @ np.linalg.inv(transform)
            @ self.reference_sampling
        )
        row_offsets, active_x, active_weights, active_bins = self._ensure_ordered_workset()
        workspace = getattr(self._parallel_workspace, "arrays", None)
        if workspace is None or workspace[0].size != active_x.size:
            workspace = (
                np.empty(active_x.size, dtype=np.float64),
                np.empty(active_x.size, dtype=np.float64),
            )
            self._parallel_workspace.arrays = workspace
        return float(
            _weighted_correlation_ratio_ordered_parallel_kernel(
                self.reference,
                self._moving_flat,
                self._moving_weight_flat,
                self.moving.shape[0],
                self.moving.shape[1],
                self.moving.shape[2],
                self._unit_moving_weight,
                self._reference_first_x,
                self._reference_last_x,
                row_offsets,
                active_x,
                active_weights,
                active_bins,
                workspace[0],
                workspace[1],
                mapping,
                self._moving_voxel_sizes,
                int(self.bins),
                float(self.smooth_size),
            )
        )

    def evaluate_many(self, transforms: np.ndarray, workers: int = 8) -> np.ndarray:
        """Evaluate candidate matrices in input order using independent workers."""

        matrices = np.asarray(transforms, dtype=np.float64)
        if matrices.ndim != 3 or matrices.shape[1:] != (4, 4) or matrices.shape[0] == 0:
            raise ValueError("transforms must have shape (n, 4, 4) with n greater than zero")
        if not isinstance(workers, (int, np.integer)) or workers < 1:
            raise ValueError("workers must be a positive integer")
        validated = [_finite_4x4(matrix, "transform") for matrix in matrices]
        if len(validated) == 1:
            return np.asarray([self(validated[0])], dtype=np.float64)
        mappings = (
            self._inverse_moving_sampling
            @ np.linalg.inv(np.asarray(validated))
            @ self.reference_sampling
        )
        with numba_threads(min(int(workers), len(validated))):
            return _weighted_correlation_ratio_many_kernel(
                self.reference,
                self._moving_flat,
                self._moving_weight_flat,
                self.moving.shape[0],
                self.moving.shape[1],
                self.moving.shape[2],
                self.reference_weight,
                self._unit_moving_weight,
                self._reference_first_x,
                self._reference_last_x,
                self._reference_bins,
                mappings,
                self._moving_voxel_sizes,
                int(self.bins),
                float(self.smooth_size),
            )


@njit(cache=True, nogil=True, fastmath=False)
def _tile(
    moving_flat: np.ndarray,
    moving_weight_flat: np.ndarray,
    nx_m: int,
    ny_m: int,
    nz_m: int,
    unit_moving_weight: bool,
    reference_weight: np.ndarray,
    reference_first_x: np.ndarray,
    reference_last_x: np.ndarray,
    reference_bins: np.ndarray,
    voxel_mapping: np.ndarray,
    moving_voxel_sizes: np.ndarray,
    bins: int,
    smooth_size: float,
    row_start: int,
    row_end: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Accumulate one spatial tile with inlined flat FP64 trilinear sampling."""

    counts = np.zeros(bins + 1, dtype=np.float64)
    sums = np.zeros(bins + 1, dtype=np.float64)
    square_sums = np.zeros(bins + 1, dtype=np.float64)
    xb1 = reference_weight.shape[0] - 1
    yb1 = reference_weight.shape[1] - 1
    xb2 = float(nx_m) - 1.0001
    yb2 = float(ny_m) - 1.0001
    zb2 = float(nz_m) - 1.0001
    nxy_m = nx_m * ny_m
    a11, a12, a13, a14 = (
        float(voxel_mapping[0, 0]),
        float(voxel_mapping[0, 1]),
        float(voxel_mapping[0, 2]),
        float(voxel_mapping[0, 3]),
    )
    a21, a22, a23, a24 = (
        float(voxel_mapping[1, 0]),
        float(voxel_mapping[1, 1]),
        float(voxel_mapping[1, 2]),
        float(voxel_mapping[1, 3]),
    )
    a31, a32, a33, a34 = (
        float(voxel_mapping[2, 0]),
        float(voxel_mapping[2, 1]),
        float(voxel_mapping[2, 2]),
        float(voxel_mapping[2, 3]),
    )
    smoothx = float(smooth_size) / float(moving_voxel_sizes[0])
    smoothy = float(smooth_size) / float(moving_voxel_sizes[1])
    smoothz = float(smooth_size) / float(moving_voxel_sizes[2])
    moving_max_x = nx_m - 1
    moving_max_y = ny_m - 1
    moving_max_z = nz_m - 1

    for row in range(row_start, row_end):
        zindex = row // (yb1 + 1)
        yindex = row - zindex * (yb1 + 1)
        first_weighted_x = reference_first_x[yindex, zindex]
        last_weighted_x = reference_last_x[yindex, zindex]
        if last_weighted_x < first_weighted_x:
            continue
        o1 = yindex * a12 + zindex * a13 + a14
        o2 = yindex * a22 + zindex * a23 + a24
        o3 = yindex * a32 + zindex * a33 + a34
        xmin, xmax = _find_range_x(o1, o2, o3, a11, a21, a31, xb1, xb2, yb2, zb2)
        first_x = xmin if xmin > first_weighted_x else first_weighted_x
        last_x = xmax if xmax < last_weighted_x else last_weighted_x
        if last_x < first_x:
            continue
        if unit_moving_weight:
            for xindex in range(first_x, last_x + 1):
                ref_weight = np.float64(reference_weight[xindex, yindex, zindex])
                if ref_weight == 0.0:
                    continue
                cx = o1 + xindex * a11
                cy = o2 + xindex * a21
                cz = o3 + xindex * a31
                if (
                    0.0 <= cx < moving_max_x
                    and 0.0 <= cy < moving_max_y
                    and 0.0 <= cz < moving_max_z
                ):
                    value = _trilinear_flat_f64(moving_flat, nx_m, nxy_m, cx, cy, cz)
                    weight = ref_weight
                    if cx < smoothx:
                        weight *= cx / smoothx
                    elif xb2 - cx < smoothx:
                        weight *= (xb2 - cx) / smoothx
                    if cy < smoothy:
                        weight *= cy / smoothy
                    elif yb2 - cy < smoothy:
                        weight *= (yb2 - cy) / smoothy
                    if cz < smoothz:
                        weight *= cz / smoothz
                    elif zb2 - cz < smoothz:
                        weight *= (zb2 - cz) / smoothz
                    if weight < 0.0:
                        weight = 0.0
                    bin_index = reference_bins[xindex, yindex, zindex]
                    weighted_value = weight * value
                    counts[bin_index] += weight
                    sums[bin_index] += weighted_value
                    square_sums[bin_index] += weighted_value * value
        else:
            for xindex in range(first_x, last_x + 1):
                ref_weight = np.float64(reference_weight[xindex, yindex, zindex])
                if ref_weight == 0.0:
                    continue
                cx = o1 + xindex * a11
                cy = o2 + xindex * a21
                cz = o3 + xindex * a31
                if (
                    0.0 <= cx < moving_max_x
                    and 0.0 <= cy < moving_max_y
                    and 0.0 <= cz < moving_max_z
                ):
                    value = _trilinear_flat_f64(moving_flat, nx_m, nxy_m, cx, cy, cz)
                    weight = (
                        _trilinear_flat_f64(
                            moving_weight_flat, nx_m, nxy_m, cx, cy, cz
                        )
                        * ref_weight
                    )
                    if cx < smoothx:
                        weight *= cx / smoothx
                    elif xb2 - cx < smoothx:
                        weight *= (xb2 - cx) / smoothx
                    if cy < smoothy:
                        weight *= cy / smoothy
                    elif yb2 - cy < smoothy:
                        weight *= (yb2 - cy) / smoothy
                    if cz < smoothz:
                        weight *= cz / smoothz
                    elif zb2 - cz < smoothz:
                        weight *= (zb2 - cz) / smoothz
                    if weight < 0.0:
                        weight = 0.0
                    bin_index = reference_bins[xindex, yindex, zindex]
                    weighted_value = weight * value
                    counts[bin_index] += weight
                    sums[bin_index] += weighted_value
                    square_sums[bin_index] += weighted_value * value

    return counts, sums, square_sums


@njit(cache=True, nogil=True, fastmath=False)
def _finish(
    counts: np.ndarray,
    sums: np.ndarray,
    square_sums: np.ndarray,
    bins: int,
) -> float:
    """Merge histogram bins in deterministic order and return correlation ratio."""

    counts[bins - 1] += counts[bins]
    sums[bins - 1] += sums[bins]
    square_sums[bins - 1] += square_sums[bins]
    total_count = 0.0
    total_sum = 0.0
    total_square = 0.0
    within = 0.0
    variance = 0.0
    for b in range(bins):
        count = counts[b]
        if count > 2.0:
            total_count += count
            total_sum += sums[b]
            total_square += square_sums[b]
            variance = (square_sums[b] - sums[b] * sums[b] / count) / (count - 1.0)
            within += variance * count
    if total_count > 0.0:
        within /= total_count
    if total_count > 1.0:
        variance = (total_square - total_sum * total_sum / total_count) / (
            total_count - 1.0
        )
    if total_count <= 1.0 or variance <= 0.0:
        return 1.0
    return within / variance


@njit(cache=True, nogil=True, parallel=True, fastmath=False)
def _many(
    moving_flat: np.ndarray,
    moving_weight_flat: np.ndarray,
    nx_m: int,
    ny_m: int,
    nz_m: int,
    unit_moving_weight: bool,
    reference_weight: np.ndarray,
    first_x: np.ndarray,
    last_x: np.ndarray,
    reference_bins: np.ndarray,
    mappings: np.ndarray,
    sizes: np.ndarray,
    bins: int,
    smooth_size: float,
    tiles: int,
) -> np.ndarray:
    """Evaluate tiled candidate histograms independently and reduce deterministically."""

    rows = reference_weight.shape[1] * reference_weight.shape[2]
    hist = np.empty((mappings.shape[0], tiles, 3, bins + 1), dtype=np.float64)
    for task in prange(mappings.shape[0] * tiles):
        matrix = task // tiles
        tile = task % tiles
        counts, sums, squares = _tile(
            moving_flat,
            moving_weight_flat,
            nx_m,
            ny_m,
            nz_m,
            unit_moving_weight,
            reference_weight,
            first_x,
            last_x,
            reference_bins,
            mappings[matrix],
            sizes,
            bins,
            smooth_size,
            rows * tile // tiles,
            rows * (tile + 1) // tiles,
        )
        hist[matrix, tile, 0] = counts
        hist[matrix, tile, 1] = sums
        hist[matrix, tile, 2] = squares
    result = np.empty(mappings.shape[0], dtype=np.float64)
    for matrix in range(mappings.shape[0]):
        counts = np.zeros(bins + 1, dtype=np.float64)
        sums = np.zeros(bins + 1, dtype=np.float64)
        squares = np.zeros(bins + 1, dtype=np.float64)
        for tile in range(tiles):
            counts += hist[matrix, tile, 0]
            sums += hist[matrix, tile, 1]
            squares += hist[matrix, tile, 2]
        result[matrix] = _finish(counts, sums, squares, bins)
    return result


class FlirtBlockedCorrelationRatio(FlirtWeightedCorrelationRatio):
    """Evaluate correlation ratio with adaptive spatial tiling and FP64 statistics."""

    def evaluate_many(self, transforms: np.ndarray, workers: int = 8) -> np.ndarray:
        """Evaluate candidate transforms with thread-safe Numba worker control."""

        matrices = np.asarray(transforms, dtype=np.float64)
        if matrices.ndim != 3 or matrices.shape[1:] != (4, 4) or not len(matrices):
            raise ValueError(
                "transforms must have shape (n, 4, 4) with n greater than zero"
            )
        if not isinstance(workers, (int, np.integer)) or workers < 1:
            raise ValueError("workers must be a positive integer")
        validated = np.asarray([_finite_4x4(matrix, "transform") for matrix in matrices])
        mappings = (
            self._inverse_moving_sampling
            @ np.linalg.inv(validated)
            @ self.reference_sampling
        )
        # Fill available workers even for small batches (e.g. len(matrices) == 2).
        tiles = max(1, min(8, (int(workers) + len(matrices) - 1) // len(matrices)))
        with numba_threads(min(int(workers), len(matrices) * tiles)):
            return _many(
                self._moving_flat,
                self._moving_weight_flat,
                self.moving.shape[0],
                self.moving.shape[1],
                self.moving.shape[2],
                self._unit_moving_weight,
                self.reference_weight,
                self._reference_first_x,
                self._reference_last_x,
                self._reference_bins,
                mappings,
                self._moving_voxel_sizes,
                int(self.bins),
                float(self.smooth_size),
                tiles,
            )

    def __call__(
        self, moving_to_reference: np.ndarray, *, workers: int | None = None
    ) -> float:
        """Evaluate a single candidate with the same FP64 blocked reduction."""

        matrix = _finite_4x4(moving_to_reference, "moving_to_reference")
        active_workers = get_num_threads() if workers is None else int(workers)
        return float(self.evaluate_many(matrix[None], workers=active_workers)[0])

    def evaluate_ordered_parallel(
        self, moving_to_reference: np.ndarray, *, workers: int | None = None
    ) -> float:
        """Compatibility entry point using the deterministic blocked reduction."""

        return self(moving_to_reference, workers=workers)
