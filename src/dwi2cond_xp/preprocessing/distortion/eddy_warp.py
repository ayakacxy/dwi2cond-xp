"""Eddy-current field models, spline resampling, scan/model transforms, and parameter derivatives."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit, prange

from .topup import (
    _cubic_derivative_weight,
    _cubic_weight,
    _fsl_periodic_cubic_coefficients,
    _topup_movement_matrix,
)


def _validate_eddy_readout_seconds(readout_seconds: float) -> float:
    """Validate the closed readout-time interval accepted by FSL EDDY."""

    value = float(readout_seconds)
    if not np.isfinite(value) or value < 0.01 or value > 0.2:
        raise ValueError("readout seconds must be finite and within [0.01, 0.2]")
    return value


@dataclass(frozen=True)
class EddyTransformResult:
    """Hold one FSL model-to-scan transform and its reusable derivatives."""

    values: np.ndarray
    mask: np.ndarray
    jacobian: np.ndarray
    coordinates: np.ndarray
    spatial_gradient: np.ndarray


@dataclass(frozen=True)
class PreparedEddySusceptibilityField:
    """Hold a TOPUP field and its reusable mirror-spline coefficients."""

    values_hz: np.ndarray
    interpolation_coefficients: np.ndarray


@dataclass(frozen=True)
class EddyDerivativeResult:
    """Hold one base transform and FSL's 15 volume-to-volume derivatives."""

    base: EddyTransformResult
    derivatives: np.ndarray


@njit(cache=True, parallel=True, nogil=True)
def _coordinate_gradient_dot_fsl_order(
    coordinate_difference: np.ndarray, spatial_gradient: np.ndarray
) -> np.ndarray:
    """Apply ``ImageCoordinates::operator*`` with float z/y/x storage."""

    nx, ny, nz, _components = coordinate_difference.shape
    result = np.empty((nx, ny, nz), dtype=np.float32)
    for z in prange(nz):
        for y in range(ny):
            for x in range(nx):
                value = np.float32(
                    coordinate_difference[x, y, z, 0] * spatial_gradient[x, y, z, 0]
                    + coordinate_difference[x, y, z, 1] * spatial_gradient[x, y, z, 1]
                )
                result[x, y, z] = np.float32(
                    value
                    + coordinate_difference[x, y, z, 2] * spatial_gradient[x, y, z, 2]
                )
    return result



@njit(cache=True, parallel=True, nogil=True)
def _quadratic_eddy_field_fsl_order(
    shape: tuple[int, int, int],
    voxel_sizes_mm: np.ndarray,
    coefficients: np.ndarray,
) -> np.ndarray:
    """Evaluate and store FSL's quadratic field one float voxel at a time."""

    nx, ny, nz = shape
    result = np.empty(shape, dtype=np.float32)
    offset = np.float32(coefficients[9]) if coefficients.size == 10 else np.float32(0.0)
    for k in prange(nz):
        z = voxel_sizes_mm[2] * (k - (nz - 1) / 2.0)
        z_component = coefficients[2] * z
        z_squared_component = coefficients[5] * z * z
        for j in range(ny):
            y = voxel_sizes_mm[1] * (j - (ny - 1) / 2.0)
            y_component = coefficients[1] * y
            y_squared_component = coefficients[4] * y * y
            yz_component = coefficients[8] * y * z
            for i in range(nx):
                x = voxel_sizes_mm[0] * (i - (nx - 1) / 2.0)
                x_component = coefficients[0] * x
                x_squared_component = coefficients[3] * x * x
                xy_component = coefficients[6] * x * y
                xz_component = coefficients[7] * x * z
                total = x_component + y_component
                total += z_component
                total += x_squared_component
                total += y_squared_component
                total += z_squared_component
                total += xy_component
                total += xz_component
                total += yz_component
                result[i, j, k] = np.float32(np.float64(offset) + total)
    return result


def quadratic_eddy_field(
    shape: tuple[int, int, int],
    voxel_sizes_mm: tuple[float, float, float],
    parameters: np.ndarray,
) -> np.ndarray:
    """Evaluate FSL's quadratic EC field in physical centered coordinates."""

    if len(shape) != 3 or any(size < 1 for size in shape):
        raise ValueError("shape must contain three positive dimensions")
    voxel_sizes = np.asarray(voxel_sizes_mm, dtype=np.float64)
    if (
        voxel_sizes.shape != (3,)
        or not np.all(np.isfinite(voxel_sizes))
        or np.any(voxel_sizes <= 0.0)
    ):
        raise ValueError("voxel_sizes_mm must contain three positive finite values")
    coefficients = np.asarray(parameters, dtype=np.float64)
    if coefficients.shape not in ((9,), (10,)) or not np.all(np.isfinite(coefficients)):
        raise ValueError("quadratic EC parameters must contain 9 or 10 finite values")
    return _quadratic_eddy_field_fsl_order(shape, voxel_sizes, coefficients)


@njit(cache=True, parallel=True, nogil=True)
def _invert_displacement_lines(
    forward: np.ndarray, input_mask: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Invert PE-first displacement lines with FSL's linear crossing formula."""

    line_length, second_size, third_size = forward.shape
    inverse = np.empty_like(forward)
    output_mask = np.zeros(forward.shape, dtype=np.uint8)
    sentinel = np.finfo(np.float32).max
    for line in prange(second_size * third_size):
        second = line // third_size
        third = line - second * third_size
        previous = 0
        for output_index in range(line_length):
            source_index = previous
            while (
                source_index < line_length
                and forward[source_index, second, third] + source_index < output_index
            ):
                source_index += 1
            if source_index > 0 and source_index < line_length:
                lower = float(forward[source_index - 1, second, third])
                upper = float(forward[source_index, second, third])
                inverse[output_index, second, third] = np.float32(
                    float(source_index - output_index)
                    - 1.0
                    + (float(output_index + 1 - source_index) - lower)
                    / (upper + 1.0 - lower)
                )
                output_mask[output_index, second, third] = input_mask[
                    source_index - 1, second, third
                ]
            else:
                inverse[output_index, second, third] = sentinel
            previous = max(0, source_index - 1)
        source_index = 0
        while (
            source_index < line_length - 1
            and inverse[source_index, second, third] == sentinel
        ):
            source_index += 1
        while source_index > 0:
            inverse[source_index - 1, second, third] = inverse[
                source_index, second, third
            ]
            source_index -= 1
        source_index = line_length - 1
        while source_index > 0 and inverse[source_index, second, third] == sentinel:
            source_index -= 1
        while source_index < line_length - 1:
            inverse[source_index + 1, second, third] = inverse[
                source_index, second, third
            ]
            source_index += 1
    return inverse, output_mask


def invert_eddy_displacement(
    forward_displacement_voxels: np.ndarray,
    phase_encoding_axis: int,
    input_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Reproduce FSL ``Invert1DDisplacementField`` for one PE axis."""

    forward = np.asarray(forward_displacement_voxels, dtype=np.float32)
    mask = np.asarray(input_mask, dtype=np.uint8)
    if forward.ndim != 3 or mask.shape != forward.shape:
        raise ValueError("forward displacement and mask must share a 3D grid")
    if phase_encoding_axis not in (0, 1, 2):
        raise ValueError("phase_encoding_axis must be 0, 1, or 2")
    if not np.all(np.isfinite(forward)):
        raise ValueError("forward displacement must be finite")
    forward_pe = np.ascontiguousarray(np.moveaxis(forward, phase_encoding_axis, 0))
    mask_pe = np.ascontiguousarray(np.moveaxis(mask, phase_encoding_axis, 0))
    inverse_pe, output_mask_pe = _invert_displacement_lines(forward_pe, mask_pe)
    return (
        np.moveaxis(inverse_pe, 0, phase_encoding_axis),
        np.moveaxis(output_mask_pe, 0, phase_encoding_axis),
    )


@njit(cache=True, parallel=True, nogil=True)
def _mirror_cubic_deconvolve_lines(values: np.ndarray) -> np.ndarray:
    """Run one axis of FSL Splinterpolator's float coefficient sweep."""

    line_length, second_size, third_size = values.shape
    output = values.copy()
    if line_length == 1:
        return output
    pole = np.sqrt(3.0) - 2.0
    precision = 1.0e-8
    sweep_count = int(np.log(precision) / np.log(abs(pole)) + 1.5)
    sweep_count = min(sweep_count, line_length)
    for line_index in prange(second_size * third_size):
        second = line_index // third_size
        third = line_index - second * third_size
        coefficients = np.empty(line_length, dtype=np.float64)
        for index in range(line_length):
            coefficients[index] = values[index, second, third]
        original_last = coefficients[-1]
        initial = coefficients[0]
        power = pole
        for index in range(1, sweep_count):
            initial += power * coefficients[index]
            power *= pole
        coefficients[0] = initial
        for index in range(1, line_length):
            coefficients[index] += pole * coefficients[index - 1]
        coefficients[-1] = (
            -pole / (1.0 - pole * pole) * (2.0 * coefficients[-1] - original_last)
        )
        for index in range(line_length - 2, -1, -1):
            coefficients[index] = pole * (coefficients[index + 1] - coefficients[index])
        for index in range(line_length):
            output[index, second, third] = np.float32(coefficients[index] * 6.0)
    return output


@njit(cache=True, parallel=True, nogil=True)
def _mirror_cubic_derivative_from_coefficients(
    coefficients: np.ndarray, axis: int
) -> np.ndarray:
    """Evaluate FSL's integer-grid 3D derivative from float coefficients."""

    nx, ny, nz = coefficients.shape
    derivative = np.empty(coefficients.shape, dtype=np.float32)
    weights = (0.166666666666667, 0.666666666666667, 0.166666666666667)
    derivative_weights = (-0.5, 0.0, 0.5)
    for z in prange(nz):
        for y in range(ny):
            for x in range(nx):
                value = 0.0
                for offset_z in range(3):
                    index_z = z - 1 + offset_z
                    if index_z < 0:
                        index_z = 0
                    elif index_z >= nz:
                        index_z = nz - 1
                    weight_z = weights[offset_z]
                    derivative_weight_one = (
                        derivative_weights[offset_z] if axis == 2 else weight_z
                    )
                    for offset_y in range(3):
                        index_y = y - 1 + offset_y
                        if index_y < 0:
                            index_y = 0
                        elif index_y >= ny:
                            index_y = ny - 1
                        weight_y = weights[offset_y]
                        derivative_weight_y = derivative_weights[offset_y]
                        derivative_weight_two = derivative_weight_one * (
                            derivative_weight_y if axis == 1 else weight_y
                        )
                        for offset_x in range(3):
                            index_x = x - 1 + offset_x
                            if index_x < 0:
                                index_x = 0
                            elif index_x >= nx:
                                index_x = nx - 1
                            weight_x = weights[offset_x]
                            derivative_weight_x = derivative_weights[offset_x]
                            coefficient = float(coefficients[index_x, index_y, index_z])
                            if axis == 0:
                                add = (
                                    coefficient
                                    * derivative_weight_x
                                    * derivative_weight_two
                                )
                            else:
                                add = coefficient * weight_x * derivative_weight_two
                            value += add
                derivative[x, y, z] = np.float32(value)
    return derivative


def _mirror_cubic_grid_derivative(values: np.ndarray, axis: int) -> np.ndarray:
    """Evaluate FSL's mirror cubic derivative at every integer grid point."""

    coefficients = np.ascontiguousarray(values, dtype=np.float32)
    for coefficient_axis in range(3):
        moved = np.ascontiguousarray(np.moveaxis(coefficients, coefficient_axis, 0))
        coefficients = np.ascontiguousarray(
            np.moveaxis(_mirror_cubic_deconvolve_lines(moved), 0, coefficient_axis)
        )
    return _mirror_cubic_derivative_from_coefficients(coefficients, axis)


def _fsl_zeropad_cubic_coefficients(values: np.ndarray) -> np.ndarray:
    """Create NEWIMAGE cubic coefficients for the default zero extrapolation."""

    coefficients = np.ascontiguousarray(values, dtype=np.float32)
    for coefficient_axis in range(3):
        moved = np.ascontiguousarray(
            np.moveaxis(coefficients, coefficient_axis, 0)
        )
        coefficients = np.ascontiguousarray(
            np.moveaxis(
                _mirror_cubic_deconvolve_lines(moved), 0, coefficient_axis
            )
        )
    return coefficients


def prepare_eddy_susceptibility_field(
    field_hz: np.ndarray,
) -> PreparedEddySusceptibilityField:
    """Prepare one TOPUP field for repeated EDDY transforms."""

    values = np.asarray(field_hz, dtype=np.float32)
    if values.ndim != 3 or not np.all(np.isfinite(values)):
        raise ValueError("susceptibility field must be a finite 3D array")
    values = np.ascontiguousarray(values)
    return PreparedEddySusceptibilityField(
        values, _fsl_zeropad_cubic_coefficients(values)
    )


def _prepared_eddy_susceptibility_field(
    field: np.ndarray | PreparedEddySusceptibilityField | None,
    shape: tuple[int, int, int],
) -> PreparedEddySusceptibilityField | None:
    """Validate or prepare an optional EDDY susceptibility field."""

    if field is None:
        return None
    prepared = (
        field
        if isinstance(field, PreparedEddySusceptibilityField)
        else prepare_eddy_susceptibility_field(field)
    )
    if prepared.values_hz.shape != shape:
        raise ValueError("susceptibility field must match the scan grid")
    return prepared


@njit(cache=True, parallel=True, nogil=True)
def _sample_fsl_zeropad_cubic_translation(
    coefficients: np.ndarray,
    joint_mask: np.ndarray,
    translation_voxels: float,
    axis: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply NEWIMAGE spline/linear affine translation with zero extrapolation."""

    nx, ny, nz = coefficients.shape
    output = np.zeros(coefficients.shape, dtype=np.float32)
    output_mask = np.zeros(coefficients.shape, dtype=np.float32)
    for z in prange(nz):
        for y in range(ny):
            for x in range(nx):
                coordinate_x = float(x)
                coordinate_y = float(y)
                coordinate_z = float(z)
                if axis == 0:
                    coordinate_x -= translation_voxels
                elif axis == 1:
                    coordinate_y -= translation_voxels
                else:
                    coordinate_z -= translation_voxels
                if (
                    coordinate_x < 0.0
                    or coordinate_x > nx - 1
                    or coordinate_y < 0.0
                    or coordinate_y > ny - 1
                    or coordinate_z < 0.0
                    or coordinate_z > nz - 1
                ):
                    continue
                rounded_x = int(coordinate_x + 0.5)
                rounded_y = int(coordinate_y + 0.5)
                rounded_z = int(coordinate_z + 0.5)
                start_x = rounded_x - (1 if rounded_x < coordinate_x else 2)
                start_y = rounded_y - (1 if rounded_y < coordinate_y else 2)
                start_z = rounded_z - (1 if rounded_z < coordinate_z else 2)
                value = 0.0
                for offset_z in range(4):
                    index_z = start_z + offset_z
                    weight_z = _cubic_weight(coordinate_z - index_z)
                    if index_z < 0:
                        index_z = -1 - index_z
                    elif index_z >= nz:
                        index_z = 2 * nz - 1 - index_z
                    for offset_y in range(4):
                        index_y = start_y + offset_y
                        weight_y = _cubic_weight(coordinate_y - index_y)
                        if index_y < 0:
                            index_y = -1 - index_y
                        elif index_y >= ny:
                            index_y = 2 * ny - 1 - index_y
                        weight_zy = weight_z * weight_y
                        for offset_x in range(4):
                            index_x = start_x + offset_x
                            weight_x = _cubic_weight(coordinate_x - index_x)
                            if index_x < 0:
                                index_x = -1 - index_x
                            elif index_x >= nx:
                                index_x = 2 * nx - 1 - index_x
                            value += (
                                coefficients[index_x, index_y, index_z]
                                * weight_x
                                * weight_zy
                            )
                output[x, y, z] = np.float32(value)
                if axis == 0:
                    low = int(np.floor(coordinate_x))
                    high = min(low + 1, nx - 1)
                    remainder = coordinate_x - float(low)
                    output_mask[x, y, z] = np.float32(
                        float(joint_mask[low, y, z]) * (1.0 - remainder)
                        + float(joint_mask[high, y, z]) * remainder
                    )
                else:
                    low = int(np.floor(coordinate_y))
                    high = min(low + 1, ny - 1)
                    remainder = coordinate_y - float(low)
                    output_mask[x, y, z] = np.float32(
                        float(joint_mask[x, low, z]) * (1.0 - remainder)
                        + float(joint_mask[x, high, z]) * remainder
                    )
    return output, output_mask


@njit(cache=True, parallel=True, nogil=True, fastmath=False)
def _sample_fsl_zeropad_cubic_affine(
    coefficients: np.ndarray,
    joint_mask: np.ndarray,
    pull_matrix: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply NEWIMAGE spline/linear affine sampling using separable 1D weights."""

    nx, ny, nz = coefficients.shape
    output = np.zeros(coefficients.shape, dtype=np.float32)
    output_mask = np.zeros(coefficients.shape, dtype=np.float32)
    m00, m01, m02, m03 = float(pull_matrix[0, 0]), float(pull_matrix[0, 1]), float(pull_matrix[0, 2]), float(pull_matrix[0, 3])
    m10, m11, m12, m13 = float(pull_matrix[1, 0]), float(pull_matrix[1, 1]), float(pull_matrix[1, 2]), float(pull_matrix[1, 3])
    m20, m21, m22, m23 = float(pull_matrix[2, 0]), float(pull_matrix[2, 1]), float(pull_matrix[2, 2]), float(pull_matrix[2, 3])
    tol = 1.0e-8
    for z in prange(nz):
        wx = np.empty(4, dtype=np.float64)
        wy = np.empty(4, dtype=np.float64)
        wz = np.empty(4, dtype=np.float64)
        ix = np.empty(4, dtype=np.int64)
        iy = np.empty(4, dtype=np.int64)
        iz = np.empty(4, dtype=np.int64)
        fz = float(z)
        for x in range(nx):
            fx = float(x)
            base_x = m00 * fx + m02 * fz + m03
            base_y = m10 * fx + m12 * fz + m13
            base_z = m20 * fx + m22 * fz + m23
            for y in range(ny):
                fy = float(y)
                coordinate_x = base_x + m01 * fy
                coordinate_y = base_y + m11 * fy
                coordinate_z = base_z + m21 * fy
                coordinate_valid = (
                    -tol <= coordinate_x <= (nx - 1) + tol
                    and -tol <= coordinate_y <= (ny - 1) + tol
                    and -tol <= coordinate_z <= (nz - 1) + tol
                )
                rounded_x = int(coordinate_x + 0.5)
                rounded_y = int(coordinate_y + 0.5)
                rounded_z = int(coordinate_z + 0.5)
                start_x = rounded_x - (1 if rounded_x < coordinate_x else 2)
                start_y = rounded_y - (1 if rounded_y < coordinate_y else 2)
                start_z = rounded_z - (1 if rounded_z < coordinate_z else 2)
                for k in range(4):
                    tx = start_x + k
                    wx[k] = _cubic_weight(coordinate_x - tx)
                    tx %= 2 * nx
                    ix[k] = 2 * nx - 1 - tx if tx >= nx else tx
                    ty = start_y + k
                    wy[k] = _cubic_weight(coordinate_y - ty)
                    ty %= 2 * ny
                    iy[k] = 2 * ny - 1 - ty if ty >= ny else ty
                    tz = start_z + k
                    wz[k] = _cubic_weight(coordinate_z - tz)
                    tz %= 2 * nz
                    iz[k] = 2 * nz - 1 - tz if tz >= nz else tz
                value = 0.0
                for oz in range(4):
                    kz = iz[oz]
                    vz = 0.0
                    for oy in range(4):
                        ky = iy[oy]
                        vy = 0.0
                        for ox in range(4):
                            vy += float(coefficients[ix[ox], ky, kz]) * wx[ox]
                        vz += vy * wy[oy]
                    value += vz * wz[oz]
                output[x, y, z] = np.float32(value)
                mask_coordinate_x = min(max(coordinate_x, 0.0), float(nx - 1))
                mask_coordinate_y = min(max(coordinate_y, 0.0), float(ny - 1))
                mask_coordinate_z = min(max(coordinate_z, 0.0), float(nz - 1))
                low_x = int(np.floor(mask_coordinate_x))
                low_y = int(np.floor(mask_coordinate_y))
                low_z = int(np.floor(mask_coordinate_z))
                high_x = min(low_x + 1, nx - 1)
                high_y = min(low_y + 1, ny - 1)
                high_z = min(low_z + 1, nz - 1)
                rx = mask_coordinate_x - float(low_x)
                ry = mask_coordinate_y - float(low_y)
                rz = mask_coordinate_z - float(low_z)
                omx = 1.0 - rx
                omy = 1.0 - ry
                low_xy = (
                    float(joint_mask[low_x, low_y, low_z]) * omx
                    + float(joint_mask[high_x, low_y, low_z]) * rx
                )
                high_xy = (
                    float(joint_mask[low_x, high_y, low_z]) * omx
                    + float(joint_mask[high_x, high_y, low_z]) * rx
                )
                low_xyz = low_xy * omy + high_xy * ry
                low_xy = (
                    float(joint_mask[low_x, low_y, high_z]) * omx
                    + float(joint_mask[high_x, low_y, high_z]) * rx
                )
                high_xy = (
                    float(joint_mask[low_x, high_y, high_z]) * omx
                    + float(joint_mask[high_x, high_y, high_z]) * rx
                )
                high_xyz = low_xy * omy + high_xy * ry
                output_mask[x, y, z] = np.float32(
                    (low_xyz * (1.0 - rz) + high_xyz * rz)
                    if coordinate_valid
                    else 0.0
                )
    return output, output_mask


@njit(cache=True, parallel=True, nogil=True, fastmath=False)
def _sample_eddy_cubic_warp_fsl_order(
    coefficients: np.ndarray,
    displacement_mm: np.ndarray,
    phase_encoding_axis: int,
    affine_to_mm: np.ndarray,
    mm_to_source_voxels: np.ndarray,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Warp using precomputed 1D cubic B-spline weights (12 evals vs 84) in float64."""

    source_nx, source_ny, source_nz = coefficients.shape
    nx, ny, nz = displacement_mm.shape
    a00, a01, a02, a03 = affine_to_mm[0, 0], affine_to_mm[0, 1], affine_to_mm[0, 2], affine_to_mm[0, 3]
    a10, a11, a12, a13 = affine_to_mm[1, 0], affine_to_mm[1, 1], affine_to_mm[1, 2], affine_to_mm[1, 3]
    a20, a21, a22, a23 = affine_to_mm[2, 0], affine_to_mm[2, 1], affine_to_mm[2, 2], affine_to_mm[2, 3]
    s00, s01, s02, s03 = mm_to_source_voxels[0, 0], mm_to_source_voxels[0, 1], mm_to_source_voxels[0, 2], mm_to_source_voxels[0, 3]
    s10, s11, s12, s13 = mm_to_source_voxels[1, 0], mm_to_source_voxels[1, 1], mm_to_source_voxels[1, 2], mm_to_source_voxels[1, 3]
    s20, s21, s22, s23 = mm_to_source_voxels[2, 0], mm_to_source_voxels[2, 1], mm_to_source_voxels[2, 2], mm_to_source_voxels[2, 3]
    values = np.empty((nx, ny, nz), dtype=np.float32)
    derivative_x = np.empty_like(values)
    derivative_y = np.empty_like(values)
    derivative_z = np.empty_like(values)
    mask = np.empty((nx, ny, nz), dtype=np.uint8)
    coordinates = np.empty((nx, ny, nz, 3), dtype=np.float32)
    for z in prange(nz):
        wx = np.empty(4, dtype=np.float64)
        dwx = np.empty(4, dtype=np.float64)
        wy = np.empty(4, dtype=np.float64)
        dwy = np.empty(4, dtype=np.float64)
        wz = np.empty(4, dtype=np.float64)
        dwz = np.empty(4, dtype=np.float64)
        ix = np.empty(4, dtype=np.int64)
        iy = np.empty(4, dtype=np.int64)
        iz = np.empty(4, dtype=np.int64)
        for y in range(ny):
            for x in range(nx):
                mm_x = a00 * x + a01 * y + a02 * z + a03
                mm_y = a10 * x + a11 * y + a12 * z + a13
                mm_z = a20 * x + a21 * y + a22 * z + a23
                disp = float(displacement_mm[x, y, z])
                if phase_encoding_axis == 0:
                    mm_x += disp
                elif phase_encoding_axis == 1:
                    mm_y += disp
                else:
                    mm_z += disp
                cx = s00 * mm_x + s01 * mm_y + s02 * mm_z + s03
                cy = s10 * mm_x + s11 * mm_y + s12 * mm_z + s13
                cz = s20 * mm_x + s21 * mm_y + s22 * mm_z + s23
                coordinates[x, y, z, 0] = np.float32(cx)
                coordinates[x, y, z, 1] = np.float32(cy)
                coordinates[x, y, z, 2] = np.float32(cz)
                valid = (
                    0.0 <= cx <= source_nx - 1
                    and 0.0 <= cy <= source_ny - 1
                    and 0.0 <= cz <= source_nz - 1
                )
                rounded_x = int(cx + 0.5)
                rounded_y = int(cy + 0.5)
                rounded_z = int(cz + 0.5)
                start_x = rounded_x - (1 if rounded_x < cx else 2)
                start_y = rounded_y - (1 if rounded_y < cy else 2)
                start_z = rounded_z - (1 if rounded_z < cz else 2)
                for k in range(4):
                    tx = start_x + k
                    wx[k] = _cubic_weight(cx - tx)
                    dwx[k] = _cubic_derivative_weight(cx - tx)
                    ix[k] = tx % source_nx
                    ty = start_y + k
                    wy[k] = _cubic_weight(cy - ty)
                    dwy[k] = _cubic_derivative_weight(cy - ty)
                    iy[k] = ty % source_ny
                    tz = start_z + k
                    wz[k] = _cubic_weight(cz - tz)
                    dwz[k] = _cubic_derivative_weight(cz - tz)
                    iz[k] = tz % source_nz
                value = 0.0
                dx = 0.0
                dy = 0.0
                dz = 0.0
                for oz in range(4):
                    kz = iz[oz]
                    wzv = wz[oz]
                    dwzv = dwz[oz]
                    vz = 0.0
                    dxz = 0.0
                    dyz = 0.0
                    for oy in range(4):
                        ky = iy[oy]
                        wyv = wy[oy]
                        dwyv = dwy[oy]
                        vy = 0.0
                        dxy = 0.0
                        for ox in range(4):
                            coeff = float(coefficients[ix[ox], ky, kz])
                            vy += coeff * wx[ox]
                            dxy += coeff * dwx[ox]
                        vz += vy * wyv
                        dxz += dxy * wyv
                        dyz += vy * dwyv
                    value += vz * wzv
                    dx += dxz * wzv
                    dy += dyz * wzv
                    dz += vz * dwzv
                values[x, y, z] = np.float32(value)
                derivative_x[x, y, z] = np.float32(dx)
                derivative_y[x, y, z] = np.float32(dy)
                derivative_z[x, y, z] = np.float32(dz)
                mask[x, y, z] = 1 if valid else 0
    return values, derivative_x, derivative_y, derivative_z, mask, coordinates


@njit(cache=True, parallel=True, nogil=True, fastmath=False)
def _eddy_warp_coordinates_fsl_order(
    displacement_mm: np.ndarray,
    phase_encoding_axis: int,
    affine_to_mm: np.ndarray,
    mm_to_source_voxels: np.ndarray,
) -> np.ndarray:
    """Evaluate warp coordinates in float64 for finite-difference steps."""

    nx, ny, nz = displacement_mm.shape
    a00, a01, a02, a03 = float(affine_to_mm[0, 0]), float(affine_to_mm[0, 1]), float(affine_to_mm[0, 2]), float(affine_to_mm[0, 3])
    a10, a11, a12, a13 = float(affine_to_mm[1, 0]), float(affine_to_mm[1, 1]), float(affine_to_mm[1, 2]), float(affine_to_mm[1, 3])
    a20, a21, a22, a23 = float(affine_to_mm[2, 0]), float(affine_to_mm[2, 1]), float(affine_to_mm[2, 2]), float(affine_to_mm[2, 3])
    s00, s01, s02, s03 = float(mm_to_source_voxels[0, 0]), float(mm_to_source_voxels[0, 1]), float(mm_to_source_voxels[0, 2]), float(mm_to_source_voxels[0, 3])
    s10, s11, s12, s13 = float(mm_to_source_voxels[1, 0]), float(mm_to_source_voxels[1, 1]), float(mm_to_source_voxels[1, 2]), float(mm_to_source_voxels[1, 3])
    s20, s21, s22, s23 = float(mm_to_source_voxels[2, 0]), float(mm_to_source_voxels[2, 1]), float(mm_to_source_voxels[2, 2]), float(mm_to_source_voxels[2, 3])
    coordinates = np.empty((nx, ny, nz, 3), dtype=np.float32)
    for z in prange(nz):
        fz = float(z)
        for y in range(ny):
            fy = float(y)
            for x in range(nx):
                fx = float(x)
                mm_x = a00 * fx + a01 * fy + a02 * fz + a03
                mm_y = a10 * fx + a11 * fy + a12 * fz + a13
                mm_z = a20 * fx + a21 * fy + a22 * fz + a23
                disp = float(displacement_mm[x, y, z])
                if phase_encoding_axis == 0:
                    mm_x += disp
                elif phase_encoding_axis == 1:
                    mm_y += disp
                else:
                    mm_z += disp
                coordinates[x, y, z, 0] = np.float32(s00 * mm_x + s01 * mm_y + s02 * mm_z + s03)
                coordinates[x, y, z, 1] = np.float32(s10 * mm_x + s11 * mm_y + s12 * mm_z + s13)
                coordinates[x, y, z, 2] = np.float32(s20 * mm_x + s21 * mm_y + s22 * mm_z + s23)
    return coordinates


@njit(cache=True, parallel=True, nogil=True, fastmath=False)
def _sample_eddy_field_affine_fsl_order(
    coefficients: np.ndarray,
    pull_matrix: np.ndarray,
    phase_encoding_axis: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply affine cubic spline resampling to an EC field using separable 1D weights."""

    source_nx, source_ny, source_nz = coefficients.shape
    m00, m01, m02, m03 = float(pull_matrix[0, 0]), float(pull_matrix[0, 1]), float(pull_matrix[0, 2]), float(pull_matrix[0, 3])
    m10, m11, m12, m13 = float(pull_matrix[1, 0]), float(pull_matrix[1, 1]), float(pull_matrix[1, 2]), float(pull_matrix[1, 3])
    m20, m21, m22, m23 = float(pull_matrix[2, 0]), float(pull_matrix[2, 1]), float(pull_matrix[2, 2]), float(pull_matrix[2, 3])
    values = np.empty(coefficients.shape, dtype=np.float32)
    mask = np.empty(coefficients.shape, dtype=np.uint8)
    for z in prange(source_nz):
        wx = np.empty(4, dtype=np.float64)
        wy = np.empty(4, dtype=np.float64)
        wz = np.empty(4, dtype=np.float64)
        ix = np.empty(4, dtype=np.int64)
        iy = np.empty(4, dtype=np.int64)
        iz = np.empty(4, dtype=np.int64)
        fz = float(z)
        for x in range(source_nx):
            fx = float(x)
            base_x = m00 * fx + m02 * fz + m03
            base_y = m10 * fx + m12 * fz + m13
            base_z = m20 * fx + m22 * fz + m23
            for y in range(source_ny):
                fy = float(y)
                coordinate_x = base_x + m01 * fy
                coordinate_y = base_y + m11 * fy
                coordinate_z = base_z + m21 * fy
                valid = (
                    0.0 <= coordinate_x <= source_nx - 1
                    and 0.0 <= coordinate_y <= source_ny - 1
                    and 0.0 <= coordinate_z <= source_nz - 1
                )
                rounded_x = int(coordinate_x + 0.5)
                rounded_y = int(coordinate_y + 0.5)
                rounded_z = int(coordinate_z + 0.5)
                start_x = rounded_x - (1 if rounded_x < coordinate_x else 2)
                start_y = rounded_y - (1 if rounded_y < coordinate_y else 2)
                start_z = rounded_z - (1 if rounded_z < coordinate_z else 2)
                for k in range(4):
                    tx = start_x + k
                    wx[k] = _cubic_weight(coordinate_x - tx)
                    ix[k] = tx % source_nx
                    ty = start_y + k
                    wy[k] = _cubic_weight(coordinate_y - ty)
                    iy[k] = ty % source_ny
                    tz = start_z + k
                    wz[k] = _cubic_weight(coordinate_z - tz)
                    iz[k] = tz % source_nz
                value = 0.0
                for oz in range(4):
                    kz = iz[oz]
                    vz = 0.0
                    for oy in range(4):
                        ky = iy[oy]
                        vy = 0.0
                        for ox in range(4):
                            vy += float(coefficients[ix[ox], ky, kz]) * wx[ox]
                        vz += vy * wy[oy]
                    value += vz * wz[oz]
                values[x, y, z] = np.float32(value)
                mask[x, y, z] = 1 if valid else 0
    return values, mask


def transform_eddy_model_to_scan(
    prediction: np.ndarray,
    movement_parameters: np.ndarray,
    quadratic_ec_parameters: np.ndarray,
    voxel_sizes_mm: tuple[float, float, float],
    phase_encoding_axis: int,
    phase_encoding_sign: int,
    readout_seconds: float,
    *,
    jacobian_modulation: bool = True,
    susceptibility_field_hz: np.ndarray
    | PreparedEddySusceptibilityField
    | None = None,
) -> EddyTransformResult:
    """Apply FSL's model-to-scan cubic transform with Jacobian modulation."""

    source = np.asarray(prediction, dtype=np.float32)
    if source.ndim != 3 or not np.all(np.isfinite(source)):
        raise ValueError("prediction must be a finite three-dimensional image")
    if phase_encoding_axis not in (0, 1, 2) or phase_encoding_sign not in (-1, 1):
        raise ValueError("phase encoding must contain one signed spatial axis")
    if not np.isfinite(readout_seconds) or readout_seconds <= 0.0:
        raise ValueError("readout_seconds must be positive and finite")
    field = np.asarray(
        quadratic_eddy_field(source.shape, voxel_sizes_mm, quadratic_ec_parameters),
        dtype=np.float32,
    )
    prepared_field = _prepared_eddy_susceptibility_field(
        susceptibility_field_hz, source.shape
    )
    sampling = np.diag((*voxel_sizes_mm, 1.0))
    movement_matrix = _topup_movement_matrix(
        np.asarray(movement_parameters, dtype=np.float64),
        source.shape,
        voxel_sizes_mm,
    )
    field_mask = np.ones(source.shape, dtype=np.uint8)
    if prepared_field is not None:
        susceptibility_pull = (
            np.linalg.inv(sampling) @ np.linalg.inv(movement_matrix) @ sampling
        )
        moved_susceptibility, susceptibility_mask = (
            _sample_fsl_zeropad_cubic_affine(
                prepared_field.interpolation_coefficients,
                np.ones(source.shape, dtype=np.float32),
                susceptibility_pull,
            )
        )
        field += moved_susceptibility
        field_mask = np.asarray(susceptibility_mask != 0.0, dtype=np.uint8)
    scale = np.float32(phase_encoding_sign * readout_seconds)
    forward_displacement = np.asarray(scale * field, dtype=np.float32)
    inverse_displacement, inverse_mask = invert_eddy_displacement(
        forward_displacement,
        phase_encoding_axis,
        field_mask,
    )
    jacobian = np.asarray(
        np.float32(1.0)
        + _mirror_cubic_grid_derivative(inverse_displacement, phase_encoding_axis),
        dtype=np.float32,
    )
    mm_to_source_voxels = np.linalg.inv(sampling) @ np.linalg.inv(movement_matrix)
    with np.errstate(over="ignore"):
        displacement_mm = np.asarray(
            inverse_displacement * np.float32(voxel_sizes_mm[phase_encoding_axis]),
            dtype=np.float32,
        )
    coefficients = _fsl_periodic_cubic_coefficients(source)
    (
        sampled,
        derivative_x,
        derivative_y,
        derivative_z,
        affine_mask,
        coordinates,
    ) = _sample_eddy_cubic_warp_fsl_order(
        coefficients,
        displacement_mm,
        phase_encoding_axis,
        sampling,
        mm_to_source_voxels,
    )
    gradient = np.stack((derivative_x, derivative_y, derivative_z), axis=3)
    combined_mask = np.asarray(inverse_mask * affine_mask, dtype=np.uint8)
    return EddyTransformResult(
        np.asarray(
            sampled * jacobian if jacobian_modulation else sampled, dtype=np.float32
        ),
        combined_mask,
        jacobian,
        coordinates,
        gradient,
    )


def _eddy_inverse_displacement_geometry(
    shape: tuple[int, int, int],
    quadratic_ec_parameters: np.ndarray,
    voxel_sizes_mm: tuple[float, float, float],
    phase_encoding_axis: int,
    phase_encoding_sign: int,
    readout_seconds: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the movement-invariant inverse displacement and Jacobian."""

    field = np.asarray(
        quadratic_eddy_field(shape, voxel_sizes_mm, quadratic_ec_parameters),
        dtype=np.float32,
    )
    scale = np.float32(phase_encoding_sign * readout_seconds)
    forward_displacement = np.asarray(scale * field, dtype=np.float32)
    inverse_displacement, _inverse_mask = invert_eddy_displacement(
        forward_displacement,
        phase_encoding_axis,
        np.ones(shape, dtype=np.uint8),
    )
    jacobian = np.asarray(
        np.float32(1.0)
        + _mirror_cubic_grid_derivative(inverse_displacement, phase_encoding_axis),
        dtype=np.float32,
    )
    with np.errstate(over="ignore"):
        displacement_mm = np.asarray(
            inverse_displacement * np.float32(voxel_sizes_mm[phase_encoding_axis]),
            dtype=np.float32,
        )
    return displacement_mm, jacobian


def _eddy_model_to_scan_geometry(
    shape: tuple[int, int, int],
    movement_parameters: np.ndarray,
    quadratic_ec_parameters: np.ndarray,
    voxel_sizes_mm: tuple[float, float, float],
    phase_encoding_axis: int,
    phase_encoding_sign: int,
    readout_seconds: float,
    susceptibility_field_hz: np.ndarray
    | PreparedEddySusceptibilityField
    | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute FSL model-to-scan coordinates and Jacobian without image sampling."""

    sampling = np.diag((*voxel_sizes_mm, 1.0))
    movement_matrix = _topup_movement_matrix(
        np.asarray(movement_parameters, dtype=np.float64), shape, voxel_sizes_mm
    )
    prepared_field = _prepared_eddy_susceptibility_field(
        susceptibility_field_hz, shape
    )
    if prepared_field is None:
        displacement_mm, jacobian = _eddy_inverse_displacement_geometry(
            shape,
            quadratic_ec_parameters,
            voxel_sizes_mm,
            phase_encoding_axis,
            phase_encoding_sign,
            readout_seconds,
        )
    else:
        field = np.asarray(
            quadratic_eddy_field(
                shape, voxel_sizes_mm, quadratic_ec_parameters
            ),
            dtype=np.float32,
        )
        susceptibility_pull = (
            np.linalg.inv(sampling) @ np.linalg.inv(movement_matrix) @ sampling
        )
        moved_susceptibility, susceptibility_mask = (
            _sample_fsl_zeropad_cubic_affine(
                prepared_field.interpolation_coefficients,
                np.ones(shape, dtype=np.float32),
                susceptibility_pull,
            )
        )
        field += moved_susceptibility
        forward_displacement = np.asarray(
            np.float32(phase_encoding_sign * readout_seconds) * field,
            dtype=np.float32,
        )
        inverse_displacement, _inverse_mask = invert_eddy_displacement(
            forward_displacement,
            phase_encoding_axis,
            np.asarray(susceptibility_mask != 0.0, dtype=np.uint8),
        )
        jacobian = np.asarray(
            np.float32(1.0)
            + _mirror_cubic_grid_derivative(
                inverse_displacement, phase_encoding_axis
            ),
            dtype=np.float32,
        )
        with np.errstate(over="ignore"):
            displacement_mm = np.asarray(
                inverse_displacement
                * np.float32(voxel_sizes_mm[phase_encoding_axis]),
                dtype=np.float32,
            )
    mm_to_source_voxels = np.linalg.inv(sampling) @ np.linalg.inv(movement_matrix)
    coordinates = _eddy_warp_coordinates_fsl_order(
        displacement_mm,
        phase_encoding_axis,
        sampling,
        mm_to_source_voxels,
    )
    return coordinates, jacobian


def transform_eddy_scan_to_model(
    observed_scan: np.ndarray,
    movement_parameters: np.ndarray,
    quadratic_ec_parameters: np.ndarray,
    voxel_sizes_mm: tuple[float, float, float],
    phase_encoding_axis: int,
    phase_encoding_sign: int,
    readout_seconds: float,
    *,
    susceptibility_field_hz: np.ndarray
    | PreparedEddySusceptibilityField
    | None = None,
) -> EddyTransformResult:
    """Apply FSL's scan-to-model transform with Jacobian modulation."""

    source = np.asarray(observed_scan, dtype=np.float32)
    if source.ndim != 3 or not np.all(np.isfinite(source)):
        raise ValueError("observed_scan must be a finite three-dimensional image")
    if phase_encoding_axis not in (0, 1, 2) or phase_encoding_sign not in (-1, 1):
        raise ValueError("phase encoding must contain one signed spatial axis")
    if not np.isfinite(readout_seconds) or readout_seconds <= 0.0:
        raise ValueError("readout_seconds must be positive and finite")
    movement_matrix = _topup_movement_matrix(
        np.asarray(movement_parameters, dtype=np.float64),
        source.shape,
        voxel_sizes_mm,
    )
    sampling = np.diag((*voxel_sizes_mm, 1.0))
    field_pull = np.linalg.inv(sampling) @ movement_matrix @ sampling
    prepared_field = _prepared_eddy_susceptibility_field(
        susceptibility_field_hz, source.shape
    )
    if np.any(quadratic_ec_parameters != 0.0):
        field = np.asarray(
            quadratic_eddy_field(source.shape, voxel_sizes_mm, quadratic_ec_parameters),
            dtype=np.float32,
        )
        field_coefficients = _fsl_periodic_cubic_coefficients(field)
        moved_field, field_mask = _sample_eddy_field_affine_fsl_order(
            field_coefficients,
            field_pull,
            phase_encoding_axis,
        )
        if prepared_field is not None:
            moved_field += prepared_field.values_hz
    else:
        field_mask = np.ones(source.shape, dtype=np.uint8)
        moved_field = (
            prepared_field.values_hz.copy()
            if prepared_field is not None
            else np.zeros(source.shape, dtype=np.float32)
        )
    scale = np.float32(phase_encoding_sign * readout_seconds)
    forward_displacement = np.asarray(scale * moved_field, dtype=np.float32)
    jacobian = np.asarray(
        np.float32(1.0)
        + _mirror_cubic_grid_derivative(forward_displacement, phase_encoding_axis),
        dtype=np.float32,
    )
    displacement_mm = np.asarray(
        forward_displacement * np.float32(voxel_sizes_mm[phase_encoding_axis]),
        dtype=np.float32,
    )
    source_coefficients = _fsl_periodic_cubic_coefficients(source)
    (
        sampled,
        derivative_x,
        derivative_y,
        derivative_z,
        sample_mask,
        coordinates,
    ) = _sample_eddy_cubic_warp_fsl_order(
        source_coefficients,
        displacement_mm,
        phase_encoding_axis,
        movement_matrix @ sampling,
        np.linalg.inv(sampling),
    )
    gradient = np.stack((derivative_x, derivative_y, derivative_z), axis=3)
    combined_mask = np.asarray(field_mask * sample_mask, dtype=np.uint8)
    return EddyTransformResult(
        np.asarray(sampled * jacobian, dtype=np.float32),
        combined_mask,
        jacobian,
        coordinates,
        gradient,
    )


def eddy_parameter_derivatives(
    prediction: np.ndarray,
    movement_parameters: np.ndarray,
    quadratic_ec_parameters: np.ndarray,
    voxel_sizes_mm: tuple[float, float, float],
    phase_encoding_axis: int,
    phase_encoding_sign: int,
    readout_seconds: float,
    *,
    number_of_parameters: int = 15,
    susceptibility_field_hz: np.ndarray
    | PreparedEddySusceptibilityField
    | None = None,
) -> EddyDerivativeResult:
    """Reproduce FSL's forward coordinate/Jacobian parameter derivatives."""

    movement = np.asarray(movement_parameters, dtype=np.float64)
    eddy = np.asarray(quadratic_ec_parameters, dtype=np.float64)
    if movement.shape != (6,) or eddy.shape not in ((9,), (10,)):
        raise ValueError(
            "EDDY derivatives require 6 movement and 9 or 10 EC parameters"
        )
    if number_of_parameters not in (6, 15, 16):
        raise ValueError("number_of_parameters must be 6, 15, or 16")
    if number_of_parameters == 16 and eddy.shape != (10,):
        raise ValueError("16-parameter EDDY derivatives require 10 EC parameters")
    base = transform_eddy_model_to_scan(
        prediction,
        movement,
        eddy,
        voxel_sizes_mm,
        phase_encoding_axis,
        phase_encoding_sign,
        readout_seconds,
        susceptibility_field_hz=susceptibility_field_hz,
    )
    scales = np.array(
        (1.0e-2,) * 3
        + (1.0e-5,) * 3
        + (1.0e-3,) * 3
        + (1.0e-5,) * 6
        + (1.0e-2,)
    )
    derivatives = np.empty(
        (*base.values.shape, number_of_parameters), dtype=np.float32
    )
    prepared_field = _prepared_eddy_susceptibility_field(
        susceptibility_field_hz, prediction.shape
    )
    sampling = np.diag((*voxel_sizes_mm, 1.0))
    inverse_sampling = np.linalg.inv(sampling)
    base_moved_susceptibility: np.ndarray | None = None
    base_susceptibility_mask: np.ndarray | None = None
    if prepared_field is None:
        base_displacement_mm, base_geometry_jacobian = (
            _eddy_inverse_displacement_geometry(
                prediction.shape,
                eddy,
                voxel_sizes_mm,
                phase_encoding_axis,
                phase_encoding_sign,
                readout_seconds,
            )
        )
    else:
        # Cache susceptibility field once at the base movement; all 10 EC perturbations reuse it.
        base_movement_matrix = _topup_movement_matrix(
            movement, prediction.shape, voxel_sizes_mm
        )
        susceptibility_pull = (
            inverse_sampling @ np.linalg.inv(base_movement_matrix) @ sampling
        )
        base_moved_susceptibility, raw_susc_mask = _sample_fsl_zeropad_cubic_affine(
            prepared_field.interpolation_coefficients,
            np.ones(prediction.shape, dtype=np.float32),
            susceptibility_pull,
        )
        base_susceptibility_mask = np.asarray(raw_susc_mask != 0.0, dtype=np.uint8)
        base_mm_to_source = inverse_sampling @ np.linalg.inv(base_movement_matrix)
    for parameter_index, scale in enumerate(scales[:number_of_parameters]):
        perturbed_movement = movement.copy()
        perturbed_eddy = eddy.copy()
        if parameter_index < 6:
            perturbed_movement[parameter_index] += scale
        else:
            perturbed_eddy[parameter_index - 6] += scale
        if parameter_index < 6 and prepared_field is None:
            perturbed_matrix = _topup_movement_matrix(
                perturbed_movement, prediction.shape, voxel_sizes_mm
            )
            perturbed_coordinates = _eddy_warp_coordinates_fsl_order(
                base_displacement_mm,
                phase_encoding_axis,
                sampling,
                inverse_sampling @ np.linalg.inv(perturbed_matrix),
            )
            perturbed_jacobian = base_geometry_jacobian
        elif parameter_index >= 6 and prepared_field is not None:
            assert base_moved_susceptibility is not None and base_susceptibility_mask is not None
            perturbed_field = (
                quadratic_eddy_field(prediction.shape, voxel_sizes_mm, perturbed_eddy).astype(
                    np.float32
                )
                + base_moved_susceptibility
            )
            fwd = np.asarray(
                phase_encoding_sign * readout_seconds * perturbed_field, dtype=np.float32
            )
            inv_disp, _ = invert_eddy_displacement(
                fwd, phase_encoding_axis, base_susceptibility_mask
            )
            perturbed_jacobian = np.asarray(
                1.0 + _mirror_cubic_grid_derivative(inv_disp, phase_encoding_axis),
                dtype=np.float32,
            )
            disp_mm = np.asarray(
                inv_disp * voxel_sizes_mm[phase_encoding_axis], dtype=np.float32
            )
            perturbed_coordinates = _eddy_warp_coordinates_fsl_order(
                disp_mm, phase_encoding_axis, sampling, base_mm_to_source
            )
        else:
            perturbed_coordinates, perturbed_jacobian = (
                _eddy_model_to_scan_geometry(
                    prediction.shape,
                    perturbed_movement,
                    perturbed_eddy,
                    voxel_sizes_mm,
                    phase_encoding_axis,
                    phase_encoding_sign,
                    readout_seconds,
                    prepared_field,
                )
            )
        coordinate_term = _coordinate_gradient_dot_fsl_order(
            np.asarray(perturbed_coordinates - base.coordinates, dtype=np.float32),
            base.spatial_gradient,
        )
        derivatives[..., parameter_index] = np.asarray(
            coordinate_term / np.float32(scale)
            + base.values
            * (perturbed_jacobian - base.jacobian)
            / np.float32(scale),
            dtype=np.float32,
        )
    return EddyDerivativeResult(base, derivatives)
