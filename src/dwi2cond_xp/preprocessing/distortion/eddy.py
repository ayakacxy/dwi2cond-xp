"""Source-faithful fixed-subset solver and NIfTI runner for FSL EDDY volume correction."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import json
from pathlib import Path
from time import perf_counter

import nibabel as nib
import numpy as np
from numba import njit, prange

from dwi2cond_xp.core.orientation import (
    reorient_bvecs_fsl,
    validate_fsl_raw_sampling,
    write_fsl_reoriented,
)
from dwi2cond_xp.core.runtime import (
    create_numba_executor as _create_numba_executor,
    numba_threads,
    shutdown_numba_executor as _shutdown_numba_executor,
)
from dwi2cond_xp.dti.gradients import _is_single_fsl_shell, load_gradients
from ..brain_mask import robust_intensity_limits
from .eddy_gp import (
    EddyHyperparameterResult,
    EddyOutlierResult,
    EddySliceStatistics,
    EddySphericalGP,
    GP_VOXEL_SELECTION_ATTEMPT_LIMIT,
    _fsl_zero_cost_difference,
    detect_eddy_slice_outliers,
    eddy_slice_statistics,
    estimate_spherical_gp_hyperparameters,
    fit_spherical_gp_weights,
    predict_spherical_gp,
    select_fsl_gp_voxels,
    spherical_gp_covariance,
    spherical_gp_cv_cost,
)
from .eddy_warp import (
    EddyDerivativeResult,
    EddyTransformResult,
    PreparedEddySusceptibilityField,
    _fsl_zeropad_cubic_coefficients,
    _prepared_eddy_susceptibility_field,
    _sample_fsl_zeropad_cubic_affine,
    _sample_fsl_zeropad_cubic_translation,
    _validate_eddy_readout_seconds,
    eddy_parameter_derivatives,
    invert_eddy_displacement,
    prepare_eddy_susceptibility_field,
    quadratic_eddy_field,
    transform_eddy_model_to_scan,
    transform_eddy_scan_to_model,
)
from .topup import (
    _fsl_affine_inverse_4x4,
    _fsl_matrix_multiply_4x4,
    _topup_matrix_to_movement_parameters,
    _topup_movement_matrix,
)


@dataclass(frozen=True)
class EddyGaussNewtonResult:
    """Hold FSL's per-volume normal equations, update, and pre-update MSS."""

    xtx: np.ndarray
    xty: np.ndarray
    update: np.ndarray
    mean_squared_error: float


@dataclass(frozen=True)
class EddyIterationResult:
    """Hold one source-ordered DWI registration iteration."""

    hyperparameters: np.ndarray
    updates: np.ndarray
    mean_squared_errors: np.ndarray
    accepted: np.ndarray
    joint_mask: np.ndarray


@dataclass(frozen=True)
class EddyDwiRegistrationResult:
    """Hold the fixed-subset DWI registration trajectory and final state."""

    movement_parameters: np.ndarray
    quadratic_ec_parameters: np.ndarray
    unwarped_scans: np.ndarray
    rotated_bvecs: np.ndarray
    iterations: tuple[EddyIterationResult, ...]
    joint_mask: np.ndarray
    outlier_map: np.ndarray | None = None
    outlier_free_scans: np.ndarray | None = None
    formal_scan_space_scans: np.ndarray | None = None


@dataclass(frozen=True)
class EddyB0RegistrationResult:
    """Hold FSL's fixed movement-only b0 registration state."""

    movement_parameters: np.ndarray
    unwarped_scans: np.ndarray
    iterations: tuple[EddyIterationResult, ...]
    joint_mask: np.ndarray


@dataclass(frozen=True)
class EddyRunResult:
    """Hold the complete no-TOPUP SimNIBS EDDY fixed-subset result."""

    corrected_scans: np.ndarray
    movement_parameters: np.ndarray
    quadratic_ec_parameters: np.ndarray
    rotated_bvecs: np.ndarray
    outlier_map: np.ndarray
    outlier_free_scans: np.ndarray | None
    joint_mask: np.ndarray
    scale_factor: float
    shell_pe_translation_mm: float
    shell_alignment_parameters: np.ndarray
    b0_registration: EddyB0RegistrationResult
    dwi_registration: EddyDwiRegistrationResult


@njit(cache=True, nogil=True, parallel=True, fastmath=False)
def _eddy_normal_equations_fsl_order(
    derivatives: np.ndarray, residual: np.ndarray, mask: np.ndarray
) -> tuple[np.ndarray, np.ndarray, float, int]:
    """Single-pass voxel-major parallel normal equations (XtX, Xty) in float64."""

    nx, ny, nz, p = derivatives.shape
    slice_xtx = np.zeros((nz, p, p), dtype=np.float64)
    slice_xty = np.zeros((nz, p), dtype=np.float64)
    slice_err = np.zeros(nz, dtype=np.float64)
    slice_cnt = np.zeros(nz, dtype=np.int64)
    for z in prange(nz):
        local_xtx = np.zeros((p, p), dtype=np.float64)
        local_xty = np.zeros(p, dtype=np.float64)
        local_err = 0.0
        local_cnt = 0
        row_vec = np.empty(p, dtype=np.float64)
        for y in range(ny):
            for x in range(nx):
                if mask[x, y, z] != 0:
                    r = float(residual[x, y, z])
                    local_err += r * r
                    local_cnt += 1
                    for i in range(p):
                        row_vec[i] = float(derivatives[x, y, z, i])
                    for i in range(p):
                        di = row_vec[i]
                        local_xty[i] += di * r
                        for j in range(i, p):
                            local_xtx[i, j] += di * row_vec[j]
        slice_xtx[z] = local_xtx
        slice_xty[z] = local_xty
        slice_err[z] = local_err
        slice_cnt[z] = local_cnt
    xtx = np.zeros((p, p), dtype=np.float64)
    xty = np.zeros(p, dtype=np.float64)
    squared_error = 0.0
    valid_count = 0
    for z in range(nz):
        squared_error += slice_err[z]
        valid_count += slice_cnt[z]
        for i in range(p):
            xty[i] += slice_xty[z, i]
            for j in range(i, p):
                xtx[i, j] += slice_xtx[z, i, j]
    for i in range(p):
        for j in range(i + 1, p):
            xtx[j, i] = xtx[i, j]
    return xtx, xty, squared_error, valid_count


def eddy_gauss_newton_update(
    derivatives: EddyDerivativeResult,
    observed_scan: np.ndarray,
    parameter_mask: np.ndarray | None = None,
) -> EddyGaussNewtonResult:
    """Solve FSL's unit-damped 15-parameter per-volume normal equations."""

    observed = np.asarray(observed_scan, dtype=np.float32)
    if observed.shape != derivatives.base.values.shape or not np.all(
        np.isfinite(observed)
    ):
        raise ValueError(
            "observed scan must be finite and match the transformed prediction"
        )
    mask = derivatives.base.mask
    if parameter_mask is not None:
        extra_mask = np.asarray(parameter_mask)
        if extra_mask.shape != mask.shape:
            raise ValueError("parameter_mask must match the scan grid")
        mask = np.asarray(mask * (extra_mask != 0), dtype=np.uint8)
    residual = np.asarray(derivatives.base.values - observed, dtype=np.float32)
    xtx, xty, squared_error, valid_count = _eddy_normal_equations_fsl_order(
        np.ascontiguousarray(derivatives.derivatives),
        np.ascontiguousarray(residual),
        np.ascontiguousarray(mask),
    )
    if valid_count == 0:
        raise ValueError("EDDY parameter update has no valid voxels")
    update = -np.linalg.solve(xtx + np.eye(xtx.shape[0]), xty)
    return EddyGaussNewtonResult(xtx, xty, update, squared_error / valid_count)


@njit(cache=True, nogil=True, parallel=True, fastmath=False)
def _eddy_masked_mss_fsl_order(
    predicted: np.ndarray,
    observed: np.ndarray,
    mask: np.ndarray,
) -> float:
    """Accumulate masked mean squared residual in parallel float64."""

    nx, ny, nz = predicted.shape
    slice_err = np.zeros(nz, dtype=np.float64)
    slice_cnt = np.zeros(nz, dtype=np.int64)
    for z in prange(nz):
        err = 0.0
        cnt = 0
        for y in range(ny):
            for x in range(nx):
                if mask[x, y, z] != 0:
                    diff = float(predicted[x, y, z]) - float(observed[x, y, z])
                    err += diff * diff
                    cnt += 1
        slice_err[z] = err
        slice_cnt[z] = cnt
    squared_error = 0.0
    valid_count = 0
    for z in range(nz):
        squared_error += slice_err[z]
        valid_count += slice_cnt[z]
    if valid_count == 0:
        return np.inf
    return squared_error / valid_count


@njit(cache=True, parallel=True, nogil=True, fastmath=False)
def _sample_eddy_trilinear_mirror_fsl_order(
    values: np.ndarray, coordinates: np.ndarray
) -> np.ndarray:
    """Sample parameter mask with trilinear mirror extrapolation in float64."""

    nx, ny, nz = values.shape
    output = np.empty(values.shape, dtype=np.float32)
    for z in prange(nz):
        for y in range(ny):
            for x in range(nx):
                coordinate_x = float(coordinates[x, y, z, 0])
                coordinate_y = float(coordinates[x, y, z, 1])
                coordinate_z = float(coordinates[x, y, z, 2])
                lower_x = int(np.floor(coordinate_x))
                lower_y = int(np.floor(coordinate_y))
                lower_z = int(np.floor(coordinate_z))
                dx = coordinate_x - float(lower_x)
                dy = coordinate_y - float(lower_y)
                dz = coordinate_z - float(lower_z)

                mx0 = lower_x % (2 * nx)
                mx1 = (lower_x + 1) % (2 * nx)
                my0 = lower_y % (2 * ny)
                my1 = (lower_y + 1) % (2 * ny)
                mz0 = lower_z % (2 * nz)
                mz1 = (lower_z + 1) % (2 * nz)
                mx0 = 2 * nx - 1 - mx0 if mx0 >= nx else mx0
                mx1 = 2 * nx - 1 - mx1 if mx1 >= nx else mx1
                my0 = 2 * ny - 1 - my0 if my0 >= ny else my0
                my1 = 2 * ny - 1 - my1 if my1 >= ny else my1
                mz0 = 2 * nz - 1 - mz0 if mz0 >= nz else mz0
                mz1 = 2 * nz - 1 - mz1 if mz1 >= nz else mz1

                value_000 = float(values[mx0, my0, mz0])
                value_001 = float(values[mx0, my0, mz1])
                value_010 = float(values[mx0, my1, mz0])
                value_011 = float(values[mx0, my1, mz1])
                value_100 = float(values[mx1, my0, mz0])
                value_101 = float(values[mx1, my0, mz1])
                value_110 = float(values[mx1, my1, mz0])
                value_111 = float(values[mx1, my1, mz1])
                temporary_1 = (value_100 - value_000) * dx + value_000
                temporary_2 = (value_101 - value_001) * dx + value_001
                temporary_3 = (value_110 - value_010) * dx + value_010
                temporary_4 = (value_111 - value_011) * dx + value_011
                temporary_5 = (temporary_3 - temporary_1) * dy + temporary_1
                temporary_6 = (temporary_4 - temporary_2) * dy + temporary_2
                output[x, y, z] = np.float32(
                    (temporary_6 - temporary_5) * dz + temporary_5
                )
    return output


def _eddy_scan_space_parameter_mask(
    model_mask: np.ndarray,
    movement_parameters: np.ndarray,
    quadratic_ec_parameters: np.ndarray,
    voxel_sizes_mm: tuple[float, float, float],
    phase_encoding_axis: int,
    phase_encoding_sign: int,
    readout_seconds: float,
    susceptibility_field_hz: np.ndarray
    | PreparedEddySusceptibilityField
    | None = None,
    *,
    coordinates: np.ndarray | None = None,
) -> np.ndarray:
    """Transform and threshold the joint model-space parameter mask, reusing coordinates."""

    if coordinates is None:
        transformed = transform_eddy_model_to_scan(
            np.asarray(model_mask, dtype=np.float32),
            movement_parameters,
            quadratic_ec_parameters,
            voxel_sizes_mm,
            phase_encoding_axis,
            phase_encoding_sign,
            readout_seconds,
            jacobian_modulation=False,
            susceptibility_field_hz=susceptibility_field_hz,
        )
        coordinates = transformed.coordinates
    sampled_mask = _sample_eddy_trilinear_mirror_fsl_order(
        np.ascontiguousarray(model_mask, dtype=np.float32), coordinates
    )
    return np.asarray(sampled_mask > np.float32(0.99), dtype=np.uint8)


@njit(cache=True, parallel=True, nogil=True)
def _mean_volumes_fsl_order(scans: np.ndarray) -> np.ndarray:
    """Average scans with FSL b0Predictor float accumulation order."""

    mean = np.empty(scans.shape[:3], dtype=np.float32)
    for z in prange(scans.shape[2]):
        for y in range(scans.shape[1]):
            for x in range(scans.shape[0]):
                value = np.float32(0.0)
                for volume in range(scans.shape[3]):
                    value = np.float32(value + scans[x, y, z, volume])
                mean[x, y, z] = np.float32(value / np.float32(scans.shape[3]))
    return mean


@njit(cache=True, nogil=True, fastmath=False)
def _soft_mutual_information_fsl_order(
    first: np.ndarray,
    second: np.ndarray,
    weights: np.ndarray,
    first_minimum: float,
    first_maximum: float,
    second_minimum: float,
    second_maximum: float,
) -> float:
    """Evaluate EDDY MutualInfoHelper::SoftMI in float64 arithmetic."""

    number_of_bins = 256
    first_histogram = np.zeros(number_of_bins, dtype=np.float64)
    second_histogram = np.zeros(number_of_bins, dtype=np.float64)
    joint_histogram = np.zeros(number_of_bins * number_of_bins, dtype=np.float64)
    voxel_weight = 0.0
    first_scale = float(number_of_bins) / (float(first_maximum) - float(first_minimum))
    second_scale = float(number_of_bins) / (float(second_maximum) - float(second_minimum))
    max_edge = float(number_of_bins) - 0.5
    for z in range(first.shape[2]):
        for y in range(first.shape[1]):
            for x in range(first.shape[0]):
                weight = float(weights[x, y, z])
                if weight == 0.0:
                    continue
                first_position = (float(first[x, y, z]) - float(first_minimum)) * first_scale
                second_position = (float(second[x, y, z]) - float(second_minimum)) * second_scale
                if first_position <= 0.5:
                    first_index = 0
                    first_remainder = 0.0
                elif first_position >= max_edge:
                    first_index = number_of_bins - 1
                    first_remainder = 0.0
                else:
                    first_index = int(first_position - 0.5)
                    first_remainder = first_position - 0.5 - float(first_index)
                if second_position <= 0.5:
                    second_index = 0
                    second_remainder = 0.0
                elif second_position >= max_edge:
                    second_index = number_of_bins - 1
                    second_remainder = 0.0
                else:
                    second_index = int(second_position - 0.5)
                    second_remainder = second_position - 0.5 - float(second_index)
                omf = 1.0 - first_remainder
                oms = 1.0 - second_remainder
                first_histogram[first_index] += weight * omf
                second_histogram[second_index] += weight * oms
                joint_histogram[second_index * number_of_bins + first_index] += (
                    weight * omf * oms
                )
                if first_remainder != 0.0:
                    first_histogram[first_index + 1] += weight * first_remainder
                    joint_histogram[
                        second_index * number_of_bins + first_index + 1
                    ] += weight * first_remainder * oms
                if second_remainder != 0.0:
                    second_histogram[second_index + 1] += weight * second_remainder
                    joint_histogram[
                        (second_index + 1) * number_of_bins + first_index
                    ] += weight * omf * second_remainder
                if first_remainder != 0.0 and second_remainder != 0.0:
                    joint_histogram[
                        (second_index + 1) * number_of_bins + first_index + 1
                    ] += weight * first_remainder * second_remainder
                voxel_weight += weight
    if voxel_weight == 0.0:
        return -np.inf
    first_entropy = 0.0
    second_entropy = 0.0
    joint_entropy = 0.0
    for first_index in range(number_of_bins):
        probability = first_histogram[first_index] / voxel_weight
        if probability != 0.0:
            first_entropy -= probability * np.log(probability)
        probability = second_histogram[first_index] / voxel_weight
        if probability != 0.0:
            second_entropy -= probability * np.log(probability)
        for second_index in range(number_of_bins):
            probability = (
                joint_histogram[second_index * number_of_bins + first_index]
                / voxel_weight
            )
            if probability != 0.0:
                joint_entropy -= probability * np.log(probability)
    return first_entropy + second_entropy - joint_entropy


def estimate_eddy_shell_pe_translation(
    b0_scans: np.ndarray,
    dwi_scans: np.ndarray,
    b0_joint_mask: np.ndarray,
    dwi_joint_mask: np.ndarray,
    voxel_sizes_mm: tuple[float, float, float],
    phase_encoding_axis: int,
    *,
    maximum_iterations: int = 200,
    fractional_cost_tolerance: float = 1.0e-8,
) -> float:
    """Estimate FSL's post-EDDY shell translation along the PE axis."""

    b0_values = np.asarray(b0_scans, dtype=np.float32)
    dwi_values = np.asarray(dwi_scans, dtype=np.float32)
    b0_mask = np.asarray(b0_joint_mask, dtype=np.uint8)
    dwi_mask = np.asarray(dwi_joint_mask, dtype=np.uint8)
    if (
        b0_values.ndim != 4
        or dwi_values.ndim != 4
        or b0_values.shape[:3] != dwi_values.shape[:3]
    ):
        raise ValueError("b0 and DWI scans must share one finite 3D grid")
    if not np.all(np.isfinite(b0_values)) or not np.all(np.isfinite(dwi_values)):
        raise ValueError("b0 and DWI scans must be finite")
    if b0_mask.shape != b0_values.shape[:3] or dwi_mask.shape != b0_mask.shape:
        raise ValueError("joint masks must match the scan grid")
    if phase_encoding_axis not in (0, 1, 2):
        raise ValueError("FSL post-EDDY shell alignment requires x, y, or z PE")
    if maximum_iterations < 1 or fractional_cost_tolerance <= 0.0:
        raise ValueError("Nelder-Mead limits must be positive")
    b0_mean = _mean_volumes_fsl_order(b0_values)
    dwi_mean = _mean_volumes_fsl_order(dwi_values)
    joint_mask = np.asarray(b0_mask * dwi_mask, dtype=np.float32)
    b0_minimum, b0_maximum = robust_intensity_limits(b0_mean)
    dwi_minimum, dwi_maximum = robust_intensity_limits(dwi_mean)
    b0_coefficients = _fsl_zeropad_cubic_coefficients(b0_mean)
    dwi_coefficients = _fsl_zeropad_cubic_coefficients(dwi_mean)
    axis_size_mm = float(voxel_sizes_mm[phase_encoding_axis])

    def transformed(
        coefficients: np.ndarray, translation_mm: float
    ) -> tuple[np.ndarray, np.ndarray]:
        return _sample_fsl_zeropad_cubic_translation(
            coefficients,
            joint_mask,
            translation_mm / axis_size_mm,
            phase_encoding_axis,
        )

    def cost(translation_mm: float) -> float:
        forward, forward_mask = transformed(dwi_coefficients, translation_mm)
        backward, backward_mask = transformed(b0_coefficients, -translation_mm)
        forward_mi = _soft_mutual_information_fsl_order(
            b0_mean,
            forward,
            forward_mask,
            b0_minimum,
            b0_maximum,
            dwi_minimum,
            dwi_maximum,
        )
        backward_mi = _soft_mutual_information_fsl_order(
            dwi_mean,
            backward,
            backward_mask,
            dwi_minimum,
            dwi_maximum,
            b0_minimum,
            b0_maximum,
        )
        return -0.5 * (forward_mi + backward_mi)

    simplex = np.array((0.0, 1.0), dtype=np.float64)
    costs = np.array((cost(0.0), cost(1.0)), dtype=np.float64)
    for _iteration in range(maximum_iterations):
        best = int(np.argmin(costs))
        worst = int(np.argmax(costs))
        if _fsl_zero_cost_difference(
            float(costs[worst]), float(costs[best]), fractional_cost_tolerance
        ):
            break
        centroid = simplex[best]
        reflected = 2.0 * centroid - simplex[worst]
        reflected_cost = cost(float(reflected))
        if reflected_cost < costs[worst]:
            simplex[worst] = reflected
            costs[worst] = reflected_cost
        if reflected_cost <= costs[best]:
            expanded = 2.0 * simplex[worst] - centroid
            expanded_cost = cost(float(expanded))
            if expanded_cost < costs[worst]:
                simplex[worst] = expanded
                costs[worst] = expanded_cost
        elif reflected_cost >= costs[best]:
            old_worst_cost = costs[worst]
            contracted = 0.5 * (simplex[worst] + centroid)
            contracted_cost = cost(float(contracted))
            if contracted_cost < costs[worst]:
                simplex[worst] = contracted
                costs[worst] = contracted_cost
            if contracted_cost >= old_worst_cost:
                simplex[worst] = 0.5 * (simplex[worst] + simplex[best])
                costs[worst] = cost(float(simplex[worst]))
    return float(simplex[int(np.argmin(costs))])


def estimate_eddy_shell_rigid_alignment(
    b0_scans: np.ndarray,
    dwi_scans: np.ndarray,
    b0_joint_mask: np.ndarray,
    dwi_joint_mask: np.ndarray,
    voxel_sizes_mm: tuple[float, float, float],
    *,
    maximum_iterations: int = 200,
    fractional_cost_tolerance: float = 1.0e-8,
) -> np.ndarray:
    """Estimate FSL's post-EDDY six-parameter shell alignment."""

    b0_values = np.asarray(b0_scans, dtype=np.float32)
    dwi_values = np.asarray(dwi_scans, dtype=np.float32)
    b0_mask = np.asarray(b0_joint_mask, dtype=np.uint8)
    dwi_mask = np.asarray(dwi_joint_mask, dtype=np.uint8)
    if (
        b0_values.ndim != 4
        or dwi_values.ndim != 4
        or b0_values.shape[:3] != dwi_values.shape[:3]
    ):
        raise ValueError("b0 and DWI scans must share one finite 3D grid")
    if not np.all(np.isfinite(b0_values)) or not np.all(np.isfinite(dwi_values)):
        raise ValueError("b0 and DWI scans must be finite")
    if b0_mask.shape != b0_values.shape[:3] or dwi_mask.shape != b0_mask.shape:
        raise ValueError("joint masks must match the scan grid")
    if maximum_iterations < 1 or fractional_cost_tolerance <= 0.0:
        raise ValueError("Nelder-Mead limits must be positive")
    b0_mean = _mean_volumes_fsl_order(b0_values)
    dwi_mean = _mean_volumes_fsl_order(dwi_values)
    joint_mask = np.asarray(b0_mask * dwi_mask, dtype=np.float32)
    b0_minimum, b0_maximum = robust_intensity_limits(b0_mean)
    dwi_minimum, dwi_maximum = robust_intensity_limits(dwi_mean)
    b0_coefficients = _fsl_zeropad_cubic_coefficients(b0_mean)
    dwi_coefficients = _fsl_zeropad_cubic_coefficients(dwi_mean)
    sampling = np.diag((*voxel_sizes_mm, 1.0))
    inverse_sampling = np.linalg.inv(sampling)

    def cost(parameters: np.ndarray) -> float:
        movement_matrix = _topup_movement_matrix(
            parameters, b0_values.shape[:3], voxel_sizes_mm
        )
        forward_pull = inverse_sampling @ np.linalg.inv(movement_matrix) @ sampling
        backward_pull = inverse_sampling @ movement_matrix @ sampling
        forward, forward_mask = _sample_fsl_zeropad_cubic_affine(
            dwi_coefficients, joint_mask, forward_pull
        )
        backward, backward_mask = _sample_fsl_zeropad_cubic_affine(
            b0_coefficients, joint_mask, backward_pull
        )
        forward_mi = _soft_mutual_information_fsl_order(
            b0_mean,
            forward,
            forward_mask,
            b0_minimum,
            b0_maximum,
            dwi_minimum,
            dwi_maximum,
        )
        backward_mi = _soft_mutual_information_fsl_order(
            dwi_mean,
            backward,
            backward_mask,
            dwi_minimum,
            dwi_maximum,
            b0_minimum,
            b0_maximum,
        )
        return -0.5 * (forward_mi + backward_mi)

    dimension = 6
    simplex = np.zeros((dimension + 1, dimension), dtype=np.float64)
    steps = np.asarray(
        (1.0, 1.0, 1.0) + (3.1415 / 180.0,) * 3, dtype=np.float64
    )
    for index in range(dimension):
        simplex[index + 1, index] = steps[index]
    costs = np.asarray([cost(point) for point in simplex], dtype=np.float64)
    for _iteration in range(maximum_iterations):
        best = int(np.argmin(costs))
        worst = int(np.argmax(costs))
        remaining = [index for index in range(dimension + 1) if index != worst]
        second_worst = max(remaining, key=lambda index: costs[index])
        if _fsl_zero_cost_difference(
            float(costs[worst]), float(costs[best]), fractional_cost_tolerance
        ):
            break
        centroid = np.sum(simplex[remaining], axis=0, dtype=np.float64) / dimension
        reflected = 2.0 * centroid - simplex[worst]
        reflected_cost = cost(reflected)
        if reflected_cost < costs[worst]:
            simplex[worst] = reflected
            costs[worst] = reflected_cost
        if reflected_cost <= costs[best]:
            expanded = 2.0 * simplex[worst] - centroid
            expanded_cost = cost(expanded)
            if expanded_cost < costs[worst]:
                simplex[worst] = expanded
                costs[worst] = expanded_cost
        elif reflected_cost >= costs[second_worst]:
            old_worst_cost = costs[worst]
            contracted = 0.5 * (simplex[worst] + centroid)
            contracted_cost = cost(contracted)
            if contracted_cost < costs[worst]:
                simplex[worst] = contracted
                costs[worst] = contracted_cost
            if contracted_cost >= old_worst_cost:
                for index in range(dimension + 1):
                    if index != best:
                        simplex[index] = 0.5 * (simplex[index] + simplex[best])
                        costs[index] = cost(simplex[index])
    return simplex[int(np.argmin(costs))].copy()


def apply_eddy_shell_rigid_alignment(
    movement_parameters: np.ndarray,
    shell_parameters: np.ndarray,
    shape: tuple[int, int, int],
    voxel_sizes_mm: tuple[float, float, float],
) -> np.ndarray:
    """Apply PEASUtils::update_mov_par_estimates to one DWI shell."""

    movements = np.asarray(movement_parameters, dtype=np.float64)
    parameters = np.asarray(shell_parameters, dtype=np.float64)
    if movements.ndim != 2 or movements.shape[1] != 6:
        raise ValueError("movement_parameters must have shape (N, 6)")
    if parameters.shape != (6,) or not np.all(np.isfinite(parameters)):
        raise ValueError("shell_parameters must be a finite six-vector")
    shell_matrix = _topup_movement_matrix(parameters, shape, voxel_sizes_mm)
    result = np.empty_like(movements)
    for volume in range(movements.shape[0]):
        movement_matrix = _topup_movement_matrix(
            movements[volume], shape, voxel_sizes_mm
        )
        updated_matrix = np.linalg.inv(
            shell_matrix @ np.linalg.inv(movement_matrix)
        )
        result[volume] = _topup_matrix_to_movement_parameters(
            updated_matrix, shape, voxel_sizes_mm
        )
    return result


def apply_eddy_shell_pe_translation(
    movement_parameters: np.ndarray,
    translation_mm: float,
    shape: tuple[int, int, int],
    voxel_sizes_mm: tuple[float, float, float],
    phase_encoding_axis: int,
) -> np.ndarray:
    """Apply PEASUtils::update_mov_par_estimates to one DWI shell."""

    movements = np.asarray(movement_parameters, dtype=np.float64)
    if movements.ndim != 2 or movements.shape[1] != 6:
        raise ValueError("movement_parameters must have shape (N, 6)")
    if phase_encoding_axis not in (0, 1, 2):
        raise ValueError("FSL post-EDDY shell alignment requires x, y, or z PE")
    shell_parameters = np.zeros(6, dtype=np.float64)
    shell_parameters[phase_encoding_axis] = translation_mm
    return apply_eddy_shell_rigid_alignment(
        movements, shell_parameters, shape, voxel_sizes_mm
    )


def run_eddy_b0_iterations(
    fsl_scaled_scans: np.ndarray,
    brain_mask: np.ndarray,
    voxel_sizes_mm: tuple[float, float, float],
    phase_encoding_axis: int,
    phase_encoding_sign: int,
    readout_seconds: float,
    *,
    number_of_iterations: int = 5,
    workers: int = 8,
    initial_movement_parameters: np.ndarray | None = None,
    susceptibility_field_hz: np.ndarray
    | PreparedEddySusceptibilityField
    | None = None,
) -> EddyB0RegistrationResult:
    """Run FSL's fixed movement-only b0 registration iterations."""

    _validate_eddy_readout_seconds(readout_seconds)
    scans = np.asarray(fsl_scaled_scans, dtype=np.float32).copy()
    mask = np.asarray(brain_mask)
    if scans.ndim != 4 or scans.shape[3] < 2 or not np.all(np.isfinite(scans)):
        raise ValueError("fsl_scaled_scans must be finite with shape (X, Y, Z, N)")
    if mask.shape != scans.shape[:3] or np.count_nonzero(mask) == 0:
        raise ValueError("brain_mask must be nonempty and match the scan grid")
    if number_of_iterations < 1:
        raise ValueError("number_of_iterations must be positive")
    if workers < 1:
        raise ValueError("workers must be positive")
    if initial_movement_parameters is None:
        movement = np.zeros((scans.shape[3], 6), dtype=np.float64)
    else:
        movement = np.asarray(initial_movement_parameters, dtype=np.float64)
        if movement.shape != (scans.shape[3], 6) or not np.all(
            np.isfinite(movement)
        ):
            raise ValueError(
                "initial_movement_parameters must be finite with shape (N, 6)"
            )
        movement = movement.copy()
    zero_eddy = np.zeros(10, dtype=np.float64)
    prepared_field = _prepared_eddy_susceptibility_field(
        susceptibility_field_hz, scans.shape[:3]
    )
    unwarped = np.empty_like(scans)
    volume_indices = tuple(range(scans.shape[3]))
    history: list[EddyIterationResult] = []

    executor, previous_numba_threads = _create_numba_executor(
        workers, scans.shape[3]
    )

    def unwarp_volume(volume: int) -> EddyTransformResult:
        return transform_eddy_scan_to_model(
            scans[..., volume],
            movement[volume],
            zero_eddy,
            voxel_sizes_mm,
            phase_encoding_axis,
            phase_encoding_sign,
            readout_seconds,
            susceptibility_field_hz=prepared_field,
        )

    try:
        for _iteration in range(number_of_iterations):
            transformed_volumes = (
                list(executor.map(unwarp_volume, volume_indices))
                if executor is not None
                else list(map(unwarp_volume, volume_indices))
            )
            joint_mask = np.ones(scans.shape[:3], dtype=np.uint8)
            for volume, transformed in enumerate(transformed_volumes):
                unwarped[..., volume] = transformed.values
                joint_mask *= transformed.mask
            prediction = _mean_volumes_fsl_order(unwarped)

            def update_volume(
                volume: int,
            ) -> tuple[np.ndarray, float, np.ndarray, bool]:
                derivatives = eddy_parameter_derivatives(
                    prediction,
                    movement[volume],
                    zero_eddy,
                    voxel_sizes_mm,
                    phase_encoding_axis,
                    phase_encoding_sign,
                    readout_seconds,
                    number_of_parameters=6,
                    susceptibility_field_hz=prepared_field,
                )
                parameter_mask = _eddy_scan_space_parameter_mask(
                    joint_mask,
                    movement[volume],
                    zero_eddy,
                    voxel_sizes_mm,
                    phase_encoding_axis,
                    phase_encoding_sign,
                    readout_seconds,
                    prepared_field,
                    coordinates=derivatives.base.coordinates,
                )
                update = eddy_gauss_newton_update(
                    derivatives, scans[..., volume], parameter_mask
                )
                candidate_movement = movement[volume] + update.update
                candidate = transform_eddy_model_to_scan(
                    prediction,
                    candidate_movement,
                    zero_eddy,
                    voxel_sizes_mm,
                    phase_encoding_axis,
                    phase_encoding_sign,
                    readout_seconds,
                    susceptibility_field_hz=prepared_field,
                )
                candidate_mask = _eddy_scan_space_parameter_mask(
                    joint_mask,
                    candidate_movement,
                    zero_eddy,
                    voxel_sizes_mm,
                    phase_encoding_axis,
                    phase_encoding_sign,
                    readout_seconds,
                    prepared_field,
                    coordinates=candidate.coordinates,
                )
                candidate_mask *= candidate.mask
                candidate_mss = _eddy_masked_mss_fsl_order(
                    candidate.values, scans[..., volume], candidate_mask
                )
                return (
                    update.update,
                    update.mean_squared_error,
                    candidate_movement,
                    candidate_mss <= update.mean_squared_error,
                )

            volume_results = (
                list(executor.map(update_volume, volume_indices))
                if executor is not None
                else list(map(update_volume, volume_indices))
            )
            updates = np.empty((scans.shape[3], 6), dtype=np.float64)
            mean_squared_errors = np.empty(scans.shape[3], dtype=np.float64)
            accepted = np.zeros(scans.shape[3], dtype=bool)
            for volume, volume_result in enumerate(volume_results):
                update, mss, candidate_movement, was_accepted = volume_result
                updates[volume] = update
                mean_squared_errors[volume] = mss
                if was_accepted:
                    movement[volume] = candidate_movement
                    accepted[volume] = True
            history.append(
                EddyIterationResult(
                    np.empty(0, dtype=np.float64),
                    updates,
                    mean_squared_errors,
                    accepted,
                    joint_mask.copy(),
                )
            )
        movement = _apply_eddy_dwi_location_reference(
            movement, scans.shape[:3], voxel_sizes_mm
        )
        transformed_volumes = (
            list(executor.map(unwarp_volume, volume_indices))
            if executor is not None
            else list(map(unwarp_volume, volume_indices))
        )
        final_joint_mask = np.ones(scans.shape[:3], dtype=np.uint8)
        for volume, transformed in enumerate(transformed_volumes):
            unwarped[..., volume] = transformed.values
            final_joint_mask *= transformed.mask
    finally:
        _shutdown_numba_executor(executor, previous_numba_threads)
    return EddyB0RegistrationResult(
        movement.copy(), unwarped.copy(), tuple(history), final_joint_mask
    )


def _eddy_flagged_volumes(outlier_map: np.ndarray) -> tuple[int, ...]:
    """Return, in ascending order, volume indices containing at least one outlier slice."""

    return tuple(int(index) for index in np.flatnonzero(np.any(outlier_map, axis=1)))


def _apply_eddy_outlier_slices(
    scans: np.ndarray,
    original_scans: np.ndarray,
    stored_outliers: np.ndarray,
    current_outliers: np.ndarray,
    predicted_scan: np.ndarray,
    replacement_mask: np.ndarray,
    volume: int,
) -> None:
    """Restore revoked outliers and write this iteration's outlier slices in FSL order."""

    removed = stored_outliers[volume] & ~current_outliers
    for slice_index in np.flatnonzero(removed):
        scans[:, :, slice_index, volume] = original_scans[
            :, :, slice_index, volume
        ]
    for slice_index in np.flatnonzero(current_outliers):
        selected = replacement_mask[:, :, slice_index] != 0
        scans[:, :, slice_index, volume][selected] = predicted_scan[
            :, :, slice_index
        ][selected]
    stored_outliers[volume] = current_outliers


def _interpolate_interspersed_b0_movement(
    b0_indices: np.ndarray,
    dwi_indices: np.ndarray,
    b0_movement_parameters: np.ndarray,
    total_scan_count: int,
) -> np.ndarray | None:
    """Interpolate FSL's useful interspersed-b0 movement onto DWI scans."""

    b0 = np.asarray(b0_indices, dtype=np.int64).reshape(-1)
    dwi = np.asarray(dwi_indices, dtype=np.int64).reshape(-1)
    movement = np.asarray(b0_movement_parameters, dtype=np.float64)
    if movement.shape != (b0.size, 6):
        raise ValueError("b0 movement parameters must have shape (N_b0, 6)")
    if total_scan_count < 1 or np.any(b0 < 0) or np.any(dwi < 0):
        raise ValueError("scan indices and total scan count must be valid")
    if (
        b0.size <= 2
        or float(b0[0]) >= 0.25 * total_scan_count
        or float(b0[-1]) <= 0.75 * total_scan_count
    ):
        return None

    interpolated = np.empty((dwi.size, 6), dtype=np.float64)
    for local_index, global_index in enumerate(dwi):
        upper = int(np.searchsorted(b0, global_index, side="right"))
        if upper == 0:
            interpolated[local_index] = movement[0]
        elif upper == b0.size:
            interpolated[local_index] = movement[-1]
        else:
            lower = upper - 1
            alpha = float(global_index - b0[lower]) / float(
                b0[upper] - b0[lower]
            )
            interpolated[local_index] = (
                (1.0 - alpha) * movement[lower] + alpha * movement[upper]
            )
    return interpolated


def run_eddy_dwi_iterations(
    fsl_scaled_scans: np.ndarray,
    bvecs: np.ndarray,
    brain_mask: np.ndarray,
    voxel_sizes_mm: tuple[float, float, float],
    phase_encoding_axis: int,
    phase_encoding_sign: int,
    readout_seconds: float,
    *,
    number_of_iterations: int = 5,
    number_of_hyperparameter_voxels: int = 1000,
    random_seed: int,
    bvals: np.ndarray | None = None,
    workers: int = 8,
    replace_outliers: bool = False,
    initial_movement_parameters: np.ndarray | None = None,
    initial_quadratic_ec_parameters: np.ndarray | None = None,
    susceptibility_field_hz: np.ndarray
    | PreparedEddySusceptibilityField
    | None = None,
    post_location_movement_transform: Callable[
        [np.ndarray, np.ndarray, np.ndarray], np.ndarray
    ]
    | None = None,
) -> EddyDwiRegistrationResult:
    """Run FSL's fixed no-TOPUP DWI registration and optional ``--repol``.

    Input scans must already carry EDDY's global signal scale.  This runner
    applies FSL's first-DWI location reference before final resampling; B0
    estimation remains a separate stage.
    """

    _validate_eddy_readout_seconds(readout_seconds)
    scans = np.asarray(fsl_scaled_scans, dtype=np.float32).copy()
    original_scans = scans.copy()
    vectors = np.asarray(bvecs, dtype=np.float64)
    shell_bvals = None if bvals is None else np.asarray(bvals, dtype=np.float64).reshape(-1)
    mask = np.asarray(brain_mask)
    if scans.ndim != 4 or scans.shape[3] < 2 or not np.all(np.isfinite(scans)):
        raise ValueError("fsl_scaled_scans must be finite with shape (X, Y, Z, N)")
    if vectors.shape != (3, scans.shape[3]) or not np.all(np.isfinite(vectors)):
        raise ValueError("bvecs must be finite with shape (3, N)")
    if shell_bvals is not None and (
        shell_bvals.shape != (scans.shape[3],)
        or not np.all(np.isfinite(shell_bvals))
        or np.any(shell_bvals <= 0.0)
    ):
        raise ValueError("bvals must contain one positive finite value per DWI")
    if mask.shape != scans.shape[:3] or np.count_nonzero(mask) == 0:
        raise ValueError("brain_mask must be nonempty and match the scan grid")
    if number_of_iterations < 1:
        raise ValueError("number_of_iterations must be positive")
    if workers < 1:
        raise ValueError("workers must be positive")
    if initial_movement_parameters is None:
        movement = np.zeros((scans.shape[3], 6), dtype=np.float64)
    else:
        movement = np.asarray(initial_movement_parameters, dtype=np.float64)
        if movement.shape != (scans.shape[3], 6) or not np.all(
            np.isfinite(movement)
        ):
            raise ValueError(
                "initial_movement_parameters must be finite with shape (N, 6)"
            )
        movement = movement.copy()
    if initial_quadratic_ec_parameters is None:
        eddy = np.zeros((scans.shape[3], 10), dtype=np.float64)
    else:
        eddy = np.asarray(initial_quadratic_ec_parameters, dtype=np.float64)
        if eddy.shape not in (
            (scans.shape[3], 9),
            (scans.shape[3], 10),
        ) or not np.all(np.isfinite(eddy)):
            raise ValueError(
                "initial_quadratic_ec_parameters must be finite with shape (N, 9 or 10)"
            )
        if eddy.shape[1] == 9:
            eddy = np.column_stack(
                (eddy, np.zeros(scans.shape[3], dtype=np.float64))
            )
        else:
            eddy = eddy.copy()
    prepared_field = _prepared_eddy_susceptibility_field(
        susceptibility_field_hz, scans.shape[:3]
    )
    parameter_count = 16 if prepared_field is not None else 15
    if prepared_field is not None and shell_bvals is None:
        raise ValueError("bvals are required when estimating TOPUP field offsets")
    history: list[EddyIterationResult] = []
    unwarped = np.empty_like(scans)
    volume_indices = tuple(range(scans.shape[3]))
    outlier_result: EddyOutlierResult | None = None
    stored_outliers = np.zeros((scans.shape[3], scans.shape[2]), dtype=bool)

    executor, previous_numba_threads = _create_numba_executor(
        workers, scans.shape[3]
    )

    def unwarp_volume(volume: int) -> EddyTransformResult:
        return transform_eddy_scan_to_model(
            scans[..., volume],
            movement[volume],
            eddy[volume],
            voxel_sizes_mm,
            phase_encoding_axis,
            phase_encoding_sign,
            readout_seconds,
            susceptibility_field_hz=prepared_field,
        )

    def load_prediction_state(
        error_variance_fudge_factor: float = 10.0,
    ) -> tuple[
        np.ndarray,
        EddyHyperparameterResult,
        EddySphericalGP,
        np.ndarray,
    ]:
        transformed_volumes = (
            list(executor.map(unwarp_volume, volume_indices))
            if executor is not None
            else list(map(unwarp_volume, volume_indices))
        )
        joint_mask = np.ones(scans.shape[:3], dtype=np.uint8)
        for volume, transformed in enumerate(transformed_volumes):
            unwarped[..., volume] = transformed.values
            joint_mask *= transformed.mask
        selected, _coordinates = select_fsl_gp_voxels(
            unwarped,
            np.asarray(joint_mask * (mask != 0), dtype=np.uint8),
            number_of_voxels=number_of_hyperparameter_voxels,
            random_seed=random_seed,
        )
        hyperparameter_result = estimate_spherical_gp_hyperparameters(
            selected,
            vectors,
            error_variance_fudge_factor=error_variance_fudge_factor,
        )
        gp = fit_spherical_gp_weights(
            vectors, hyperparameter_result.hyperparameters
        )
        with numba_threads(workers):
            predictions = predict_spherical_gp(unwarped, gp)
        return joint_mask, hyperparameter_result, gp, predictions

    def detect_outliers(
        predictions: np.ndarray, joint_mask: np.ndarray
    ) -> EddyOutlierResult:
        def scan_space_prediction(
            volume: int,
        ) -> tuple[np.ndarray, np.ndarray]:
            transformed = transform_eddy_model_to_scan(
                predictions[..., volume],
                movement[volume],
                eddy[volume],
                voxel_sizes_mm,
                phase_encoding_axis,
                phase_encoding_sign,
                readout_seconds,
                susceptibility_field_hz=prepared_field,
            )
            detection_mask = _eddy_scan_space_parameter_mask(
                np.asarray(joint_mask * (mask != 0), dtype=np.uint8),
                movement[volume],
                eddy[volume],
                voxel_sizes_mm,
                phase_encoding_axis,
                phase_encoding_sign,
                readout_seconds,
                prepared_field,
                coordinates=transformed.coordinates,
            )
            detection_mask *= transformed.mask
            return transformed.values, detection_mask

        transformed = (
            list(executor.map(scan_space_prediction, volume_indices))
            if executor is not None
            else list(map(scan_space_prediction, volume_indices))
        )
        scan_predictions = np.stack(
            tuple(item[0] for item in transformed), axis=3
        )
        scan_masks = np.stack(tuple(item[1] for item in transformed), axis=3)
        statistics = eddy_slice_statistics(
            original_scans, scan_predictions, scan_masks
        )
        previous = None if outlier_result is None else outlier_result.outlier_map
        return detect_eddy_slice_outliers(
            statistics, previous_outlier_map=previous
        )

    def replace_detected_outliers(
        detected: EddyOutlierResult,
        joint_mask: np.ndarray,
        hyperparameters: np.ndarray,
    ) -> bool:
        nonlocal stored_outliers
        flagged_volumes = _eddy_flagged_volumes(detected.outlier_map)
        if not flagged_volumes:
            return False
        leave_one_out_gp = fit_spherical_gp_weights(
            vectors, hyperparameters, exclude_target=True
        )
        with numba_threads(workers):
            leave_one_out_subset = predict_spherical_gp(
                unwarped,
                leave_one_out_gp,
                exclude_target=True,
                target_indices=flagged_volumes,
            )
        flagged_lookup = {
            volume: pos for pos, volume in enumerate(flagged_volumes)
        }

        def replacement_volume(
            volume: int,
        ) -> tuple[int, np.ndarray, np.ndarray]:
            transformed = transform_eddy_model_to_scan(
                leave_one_out_subset[..., flagged_lookup[volume]],
                movement[volume],
                eddy[volume],
                voxel_sizes_mm,
                phase_encoding_axis,
                phase_encoding_sign,
                readout_seconds,
                susceptibility_field_hz=prepared_field,
            )
            sampled_mask = _sample_eddy_trilinear_mirror_fsl_order(
                np.ascontiguousarray(joint_mask, dtype=np.float32),
                transformed.coordinates,
            )
            replacement_mask = np.asarray(
                transformed.mask * (sampled_mask > np.float32(0.9)),
                dtype=np.uint8,
            )
            return volume, transformed.values, replacement_mask

        replacements = (
            list(executor.map(replacement_volume, flagged_volumes))
            if executor is not None
            else list(map(replacement_volume, flagged_volumes))
        )
        for volume, predicted_scan, replacement_mask in replacements:
            current = detected.outlier_map[volume]
            _apply_eddy_outlier_slices(
                scans,
                original_scans,
                stored_outliers,
                current,
                predicted_scan,
                replacement_mask,
                volume,
            )
        return True

    try:
        for _iteration in range(number_of_iterations):
            joint_mask, hyperparameter_result, _gp, predictions = (
                load_prediction_state()
            )
            outlier_result = detect_outliers(predictions, joint_mask)
            if _iteration and replace_detected_outliers(
                outlier_result,
                joint_mask,
                hyperparameter_result.hyperparameters,
            ):
                # Recompute prediction state only when at least one volume was replaced.
                joint_mask, hyperparameter_result, _gp, predictions = (
                    load_prediction_state()
                )

            def update_volume(
                volume: int,
            ) -> tuple[np.ndarray, float, np.ndarray, np.ndarray, bool]:
                derivatives = eddy_parameter_derivatives(
                    predictions[..., volume],
                    movement[volume],
                    eddy[volume],
                    voxel_sizes_mm,
                    phase_encoding_axis,
                    phase_encoding_sign,
                    readout_seconds,
                    number_of_parameters=parameter_count,
                    susceptibility_field_hz=prepared_field,
                )
                parameter_mask = _eddy_scan_space_parameter_mask(
                    joint_mask,
                    movement[volume],
                    eddy[volume],
                    voxel_sizes_mm,
                    phase_encoding_axis,
                    phase_encoding_sign,
                    readout_seconds,
                    prepared_field,
                    coordinates=derivatives.base.coordinates,
                )
                update = eddy_gauss_newton_update(
                    derivatives, scans[..., volume], parameter_mask
                )
                candidate_movement = movement[volume] + update.update[:6]
                candidate_eddy = eddy[volume].copy()
                candidate_eddy[: parameter_count - 6] += update.update[6:]
                candidate = transform_eddy_model_to_scan(
                    predictions[..., volume],
                    candidate_movement,
                    candidate_eddy,
                    voxel_sizes_mm,
                    phase_encoding_axis,
                    phase_encoding_sign,
                    readout_seconds,
                    susceptibility_field_hz=prepared_field,
                )
                candidate_mask = _eddy_scan_space_parameter_mask(
                    joint_mask,
                    candidate_movement,
                    candidate_eddy,
                    voxel_sizes_mm,
                    phase_encoding_axis,
                    phase_encoding_sign,
                    readout_seconds,
                    prepared_field,
                    coordinates=candidate.coordinates,
                )
                candidate_mask *= candidate.mask
                candidate_mss = _eddy_masked_mss_fsl_order(
                    candidate.values, scans[..., volume], candidate_mask
                )
                return (
                    update.update,
                    update.mean_squared_error,
                    candidate_movement,
                    candidate_eddy,
                    candidate_mss <= update.mean_squared_error,
                )

            volume_results = (
                list(executor.map(update_volume, volume_indices))
                if executor is not None
                else list(map(update_volume, volume_indices))
            )
            updates = np.empty(
                (scans.shape[3], parameter_count), dtype=np.float64
            )
            mean_squared_errors = np.empty(scans.shape[3], dtype=np.float64)
            accepted = np.zeros(scans.shape[3], dtype=bool)
            for volume, volume_result in enumerate(volume_results):
                update, mss, candidate_movement, candidate_eddy, was_accepted = (
                    volume_result
                )
                updates[volume] = update
                mean_squared_errors[volume] = mss
                if was_accepted:
                    movement[volume] = candidate_movement
                    eddy[volume] = candidate_eddy
                    accepted[volume] = True
            history.append(
                EddyIterationResult(
                    hyperparameter_result.hyperparameters.copy(),
                    updates,
                    mean_squared_errors,
                    accepted,
                    joint_mask.copy(),
                )
            )
            if prepared_field is not None:
                movement, eddy = _separate_eddy_field_offset_from_movement(
                    movement,
                    eddy,
                    shell_bvals,
                    vectors,
                    scans.shape[:3],
                    voxel_sizes_mm,
                    phase_encoding_axis,
                    phase_encoding_sign,
                    readout_seconds,
                )
        movement = _apply_eddy_dwi_location_reference(
            movement, scans.shape[:3], voxel_sizes_mm
        )
        if post_location_movement_transform is not None:
            transformed_movement = np.asarray(
                post_location_movement_transform(
                    movement.copy(), eddy.copy(), scans.copy()
                ),
                dtype=np.float64,
            )
            if transformed_movement.shape != movement.shape or not np.all(
                np.isfinite(transformed_movement)
            ):
                raise ValueError(
                    "post-location movement transform returned an invalid array"
                )
            movement = transformed_movement
        final_joint_mask, final_hyperparameters, _gp, final_predictions = (
            load_prediction_state(error_variance_fudge_factor=1.0)
        )
        outlier_result = detect_outliers(final_predictions, final_joint_mask)
        replace_detected_outliers(
            outlier_result,
            final_joint_mask,
            final_hyperparameters.hyperparameters,
        )
        outlier_free_scans = scans.copy() if replace_outliers else None
        transformed_volumes = (
            list(executor.map(unwarp_volume, volume_indices))
            if executor is not None
            else list(map(unwarp_volume, volume_indices))
        )
        final_joint_mask = np.ones(scans.shape[:3], dtype=np.uint8)
        for volume, transformed in enumerate(transformed_volumes):
            unwarped[..., volume] = transformed.values
            final_joint_mask *= transformed.mask
    finally:
        _shutdown_numba_executor(executor, previous_numba_threads)
    rotated = rotate_bvecs_eddy(
        vectors,
        np.ones(scans.shape[3], dtype=np.float64),
        movement,
        scans.shape[:3],
        voxel_sizes_mm,
    )
    return EddyDwiRegistrationResult(
        movement.copy(),
        eddy.copy(),
        unwarped.copy(),
        rotated,
        tuple(history),
        final_joint_mask,
        None if outlier_result is None else outlier_result.outlier_map.copy(),
        outlier_free_scans,
        (scans if replace_outliers else original_scans).copy(),
    )


def _same_diffusion_shell(bvals: np.ndarray) -> bool:
    """Return FSL EDDY's template/mean/reassignment single-shell predicate."""

    return _is_single_fsl_shell(np.asarray(bvals, dtype=np.float64))


def run_simnibs46_eddy(
    scans: np.ndarray,
    bvals: np.ndarray,
    bvecs: np.ndarray,
    brain_mask: np.ndarray,
    voxel_sizes_mm: tuple[float, float, float],
    phase_encoding_axis: int,
    phase_encoding_sign: int,
    readout_seconds: float,
    *,
    random_seed: int,
    susceptibility_field_hz: np.ndarray
    | PreparedEddySusceptibilityField
    | None = None,
    workers: int = 8,
    replace_outliers: bool = True,
    align_shells_post_eddy: bool = True,
    progress: Callable[[str, int, int], None] | None = None,
) -> EddyRunResult:
    """Run the single-shell EDDY core on arrays in FSL internal radiological layout.

    Gradients, phase encoding, and movement parameters use FSL scaled-mm coordinates;
    NIfTI storage conversion is handled by the caller.
    """

    _validate_eddy_readout_seconds(readout_seconds)
    values = np.asarray(scans, dtype=np.float32)
    shell_values = np.asarray(bvals, dtype=np.float64).reshape(-1)
    vectors = np.asarray(bvecs, dtype=np.float64)
    mask = np.asarray(brain_mask)
    if values.ndim != 4 or values.shape[3] != shell_values.size:
        raise ValueError("scans and bvals must share the fourth-axis length")
    if vectors.shape != (3, shell_values.size):
        raise ValueError("bvecs must have shape (3, N) matching bvals")
    if not np.all(np.isfinite(values)) or not np.all(np.isfinite(shell_values)):
        raise ValueError("scans and bvals must be finite")
    if not np.all(np.isfinite(vectors)):
        raise ValueError("bvecs must be finite")
    if mask.shape != values.shape[:3] or np.count_nonzero(mask) == 0:
        raise ValueError("brain_mask must be nonempty and match the scan grid")
    if workers < 1:
        raise ValueError("workers must be positive")
    b0_indices = np.flatnonzero(shell_values <= 100.0)
    dwi_indices = np.flatnonzero(shell_values > 100.0)
    if b0_indices.size == 0 or dwi_indices.size < 2:
        raise ValueError("the fixed subset requires at least one b0 and two DWI scans")
    positive_bvals = shell_values[dwi_indices]
    if not _same_diffusion_shell(positive_bvals):
        raise ValueError("the fixed EDDY subset supports one diffusion shell")
    first_b0 = values[..., int(b0_indices[0])]
    mask_values = mask != 0
    first_b0_mean = float(np.mean(first_b0[mask_values], dtype=np.float64))
    if first_b0_mean == 0.0:
        raise ValueError("the first b0 has zero mean inside the brain mask")
    scale_factor = 100.0 / first_b0_mean
    scaled = np.asarray(values * np.float32(scale_factor), dtype=np.float32)
    prepared_field = _prepared_eddy_susceptibility_field(
        susceptibility_field_hz, values.shape[:3]
    )

    if progress is not None:
        progress("register_b0", 0, 1)
    if b0_indices.size > 1:
        b0_result = run_eddy_b0_iterations(
            scaled[..., b0_indices],
            mask,
            voxel_sizes_mm,
            phase_encoding_axis,
            phase_encoding_sign,
            readout_seconds,
            workers=workers,
            susceptibility_field_hz=prepared_field,
        )
    else:
        identity = transform_eddy_scan_to_model(
            scaled[..., int(b0_indices[0])],
            np.zeros(6, dtype=np.float64),
            np.zeros(10, dtype=np.float64),
            voxel_sizes_mm,
            phase_encoding_axis,
            phase_encoding_sign,
            readout_seconds,
            susceptibility_field_hz=prepared_field,
        )
        b0_result = EddyB0RegistrationResult(
            np.zeros((1, 6), dtype=np.float64),
            identity.values[..., None],
            (),
            identity.mask.copy(),
        )
    if progress is not None:
        progress("register_b0", 1, 1)
        progress("register_dwi", 0, 1)

    initial_dwi_movement = _interpolate_interspersed_b0_movement(
        b0_indices,
        dwi_indices,
        b0_result.movement_parameters,
        values.shape[3],
    )
    shell_translation = 0.0
    shell_alignment = np.zeros(6, dtype=np.float64)

    def align_after_location_reference(
        movement_parameters: np.ndarray,
        eddy_parameters: np.ndarray,
        current_scans: np.ndarray,
    ) -> np.ndarray:
        nonlocal shell_translation, shell_alignment
        dwi_unwarped = np.empty_like(current_scans)
        dwi_joint_mask = np.ones(values.shape[:3], dtype=np.uint8)
        for local_index in range(current_scans.shape[3]):
            transformed = transform_eddy_scan_to_model(
                current_scans[..., local_index],
                movement_parameters[local_index],
                eddy_parameters[local_index],
                voxel_sizes_mm,
                phase_encoding_axis,
                phase_encoding_sign,
                readout_seconds,
                susceptibility_field_hz=prepared_field,
            )
            dwi_unwarped[..., local_index] = transformed.values
            dwi_joint_mask *= transformed.mask
        shell_translation = estimate_eddy_shell_pe_translation(
            b0_result.unwarped_scans,
            dwi_unwarped,
            b0_result.joint_mask,
            dwi_joint_mask,
            voxel_sizes_mm,
            phase_encoding_axis,
        )
        shell_alignment = estimate_eddy_shell_rigid_alignment(
            b0_result.unwarped_scans,
            dwi_unwarped,
            b0_result.joint_mask,
            dwi_joint_mask,
            voxel_sizes_mm,
        )
        if align_shells_post_eddy:
            return apply_eddy_shell_rigid_alignment(
                movement_parameters,
                shell_alignment,
                values.shape[:3],
                voxel_sizes_mm,
            )
        return apply_eddy_shell_pe_translation(
            movement_parameters,
            shell_translation,
            values.shape[:3],
            voxel_sizes_mm,
            phase_encoding_axis,
        )

    dwi_result = run_eddy_dwi_iterations(
        scaled[..., dwi_indices],
        vectors[:, dwi_indices],
        mask,
        voxel_sizes_mm,
        phase_encoding_axis,
        phase_encoding_sign,
        readout_seconds,
        random_seed=random_seed,
        bvals=shell_values[dwi_indices],
        workers=workers,
        replace_outliers=replace_outliers,
        initial_movement_parameters=initial_dwi_movement,
        susceptibility_field_hz=prepared_field,
        post_location_movement_transform=align_after_location_reference,
    )
    if progress is not None:
        progress("register_dwi", 1, 1)
        progress("align_shells", 0, 1)
    dwi_movement = dwi_result.movement_parameters.copy()
    movement = np.zeros((values.shape[3], 6), dtype=np.float64)
    movement[b0_indices] = b0_result.movement_parameters
    movement[dwi_indices] = dwi_movement
    # Match FSL ECScanManager::ApplyLocationReference() (global index 0 reference)
    # before final resampling so both b0 and DWI share the same reference frame.
    applied_global_reference = int(b0_indices[0]) != 0
    if applied_global_reference:
        movement = _apply_eddy_dwi_location_reference(
            movement, values.shape[:3], voxel_sizes_mm, reference=0
        )
        dwi_movement = movement[dwi_indices].copy()
    if progress is not None:
        progress("align_shells", 1, 1)
        progress("final_resampling", 0, int(values.shape[3]))

    corrected_scaled = np.empty_like(scaled)
    if applied_global_reference:
        b0_joint_mask = np.ones(values.shape[:3], dtype=np.uint8)
        for global_index in b0_indices:
            transformed = transform_eddy_scan_to_model(
                scaled[..., int(global_index)],
                movement[int(global_index)],
                np.zeros(10, dtype=np.float64),
                voxel_sizes_mm,
                phase_encoding_axis,
                phase_encoding_sign,
                readout_seconds,
                susceptibility_field_hz=prepared_field,
            )
            corrected_scaled[..., int(global_index)] = transformed.values
            b0_joint_mask *= transformed.mask
        b0_result = EddyB0RegistrationResult(
            movement[b0_indices].copy(),
            corrected_scaled[..., b0_indices].copy(),
            b0_result.iterations,
            b0_joint_mask,
        )
    else:
        corrected_scaled[..., b0_indices] = b0_result.unwarped_scans
    dwi_scan_space = (
        dwi_result.formal_scan_space_scans
        if dwi_result.formal_scan_space_scans is not None
        else (
            dwi_result.outlier_free_scans
            if dwi_result.outlier_free_scans is not None
            else scaled[..., dwi_indices]
        )
    )

    final_joint_mask = b0_result.joint_mask.copy()
    if (
        replace_outliers
        and not applied_global_reference
        and dwi_result.formal_scan_space_scans is None
    ):
        # Reuse unwarped DWI scans directly when movement reference did not change.
        corrected_scaled[..., dwi_indices] = dwi_result.unwarped_scans
        final_joint_mask *= dwi_result.joint_mask
        if progress is not None:
            progress("final_resampling", values.shape[3], values.shape[3])
    else:
        def resample_dwi(local_index: int) -> tuple[int, np.ndarray, np.ndarray]:
            transformed = transform_eddy_scan_to_model(
                dwi_scan_space[..., local_index],
                dwi_movement[local_index],
                dwi_result.quadratic_ec_parameters[local_index],
                voxel_sizes_mm,
                phase_encoding_axis,
                phase_encoding_sign,
                readout_seconds,
                susceptibility_field_hz=prepared_field,
            )
            return local_index, transformed.values, transformed.mask

        dwi_local_indices = tuple(range(dwi_indices.size))
        executor, previous_numba_threads = _create_numba_executor(
            workers, dwi_indices.size
        )
        try:
            resampled_dwi = (
                list(executor.map(resample_dwi, dwi_local_indices))
                if executor is not None
                else list(map(resample_dwi, dwi_local_indices))
            )
        finally:
            _shutdown_numba_executor(executor, previous_numba_threads)
        for completed, (local_index, corrected, sampled_mask) in enumerate(
            resampled_dwi, start=1
        ):
            corrected_scaled[..., int(dwi_indices[local_index])] = corrected
            final_joint_mask *= sampled_mask
            if progress is not None:
                progress("final_resampling", int(b0_indices.size) + completed, values.shape[3])
        if progress is not None and b0_indices.size:
            progress("final_resampling", values.shape[3], values.shape[3])

    eddy = np.zeros((values.shape[3], 10), dtype=np.float64)
    eddy[dwi_indices] = dwi_result.quadratic_ec_parameters
    rotated = rotate_bvecs_eddy(
        vectors,
        shell_values,
        movement,
        values.shape[:3],
        voxel_sizes_mm,
    )
    outlier_map = np.zeros((values.shape[3], values.shape[2]), dtype=bool)
    if dwi_result.outlier_map is not None:
        outlier_map[dwi_indices] = dwi_result.outlier_map
    outlier_free = None
    if dwi_result.outlier_free_scans is not None:
        outlier_free_scaled = scaled.copy()
        outlier_free_scaled[..., dwi_indices] = dwi_result.outlier_free_scans
        outlier_free = np.asarray(
            outlier_free_scaled / np.float32(scale_factor), dtype=np.float32
        )
    corrected_scaled *= final_joint_mask[..., None]
    return EddyRunResult(
        np.asarray(corrected_scaled / np.float32(scale_factor), dtype=np.float32),
        movement,
        eddy,
        rotated,
        outlier_map,
        outlier_free,
        final_joint_mask,
        scale_factor,
        shell_translation,
        shell_alignment,
        b0_result,
        dwi_result,
    )


def run_eddy_nifti(
    dwi_file: str | Path,
    bvals_file: str | Path,
    bvecs_file: str | Path,
    brain_mask_file: str | Path,
    output_directory: str | Path,
    *,
    readout_seconds: float,
    phase_encoding_direction: str,
    susceptibility_field_file: str | Path | None = None,
    random_seed: int = 1,
    workers: int = 8,
    replace_outliers: bool = True,
    align_shells_post_eddy: bool = True,
    component_mode: str = "physical",
    progress: Callable[[str, int, int], None] | None = None,
) -> dict[str, object]:
    """Convert between NIfTI storage and FSL internal coordinates, run EDDY, and save outputs."""

    import nibabel as nib

    directions = {
        "x": (0, 1),
        "x-": (0, -1),
        "y": (1, 1),
        "y-": (1, -1),
        "z": (2, 1),
        "z-": (2, -1),
    }
    if phase_encoding_direction not in directions:
        raise ValueError("phase encoding direction must be x, x-, y, y-, z, or z-")
    _validate_eddy_readout_seconds(readout_seconds)
    if workers < 1:
        raise ValueError("workers must be positive")
    if random_seed < 0:
        raise ValueError("random seed must be nonnegative")
    if component_mode not in ("physical", "simnibs46-literal"):
        raise ValueError("component_mode must be physical or simnibs46-literal")
    source_dwi_image = nib.load(str(dwi_file))
    validate_fsl_raw_sampling(source_dwi_image)
    validate_fsl_raw_sampling(nib.load(str(brain_mask_file)))
    if susceptibility_field_file is not None:
        validate_fsl_raw_sampling(nib.load(str(susceptibility_field_file)))

    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=True)
    prepared_dwi = write_fsl_reoriented(
        dwi_file,
        output / "DWIraw.nii",
        float32=True,
        nonnegative=False,
    )
    prepared_mask = write_fsl_reoriented(
        brain_mask_file,
        output / "nodif_brain_mask.nii.gz",
    )
    image = nib.load(str(prepared_dwi))
    mask_image = nib.load(str(prepared_mask))
    scans = np.asarray(image.dataobj, dtype=np.float32)
    mask = np.asarray(mask_image.dataobj)
    if scans.ndim != 4:
        raise ValueError("DWI input must be four-dimensional")
    if mask.shape != scans.shape[:3]:
        raise ValueError("brain mask must match the DWI spatial shape")
    if not np.allclose(image.affine, mask_image.affine, rtol=0.0, atol=1.0e-6):
        raise ValueError("brain mask and DWI must share one affine")
    bvals, loaded_bvecs = load_gradients(bvals_file, bvecs_file)
    if component_mode == "physical":
        # Reordering storage axes must transform gradients; the internal x flip does not alter FSL bvecs.
        loaded_bvecs = reorient_bvecs_fsl(
            loaded_bvecs, source_dwi_image.affine
        )
    bvecs = loaded_bvecs.T
    if bvals.shape != (scans.shape[3],):
        raise ValueError("b-values must contain one value per DWI volume")

    susceptibility_field: np.ndarray | None = None
    if susceptibility_field_file is not None:
        prepared_field = write_fsl_reoriented(
            susceptibility_field_file,
            output / "susceptibility_field_hz.nii.gz",
            float32=True,
        )
        field_image = nib.load(str(prepared_field))
        susceptibility_field = np.asarray(field_image.dataobj, dtype=np.float32)
        if susceptibility_field.shape != scans.shape[:3]:
            raise ValueError("susceptibility field must match the DWI spatial shape")
        if not np.allclose(image.affine, field_image.affine, rtol=0.0, atol=1.0e-6):
            raise ValueError("susceptibility field and DWI must share one affine")

    phase_encoding_axis, phase_encoding_sign = directions[
        phase_encoding_direction
    ]
    voxel_sizes = tuple(float(value) for value in image.header.get_zooms()[:3])
    radiological_flip = np.linalg.det(image.affine[:3, :3]) > 0.0
    if radiological_flip:
        scans_internal = np.ascontiguousarray(scans[::-1])
        mask_internal = np.ascontiguousarray(mask[::-1])
        field_internal = (
            None
            if susceptibility_field is None
            else np.ascontiguousarray(susceptibility_field[::-1])
        )
    else:
        scans_internal, mask_internal = scans, mask
        field_internal = susceptibility_field
    started = perf_counter()
    result = run_simnibs46_eddy(
        scans_internal,
        bvals,
        bvecs,
        mask_internal,
        voxel_sizes,
        phase_encoding_axis,
        phase_encoding_sign,
        readout_seconds,
        random_seed=random_seed,
        susceptibility_field_hz=field_internal,
        workers=workers,
        replace_outliers=replace_outliers,
        align_shells_post_eddy=align_shells_post_eddy,
        progress=progress,
    )
    algorithm_seconds = perf_counter() - started
    # Restore spatial arrays only; movement, EC, shell transforms, and rotated bvecs stay in FSL coordinates.
    corrected_scans = (
        result.corrected_scans[::-1] if radiological_flip else result.corrected_scans
    )
    joint_mask = result.joint_mask[::-1] if radiological_flip else result.joint_mask
    outlier_free_scans = result.outlier_free_scans
    if radiological_flip and outlier_free_scans is not None:
        outlier_free_scans = outlier_free_scans[::-1]

    float_header = image.header.copy()
    float_header.set_data_dtype(np.float32)
    nib.save(
        nib.Nifti1Image(corrected_scans, image.affine, float_header),
        output / "corrected_dwi.nii.gz",
    )
    mask_header = mask_image.header.copy()
    mask_header.set_data_dtype(np.uint8)
    nib.save(
        nib.Nifti1Image(joint_mask.astype(np.uint8), image.affine, mask_header),
        output / "eddy_output_mask.nii.gz",
    )
    if outlier_free_scans is not None:
        nib.save(
            nib.Nifti1Image(outlier_free_scans, image.affine, float_header),
            output / "outlier_free_data.nii.gz",
        )
    parameters = np.column_stack(
        (result.movement_parameters, result.quadratic_ec_parameters)
    )
    np.savetxt(output / "eddy_parameters.txt", parameters, fmt="%.10g")
    np.savetxt(output / "rotated_bvecs", result.rotated_bvecs, fmt="%.10g")
    np.savetxt(output / "bvals", bvals[None, :], fmt="%.10g")
    np.savetxt(
        output / "outlier_map.txt", result.outlier_map.astype(np.uint8), fmt="%d"
    )
    np.savetxt(
        output / "shell_pe_translation.txt",
        np.asarray((result.shell_pe_translation_mm,))[None, :],
        fmt="%.10g",
    )
    np.savetxt(
        output / "shell_alignment_parameters.txt",
        result.shell_alignment_parameters[None, :],
        fmt="%.10g",
    )
    if result.dwi_registration.iterations:
        np.savetxt(
            output / "dwi_hyperparameter_history.txt",
            np.stack(
                [
                    iteration.hyperparameters
                    for iteration in result.dwi_registration.iterations
                ]
            ),
            fmt="%.10g",
        )
        np.savetxt(
            output / "dwi_update_history.txt",
            np.stack(
                [
                    iteration.updates.reshape(-1)
                    for iteration in result.dwi_registration.iterations
                ]
            ),
            fmt="%.10g",
        )

    report: dict[str, object] = {
        "status": "complete",
        "algorithm": "SimNIBS-4.6-eddy-repol-fixed-subset",
        "algorithm_seconds": algorithm_seconds,
        "input_shape": list(scans.shape),
        "voxel_sizes_mm": list(voxel_sizes),
        "phase_encoding_direction": phase_encoding_direction,
        "readout_seconds": readout_seconds,
        "workers": workers,
        "random_seed": random_seed,
        "replace_outliers": replace_outliers,
        "align_shells_post_eddy": align_shells_post_eddy,
        "susceptibility_field": susceptibility_field is not None,
        "raw_storage_reorientation": "fslreorient2std-compatible-no-interpolation",
        "component_mode": component_mode,
        "internal_coordinate_system": "fsl-radiological-scaled-mm",
        "internal_x_reflection": bool(radiological_flip),
        "outlier_slices": int(np.count_nonzero(result.outlier_map)),
        "joint_mask_voxels": int(np.count_nonzero(result.joint_mask)),
        "scale_factor": result.scale_factor,
        "shell_pe_translation_mm": result.shell_pe_translation_mm,
        "shell_alignment_parameters": result.shell_alignment_parameters.tolist(),
    }
    (output / "eddy_qa.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return report


def _separate_eddy_field_offset_from_movement(
    movement_parameters: np.ndarray,
    quadratic_ec_parameters: np.ndarray,
    bvals: np.ndarray,
    bvecs: np.ndarray,
    shape: tuple[int, int, int],
    voxel_sizes_mm: tuple[float, float, float],
    phase_encoding_axis: int,
    phase_encoding_sign: int,
    readout_seconds: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply FSL's default linear field-offset separation after one iteration."""

    movement = np.asarray(movement_parameters, dtype=np.float64).copy()
    eddy = np.asarray(quadratic_ec_parameters, dtype=np.float64).copy()
    shell_bvals = np.asarray(bvals, dtype=np.float64).reshape(-1)
    vectors = np.asarray(bvecs, dtype=np.float64)
    number_of_scans = movement.shape[0]
    if movement.shape != (number_of_scans, 6):
        raise ValueError("movement_parameters must have shape (N, 6)")
    if eddy.shape != (number_of_scans, 10):
        raise ValueError("quadratic_ec_parameters must have shape (N, 10)")
    if shell_bvals.shape != (number_of_scans,) or vectors.shape != (
        3,
        number_of_scans,
    ):
        raise ValueError("bvals and bvecs must match the parameter rows")

    normalized = np.empty_like(vectors)
    for scan in range(number_of_scans):
        norm = np.sqrt(
            vectors[0, scan] * vectors[0, scan]
            + vectors[2, scan] * vectors[2, scan]
            + vectors[1, scan] * vectors[1, scan]
        )
        if norm == 0.0 or not np.isfinite(norm):
            raise ValueError("DWI b-vectors must be finite and nonzero")
        normalized[:, scan] = vectors[:, scan] / norm

    design = normalized.T * (shell_bvals / 1000.0)[:, None]
    for column in range(design.shape[1]):
        column_mean = 0.0
        for row in range(design.shape[0]):
            column_mean += design[row, column]
        column_mean /= float(design.shape[0])
        for row in range(design.shape[0]):
            design[row, column] -= column_mean

    hz_to_mm = np.float64(
        voxel_sizes_mm[phase_encoding_axis]
        * phase_encoding_sign
        * readout_seconds
    )
    inverse_hz_to_mm = np.float64(1.0) / hz_to_mm
    hz = np.asarray(
        eddy[:, 9]
        + inverse_hz_to_mm * movement[:, phase_encoding_axis],
        dtype=np.float64,
    )
    try:
        projection = design @ np.linalg.inv(design.T @ design) @ design.T
    except np.linalg.LinAlgError as error:
        raise ValueError("DWI directions cannot fit FSL's linear offset model") from error
    fitted_hz = np.asarray(projection @ hz, dtype=np.float64)
    eddy[:, 9] = fitted_hz
    movement[:, phase_encoding_axis] = (hz - fitted_hz) * hz_to_mm
    movement = _apply_eddy_dwi_location_reference(
        movement, shape, voxel_sizes_mm
    )
    return movement, eddy


def _apply_eddy_dwi_location_reference(
    movement_parameters: np.ndarray,
    shape: tuple[int, int, int],
    voxel_sizes_mm: tuple[float, float, float],
    reference: int = 0,
) -> np.ndarray:
    """Apply FSL ``ECScanManager::set_reference`` to DWI movements."""

    movements = np.asarray(movement_parameters, dtype=np.float64)
    if movements.ndim != 2 or movements.shape[1] != 6:
        raise ValueError("movement_parameters must have shape (N, 6)")
    if not np.all(np.isfinite(movements)):
        raise ValueError("movement_parameters must be finite")
    if reference < 0 or reference >= movements.shape[0]:
        raise ValueError("reference must select one movement row")

    reference_inverse = _fsl_affine_inverse_4x4(
        _topup_movement_matrix(movements[reference], shape, voxel_sizes_mm)
    )
    referenced = np.empty_like(movements)
    for index, parameters in enumerate(movements):
        relative = _fsl_matrix_multiply_4x4(
            _topup_movement_matrix(parameters, shape, voxel_sizes_mm),
            reference_inverse,
        )
        referenced[index] = _topup_matrix_to_movement_parameters(
            relative, shape, voxel_sizes_mm
        )
    return referenced


def rotate_bvecs_eddy(
    bvecs: np.ndarray,
    bvals: np.ndarray,
    movement_parameters: np.ndarray,
    shape: tuple[int, int, int],
    voxel_sizes_mm: tuple[float, float, float],
) -> np.ndarray:
    """Rotate b-vectors by FSL's inverse volume movement matrices."""

    vectors = np.asarray(bvecs, dtype=np.float64)
    if vectors.ndim != 2 or vectors.shape[0] != 3:
        raise ValueError("bvecs must have shape (3, N)")
    values = np.asarray(bvals, dtype=np.float64).reshape(-1)
    movements = np.asarray(movement_parameters, dtype=np.float64)
    if values.shape != (vectors.shape[1],):
        raise ValueError("bvals must contain one value per b-vector")
    if (
        movements.ndim != 2
        or movements.shape[0] != vectors.shape[1]
        or movements.shape[1] < 6
    ):
        raise ValueError("movement_parameters must have shape (N, at least 6)")
    if (
        not np.all(np.isfinite(vectors))
        or not np.all(np.isfinite(values))
        or not np.all(np.isfinite(movements[:, :6]))
    ):
        raise ValueError("b-vectors, b-values, and movement parameters must be finite")
    output = np.empty_like(vectors)
    for index in range(vectors.shape[1]):
        vector = vectors[:, index]
        if values[index] != 0.0:
            norm = np.linalg.norm(vector)
            if norm == 0.0:
                raise ValueError("nonzero b-values require nonzero b-vectors")
            vector = vector / norm
        matrix = _topup_movement_matrix(movements[index, :6], shape, voxel_sizes_mm)
        output[:, index] = np.linalg.inv(matrix)[:3, :3] @ vector
        if values[index] != 0.0:
            output[:, index] /= np.linalg.norm(output[:, index])
    return output

