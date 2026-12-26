"""Spherical Gaussian process model, hyperparameter estimation, and slice outlier detection for EDDY."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import islice

import numpy as np
from numba import njit, prange


GP_VOXEL_SELECTION_ATTEMPT_LIMIT = 100_000_000


@dataclass(frozen=True)
class EddySliceStatistics:
    """Hold the per-volume, per-slice residual statistics used by FSL EDDY."""

    mean_difference: np.ndarray
    mean_squared_difference: np.ndarray
    voxel_count: np.ndarray


@dataclass(frozen=True)
class EddyOutlierResult:
    """Hold FSL-style slice outlier flags and normalized residual statistics."""

    outlier_map: np.ndarray
    n_standard_deviations: np.ndarray
    n_squared_standard_deviations: np.ndarray


@dataclass(frozen=True)
class EddySphericalGP:
    """Hold a fitted single-shell spherical GP and its prediction weights."""

    hyperparameters: np.ndarray
    covariance: np.ndarray
    prediction_weights: np.ndarray


@dataclass(frozen=True)
class EddyHyperparameterResult:
    """Hold FSL Nelder-Mead GP hyperparameters and convergence evidence."""

    hyperparameters: np.ndarray
    cost: float
    iterations: int
    converged: bool



def _glibc_rand_stream(seed: int):
    """Yield the glibc ``rand`` stream used by the Linux FSL reference."""

    if seed < 0 or seed > np.iinfo(np.uint32).max:
        raise ValueError("seed must be a uint32 value")
    effective_seed = 1 if seed == 0 else seed
    state = [effective_seed]
    for _index in range(1, 31):
        state.append((16807 * state[-1]) % 2147483647)
    state.extend((state[0], state[1], state[2]))
    for index in range(34, 344):
        state.append((state[index - 31] + state[index - 3]) & 0xFFFFFFFF)
    index = 344
    while True:
        state.append((state[index - 31] + state[index - 3]) & 0xFFFFFFFF)
        yield state[index] >> 1
        index += 1


def _glibc_rand_values(seed: int, count: int) -> np.ndarray:
    """Return a finite prefix of the Linux FSL reference random stream."""

    if count < 0:
        raise ValueError("random value count must be nonnegative")
    return np.fromiter(
        islice(_glibc_rand_stream(seed), count), dtype=np.int64, count=count
    )


def select_fsl_gp_voxels(
    scans: np.ndarray,
    mask: np.ndarray,
    *,
    number_of_voxels: int = 1000,
    random_seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Reproduce FSL ``DataSelector`` coordinate rejection with glibc ``rand``."""

    values = np.asarray(scans)
    mask_values = np.asarray(mask)
    if values.ndim != 4 or mask_values.shape != values.shape[:3]:
        raise ValueError("scans and mask must have shapes (X, Y, Z, N) and (X, Y, Z)")
    if number_of_voxels < 1 or np.count_nonzero(mask_values) < number_of_voxels:
        raise ValueError("number_of_voxels must fit within the nonzero mask")
    coordinates: list[tuple[int, int, int]] = []
    selected: set[tuple[int, int, int]] = set()
    random_values = _glibc_rand_stream(random_seed)
    attempts = 0
    while len(coordinates) < number_of_voxels:
        if attempts == GP_VOXEL_SELECTION_ATTEMPT_LIMIT:
            raise RuntimeError("unable to select the requested unique GP voxels")
        coordinate = tuple(
            int(next(random_values) % values.shape[axis]) for axis in range(3)
        )
        attempts += 1
        if mask_values[coordinate] != 0 and coordinate not in selected:
            selected.add(coordinate)
            coordinates.append(coordinate)
    coordinate_array = np.asarray(coordinates, dtype=np.int64)
    data = values[
        coordinate_array[:, 0], coordinate_array[:, 1], coordinate_array[:, 2], :
    ].astype(np.float64, copy=False)
    return data, coordinate_array


def spherical_gp_cv_cost(
    mean_corrected_data: np.ndarray,
    bvecs: np.ndarray,
    hyperparameters: np.ndarray,
) -> float:
    """Evaluate FSL's leave-one-out CV hyperparameter cost."""

    data = np.asarray(mean_corrected_data, dtype=np.float64)
    if data.ndim != 2 or data.shape[1] != np.asarray(bvecs).shape[1]:
        raise ValueError("GP data must have shape (V, N) matching bvecs")
    angles = _spherical_gp_angles_fsl_order(bvecs)
    covariance, _signal = _spherical_gp_covariance_from_angles_fsl_order(
        angles, hyperparameters
    )
    try:
        cholesky = np.linalg.cholesky(covariance)
    except np.linalg.LinAlgError:
        return float(np.finfo(np.float64).max)
    inverse_cholesky = np.linalg.inv(cholesky)
    inverse_covariance = inverse_cholesky.T @ inverse_cholesky
    qn = data @ inverse_covariance.T
    squared = np.sum(qn * qn, axis=0, dtype=np.float64)
    diagonal = np.diag(inverse_covariance)
    return float(
        np.sum(squared / (diagonal * diagonal), dtype=np.float64) / data.shape[1]
    )


def _fsl_zero_cost_difference(old: float, new: float, tolerance: float) -> bool:
    """Return the fractional cost convergence test from FSL ``nonlin``."""

    return 2.0 * abs(old - new) <= tolerance * (
        abs(old) + abs(new) + np.finfo(np.float64).eps
    )


def estimate_spherical_gp_hyperparameters(
    selected_shell_data: np.ndarray,
    bvecs: np.ndarray,
    *,
    error_variance_fudge_factor: float = 10.0,
    maximum_iterations: int = 500,
    fractional_cost_tolerance: float = 1.0e-8,
) -> EddyHyperparameterResult:
    """Run FSL's CV-cost, unit-simplex Nelder-Mead hyperparameter estimator."""

    data = np.asarray(selected_shell_data, dtype=np.float64)
    if data.ndim != 2 or data.shape[1] < 2 or not np.all(np.isfinite(data)):
        raise ValueError(
            "selected shell data must be a finite matrix with at least two scans"
        )
    if np.asarray(bvecs).shape != (3, data.shape[1]):
        raise ValueError("bvecs must have shape (3, N) matching selected shell data")
    if error_variance_fudge_factor < 1.0 or maximum_iterations < 1:
        raise ValueError("fudge factor and maximum iterations must be at least one")
    centered = data.copy()
    centered -= np.mean(centered, axis=1, keepdims=True)
    variance = float(np.mean(np.var(centered, axis=1, ddof=1), dtype=np.float64))
    if not np.isfinite(variance) or variance <= 0.0:
        raise ValueError("selected shell data must have positive directional variance")
    initial = np.array((0.9 * np.log(variance / 3.0), 0.45, np.log(variance / 3.0)))
    angles = _spherical_gp_angles_fsl_order(bvecs)

    def cost(parameters: np.ndarray) -> float:
        covariance, _signal = _spherical_gp_covariance_from_angles_fsl_order(
            angles, parameters
        )
        try:
            cholesky = np.linalg.cholesky(covariance)
        except np.linalg.LinAlgError:
            return float(np.finfo(np.float64).max)
        inverse_cholesky = np.linalg.inv(cholesky)
        inverse_covariance = inverse_cholesky.T @ inverse_cholesky
        qn = centered @ inverse_covariance.T
        squared = np.sum(qn * qn, axis=0, dtype=np.float64)
        diagonal = np.diag(inverse_covariance)
        return float(
            np.sum(squared / (diagonal * diagonal), dtype=np.float64)
            / centered.shape[1]
        )

    dimension = initial.size
    simplex = np.repeat(initial[None, :], dimension + 1, axis=0)
    for index in range(dimension):
        simplex[index + 1, index] += 1.0
    costs = np.asarray([cost(point) for point in simplex], dtype=np.float64)
    converged = False
    iterations = 0
    for iterations in range(maximum_iterations):
        best = int(np.argmin(costs))
        worst = int(np.argmax(costs))
        remaining = [index for index in range(dimension + 1) if index != worst]
        second_worst = max(remaining, key=lambda index: costs[index])
        if _fsl_zero_cost_difference(
            float(costs[worst]), float(costs[best]), fractional_cost_tolerance
        ):
            converged = True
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
    best = int(np.argmin(costs))
    result = simplex[best].copy()
    result[2] += np.log(error_variance_fudge_factor)
    return EddyHyperparameterResult(
        result, float(costs[best]), iterations + (0 if converged else 1), converged
    )


def spherical_gp_covariance(
    bvecs: np.ndarray, hyperparameters: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Build FSL's single-shell antipodal spherical covariance and signal kernel."""

    parameters = np.asarray(hyperparameters, dtype=np.float64)
    angles = _spherical_gp_angles_fsl_order(bvecs)
    if parameters.shape != (3,) or not np.all(np.isfinite(parameters)):
        raise ValueError(
            "single-shell spherical GP requires three finite hyperparameters"
        )
    return _spherical_gp_covariance_from_angles_fsl_order(angles, parameters)


def _spherical_gp_angles_fsl_order(bvecs: np.ndarray) -> np.ndarray:
    """Build FSL's ordered antipodal angle matrix once per b-vector table."""

    vectors = np.asarray(bvecs, dtype=np.float64)
    if vectors.ndim != 2 or vectors.shape[0] != 3 or vectors.shape[1] < 2:
        raise ValueError("single-shell bvecs must have shape (3, N) with N at least 2")
    unit = np.empty_like(vectors)
    for volume in range(vectors.shape[1]):
        squared_norm = (
            vectors[0, volume] * vectors[0, volume]
            + vectors[2, volume] * vectors[2, volume]
        ) + vectors[1, volume] * vectors[1, volume]
        norm = np.sqrt(squared_norm)
        if norm == 0.0 or not np.isfinite(norm):
            raise ValueError("single-shell b-vectors must be finite and nonzero")
        unit[:, volume] = vectors[:, volume] / norm
    angles = np.empty((vectors.shape[1], vectors.shape[1]), dtype=np.float64)
    for column in range(vectors.shape[1]):
        for row in range(column, vectors.shape[1]):
            dot_product = (
                unit[0, row] * unit[0, column]
                + unit[2, row] * unit[2, column]
            ) + unit[1, row] * unit[1, column]
            angle = np.arccos(min(1.0, abs(dot_product)))
            angles[row, column] = angle
            angles[column, row] = angle
    return angles


def _spherical_gp_covariance_from_angles_fsl_order(
    angles: np.ndarray, hyperparameters: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate FSL's covariance while reusing one invariant angle matrix."""

    parameters = np.asarray(hyperparameters, dtype=np.float64)
    if parameters.shape != (3,) or not np.all(np.isfinite(parameters)):
        raise ValueError(
            "single-shell spherical GP requires three finite hyperparameters"
        )
    signal_variance = np.exp(parameters[0])
    angular_scale = np.exp(parameters[1])
    ratio = angles / angular_scale
    signal = np.where(
        angles < angular_scale,
        signal_variance * (1.0 - 1.5 * ratio + 0.5 * ratio**3),
        0.0,
    )
    covariance = signal.copy()
    covariance.flat[:: covariance.shape[0] + 1] += np.exp(parameters[2])
    return covariance, signal


def fit_spherical_gp_weights(
    bvecs: np.ndarray,
    hyperparameters: np.ndarray,
    *,
    exclude_target: bool = False,
) -> EddySphericalGP:
    """Compute FSL ``PredVec`` weights for a fixed single-shell GP."""

    covariance, signal = spherical_gp_covariance(bvecs, hyperparameters)
    count = covariance.shape[0]
    if not exclude_target:
        weights = np.linalg.solve(covariance, signal.T).T
    else:
        weights = np.zeros_like(covariance)
        all_indices = np.arange(count)
        for target in range(count):
            retained = all_indices != target
            weights[target, retained] = np.linalg.solve(
                covariance[np.ix_(retained, retained)], signal[target, retained]
            )
    return EddySphericalGP(
        np.asarray(hyperparameters, dtype=np.float64).copy(), covariance, weights
    )


@njit(cache=True, nogil=True, parallel=True, fastmath=False)
def _predict_spherical_gp_kernel(
    flat_scans: np.ndarray,
    weights: np.ndarray,
    target_idx: np.ndarray,
    exclude_target: bool,
) -> tuple[np.ndarray, int]:
    """Predict single-shell GP volumes in parallel without materializing float64 copies."""

    n_vox = flat_scans.shape[0]
    n_vol = flat_scans.shape[1]
    n_out = target_idx.size
    out = np.zeros((n_vox, n_out), dtype=np.float32)
    chunk_size = 256
    n_chunks = (n_vox + chunk_size - 1) // chunk_size
    nonfinite_count = 0
    inv_nvol = 1.0 / float(n_vol)

    for chunk in prange(n_chunks):
        v0 = chunk * chunk_size
        v1 = v0 + chunk_size
        if v1 > n_vox:
            v1 = n_vox
        centered = np.empty(n_vol, dtype=np.float64)
        for v in range(v0, v1):
            total = 0.0
            bad = False
            for j in range(n_vol):
                val = float(flat_scans[v, j])
                if not np.isfinite(val):
                    bad = True
                    break
                total += val
            if bad:
                nonfinite_count += 1
                continue
            mean = total * inv_nvol
            zero_count = 0
            for j in range(n_vol):
                c = float(flat_scans[v, j]) - mean
                centered[j] = c
                if c == 0.0:
                    zero_count += 1
            for k in range(n_out):
                t = target_idx[k]
                zc = zero_count
                if exclude_target and centered[t] == 0.0:
                    zc -= 1
                if zc > 0:
                    out[v, k] = np.float32(0.0)
                    continue
                acc = 0.0
                for j in range(n_vol):
                    if exclude_target and j == t:
                        continue
                    acc += weights[t, j] * centered[j]
                out[v, k] = np.float32(acc + mean)
    return out, nonfinite_count


def predict_spherical_gp(
    scans: np.ndarray,
    model: EddySphericalGP,
    *,
    exclude_target: bool = False,
    target_indices: Sequence[int] | None = None,
) -> np.ndarray:
    """Predict single-shell volumes via a parallel mean-centered Numba kernel."""

    values = np.asarray(scans)
    n_vol = model.prediction_weights.shape[0]
    if values.ndim != 4 or values.shape[3] != n_vol:
        raise ValueError("scans must have shape (X, Y, Z, N) matching the GP")
    if values.dtype not in (np.float32, np.float64):
        values = values.astype(np.float64)
    else:
        values = np.ascontiguousarray(values)
    weights = np.ascontiguousarray(model.prediction_weights, dtype=np.float64)
    if target_indices is None:
        target_idx = np.arange(n_vol, dtype=np.int64)
    else:
        target_idx = np.asarray(list(target_indices), dtype=np.int64)
        if target_idx.size > 0 and (
            np.any(target_idx < 0) or np.any(target_idx >= n_vol)
        ):
            raise ValueError(f"target_indices must be within [0, {n_vol})")
    flat = values.reshape(-1, n_vol)
    predicted, nonfinite_count = _predict_spherical_gp_kernel(
        flat, weights, target_idx, bool(exclude_target)
    )
    if nonfinite_count > 0:
        raise ValueError("GP input scans must be finite")
    return predicted.reshape(values.shape[:3] + (target_idx.size,))


@njit(cache=True, parallel=True, nogil=True)
def _eddy_slice_statistics_fsl_order(
    observed: np.ndarray, predicted: np.ndarray, mask: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Accumulate FSL ``DiffStats`` with x as the innermost dimension."""

    volume_count = observed.shape[3]
    slice_count = observed.shape[2]
    means = np.zeros((volume_count, slice_count), dtype=np.float64)
    means_squared = np.zeros((volume_count, slice_count), dtype=np.float64)
    counts = np.zeros((volume_count, slice_count), dtype=np.int64)
    for item in prange(volume_count * slice_count):
        volume = item // slice_count
        slice_index = item - volume * slice_count
        mean = 0.0
        mean_squared = 0.0
        count = 0
        for y in range(observed.shape[1]):
            for x in range(observed.shape[0]):
                if mask[x, y, slice_index, volume] != 0:
                    difference = float(observed[x, y, slice_index, volume]) - float(
                        predicted[x, y, slice_index, volume]
                    )
                    mean += difference
                    mean_squared += difference * difference
                    count += 1
        counts[volume, slice_index] = count
        if count:
            means[volume, slice_index] = mean / count
            means_squared[volume, slice_index] = mean_squared / count
    return means, means_squared, counts


def eddy_slice_statistics(
    observed: np.ndarray, predicted: np.ndarray, mask: np.ndarray
) -> EddySliceStatistics:
    """Compute FSL ``DiffStats`` values with x-fastest slice accumulation."""

    observed_values = np.asarray(observed)
    predicted_values = np.asarray(predicted)
    mask_values = np.asarray(mask)
    if observed_values.ndim != 4 or predicted_values.shape != observed_values.shape:
        raise ValueError("observed and predicted must have matching shape (X, Y, Z, N)")
    if mask_values.shape not in (observed_values.shape[:3], observed_values.shape):
        raise ValueError("mask must be spatial or match the complete DWI shape")
    if not np.all(np.isfinite(observed_values)) or not np.all(
        np.isfinite(predicted_values)
    ):
        raise ValueError("observed and predicted values must be finite")
    if mask_values.ndim == 3:
        mask_values = np.broadcast_to(mask_values[..., None], observed_values.shape)
    means, means_squared, counts = _eddy_slice_statistics_fsl_order(
        np.ascontiguousarray(observed_values, dtype=np.float32),
        np.ascontiguousarray(predicted_values, dtype=np.float32),
        np.ascontiguousarray(mask_values, dtype=np.uint8),
    )
    return EddySliceStatistics(means, means_squared, counts)


def detect_eddy_slice_outliers(
    statistics: EddySliceStatistics,
    *,
    threshold_standard_deviations: float = 4.0,
    minimum_voxels: int = 250,
    consider_positive: bool = False,
    consider_squared: bool = False,
    previous_outlier_map: np.ndarray | None = None,
) -> EddyOutlierResult:
    """Apply FSL's default slice-wise ``ReplacementManager`` update."""

    mean = np.asarray(statistics.mean_difference, dtype=np.float64)
    squared = np.asarray(statistics.mean_squared_difference, dtype=np.float64)
    counts = np.asarray(statistics.voxel_count, dtype=np.int64)
    if mean.ndim != 2 or squared.shape != mean.shape or counts.shape != mean.shape:
        raise ValueError("slice statistics must have matching shape (N, Z)")
    if threshold_standard_deviations <= 0.0 or minimum_voxels < 1:
        raise ValueError("outlier threshold and minimum voxel count must be positive")
    eligible = counts >= minimum_voxels
    fit_eligible = eligible.copy()
    if previous_outlier_map is not None:
        previous = np.asarray(previous_outlier_map, dtype=bool)
        if previous.shape != mean.shape:
            raise ValueError("previous_outlier_map must match the statistics shape")
        fit_eligible &= ~previous
    item_count = int(np.count_nonzero(fit_eligible))
    mean_center = 0.0
    squared_center = 0.0
    total_voxels = 0
    for slice_index in range(mean.shape[1]):
        for volume in range(mean.shape[0]):
            if fit_eligible[volume, slice_index]:
                voxel_count = int(counts[volume, slice_index])
                mean_center += voxel_count * mean[volume, slice_index]
                squared_center += voxel_count * squared[volume, slice_index]
                total_voxels += voxel_count
    with np.errstate(divide="ignore", invalid="ignore"):
        mean_center = float(np.divide(np.float64(mean_center), total_voxels))
        squared_center = float(
            np.divide(np.float64(squared_center), total_voxels)
        )
    mean_variance = 0.0
    squared_variance = 0.0
    for slice_index in range(mean.shape[1]):
        for volume in range(mean.shape[0]):
            if fit_eligible[volume, slice_index]:
                voxel_count = int(counts[volume, slice_index])
                mean_delta = mean[volume, slice_index] - mean_center
                squared_delta = squared[volume, slice_index] - squared_center
                mean_variance += voxel_count * mean_delta * mean_delta
                squared_variance += voxel_count * squared_delta * squared_delta
    with np.errstate(divide="ignore", invalid="ignore"):
        mean_std = float(
            np.sqrt(np.divide(np.float64(mean_variance), item_count - 1))
        )
        squared_std = float(
            np.sqrt(np.divide(np.float64(squared_variance), item_count - 1))
        )
    normalized = np.zeros_like(mean)
    normalized_squared = np.zeros_like(mean)
    scale = np.zeros_like(mean)
    scale[eligible] = 1.0 / np.sqrt(counts[eligible])
    with np.errstate(divide="ignore", invalid="ignore"):
        normalized[eligible] = (mean[eligible] - mean_center) / (
            scale[eligible] * mean_std
        )
        normalized_squared[eligible] = (
            squared[eligible] - squared_center
        ) / (scale[eligible] * squared_std)
    outliers = eligible & (-normalized > threshold_standard_deviations)
    if consider_positive:
        outliers |= eligible & (normalized > threshold_standard_deviations)
    if consider_squared:
        outliers |= eligible & (normalized_squared > threshold_standard_deviations)
    return EddyOutlierResult(outliers, normalized, normalized_squared)
