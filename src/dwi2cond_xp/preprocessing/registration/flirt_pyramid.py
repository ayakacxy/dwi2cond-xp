"""FSL FLIRT image and weight pyramid construction."""

from __future__ import annotations

from dataclasses import dataclass
import math

from numba import njit, prange
import numpy as np

from ..brain_mask import robust_intensity_limits


def _volume(values: np.ndarray, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=np.float32)
    if array.ndim != 3 or min(array.shape) < 2 or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be a finite 3D array of size at least two")
    # FSL uses x as the contiguous memory axis, matching this module's fixed z/y/x
    # traversal order.
    return np.asfortranarray(array)


def _sampling(matrix: np.ndarray, name: str) -> np.ndarray:
    values = np.asarray(matrix, dtype=np.float64)
    if values.shape != (4, 4) or not np.all(np.isfinite(values)):
        raise ValueError(f"{name} must be a finite 4x4 matrix")
    if abs(np.linalg.det(values[:3, :3])) < 1e-12:
        raise ValueError(f"{name} must be invertible")
    return values


def _background_value(volume: np.ndarray) -> float:
    xsize, ysize, zsize = volume.shape
    edge_x, edge_y, edge_z = min(2, xsize - 1), min(2, ysize - 1), min(2, zsize - 1)
    values: list[float] = []
    for edge in range(edge_z):
        for xindex in range(edge_x, xsize - edge_x):
            for yindex in range(edge_y, ysize - edge_y):
                values.extend(
                    (float(volume[xindex, yindex, edge]), float(volume[xindex, yindex, zsize - 1 - edge]))
                )
    for edge in range(edge_y):
        for xindex in range(edge_x, xsize - edge_x):
            for zindex in range(zsize):
                values.extend(
                    (float(volume[xindex, edge, zindex]), float(volume[xindex, ysize - 1 - edge, zindex]))
                )
    for edge in range(edge_x):
        for yindex in range(ysize):
            for zindex in range(zsize):
                values.extend(
                    (float(volume[edge, yindex, zindex]), float(volume[xsize - 1 - edge, yindex, zindex]))
                )
    ordered = np.sort(np.asarray(values, dtype=np.float64))
    return float(ordered[ordered.size // 10])


def _blur_kernel(final_voxel_size: float, initial_voxel_size: float) -> np.ndarray:
    ratio = float(final_voxel_size) / float(initial_voxel_size)
    if ratio < 1.1:
        return np.ones(1, dtype=np.float64)
    sigma = 0.85 * (ratio / 2.0)
    if sigma < 0.5:
        return np.ones(1, dtype=np.float64)
    size = int(sigma - 0.001) * 2 + 3
    middle = size // 2
    kernel = np.empty(size, dtype=np.float64)
    denom = sigma * sigma * 4.0
    for index in range(size):
        distance = float(index - middle)
        kernel[index] = math.exp(-(distance * distance) / denom)
    kernel /= np.sum(kernel)
    return kernel


@njit(cache=True, nogil=True, parallel=True, fastmath=False)
def _convolve_axis(
    source: np.ndarray, kernel: np.ndarray, axis: int, padding: float
) -> np.ndarray:
    nx, ny, nz = source.shape
    result = np.empty_like(source)
    middle = (kernel.size - 1) // 2
    for zindex in prange(nz):
        for yindex in range(ny):
            for xindex in range(nx):
                value = 0.0
                for kernel_index in range(kernel.size):
                    offset = kernel_index - middle
                    xx = xindex + (offset if axis == 0 else 0)
                    yy = yindex + (offset if axis == 1 else 0)
                    zz = zindex + (offset if axis == 2 else 0)
                    sample = (
                        np.float64(source[xx, yy, zz])
                        if (0 <= xx < nx and 0 <= yy < ny and 0 <= zz < nz)
                        else padding
                    )
                    value += sample * kernel[kernel_index]
                result[xindex, yindex, zindex] = np.float32(value)
    return result


def flirt_blur(
    volume: np.ndarray,
    voxel_sizes: np.ndarray,
    final_voxel_size: float,
    *,
    padding: float | None = None,
) -> np.ndarray:
    """Apply FSL ``blur`` kernels with constant background extrapolation."""

    values = _volume(volume, "volume")
    sizes = np.asarray(voxel_sizes, dtype=np.float64)
    if sizes.shape != (3,) or not np.all(np.isfinite(sizes)) or np.any(sizes <= 0):
        raise ValueError("voxel_sizes must contain three positive finite values")
    if not np.isfinite(final_voxel_size) or final_voxel_size <= 0:
        raise ValueError("final_voxel_size must be positive and finite")
    pad = 0.0 if padding is None else float(padding)
    if not math.isfinite(pad):
        raise ValueError("padding must be finite")
    result = values
    for axis in range(3):
        result = _convolve_axis(
            result, _blur_kernel(final_voxel_size, float(sizes[axis])), axis, pad
        )
    return result


@njit(cache=True, nogil=True, fastmath=False)
def _linear_sample(
    volume: np.ndarray, xvalue: float, yvalue: float, zvalue: float, padding: float
) -> float:
    xindex, yindex, zindex = int(xvalue), int(yvalue), int(zvalue)
    dx = xvalue - float(xindex)
    dy = yvalue - float(yindex)
    dz = zvalue - float(zindex)
    nx, ny, nz = volume.shape
    x0_ok = 0 <= xindex < nx
    x1_ok = 0 <= xindex + 1 < nx
    y0_ok = 0 <= yindex < ny
    y1_ok = 0 <= yindex + 1 < ny
    z0_ok = 0 <= zindex < nz
    z1_ok = 0 <= zindex + 1 < nz
    n000 = np.float64(volume[xindex, yindex, zindex]) if (x0_ok and y0_ok and z0_ok) else padding
    n001 = np.float64(volume[xindex, yindex, zindex + 1]) if (x0_ok and y0_ok and z1_ok) else padding
    n010 = np.float64(volume[xindex, yindex + 1, zindex]) if (x0_ok and y1_ok and z0_ok) else padding
    n011 = np.float64(volume[xindex, yindex + 1, zindex + 1]) if (x0_ok and y1_ok and z1_ok) else padding
    n100 = np.float64(volume[xindex + 1, yindex, zindex]) if (x1_ok and y0_ok and z0_ok) else padding
    n101 = np.float64(volume[xindex + 1, yindex, zindex + 1]) if (x1_ok and y0_ok and z1_ok) else padding
    n110 = np.float64(volume[xindex + 1, yindex + 1, zindex]) if (x1_ok and y1_ok and z0_ok) else padding
    n111 = np.float64(volume[xindex + 1, yindex + 1, zindex + 1]) if (x1_ok and y1_ok and z1_ok) else padding
    temp1 = (n100 - n000) * dx + n000
    temp2 = (n101 - n001) * dx + n001
    temp3 = (n110 - n010) * dx + n010
    temp4 = (n111 - n011) * dx + n011
    temp5 = (temp3 - temp1) * dy + temp1
    temp6 = (temp4 - temp2) * dy + temp2
    return (temp6 - temp5) * dz + temp5


@njit(cache=True, nogil=True, parallel=True, fastmath=False)
def _isotropic_kernel(
    volume: np.ndarray, steps: np.ndarray, shape: np.ndarray, padding: float
) -> np.ndarray:
    result = np.empty((shape[0], shape[1], shape[2]), dtype=np.float32)
    xcoordinates = np.empty(shape[0], dtype=np.float64)
    ycoordinates = np.empty(shape[1], dtype=np.float64)
    zcoordinates = np.empty(shape[2], dtype=np.float64)
    step_x, step_y, step_z = float(steps[0]), float(steps[1]), float(steps[2])
    for xindex in range(shape[0]):
        xcoordinates[xindex] = float(xindex) * step_x
    for yindex in range(shape[1]):
        ycoordinates[yindex] = float(yindex) * step_y
    for zindex in range(shape[2]):
        zcoordinates[zindex] = float(zindex) * step_z
    for zindex in prange(shape[2]):
        zvalue = zcoordinates[zindex]
        for yindex in range(shape[1]):
            yvalue = ycoordinates[yindex]
            for xindex in range(shape[0]):
                result[xindex, yindex, zindex] = np.float32(
                    _linear_sample(volume, xcoordinates[xindex], yvalue, zvalue, padding)
                )
    return result


def isotropic_resample(
    volume: np.ndarray,
    sampling_matrix: np.ndarray,
    scale: float,
    *,
    padding: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Reproduce NEWIMAGE ``isotropic_resample`` and its grid transform."""

    values = _volume(volume, "volume")
    sampling = _sampling(sampling_matrix, "sampling_matrix")
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("scale must be positive and finite")
    sizes = np.linalg.norm(sampling[:3, :3], axis=0)
    steps = float(scale) / sizes
    shape = np.maximum(1, np.floor(np.asarray(values.shape, dtype=np.float64) / steps).astype(np.int64))
    pad = 0.0 if padding is None else float(padding)
    output = _isotropic_kernel(values, steps, shape, pad)
    voxel_mapping = np.diag([float(steps[0]), float(steps[1]), float(steps[2]), 1.0])
    return output, sampling @ voxel_mapping


@njit(cache=True, nogil=True, parallel=True, fastmath=False)
def _subsample_kernel(volume: np.ndarray, padding: float) -> np.ndarray:
    nx, ny, nz = volume.shape
    output = np.empty(((nx + 1) // 2, (ny + 1) // 2, (nz + 1) // 2), dtype=np.float32)
    coefficients = np.array([0.125, 0.0625, 0.03125, 0.015625], dtype=np.float64)
    for zindex in prange(output.shape[2]):
        base_z = zindex * 2
        for yindex in range(output.shape[1]):
            base_y = yindex * 2
            for xindex in range(output.shape[0]):
                base_x = xindex * 2
                value = 0.0
                for zoffset in range(-1, 2):
                    zz = base_z + zoffset
                    for yoffset in range(-1, 2):
                        yy = base_y + yoffset
                        for xoffset in range(-1, 2):
                            xx = base_x + xoffset
                            distance = abs(xoffset) + abs(yoffset) + abs(zoffset)
                            sample = (
                                np.float64(volume[xx, yy, zz])
                                if (0 <= xx < nx and 0 <= yy < ny and 0 <= zz < nz)
                                else padding
                            )
                            value += sample * coefficients[distance]
                output[xindex, yindex, zindex] = np.float32(value)
    return output


def subsample_by_two(
    volume: np.ndarray, sampling_matrix: np.ndarray, *, padding: float | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Apply FLIRT's centered 27-point ``subsample_by_2`` kernel."""

    values = _volume(volume, "volume")
    sampling = _sampling(sampling_matrix, "sampling_matrix")
    pad = 0.0 if padding is None else float(padding)
    output = _subsample_kernel(values, pad)
    return output, sampling @ np.diag([2.0, 2.0, 2.0, 1.0])


def _filter_image(
    image: np.ndarray,
    weight: np.ndarray,
    operation,
) -> np.ndarray:
    binary = (weight > 0.01).astype(np.float32)
    numerator = operation(np.asarray(image * binary, dtype=np.float32))
    denominator = operation(binary)
    return np.divide(
        numerator,
        denominator,
        out=np.asarray(denominator, dtype=np.float32).copy(),
        where=denominator != 0,
    ).astype(np.float32, copy=False)


def _filter_weight(weight: np.ndarray, operation) -> np.ndarray:
    binary = (weight > 0.01).astype(np.float32)
    support = operation(binary) > 0.9
    filtered = operation(weight)
    return np.asarray(filtered * support, dtype=np.float32)


def _subsample_image_and_weight(
    image: np.ndarray, weight: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Share the identical binary-support convolution used by FSL image/weight filtering."""

    binary = (weight > 0.01).astype(np.float32)
    denominator = _subsample_kernel(binary, 0.0)
    numerator = _subsample_kernel(np.asarray(image * binary, dtype=np.float32), 0.0)
    filtered_image = np.divide(
        numerator,
        denominator,
        out=denominator.copy(),
        where=denominator != 0,
    ).astype(np.float32, copy=False)
    filtered_weight = (
        denominator
        if np.array_equal(weight, binary)
        else _subsample_kernel(weight, 0.0)
    )
    return filtered_image, np.asarray(
        filtered_weight * (denominator > 0.9), dtype=np.float32
    )


@dataclass(frozen=True)
class FlirtPyramidLevel:
    """Reference/moving images, weights, sampling and histogram count at one scale."""

    requested_scale: float
    reference: np.ndarray
    moving: np.ndarray
    reference_weight: np.ndarray
    moving_weight: np.ndarray
    reference_sampling: np.ndarray
    moving_sampling: np.ndarray
    bins: int


def build_flirt_pyramid(
    reference: np.ndarray,
    moving: np.ndarray,
    reference_weight: np.ndarray,
    moving_weight: np.ndarray,
    reference_sampling: np.ndarray,
    moving_sampling: np.ndarray,
    *,
    use_weights: bool = True,
) -> dict[int, FlirtPyramidLevel]:
    """Build the weighted or unweighted 8/4/2/minimum-scale FLIRT pyramid."""

    ref = _volume(reference, "reference")
    mov = _volume(moving, "moving")
    ref_weight = _volume(reference_weight, "reference_weight")
    mov_weight = _volume(moving_weight, "moving_weight")
    if ref_weight.shape != ref.shape or mov_weight.shape != mov.shape:
        raise ValueError("each weight must match its image")
    ref_sampling = _sampling(reference_sampling, "reference_sampling")
    mov_sampling = _sampling(moving_sampling, "moving_sampling")
    ref_min, ref_max = robust_intensity_limits(ref)
    mov_min, mov_max = robust_intensity_limits(mov)
    ref = np.clip(ref, ref_min, ref_max).astype(np.float32, copy=False)
    mov = np.clip(mov, mov_min, mov_max).astype(np.float32, copy=False)
    ref_sizes = np.linalg.norm(ref_sampling[:3, :3], axis=0)
    mov_sizes = np.linalg.norm(mov_sampling[:3, :3], axis=0)
    minimum_scale = int(math.ceil(max(float(ref_sizes.min()), float(mov_sizes.min()))))

    if use_weights:
        ref_binary = (ref_weight > 0.01).astype(np.float32)
        ref_numerator = np.asarray(ref * ref_binary, dtype=np.float32)
        numerator_blurred = flirt_blur(
            ref_numerator, ref_sizes, minimum_scale, padding=0.0
        )
        denominator_blurred = flirt_blur(
            ref_binary, ref_sizes, minimum_scale, padding=0.0
        )
        ref_base, ref_base_sampling = isotropic_resample(
            numerator_blurred, ref_sampling, minimum_scale, padding=0.0
        )
        denominator, _ = isotropic_resample(
            denominator_blurred, ref_sampling, minimum_scale, padding=0.0
        )
        ref_base = np.divide(
            ref_base,
            denominator,
            out=denominator.copy(),
            where=denominator != 0,
        ).astype(np.float32, copy=False)
        blurred_weight = (
            denominator_blurred
            if np.array_equal(ref_weight, ref_binary)
            else flirt_blur(ref_weight, ref_sizes, minimum_scale, padding=0.0)
        )
        ref_base_weight = (
            denominator
            if blurred_weight is denominator_blurred
            else isotropic_resample(
                blurred_weight, ref_sampling, minimum_scale, padding=0.0
            )[0]
        )
        ref_base_weight = np.asarray(
            ref_base_weight * (denominator > 0.9), dtype=np.float32
        )
    else:
        ref_padding = _background_value(ref)
        ref_blurred = flirt_blur(ref, ref_sizes, minimum_scale, padding=ref_padding)
        ref_base, ref_base_sampling = isotropic_resample(
            ref_blurred, ref_sampling, minimum_scale, padding=ref_padding
        )
        ref_base_weight = np.ones(ref_base.shape, dtype=np.float32)

    ref_base = np.asfortranarray(ref_base)
    ref_base_weight = np.asfortranarray(ref_base_weight)
    reference_levels: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {
        1: (ref_base, ref_base_weight, ref_base_sampling)
    }
    current_image, current_weight, current_sampling = (
        ref_base,
        ref_base_weight,
        ref_base_sampling,
    )
    for scale in (2, 4, 8):
        if minimum_scale >= scale - 0.1:
            reference_levels[scale] = (current_image, current_weight, current_sampling)
            continue
        if use_weights:
            current_image, current_weight = _subsample_image_and_weight(
                current_image, current_weight
            )
        else:
            current_image = _subsample_kernel(current_image, 0.0)
            current_weight = np.ones(current_image.shape, dtype=np.float32)
        current_image = np.asfortranarray(current_image)
        current_weight = np.asfortranarray(current_weight)
        current_sampling = current_sampling @ np.diag([2.0, 2.0, 2.0, 1.0])
        reference_levels[scale] = (current_image, current_weight, current_sampling)

    levels: dict[int, FlirtPyramidLevel] = {}
    moving_binary = (mov_weight > 0.01).astype(np.float32)
    moving_product = np.asarray(mov * moving_binary, dtype=np.float32)
    moving_padding = _background_value(mov)
    moving_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    active_scale = 8
    for requested_scale in (8, 4, 2, 1):
        if minimum_scale <= 1.25 * requested_scale:
            active_scale = requested_scale
        reference_level = reference_levels[active_scale]
        if active_scale not in moving_cache:
            if use_weights:
                moving_denominator = flirt_blur(
                    moving_binary, mov_sizes, active_scale, padding=0.0
                )
                moving_numerator = flirt_blur(
                    moving_product, mov_sizes, active_scale, padding=0.0
                )
                moving_level = np.divide(
                    moving_numerator,
                    moving_denominator,
                    out=moving_denominator.copy(),
                    where=moving_denominator != 0,
                ).astype(np.float32, copy=False)
                moving_level_weight = (
                    moving_denominator
                    if np.array_equal(mov_weight, moving_binary)
                    else flirt_blur(
                        mov_weight, mov_sizes, active_scale, padding=0.0
                    )
                )
                moving_level_weight = np.asarray(
                    moving_level_weight * (moving_denominator > 0.9), dtype=np.float32
                )
            else:
                moving_level = flirt_blur(
                    mov, mov_sizes, active_scale, padding=moving_padding
                )
                moving_level_weight = np.ones(mov.shape, dtype=np.float32)
            moving_level = np.asfortranarray(moving_level)
            moving_level_weight = np.asfortranarray(moving_level_weight)
            moving_cache[active_scale] = (moving_level, moving_level_weight)
        moving_level, moving_level_weight = moving_cache[active_scale]
        levels[requested_scale] = FlirtPyramidLevel(
            requested_scale=float(requested_scale),
            reference=reference_level[0],
            moving=moving_level,
            reference_weight=reference_level[1],
            moving_weight=moving_level_weight,
            reference_sampling=reference_level[2],
            moving_sampling=mov_sampling,
            bins=256 // active_scale,
        )
    return levels
