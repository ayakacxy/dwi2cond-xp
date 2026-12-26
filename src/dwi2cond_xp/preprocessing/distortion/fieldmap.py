"""Fixed SimNIBS 4.6 GRE fieldmap and FUGUE path."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import json
from pathlib import Path
from time import perf_counter

import nibabel as nib
from numba import njit, prange
import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion, convolve1d, label

from dwi2cond_xp.core.runtime import numba_threads
from ..brain_mask import bet_brain_mask
from ..registration.flirt import FlirtRegistrationResult, register_flirt_affine
from dwi2cond_xp.core.image_ops import masked_percentile, median_filter_box
from dwi2cond_xp.core.orientation import validate_fsl_raw_sampling, write_fsl_reoriented
from dwi2cond_xp.core.resampling import resample_image
from dwi2cond_xp.core.transforms import (
    fsl_matrix_to_world,
    fsl_voxel_to_scaled_mm,
    world_matrix_to_fsl,
)


ProgressCallback = Callable[[str, int, int], None]
_DIRECTIONS = {
    "x": (0, 1),
    "x-": (0, -1),
    "y": (1, 1),
    "y-": (1, -1),
    "z": (2, 1),
    "z-": (2, -1),
}


@dataclass(frozen=True)
class FieldmapResult:
    """Store arrays, transforms, and unit contracts for the fixed P7 path."""

    field_radians_per_second: np.ndarray
    magnitude_brain: np.ndarray
    magnitude_mask: np.ndarray
    distorted_magnitude: np.ndarray
    dwi_to_fieldmap_fsl: np.ndarray
    field_dwi_radians_per_second: np.ndarray
    fieldmap_mask_dwi: np.ndarray
    voxel_shift: np.ndarray
    displacement_world_mm: np.ndarray
    corrected_b0: np.ndarray
    corrected_mask: np.ndarray
    registration: FlirtRegistrationResult


def phase_encoding_axis_sign(direction: str) -> tuple[int, int]:
    """Return the axis and sign for the six FUGUE/convertwarp strings."""

    try:
        return _DIRECTIONS[direction]
    except KeyError as error:
        raise ValueError("phase_encoding_direction must be x, x-, y, y-, z, or z-") from error


def prepare_radians_per_second(
    field: np.ndarray,
    mask: np.ndarray,
    *,
    median_filter: bool = True,
) -> tuple[np.ndarray, float]:
    """Reproduce optional ``-fmedian`` and in-mask ``-P 50`` offset removal."""

    values = np.asarray(field, dtype=np.float32)
    selected = np.asarray(mask) > 0
    if values.ndim != 3 or selected.shape != values.shape:
        raise ValueError("field and mask must be matching three-dimensional arrays")
    if not np.all(np.isfinite(values)) or not np.any(selected):
        raise ValueError("field must be finite and mask must select at least one voxel")
    filtered = median_filter_box(values) if median_filter else values.copy()
    offset = masked_percentile(filtered, selected.astype(np.float32), 50.0)
    return np.subtract(filtered, np.float32(offset), dtype=np.float32), offset


def voxel_shift_from_field(
    field_radians_per_second: np.ndarray,
    dwell_seconds: float,
    phase_encoding_direction: str,
) -> np.ndarray:
    """Generate an unsigned voxel-shift map using FSL ``fmap2pixshift_factor``."""

    field = np.asarray(field_radians_per_second, dtype=np.float32)
    axis, _ = phase_encoding_axis_sign(phase_encoding_direction)
    if field.ndim != 3 or not np.all(np.isfinite(field)):
        raise ValueError("field_radians_per_second must be a finite 3D array")
    if not np.isfinite(dwell_seconds) or dwell_seconds <= 0:
        raise ValueError("dwell_seconds must be positive and finite")
    factor = np.float32(field.shape[axis] * dwell_seconds / (2.0 * np.pi))
    return np.multiply(field, factor, dtype=np.float32)


def displacement_from_voxel_shift(
    voxel_shift: np.ndarray,
    affine: np.ndarray,
    phase_encoding_direction: str,
) -> np.ndarray:
    """Convert signed FSL internal voxel shifts into NIfTI world millimetres."""

    shift = np.asarray(voxel_shift, dtype=np.float32)
    matrix = np.asarray(affine, dtype=np.float64)
    axis, sign = phase_encoding_axis_sign(phase_encoding_direction)
    if shift.ndim != 3 or not np.all(np.isfinite(shift)):
        raise ValueError("voxel_shift must be a finite 3D array")
    if matrix.shape != (4, 4) or not np.all(np.isfinite(matrix)):
        raise ValueError("affine must be a finite 4x4 matrix")
    direction = matrix[:3, axis] * float(sign)
    if axis == 0 and _radiological_flip_required(matrix):
        direction *= -1.0
    return np.multiply(shift[..., None], direction, dtype=np.float64)


def _radiological_flip_required(affine: np.ndarray | None) -> bool:
    """Return whether a NIfTI array must flip its x axis to enter FSL internal coordinates."""

    if affine is None:
        return False
    matrix = np.asarray(affine, dtype=np.float64)
    if matrix.shape != (4, 4) or not np.all(np.isfinite(matrix)):
        raise ValueError("affine must be a finite 4x4 matrix")
    determinant = float(np.linalg.det(matrix[:3, :3]))
    if abs(determinant) < 1e-12:
        raise ValueError("affine must have nonsingular spatial axes")
    return determinant > 0.0


def fill_head_mask(mask: np.ndarray) -> np.ndarray:
    """Reproduce FUGUE ``fill_head_mask`` closing and corner-background hole filling."""

    original = np.asarray(mask) > 0
    if original.ndim != 3 or not np.any(original):
        raise ValueError("mask must be a nonempty three-dimensional binary array")
    structure = np.ones((3, 3, 3), dtype=bool)
    closed = binary_erosion(
        binary_dilation(original, structure=structure, border_value=0),
        structure=structure,
        border_value=1,
    )
    background_labels, _ = label(~closed)
    corners = {
        int(background_labels[xindex, yindex, zindex])
        for xindex in (0, closed.shape[0] - 1)
        for yindex in (0, closed.shape[1] - 1)
        for zindex in (0, closed.shape[2] - 1)
    }
    filled = closed.copy()
    for component in np.unique(background_labels):
        if component != 0 and int(component) not in corners:
            filled[background_labels == component] = True
    return filled.astype(np.uint8)


@njit(cache=True, nogil=True, parallel=True, fastmath=False)
def _extrapolate_holes_kernel(
    values: np.ndarray,
    valid_source: np.ndarray,
    hole_coords: np.ndarray,
    maximum_radius: int,
    default_value: float,
) -> np.ndarray:
    """Fill each hole voxel from the nearest nonempty box in parallel."""

    nx, ny, nz = values.shape
    out = values.copy()
    for idx in prange(hole_coords.shape[0]):
        xi = hole_coords[idx, 0]
        yi = hole_coords[idx, 1]
        zi = hole_coords[idx, 2]
        found = False
        for radius in range(1, maximum_radius):
            x0 = max(0, xi - radius)
            x1 = min(nx, xi + radius + 1)
            y0 = max(0, yi - radius)
            y1 = min(ny, yi + radius + 1)
            z0 = max(0, zi - radius)
            z1 = min(nz, zi + radius + 1)
            total = 0.0
            count = 0
            for x in range(x0, x1):
                for y in range(y0, y1):
                    for z in range(z0, z1):
                        if valid_source[x, y, z]:
                            total += float(values[x, y, z])
                            count += 1
            if count > 0:
                out[xi, yi, zi] = np.float32(total / count)
                found = True
                break
        if not found:
            out[xi, yi, zi] = np.float32(default_value)
    return out


@njit(cache=True, nogil=True, parallel=True, fastmath=False)
def _rigidextend_y_kernel(shift_y: np.ndarray, mask_y: np.ndarray) -> None:
    """Linearly interpolate and extend shift values along PE axis in-place."""

    nx, ny, nz = shift_y.shape
    for x in prange(nx):
        for z in range(nz):
            y = 0
            while y < ny:
                if mask_y[x, y, z] == 0:
                    stop = y + 1
                    while stop < ny and mask_y[x, stop, z] == 0:
                        stop += 1
                    first = y
                    start_val = float(shift_y[x, first - 1, z]) if first > 0 else 0.0
                    if stop < ny:
                        end_val = float(shift_y[x, stop, z])
                        last = stop
                    else:
                        end_val = start_val
                        last = ny - 1
                    if first == 0:
                        start_val = end_val
                    width = last - first
                    if width == 0:
                        shift_y[x, first, z] = np.float32(start_val)
                    else:
                        diff = end_val - start_val
                        inv_w = 1.0 / width
                        for pos in range(first, last + 1):
                            shift_y[x, pos, z] = np.float32(
                                diff * ((pos - first) * inv_w) + start_val
                            )
                    y = last
                y += 1


def extrapolate_field_holes(
    field: np.ndarray, original_mask: np.ndarray, filled_mask: np.ndarray
) -> np.ndarray:
    """Fill in-head holes using FUGUE's nearest valid box and 0.2/0.6/0.2 smoothing."""

    values = np.asarray(field, dtype=np.float32)
    original = np.asarray(original_mask) > 0
    enlarged = np.asarray(filled_mask) > 0
    if values.ndim != 3 or original.shape != values.shape or enlarged.shape != values.shape:
        raise ValueError("field and masks must share a three-dimensional grid")
    holes = enlarged & ~original
    if not np.any(holes):
        return values.copy()
    maximum_radius = min(size - 1 for size in values.shape)
    ordered = np.sort(values.reshape(-1))
    default = float(ordered[int(np.floor(ordered.size * 0.5))])
    hole_coords = np.ascontiguousarray(np.argwhere(holes), dtype=np.int64)
    extrapolated = _extrapolate_holes_kernel(
        np.ascontiguousarray(values),
        np.ascontiguousarray(original & ~holes),
        hole_coords,
        maximum_radius,
        default,
    )
    kernel = np.asarray([0.2, 0.6, 0.2], dtype=np.float64)
    smoothed = extrapolated.astype(np.float64)
    normalization = (original | holes).astype(np.float64)
    for axis in range(3):
        smoothed = convolve1d(smoothed, kernel, axis=axis, mode="constant", cval=0.0)
        normalization = convolve1d(
            normalization, kernel, axis=axis, mode="constant", cval=0.0
        )
    smoothed = smoothed / (normalization + 0.0001)
    extrapolated[holes] = smoothed[holes].astype(np.float32)
    return extrapolated


def _fsl_background_value(values: np.ndarray) -> float:
    """Return the tenth percentile over the two-layer NEWIMAGE ``backgroundval`` boundary."""

    volume = np.asarray(values, dtype=np.float32)
    edge_x = min(2, volume.shape[0] - 1)
    edge_y = min(2, volume.shape[1] - 1)
    edge_z = min(2, volume.shape[2] - 1)
    boundary: list[np.float32] = []
    for edge in range(edge_z):
        for xindex in range(edge_x, volume.shape[0] - edge_x):
            for yindex in range(edge_y, volume.shape[1] - edge_y):
                boundary.extend(
                    (volume[xindex, yindex, edge], volume[xindex, yindex, -1 - edge])
                )
    for edge in range(edge_y):
        for xindex in range(edge_x, volume.shape[0] - edge_x):
            for zindex in range(volume.shape[2]):
                boundary.extend(
                    (volume[xindex, edge, zindex], volume[xindex, -1 - edge, zindex])
                )
    for edge in range(edge_x):
        for yindex in range(volume.shape[1]):
            for zindex in range(volume.shape[2]):
                boundary.extend(
                    (volume[edge, yindex, zindex], volume[-1 - edge, yindex, zindex])
                )
    ordered = np.sort(np.asarray(boundary, dtype=np.float32))
    return float(ordered[ordered.size // 10])


def regularize_voxel_shift(
    voxel_shift: np.ndarray,
    mask: np.ndarray,
    phase_encoding_direction: str,
    *,
    affine: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Fill fieldmap holes and extrapolate in FSL coordinates; input must be internal if affine is omitted."""

    shift = np.asarray(voxel_shift, dtype=np.float32)
    original = (np.asarray(mask) > 0).astype(np.uint8)
    if shift.ndim != 3 or original.shape != shift.shape:
        raise ValueError("voxel_shift and mask must share a three-dimensional grid")
    if _radiological_flip_required(affine):
        regularized, filled = regularize_voxel_shift(
            shift[::-1], original[::-1], phase_encoding_direction
        )
        return regularized[::-1].copy(), filled[::-1].copy()
    axis, sign = phase_encoding_axis_sign(phase_encoding_direction)
    filled = fill_head_mask(original)
    regularized = extrapolate_field_holes(shift, original, filled)
    shift_y = np.moveaxis(regularized, axis, 1)
    mask_y = np.moveaxis(filled, axis, 1)
    if sign < 0:
        shift_y = shift_y[:, ::-1, :]
        mask_y = mask_y[:, ::-1, :]
    shift_y = np.ascontiguousarray(shift_y)
    mask_y = np.ascontiguousarray(mask_y, dtype=np.uint8)
    _rigidextend_y_kernel(shift_y, mask_y)
    if sign < 0:
        shift_y = shift_y[:, ::-1, :]
    return np.moveaxis(shift_y, 1, axis), filled


@njit(cache=True, nogil=True, parallel=True, fastmath=False)
def _forward_warp_y(source: np.ndarray, shift: np.ndarray) -> np.ndarray:
    """O(N_x * N_y * N_z) forward warp along +y using bounded half-voxel overlap."""

    nx, ny, nz = source.shape
    output = np.zeros(source.shape, dtype=np.float32)
    line_count = nx * nz
    for line in prange(line_count):
        xindex = line // nz
        zindex = line - xindex * nz
        for yindex in range(ny):
            intensity = float(source[xindex, yindex, zindex])
            if intensity == 0.0:
                continue
            center = float(yindex) + float(shift[xindex, yindex, zindex])
            next_center = (
                float(yindex + 1) + float(shift[xindex, yindex + 1, zindex])
                if yindex + 1 < ny
                else center + 1.0
            )
            prev_center = (
                float(yindex - 1) + float(shift[xindex, yindex - 1, zindex])
                if yindex > 0
                else center - 1.0
            )
            left_edge = 0.5 * (center + prev_center)
            right_edge = 0.5 * (center + next_center)
            for endpoint in range(2):
                first = left_edge if endpoint == 0 else center
                second = center if endpoint == 0 else right_edge
                lower = first if first <= second else second
                upper = second if first <= second else first
                width = upper - lower
                if width <= 0.0:
                    continue
                t0 = max(0, int(np.floor(lower + 0.5)))
                t1 = min(ny - 1, int(np.ceil(upper - 0.5)))
                if t0 > t1:
                    continue
                scale = 0.5 * intensity / width
                for target in range(t0, t1 + 1):
                    t_left = float(target) - 0.5
                    t_right = float(target) + 0.5
                    left = lower if lower >= t_left else t_left
                    right = upper if upper <= t_right else t_right
                    length = right - left
                    if length > 0.0:
                        output[xindex, target, zindex] = np.float32(
                            float(output[xindex, target, zindex]) + scale * length
                        )
    return output


def forward_warp_magnitude(
    magnitude: np.ndarray,
    voxel_shift: np.ndarray,
    phase_encoding_direction: str,
    *,
    workers: int = 8,
    affine: np.ndarray | None = None,
) -> np.ndarray:
    """Run FUGUE forward warping and restore storage axes; input must be internal if affine is omitted."""

    source = np.asarray(magnitude, dtype=np.float32)
    shift = np.asarray(voxel_shift, dtype=np.float32)
    axis, sign = phase_encoding_axis_sign(phase_encoding_direction)
    if source.ndim != 3 or shift.shape != source.shape:
        raise ValueError("magnitude and voxel_shift must be matching 3D arrays")
    if workers < 1:
        raise ValueError("workers must be positive")
    if _radiological_flip_required(affine):
        warped = forward_warp_magnitude(
            source[::-1], shift[::-1], phase_encoding_direction, workers=workers
        )
        return warped[::-1].copy()
    source_y = np.moveaxis(source, axis, 1)
    shift_y = np.moveaxis(shift, axis, 1)
    if sign < 0:
        source_y = source_y[:, ::-1, :]
        shift_y = shift_y[:, ::-1, :]
    with numba_threads(workers):
        warped = _forward_warp_y(
            np.ascontiguousarray(source_y), np.ascontiguousarray(shift_y)
        )
    if sign < 0:
        warped = warped[:, ::-1, :]
    return np.moveaxis(warped, 1, axis)


def run_fieldmap(
    magnitude: np.ndarray,
    field_radians_per_second: np.ndarray,
    magnitude_mask: np.ndarray,
    b0_brain: np.ndarray,
    b0_mask: np.ndarray,
    magnitude_affine: np.ndarray,
    b0_affine: np.ndarray,
    *,
    dwell_seconds: float,
    phase_encoding_direction: str,
    workers: int = 8,
    median_filter: bool = True,
    progress: ProgressCallback | None = None,
) -> FieldmapResult:
    """Execute the complete fixed GRE fieldmap path for rad/s input."""

    mag = np.asarray(magnitude, dtype=np.float32)
    mask = (np.asarray(magnitude_mask) > 0).astype(np.float32)
    b0 = np.asarray(b0_brain, dtype=np.float32)
    nodif_mask = (np.asarray(b0_mask) > 0).astype(np.uint8)
    if mag.ndim != 3 or mask.shape != mag.shape:
        raise ValueError("magnitude and magnitude_mask must share a 3D grid")
    if b0.ndim != 3 or nodif_mask.shape != b0.shape:
        raise ValueError("b0_brain and b0_mask must share a 3D grid")
    magnitude_brain = np.multiply(mag, mask, dtype=np.float32)
    field, _ = prepare_radians_per_second(
        field_radians_per_second, mask, median_filter=median_filter
    )
    shift_magnitude = voxel_shift_from_field(
        field, dwell_seconds, phase_encoding_direction
    )
    shift_magnitude, _ = regularize_voxel_shift(
        shift_magnitude, mask, phase_encoding_direction, affine=magnitude_affine
    )
    distorted = forward_warp_magnitude(
        magnitude_brain,
        shift_magnitude,
        phase_encoding_direction,
        workers=workers,
        affine=magnitude_affine,
    )
    if progress:
        progress("fieldmap_prepare", 1, 4)

    reference_sampling = fsl_voxel_to_scaled_mm(distorted.shape, magnitude_affine)
    moving_sampling = fsl_voxel_to_scaled_mm(b0.shape, b0_affine)
    qsform = world_matrix_to_fsl(
        np.eye(4), b0.shape, b0_affine, distorted.shape, magnitude_affine
    )
    registration = register_flirt_affine(
        distorted,
        b0,
        np.ones_like(distorted, dtype=np.float32),
        np.ones_like(b0, dtype=np.float32),
        reference_sampling,
        moving_sampling,
        degrees_of_freedom=6,
        qsform_matrix=qsform,
        workers=workers,
        cost_function="mutual_information",
    )
    dwi_to_fieldmap_world = fsl_matrix_to_world(
        registration.matrix,
        b0.shape,
        b0_affine,
        distorted.shape,
        magnitude_affine,
    )
    fieldmap_to_dwi_world = np.linalg.inv(dwi_to_fieldmap_world)
    if progress:
        progress("fieldmap_register", 2, 4)

    field_dwi = resample_image(
        field,
        magnitude_affine,
        b0.shape,
        b0_affine,
        fieldmap_to_dwi_world,
        interpolation="linear",
        cval=_fsl_background_value(field),
        linear_extrapolation="fsl",
    )
    mask_dwi_float = resample_image(
        mask,
        magnitude_affine,
        b0.shape,
        b0_affine,
        fieldmap_to_dwi_world,
        interpolation="linear",
        linear_extrapolation="fsl",
    )
    mask_dwi = (mask_dwi_float >= np.float32(0.5)).astype(np.uint8)
    shift = voxel_shift_from_field(field_dwi, dwell_seconds, phase_encoding_direction)
    unmasked_shift, filled_mask_dwi = regularize_voxel_shift(
        shift, mask_dwi, phase_encoding_direction, affine=b0_affine
    )
    # FSL fugue -u unwarps using the unmasked rigidextend_y field; mask only --saveshift.
    displacement = displacement_from_voxel_shift(
        unmasked_shift, b0_affine, phase_encoding_direction
    )
    shift = np.multiply(unmasked_shift, filled_mask_dwi, dtype=np.float32)
    corrected = resample_image(
        b0,
        b0_affine,
        b0.shape,
        b0_affine,
        np.eye(4),
        interpolation="linear",
        reference_to_moving_displacement=displacement,
    )
    unwarped_b0_mask = resample_image(
        nodif_mask,
        b0_affine,
        b0.shape,
        b0_affine,
        np.eye(4),
        interpolation="sinc-applywarp",
        reference_to_moving_displacement=displacement,
    )
    corrected_mask = (
        np.multiply(unwarped_b0_mask, mask_dwi, dtype=np.float32) > 0
    ).astype(np.uint8)
    corrected = np.multiply(corrected, corrected_mask, dtype=np.float32)
    if progress:
        progress("fieldmap_warp", 4, 4)
    return FieldmapResult(
        field,
        magnitude_brain,
        mask.astype(np.uint8),
        distorted,
        registration.matrix,
        field_dwi,
        mask_dwi,
        shift,
        displacement,
        corrected,
        corrected_mask,
        registration,
    )


def _load_3d(path: str | Path, name: str) -> tuple[nib.spatialimages.SpatialImage, np.ndarray]:
    """Read a finite three-dimensional NIfTI image."""

    image = nib.load(str(path))
    if len(image.shape) == 4 and image.shape[3] >= 1:
        values = np.asarray(image.dataobj[..., 0], dtype=np.float32)
    elif len(image.shape) == 3:
        values = np.asarray(image.dataobj, dtype=np.float32)
    else:
        raise ValueError(f"{name} must be 3D or have a nonempty fourth dimension")
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{name} contains NaN or Inf")
    return image, values


def _save_like(
    values: np.ndarray,
    reference: nib.spatialimages.SpatialImage,
    output: Path,
    dtype: np.dtype | type[np.generic] = np.float32,
) -> None:
    """Write a NIfTI image while preserving the reference geometry."""

    header = reference.header.copy()
    header.set_data_dtype(dtype)
    image = nib.Nifti1Image(np.asarray(values, dtype=dtype), reference.affine, header)
    image.set_qform(reference.get_qform(), int(reference.header["qform_code"]))
    image.set_sform(reference.get_sform(), int(reference.header["sform_code"]))
    nib.save(image, str(output))


def run_fieldmap_nifti(
    magnitude_file: str | Path,
    field_radians_per_second_file: str | Path,
    b0_brain_file: str | Path,
    output_directory: str | Path,
    *,
    dwell_milliseconds: float,
    phase_encoding_direction: str,
    magnitude_mask_file: str | Path | None = None,
    b0_mask_file: str | Path | None = None,
    workers: int = 8,
    bet_backend: str = "optimized",
    median_filter: bool = True,
    progress: ProgressCallback | None = None,
) -> dict[str, object]:
    """Run the P7 NIfTI CLI and write a world-mm displacement directly composable by legacy."""

    started = perf_counter()
    if not np.isfinite(dwell_milliseconds) or dwell_milliseconds <= 0:
        raise ValueError("dwell_milliseconds must be positive and finite")
    for path in (
        magnitude_file, field_radians_per_second_file, b0_brain_file,
        magnitude_mask_file, b0_mask_file,
    ):
        if path is not None:
            validate_fsl_raw_sampling(nib.load(str(path)))
    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=True)
    prepared_magnitude = write_fsl_reoriented(
        magnitude_file, output / "magnitude_reoriented.nii.gz", float32=True
    )
    prepared_field = write_fsl_reoriented(
        field_radians_per_second_file,
        output / "field_reoriented_radians_per_second.nii.gz",
        float32=True,
    )
    prepared_b0 = write_fsl_reoriented(
        b0_brain_file, output / "b0_brain_reoriented.nii.gz", float32=True
    )
    magnitude_image, magnitude = _load_3d(prepared_magnitude, "magnitude")
    field_image, field = _load_3d(prepared_field, "fieldmap")
    b0_image, b0 = _load_3d(prepared_b0, "b0 brain")
    if magnitude.shape != field.shape or not np.allclose(
        magnitude_image.affine, field_image.affine, rtol=0.0, atol=1e-5
    ):
        raise ValueError("magnitude and fieldmap must share a grid")
    if magnitude_mask_file is None:
        bet = bet_brain_mask(
            magnitude,
            nib.affines.voxel_sizes(magnitude_image.affine),
            fractional_threshold=0.5,
            workers=workers,
            backend=bet_backend,
        )
        magnitude_mask = bet.mask
    else:
        prepared_magnitude_mask = write_fsl_reoriented(
            magnitude_mask_file,
            output / "magnitude_mask_reoriented.nii.gz",
        )
        mask_image, magnitude_mask = _load_3d(
            prepared_magnitude_mask, "magnitude mask"
        )
        if mask_image.shape[:3] != magnitude.shape or not np.allclose(
            mask_image.affine, magnitude_image.affine, rtol=0.0, atol=1e-5
        ):
            raise ValueError("magnitude mask must match magnitude")
    if b0_mask_file is None:
        b0_mask = b0 > 0
    else:
        prepared_b0_mask = write_fsl_reoriented(
            b0_mask_file,
            output / "b0_mask_reoriented.nii.gz",
        )
        mask_image, b0_mask = _load_3d(prepared_b0_mask, "b0 mask")
        if mask_image.shape[:3] != b0.shape or not np.allclose(
            mask_image.affine, b0_image.affine, rtol=0.0, atol=1e-5
        ):
            raise ValueError("b0 mask must match b0 brain")
    result = run_fieldmap(
        magnitude,
        field,
        magnitude_mask,
        b0,
        b0_mask,
        magnitude_image.affine,
        b0_image.affine,
        dwell_seconds=dwell_milliseconds / 1000.0,
        phase_encoding_direction=phase_encoding_direction,
        workers=workers,
        median_filter=median_filter,
        progress=progress,
    )
    field_outputs = {
        "field_radians_per_second": (result.field_radians_per_second, magnitude_image, np.float32),
        "magnitude_brain": (result.magnitude_brain, magnitude_image, np.float32),
        "magnitude_brain_mask": (result.magnitude_mask, magnitude_image, np.uint8),
        "magnitude_brain_distorted": (result.distorted_magnitude, magnitude_image, np.float32),
        "field_dwi_radians_per_second": (result.field_dwi_radians_per_second, b0_image, np.float32),
        "fieldmap_mask_dwi": (result.fieldmap_mask_dwi, b0_image, np.uint8),
        "voxel_shift": (result.voxel_shift, b0_image, np.float32),
        "displacement_world_mm": (result.displacement_world_mm, b0_image, np.float32),
        "corrected_b0": (result.corrected_b0, b0_image, np.float32),
        "corrected_mask": (result.corrected_mask, b0_image, np.uint8),
    }
    paths: dict[str, str] = {}
    for name, (values, reference, dtype) in field_outputs.items():
        path = output / f"{name}.nii.gz"
        _save_like(values, reference, path, dtype)
        paths[name] = str(path)
    matrix_path = output / "nodif2fieldmap.mat"
    np.savetxt(matrix_path, result.dwi_to_fieldmap_fsl, fmt="%.10g")
    paths["dwi_to_fieldmap_fsl"] = str(matrix_path)
    report: dict[str, object] = {
        "status": "complete",
        "algorithm": "simnibs-4.6-gre-fieldmap-fugue-rads-input",
        "fieldmap_input_units": "radians_per_second",
        "dwell_input_units": "milliseconds",
        "dwell_seconds": dwell_milliseconds / 1000.0,
        "voxel_shift_units": "voxels",
        "displacement_units": "nifti_world_millimeters",
        "phase_encoding_direction": phase_encoding_direction,
        "median_filter": median_filter,
        "workers": workers,
        "registration_cost": "mutual_information",
        "registration_degrees_of_freedom": 6,
        "registration_evaluations": result.registration.evaluations,
        "raw_storage_reorientation": "fslreorient2std-compatible-no-interpolation",
        "elapsed_seconds": perf_counter() - started,
        "outputs": paths,
    }
    report_path = output / "fieldmap_qa.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report
