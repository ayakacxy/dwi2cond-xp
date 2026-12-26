"""Chunked NIfTI DTI fitting and output."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from collections.abc import Callable
import json
from pathlib import Path

import nibabel as nib
import numpy as np

from ..core.io import NiftiWriter, save_nifti
from ..core.runtime import numba_threads
from threadpoolctl import threadpool_limits

from .gradients import load_gradients, select_dti_volumes, validate_single_shell_volumes
from ..core.tensor import decompose_tensor6
from .fit import fit_tensor_wls


ProgressCallback = Callable[[int, int, int], None]


def _fsl_integer_mask(values: np.ndarray) -> np.ndarray:
    """Apply FSL dtifit's float-to-int mask coercion before the positive test."""

    array = np.asarray(values)
    if not np.all(np.isfinite(array)):
        raise ValueError("The mask contains NaN or Inf")
    return array.astype(np.int32) > 0


def _save_float_map(
    values: np.ndarray,
    path: Path,
    reference: nib.spatialimages.SpatialImage,
    *,
    intent_code: int | None = None,
    calibration: tuple[float, float] | None = None,
    writer: NiftiWriter | None = None,
) -> None:
    """Write a float32 scalar or vector NIfTI using the reference-space contract."""
    header = reference.header.copy()
    header.set_data_dtype(np.float32)
    header.set_xyzt_units("mm", "sec")
    if intent_code is not None:
        header.set_intent(intent_code, allow_unknown=True)
    if calibration is not None:
        header["cal_min"], header["cal_max"] = calibration
    image = nib.Nifti1Image(values.astype(np.float32, copy=False), reference.affine, header)
    image.set_qform(reference.get_qform(), int(reference.header["qform_code"]))
    image.set_sform(reference.get_sform(), int(reference.header["sform_code"]))
    save_nifti(image, path, writer=writer)


def _save_derived_maps(
    outputs: dict[str, np.ndarray],
    reference: nib.spatialimages.SpatialImage,
    output_path: Path,
    *,
    workers: int,
    executor: ThreadPoolExecutor | None = None,
    writer: NiftiWriter | None = None,
) -> dict[str, str]:
    """Write each decomposed DTI derived map independently with its geometry and calibration."""
    name = output_path.name
    base = name[:-7] if name.endswith(".nii.gz") else output_path.stem
    l1_max = float(np.max(outputs["L1"], initial=0.0))

    def save(item: tuple[str, np.ndarray]) -> tuple[str, str]:
        suffix, values = item
        path = output_path.with_name(f"{base}_{suffix}.nii.gz")
        if suffix == "FA":
            calibration = (0.0, 1.0)
        elif suffix == "MO" or suffix.startswith("V"):
            calibration = (-1.0, 1.0)
        elif suffix in {"L1", "L2", "L3", "MD"}:
            calibration = (0.0, l1_max)
        else:
            calibration = (0.0, float(np.max(values, initial=0.0)))
        _save_float_map(
            values,
            path,
            reference,
            intent_code=2003 if suffix.startswith("V") else None,
            calibration=calibration,
            writer=writer,
        )
        return suffix, str(path)

    if executor is not None:
        return dict(executor.map(save, outputs.items()))
    if workers == 1:
        return dict(map(save, outputs.items()))
    with ThreadPoolExecutor(max_workers=min(workers, len(outputs))) as executor:
        return dict(executor.map(save, outputs.items()))


def select_shell_nifti(
    data_file: str | Path,
    bvals_file: str | Path,
    bvecs_file: str | Path,
    output_data_file: str | Path,
    output_bvals_file: str | Path,
    output_bvecs_file: str | Path,
    *,
    shell: float = 1000.0,
    tolerance: float = 100.0,
    b0_threshold: float = 50.0,
) -> np.ndarray:
    """Decompress and save b=0 plus one shell for later process-shared mmap."""
    image = nib.load(str(data_file))
    if len(image.shape) != 4:
        raise ValueError("DWI data must be a four-dimensional NIfTI")
    bvals, bvecs = load_gradients(bvals_file, bvecs_file)
    if bvals.size != image.shape[3]:
        raise ValueError("The DWI fourth axis does not match bvals/bvecs")
    selected = select_dti_volumes(
        bvals,
        shell=shell,
        tolerance=tolerance,
        b0_threshold=b0_threshold,
    )
    # One sequential pass avoids every worker rescanning the same gzip stream.
    full_data = np.asanyarray(image.dataobj, dtype=np.float32)
    selected_data = np.ascontiguousarray(full_data[..., selected])
    del full_data

    output_data_path = Path(output_data_file)
    output_data_path.parent.mkdir(parents=True, exist_ok=True)
    header = image.header.copy()
    header.set_data_dtype(np.float32)
    selected_image = nib.Nifti1Image(selected_data, image.affine, header=header)
    selected_image.set_qform(image.get_qform(), int(image.header["qform_code"]))
    selected_image.set_sform(image.get_sform(), int(image.header["sform_code"]))
    nib.save(selected_image, str(output_data_path))
    np.savetxt(output_bvals_file, bvals[selected][None, :], fmt="%.10g")
    np.savetxt(output_bvecs_file, bvecs[selected].T, fmt="%.12g")
    return selected


def _masked_selected_signals(data_chunk, mask_chunk, selected):
    """Return a view for contiguous volume selections and index copy otherwise."""

    signals = data_chunk[mask_chunk]
    if selected.size and np.all(np.diff(selected) == 1):
        return signals[:, int(selected[0]):int(selected[-1]) + 1]
    return signals[:, selected]


@threadpool_limits.wrap(limits=1)
def _fit_z_block(
    data_file: str,
    mask_file: str,
    grad_dev_file: str | None,
    selected: np.ndarray,
    selected_bvals: np.ndarray,
    selected_bvecs: np.ndarray,
    z0: int,
    z1: int,
    voxel_batch: int,
    compatibility_mode: str,
) -> tuple:
    """Independent worker entry point for z-block fitting."""
    data_img = nib.load(data_file, mmap=True)
    mask_img = nib.load(mask_file, mmap=True)
    mask_chunk = _fsl_integer_mask(mask_img.dataobj[:, :, z0:z1])
    fitted_volume = np.zeros(mask_chunk.shape + (6,), dtype=np.float64)
    s0_volume = np.zeros(mask_chunk.shape, dtype=np.float32)
    sse_volume = np.zeros(mask_chunk.shape, dtype=np.float32)
    valid_volume = np.zeros(mask_chunk.shape, dtype=bool)
    masked_count = int(np.count_nonzero(mask_chunk))
    if masked_count == 0:
        return z0, z1, fitted_volume, s0_volume, sse_volume, valid_volume, 0, 0, 0, 0

    data_chunk = np.asanyarray(data_img.dataobj[:, :, z0:z1, :], dtype=np.float32)
    signals = _masked_selected_signals(data_chunk, mask_chunk, selected)
    # Only test whether any positive finite signal exists without materializing float temporaries.
    finite_values = np.isfinite(signals)
    finite = np.all(finite_values, axis=1)
    has_positive = np.any(finite_values & (signals > 0), axis=1)
    if compatibility_mode == "strict-fsl":
        if np.any(np.isinf(signals)):
            raise ValueError("strict-fsl rejects Inf because FSL dtifit aborts")
        valid = np.ones(masked_count, dtype=bool)
    elif compatibility_mode == "robust":
        valid = finite & has_positive
    else:
        raise ValueError("compatibility_mode must be strict-fsl or robust")
    nonfinite_count = int(np.count_nonzero(~finite))
    all_nonpositive_count = int(np.count_nonzero(finite & ~has_positive))
    nonpositive_measurements = int(np.count_nonzero(finite_values & (signals <= 0)))
    grad_values = None
    if grad_dev_file is not None:
        grad_img = nib.load(grad_dev_file, mmap=True)
        grad_chunk = np.asanyarray(grad_img.dataobj[:, :, z0:z1, :], dtype=np.float32)
        grad_values = grad_chunk[mask_chunk]

    valid_signals = signals[valid]
    valid_grad = None if grad_values is None else grad_values[valid]
    fitted = np.zeros((masked_count, 6), dtype=np.float64)
    fitted_valid = np.empty((valid_signals.shape[0], 6), dtype=np.float64)
    s0_valid = np.empty(valid_signals.shape[0], dtype=np.float32)
    sse_valid = np.empty(valid_signals.shape[0], dtype=np.float32)
    for start in range(0, valid_signals.shape[0], voxel_batch):
        stop = min(start + voxel_batch, valid_signals.shape[0])
        batch_grad = None if valid_grad is None else valid_grad[start:stop]
        batch_tensor, batch_s0, batch_sse = fit_tensor_wls(
            valid_signals[start:stop],
            selected_bvals,
            selected_bvecs,
            batch_grad,
            compatibility_mode=compatibility_mode,
            return_metrics=True,
        )
        fitted_valid[start:stop] = batch_tensor
        s0_valid[start:stop] = batch_s0.astype(np.float32)
        sse_valid[start:stop] = batch_sse.astype(np.float32)
    fitted[valid] = fitted_valid
    fitted_volume[mask_chunk] = fitted
    block_s0 = np.zeros(masked_count, dtype=np.float32)
    block_sse = np.zeros(masked_count, dtype=np.float32)
    block_s0[valid] = s0_valid
    block_sse[valid] = sse_valid
    s0_volume[mask_chunk] = block_s0
    sse_volume[mask_chunk] = block_sse
    valid_volume[mask_chunk] = valid
    return (
        z0,
        z1,
        fitted_volume,
        s0_volume,
        sse_volume,
        valid_volume,
        masked_count,
        nonfinite_count,
        all_nonpositive_count,
        nonpositive_measurements,
    )


def fit_dti_nifti(
    data_file: str | Path,
    bvals_file: str | Path,
    bvecs_file: str | Path,
    mask_file: str | Path,
    output_file: str | Path,
    *,
    grad_dev_file: str | Path | None = None,
    shell: float | None = None,
    tolerance: float = 100.0,
    b0_threshold: float = 0.0,
    z_chunk: int = 4,
    voxel_batch: int = 4096,
    workers: int = 1,
    compatibility_mode: str = "strict-fsl",
    progress: ProgressCallback | None = None,
    valid_mask_file: str | Path | None = None,
    qa_file: str | Path | None = None,
) -> Path:
    """Fit a NIfTI in blocks and explicitly record the strict-FSL or robust input contract."""
    if compatibility_mode not in {"strict-fsl", "robust"}:
        raise ValueError("compatibility_mode must be strict-fsl or robust")
    if z_chunk <= 0 or voxel_batch <= 0 or workers <= 0:
        raise ValueError("z_chunk, voxel_batch, and workers must be positive integers")
    data_img = nib.load(str(data_file))
    mask_img = nib.load(str(mask_file))
    if len(data_img.shape) != 4:
        raise ValueError("DWI data must be a four-dimensional NIfTI")
    if mask_img.shape != data_img.shape[:3]:
        raise ValueError("The mask shape does not match the DWI spatial shape")
    if not np.allclose(mask_img.affine, data_img.affine):
        raise ValueError("The mask affine does not match the DWI affine")

    grad_img = None
    if grad_dev_file is not None:
        grad_img = nib.load(str(grad_dev_file))
        if grad_img.shape != data_img.shape[:3] + (9,):
            raise ValueError("grad_dev shape must be the DWI spatial shape plus nine components")
        if not np.allclose(grad_img.affine, data_img.affine):
            raise ValueError("The grad_dev affine does not match the DWI affine")
        if not np.all(np.isfinite(np.asanyarray(grad_img.dataobj))):
            raise ValueError("grad_dev contains NaN or Inf")

    bvals, bvecs = load_gradients(bvals_file, bvecs_file)
    if bvals.size != data_img.shape[3]:
        raise ValueError("The DWI fourth axis does not match bvals/bvecs")
    selected = (
        validate_single_shell_volumes(
            bvals,
            b0_threshold=b0_threshold,
            shell_tolerance=tolerance,
        )
        if shell is None
        else select_dti_volumes(
            bvals,
            shell=shell,
            tolerance=tolerance,
            b0_threshold=b0_threshold,
        )
    )
    selected_bvals = bvals[selected]
    selected_bvecs = bvecs[selected]

    output = np.zeros(data_img.shape[:3] + (6,), dtype=np.float64)
    s0_output = np.zeros(data_img.shape[:3], dtype=np.float32)
    sse_output = np.zeros(data_img.shape[:3], dtype=np.float32)
    valid_output = np.zeros(data_img.shape[:3], dtype=np.uint8)
    total_masked = int(
        np.count_nonzero(_fsl_integer_mask(np.asanyarray(mask_img.dataobj)))
    )
    processed = 0
    nonfinite_voxels = 0
    all_nonpositive_voxels = 0
    nonpositive_measurements = 0
    if workers > 1:
        # Run the parallel register-level Numba WLS kernel in process to avoid
        # 8-process fork/IPC overhead and duplicated CoW page counts.
        slab_z = max(z_chunk, 16)
        with numba_threads(workers):
            (
                nonfinite_voxels,
                all_nonpositive_voxels,
                nonpositive_measurements,
            ) = _fit_dti_nifti_serial(
                data_img,
                mask_img,
                grad_img,
                selected,
                selected_bvals,
                selected_bvecs,
                output,
                total_masked,
                slab_z,
                voxel_batch,
                progress,
                valid_output,
                s0_output,
                sse_output,
                compatibility_mode,
            )
    else:
        with numba_threads(1):
            (
                nonfinite_voxels,
                all_nonpositive_voxels,
                nonpositive_measurements,
            ) = _fit_dti_nifti_serial(
                data_img,
                mask_img,
                grad_img,
                selected,
                selected_bvals,
                selected_bvecs,
                output,
                total_masked,
                z_chunk,
                voxel_batch,
                progress,
                valid_output,
                s0_output,
                sse_output,
                compatibility_mode,
            )

    header = data_img.header.copy()
    header.set_data_dtype(np.float32)
    header.set_xyzt_units("mm", "sec")
    derived = decompose_tensor6(
        output, valid_output.astype(bool), semantics="dtifit", workers=workers,
    )
    derived["S0"] = s0_output
    derived["sse"] = sse_output
    header["cal_min"] = 0.0
    # Clamp calibration maximum at zero to match fslmaths zeroing non-positive L1 values.
    header["cal_max"] = float(np.max(derived["L1"], initial=0.0))
    output_img = nib.Nifti1Image(
        output.astype(np.float32, copy=False), data_img.affine, header=header
    )
    output_img.set_qform(data_img.get_qform(), int(data_img.header["qform_code"]))
    output_img.set_sform(data_img.get_sform(), int(data_img.header["sform_code"]))
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    name = output_path.name
    base = name[:-7] if name.endswith(".nii.gz") else output_path.stem
    if valid_mask_file is None:
        valid_mask_path = output_path.with_name(f"{base}_valid_mask.nii.gz")
    else:
        valid_mask_path = Path(valid_mask_file)
    valid_mask_path.parent.mkdir(parents=True, exist_ok=True)
    valid_img = nib.Nifti1Image(valid_output, data_img.affine, header=mask_img.header.copy())
    valid_img.set_data_dtype(np.uint8)
    valid_img.set_qform(data_img.get_qform(), int(data_img.header["qform_code"]))
    valid_img.set_sform(data_img.get_sform(), int(data_img.header["sform_code"]))
    with NiftiWriter(workers) as writer:
        if workers == 1:
            writer.save(output_img, output_path)
            writer.save(valid_img, valid_mask_path)
            derived_paths = _save_derived_maps(
                derived, data_img, output_path, workers=1, writer=writer,
            )
        else:
            # Share the compression budget across file writes before emitting the fit QA JSON.
            with ThreadPoolExecutor(max_workers=workers) as executor:
                tensor_write = executor.submit(writer.save, output_img, output_path)
                mask_write = executor.submit(writer.save, valid_img, valid_mask_path)
                derived_paths = _save_derived_maps(
                    derived, data_img, output_path, workers=workers, executor=executor,
                    writer=writer,
                )
                tensor_write.result()
                mask_write.result()

    if qa_file is None:
        qa_path = output_path.with_name(f"{base}_qa.json")
    else:
        qa_path = Path(qa_file)
    qa_path.parent.mkdir(parents=True, exist_ok=True)
    qa = {
        "masked_voxels": total_masked,
        "valid_fitted_voxels": int(np.count_nonzero(valid_output)),
        "nonfinite_voxels": nonfinite_voxels,
        "all_nonpositive_voxels": all_nonpositive_voxels,
        "nonpositive_measurements": nonpositive_measurements,
        "invalid_tensor_value": 0.0,
        "compatibility_mode": compatibility_mode,
        "tensor_component_order": ["Dxx", "Dxy", "Dxz", "Dyy", "Dyz", "Dzz"],
        "valid_mask": str(valid_mask_path),
        "derived_outputs": derived_paths,
    }
    qa_path.write_text(json.dumps(qa, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return output_path


@threadpool_limits.wrap(limits=1)
def _fit_dti_nifti_serial(
    data_img: nib.spatialimages.SpatialImage,
    mask_img: nib.spatialimages.SpatialImage,
    grad_img: nib.spatialimages.SpatialImage | None,
    selected: np.ndarray,
    selected_bvals: np.ndarray,
    selected_bvecs: np.ndarray,
    output: np.ndarray,
    total_masked: int,
    z_chunk: int,
    voxel_batch: int,
    progress: ProgressCallback | None,
    valid_output: np.ndarray,
    s0_output: np.ndarray,
    sse_output: np.ndarray,
    compatibility_mode: str,
) -> tuple[int, int, int]:
    """Retain the single-process reference path."""
    processed = 0
    nonfinite_voxels = 0
    all_nonpositive_voxels = 0
    nonpositive_measurements = 0
    for z0 in range(0, data_img.shape[2], z_chunk):
        z1 = min(z0 + z_chunk, data_img.shape[2])
        mask_chunk = _fsl_integer_mask(mask_img.dataobj[:, :, z0:z1])
        if not np.any(mask_chunk):
            if progress is not None:
                progress(processed, total_masked, z1)
            continue
        masked_count = int(np.count_nonzero(mask_chunk))

        # Arbitrary time indexing is costly for gzip NIfTI; read a z-block then select volumes.
        data_chunk = np.asanyarray(data_img.dataobj[:, :, z0:z1, :], dtype=np.float32)
        signals = _masked_selected_signals(data_chunk, mask_chunk, selected)
        # Match the parallel block by computing only the required boolean statistics.
        finite_values = np.isfinite(signals)
        finite = np.all(finite_values, axis=1)
        has_positive = np.any(finite_values & (signals > 0), axis=1)
        if compatibility_mode == "strict-fsl":
            if np.any(np.isinf(signals)):
                raise ValueError("strict-fsl rejects Inf because FSL dtifit aborts")
            valid = np.ones(masked_count, dtype=bool)
        else:
            valid = finite & has_positive
        nonfinite_voxels += int(np.count_nonzero(~finite))
        all_nonpositive_voxels += int(np.count_nonzero(finite & ~has_positive))
        nonpositive_measurements += int(np.count_nonzero(finite_values & (signals <= 0)))
        grad_values = None
        if grad_img is not None:
            grad_chunk = np.asanyarray(grad_img.dataobj[:, :, z0:z1, :], dtype=np.float32)
            grad_values = grad_chunk[mask_chunk]

        valid_signals = signals[valid]
        valid_grad = None if grad_values is None else grad_values[valid]
        fitted_chunk = np.zeros((signals.shape[0], 6), dtype=np.float64)
        fitted_valid = np.empty((valid_signals.shape[0], 6), dtype=np.float64)
        s0_valid = np.empty(valid_signals.shape[0], dtype=np.float32)
        sse_valid = np.empty(valid_signals.shape[0], dtype=np.float32)
        for start in range(0, valid_signals.shape[0], voxel_batch):
            stop = min(start + voxel_batch, valid_signals.shape[0])
            batch_grad = None if valid_grad is None else valid_grad[start:stop]
            batch_tensor, batch_s0, batch_sse = fit_tensor_wls(
                valid_signals[start:stop],
                selected_bvals,
                selected_bvecs,
                batch_grad,
                compatibility_mode=compatibility_mode,
                return_metrics=True,
            )
            fitted_valid[start:stop] = batch_tensor
            s0_valid[start:stop] = batch_s0.astype(np.float32)
            sse_valid[start:stop] = batch_sse.astype(np.float32)
            processed += stop - start
            if progress is not None:
                progress(processed, total_masked, z1)

        # Invalid voxels are not fitted numerically but count as inspected progress.
        processed += int(np.count_nonzero(~valid))
        if progress is not None:
            progress(processed, total_masked, z1)

        fitted_chunk[valid] = fitted_valid

        target = output[:, :, z0:z1, :]
        target[mask_chunk] = fitted_chunk
        valid_target = valid_output[:, :, z0:z1]
        valid_target[mask_chunk] = valid
        block_s0 = np.zeros(signals.shape[0], dtype=np.float32)
        block_sse = np.zeros(signals.shape[0], dtype=np.float32)
        block_s0[valid] = s0_valid
        block_sse[valid] = sse_valid
        s0_target = s0_output[:, :, z0:z1]
        sse_target = sse_output[:, :, z0:z1]
        s0_target[mask_chunk] = block_s0
        sse_target[mask_chunk] = block_sse
    return nonfinite_voxels, all_nonpositive_voxels, nonpositive_measurements
