"""Assemble fixed preprocessing, T1 registration, unified QA, and FEM smoke into an explicit DAG."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import sys
from collections.abc import Callable

import nibabel as nib
import numpy as np

from dwi2cond_xp import __version__
from dwi2cond_xp.dti.nifti import fit_dti_nifti
from dwi2cond_xp.simnibs.simulation import run_tdcs
from ..brain_mask import write_bet_brain_mask
from ..distortion.eddy import run_eddy_nifti
from .legacy import run_legacy_nifti
from .nomoco import run_nomoco_nifti
from .nomoco import _can_reuse_raw_preparation, _prepare_bvecs, _write_json
from ..registration.nonlinear import register_tensor_fnirt_nifti
from dwi2cond_xp.core.orientation import validate_fsl_raw_sampling, write_fsl_reoriented
from dwi2cond_xp.core.pipeline import ArtifactContract, PipelineRunner, StageDefinition, StageRunResult
from .qa import PipelineQaInputs, build_pipeline_qa
from ..registration.rigid import write_aligned_b0_mean
from ..registration.t1 import run_t1_registration_nifti
from dwi2cond_xp.core.tensor import decompose_tensor6
from ..distortion.topup_eddy import run_topup_eddy_nifti


WorkflowProgress = Callable[[str, int, int, str], None]


@dataclass(frozen=True)
class Dwi2CondPipelineConfig:
    """Freeze every explicit input and mode required by one complete compatible path."""

    data: Path | None
    bvals: Path | None
    bvecs: Path | None
    m2m_directory: Path
    output_directory: Path
    prefit_tensor: Path | None = None
    preprocessing_mode: str = "legacy"
    t1_mode: str = "nonlinear"
    grad_dev: Path | None = None
    dwi_brain_mask: Path | None = None
    reverse_phase_encoding: Path | None = None
    susceptibility_field: Path | None = None
    fieldmap_corrected_mask: Path | None = None
    fieldmap_magnitude: Path | None = None
    fieldmap_radians_per_second: Path | None = None
    fieldmap_dwell_milliseconds: float | None = None
    readout_seconds: float | None = None
    phase_encoding_direction: str | None = None
    random_seed: int = 1
    workers: int = 8
    fit_compatibility_mode: str = "strict-fsl"
    bvec_mode: str = "corrected"
    component_mode: str = "physical"
    jacobian_mode: str = "physical"
    basis_mode: str = "physical"
    eigensystem_mode: str = "stable"
    publish_to_m2m: bool = True
    fem_smoke: str = "none"
    solver: str = "pardiso"
    fnirt_device: str = "cpu"
    ppd_device: str = "cpu"


@dataclass(frozen=True)
class Dwi2CondPipelineResult:
    """Return all stage manifests, the final tensor, and aggregated QA."""

    stages: tuple[StageRunResult, ...]
    final_tensor: Path
    qa_manifest: Path


def _required_m2m_files(m2m: Path, *, require_fem: bool = False) -> dict[str, Path]:
    """Resolve CHARM inputs based on the enabled stages, avoiding unrelated files when FEM is disabled."""

    subject = m2m.name.removeprefix("m2m_")
    mesh = m2m / f"{subject}.msh"
    if not mesh.is_file():
        candidates = sorted(m2m.glob("*.msh"))
        if len(candidates) == 1:
            mesh = candidates[0]
    eeg = m2m / "eeg_positions" / "EEG10-10_UI_Jurak_2007.csv"
    if not eeg.is_file():
        candidates = sorted((m2m / "eeg_positions").glob("*10-10*.csv"))
        if candidates:
            eeg = candidates[0]
    files: dict[str, Path] = {
        "t1": m2m / "T1.nii.gz",
        "final_tissues": m2m / "final_tissues.nii.gz",
        "labeling": m2m / "segmentation" / "labeling.nii.gz",
        "bias_corrected": m2m / "segmentation" / "T1_bias_corrected.nii.gz",
    }
    if require_fem:
        if not m2m.name.startswith("m2m_") or not subject:
            raise ValueError("FEM requires a CHARM directory named m2m_<subject>")
        files.update(
            {
                "mesh": mesh,
                "eeg": eeg,
            }
        )
    missing = [name for name, path in files.items() if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Missing required CHARM pipeline inputs: " + ", ".join(missing)
        )
    return files


def _validate_config(config: Dwi2CondPipelineConfig) -> dict[str, Path]:
    """Reject invalid combinations once before expensive computation."""

    if config.preprocessing_mode not in ("prefit", "nomoco", "legacy", "eddy"):
        raise ValueError("preprocessing_mode must be prefit, nomoco, legacy, or eddy")
    if config.t1_mode not in ("rigid", "affine", "nonlinear"):
        raise ValueError("t1_mode must be rigid, affine, or nonlinear")
    if config.fnirt_device not in ("cpu", "cuda"):
        raise ValueError("fnirt_device must be cpu or cuda")
    if config.fnirt_device != "cpu" and config.t1_mode != "nonlinear":
        raise ValueError("fnirt_device=cuda requires t1_mode=nonlinear")
    if config.ppd_device not in ("cpu", "cuda"):
        raise ValueError("ppd_device must be cpu or cuda")
    if config.ppd_device != "cpu" and config.t1_mode != "nonlinear":
        raise ValueError("ppd_device=cuda requires t1_mode=nonlinear")
    if config.fem_smoke not in ("none", "dry-run", "run"):
        raise ValueError("fem_smoke must be none, dry-run, or run")
    if config.workers < 1:
        raise ValueError("workers must be positive")
    if config.fit_compatibility_mode not in ("strict-fsl", "robust"):
        raise ValueError("fit_compatibility_mode must be strict-fsl or robust")
    if config.bvec_mode not in ("corrected", "compat46"):
        raise ValueError("bvec_mode must be corrected or compat46")
    for name in ("component_mode", "jacobian_mode", "basis_mode"):
        if getattr(config, name) not in ("physical", "simnibs46-literal"):
            raise ValueError(f"{name} must be physical or simnibs46-literal")
    if config.eigensystem_mode not in ("stable", "simnibs46-literal"):
        raise ValueError("eigensystem_mode must be stable or simnibs46-literal")
    if config.preprocessing_mode != "legacy" and config.bvec_mode != "corrected":
        raise ValueError("bvec_mode is only consumed by legacy preprocessing")
    if config.fem_smoke == "none" and config.solver != "pardiso":
        raise ValueError("solver is only consumed when FEM smoke execution is enabled")
    if config.preprocessing_mode != "prefit" and config.prefit_tensor is not None:
        raise ValueError("prefit_tensor is only consumed by prefit mode")
    if config.preprocessing_mode != "eddy" and config.random_seed != 1:
        raise ValueError("random_seed is only consumed by eddy preprocessing")
    if config.preprocessing_mode == "prefit":
        if config.fit_compatibility_mode != "strict-fsl":
            raise ValueError(
                "fit_compatibility_mode is not consumed by prefit preprocessing"
            )
        if config.prefit_tensor is None or not config.prefit_tensor.is_file():
            raise FileNotFoundError(f"Missing pre-fitted tensor: {config.prefit_tensor}")
        if any(
            value is not None
            for value in (
                config.data,
                config.bvals,
                config.bvecs,
                config.grad_dev,
                config.dwi_brain_mask,
                config.reverse_phase_encoding,
                config.susceptibility_field,
                config.fieldmap_corrected_mask,
                config.fieldmap_magnitude,
                config.fieldmap_radians_per_second,
                config.fieldmap_dwell_milliseconds,
                config.readout_seconds,
                config.phase_encoding_direction,
            )
        ):
            raise ValueError("prefit mode cannot be combined with raw-DWI inputs")
    else:
        for path in (config.data, config.bvals, config.bvecs):
            if path is None or not path.is_file():
                raise FileNotFoundError(f"Missing pipeline input: {path}")
        raw_image = nib.load(str(config.data), mmap=True)
        validate_fsl_raw_sampling(raw_image)
        if config.preprocessing_mode != "eddy" and config.reverse_phase_encoding is not None:
            raise ValueError("reverse phase-encoding input requires eddy preprocessing")
        if config.preprocessing_mode != "eddy" and config.dwi_brain_mask is not None:
            raise ValueError("an external DWI brain mask is only consumed by eddy preprocessing")
        if config.preprocessing_mode != "eddy" and config.readout_seconds is not None:
            raise ValueError("readout_seconds is only consumed by eddy preprocessing")
    if config.preprocessing_mode == "eddy":
        if config.reverse_phase_encoding is None:
            if config.dwi_brain_mask is not None and not config.dwi_brain_mask.is_file():
                raise FileNotFoundError(
                    f"Missing external EDDY brain mask: {config.dwi_brain_mask}"
                )
        elif not config.reverse_phase_encoding.is_file():
            raise FileNotFoundError(
                f"Missing reverse phase-encoding input: {config.reverse_phase_encoding}"
            )
        if config.readout_seconds is None or config.phase_encoding_direction is None:
            raise ValueError("eddy mode requires readout_seconds and PE direction")
        if (
            not np.isfinite(config.readout_seconds)
            or not 0.01 <= config.readout_seconds <= 0.2
        ):
            raise ValueError("readout seconds must be finite and within [0.01, 0.2]")
        if config.reverse_phase_encoding is not None:
            if config.dwi_brain_mask is not None:
                raise ValueError(
                    "reverse PE TOPUP generates its own mask and cannot use an external DWI mask"
                )
            if config.susceptibility_field is not None:
                raise ValueError(
                    "reverse PE TOPUP and an external susceptibility field are mutually exclusive"
                )
            if config.phase_encoding_direction not in ("x", "x-", "y", "y-"):
                raise ValueError("the fixed TOPUP subset supports x/x-/y/y- only")
    elif config.susceptibility_field is not None:
        if config.preprocessing_mode != "legacy":
            raise ValueError("a prepared susceptibility field is only valid for legacy or eddy")
    if config.susceptibility_field is not None and not config.susceptibility_field.is_file():
        raise FileNotFoundError(
            f"Missing susceptibility field: {config.susceptibility_field}"
        )
    if (
        config.fieldmap_corrected_mask is not None
        and not config.fieldmap_corrected_mask.is_file()
    ):
        raise FileNotFoundError(
            f"Missing corrected fieldmap mask: {config.fieldmap_corrected_mask}"
        )
    raw_fieldmap_values = (
        config.fieldmap_magnitude,
        config.fieldmap_radians_per_second,
        config.fieldmap_dwell_milliseconds,
    )
    raw_fieldmap = any(value is not None for value in raw_fieldmap_values)
    if raw_fieldmap and not all(value is not None for value in raw_fieldmap_values):
        raise ValueError(
            "raw fieldmap requires magnitude, radians-per-second field, and dwell"
        )
    if raw_fieldmap:
        if config.preprocessing_mode != "legacy":
            raise ValueError("raw fieldmap inputs require legacy preprocessing")
        if config.phase_encoding_direction is None:
            raise ValueError("raw fieldmap inputs require a PE direction")
        if config.susceptibility_field is not None or config.fieldmap_corrected_mask is not None:
            raise ValueError("raw and prepared fieldmap inputs are mutually exclusive")
        if float(config.fieldmap_dwell_milliseconds) <= 0.0:
            raise ValueError("fieldmap dwell must be positive")
        for path in (config.fieldmap_magnitude, config.fieldmap_radians_per_second):
            if path is None or not path.is_file():
                raise FileNotFoundError(f"Missing raw fieldmap input: {path}")
    elif config.preprocessing_mode == "legacy" and config.phase_encoding_direction is not None:
        raise ValueError("legacy PE direction is only consumed by raw fieldmap correction")
    if config.preprocessing_mode == "nomoco" and config.phase_encoding_direction is not None:
        raise ValueError("phase_encoding_direction is not consumed by nomoco preprocessing")
    if config.fieldmap_corrected_mask is not None:
        if config.preprocessing_mode != "legacy" or config.susceptibility_field is None:
            raise ValueError(
                "fieldmap_corrected_mask requires legacy mode and a susceptibility field"
            )
    if config.preprocessing_mode == "legacy" and config.susceptibility_field is not None:
        if config.fieldmap_corrected_mask is None:
            raise ValueError(
                "legacy fieldmap correction requires the corrected fieldmap mask"
            )
    return _required_m2m_files(
        config.m2m_directory, require_fem=config.fem_smoke != "none"
    )


def _write_nonnegative_nifti(source: Path, destination: Path) -> Path:
    """Apply the same zero-clamping as ``fslmaths -thr 0`` after all corrections are complete."""

    image = nib.load(str(source))
    values = np.asarray(image.dataobj, dtype=np.float32)
    np.maximum(values, np.float32(0.0), out=values)
    header = image.header.copy()
    header.set_data_dtype(np.float32)
    output = nib.Nifti1Image(values, image.affine, header)
    output.set_qform(image.get_qform(), int(image.header["qform_code"]))
    output.set_sform(image.get_sform(), int(image.header["sform_code"]))
    destination.parent.mkdir(parents=True, exist_ok=True)
    nib.save(output, str(destination))
    return destination


def _sha256(path: Path) -> str:
    """Compute release-artifact hashes in blocks."""

    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"


def _solver_native_identity(solver: str) -> list[dict[str, object]]:
    patterns = {
        "pardiso": ("libmkl_rt.so*", "libmkl_rt.dylib", "mkl_rt*.dll"),
        "hypre": ("libpetsc*.so*", "libpetsc*.dylib", "petsc*.dll", "libHYPRE*.so*"),
        "mumps": ("libpetsc*.so*", "libpetsc*.dylib", "petsc*.dll", "lib*mumps*.so*"),
        "petsc_pardiso": (
            "libpetsc*.so*",
            "libpetsc*.dylib",
            "petsc*.dll",
            "libmkl_rt.so*",
            "libmkl_rt.dylib",
            "mkl_rt*.dll",
        ),
    }[solver]
    roots = (
        Path(sys.prefix) / "lib",
        Path(sys.prefix) / "Library" / "bin",
        Path(sys.prefix) / "bin",
    )
    files: set[Path] = set()
    for root in roots:
        if not root.is_dir():
            continue
        for pattern in patterns:
            files.update(path.resolve() for path in root.glob(pattern) if path.is_file())
    return [
        {
            "path": str(path),
            "size_bytes": int(path.stat().st_size),
            "sha256": _sha256(path),
        }
        for path in sorted(files, key=lambda item: str(item))
    ]


def _simnibs_runtime_identity(solver: str = "pardiso") -> dict[str, object]:
    """Record the installed FEM implementation, distribution, and native solver identity."""

    if solver not in {"pardiso", "hypre", "mumps", "petsc_pardiso"}:
        raise ValueError("Unsupported FEM solver identity")
    try:
        distribution = importlib.metadata.distribution("simnibs")
    except importlib.metadata.PackageNotFoundError:
        return {
            "distribution_version": "not-installed",
            "record_sha256": None,
            "module_files": {},
            "solver": solver,
            "solver_packages": {
                "numpy": _package_version("numpy"),
                "scipy": _package_version("scipy"),
                "petsc4py": _package_version("petsc4py"),
            },
            "solver_native_files": [],
            "diagnostic_identity_complete": False,
            "cache_safe": False,
            "cache_safety_reason": "simnibs-not-installed",
        }
    relative_modules = (
        "simnibs/simulation/run_simnibs.py",
        "simnibs/simulation/sim_struct.py",
        "simnibs/simulation/fem.py",
        "simnibs/simulation/pardiso.py",
        "simnibs/utils/cond_utils.py",
        "simnibs/mesh_tools/mesh_io.py",
    )
    module_files: dict[str, object] = {}
    complete_modules = True
    for relative in relative_modules:
        path = Path(distribution.locate_file(relative)).resolve()
        if path.is_file():
            module_files[relative] = {
                "path": str(path),
                "size_bytes": int(path.stat().st_size),
                "sha256": _sha256(path),
            }
        else:
            module_files[relative] = None
            complete_modules = False
    record = distribution.read_text("RECORD")
    record_sha256 = (
        None
        if record is None
        else hashlib.sha256(record.encode("utf-8")).hexdigest()
    )
    native_files = _solver_native_identity(solver)
    return {
        "distribution_version": distribution.version,
        "record_sha256": record_sha256,
        "module_files": module_files,
        "solver": solver,
        "solver_packages": {
            "numpy": _package_version("numpy"),
            "scipy": _package_version("scipy"),
            "petsc4py": _package_version("petsc4py"),
        },
        "solver_native_files": native_files,
        "diagnostic_identity_complete": bool(
            record_sha256 and complete_modules and native_files
        ),
        "cache_safe": False,
        "cache_safety_reason": "disabled-unresolved-execution-closure",
    }


def _publish_tensor_to_m2m(source: Path, m2m: Path, version: str) -> dict[str, object]:
    """Publish the official tensor and its provenance record in a transaction that rolls back on failure."""

    destination = m2m / "DTI_coregT1_tensor.nii.gz"
    provenance = m2m / "DTI_coregT1_tensor.provenance.json"
    suffix = f".{os.getpid()}.tmp"
    temporary = m2m / f".DTI_coregT1_tensor.nii.gz{suffix}"
    temporary_json = m2m / f".DTI_coregT1_tensor.provenance.json{suffix}"
    tensor_backup = m2m / f".DTI_coregT1_tensor.nii.gz.{os.getpid()}.backup"
    provenance_backup = (
        m2m / f".DTI_coregT1_tensor.provenance.json.{os.getpid()}.backup"
    )
    payload: dict[str, object] = {
        "status": "completed",
        "implementation": "dwi2cond-xp",
        "version": version,
        "source": str(source.resolve()),
        "destination": str(destination.resolve()),
        "sha256": "",
    }
    had_tensor = destination.is_file()
    had_provenance = provenance.is_file()
    tensor_replaced = False
    provenance_replaced = False
    try:
        source_sha256 = _sha256(source)
        payload["sha256"] = source_sha256
        shutil.copyfile(source, temporary)
        if source_sha256 != _sha256(temporary):
            raise RuntimeError("published tensor does not match its source SHA-256")
        temporary_json.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        staged_record = json.loads(temporary_json.read_text(encoding="utf-8"))
        if staged_record.get("sha256") != source_sha256:
            raise RuntimeError("published tensor provenance SHA-256 is inconsistent")
        if had_tensor:
            shutil.copyfile(destination, tensor_backup)
        if had_provenance:
            shutil.copyfile(provenance, provenance_backup)
        temporary.replace(destination)
        tensor_replaced = True
        temporary_json.replace(provenance)
        provenance_replaced = True
        recorded = json.loads(provenance.read_text(encoding="utf-8"))
        if (
            recorded.get("sha256") != source_sha256
            or _sha256(destination) != source_sha256
        ):
            raise RuntimeError("published tensor provenance SHA-256 is inconsistent")
    except Exception:
        if had_tensor and tensor_backup.is_file():
            tensor_backup.replace(destination)
        elif tensor_replaced and destination.exists():
            destination.unlink()
        if had_provenance and provenance_backup.is_file():
            provenance_backup.replace(provenance)
        elif provenance_replaced and provenance.exists():
            provenance.unlink()
        raise
    finally:
        for path in (temporary, temporary_json, tensor_backup, provenance_backup):
            if path.exists():
                path.unlink()
    return payload


def _save_array_like(
    values: np.ndarray,
    reference: nib.spatialimages.SpatialImage,
    output_file: Path,
    dtype: np.dtype,
) -> Path:
    """Preserve qform/sform geometry exactly as in the reference image."""

    header = reference.header.copy()
    header.set_data_dtype(dtype)
    image = nib.Nifti1Image(np.asarray(values, dtype=dtype), reference.affine, header)
    image.set_qform(reference.get_qform(), int(reference.header["qform_code"]))
    image.set_sform(reference.get_sform(), int(reference.header["sform_code"]))
    nib.save(image, str(output_file))
    return output_file


def _import_prefit_tensor(
    source: Path, output: Path, *, component_mode: str = "physical"
) -> dict[str, object]:
    """Reproduce the official pre-fitted tensor copy, reorientation, and tensor_decomp steps."""

    output.mkdir(parents=True, exist_ok=True)
    tensor_file = write_fsl_reoriented(
        source,
        output / "DTI_tensor.nii.gz",
        float32=True,
        nonnegative=False,
        component_kind="tensor",
        component_mode=component_mode,
    )
    image = nib.load(str(tensor_file))
    tensor = np.asarray(image.dataobj, dtype=np.float32)
    if tensor.ndim != 4 or tensor.shape[3] != 6:
        raise ValueError("pre-fitted tensor must have shape XxYxZx6")
    if not np.all(np.isfinite(tensor)):
        raise ValueError("pre-fitted tensor contains NaN or Inf")
    decomposition = decompose_tensor6(tensor, semantics="fslmaths")
    _save_array_like(decomposition["FA"], image, output / "DTI_FA.nii.gz", np.float32)
    valid = decomposition["L1"] > 0
    _save_array_like(
        valid.astype(np.uint8),
        image,
        output / "DTI_valid_mask.nii.gz",
        np.uint8,
    )
    report: dict[str, object] = {
        "status": "completed",
        "mode": "prefit",
        "component_mode": component_mode,
        "algorithm_contract": "SimNIBS-4.6-prefit-fslmaths-tensor_decomp",
        "input": str(source.resolve()),
        "tensor": str(tensor_file.resolve()),
        "valid_voxels": int(np.count_nonzero(valid)),
    }
    (output / "prefit_qa.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return report


def run_dwi2cond_pipeline(
    config: Dwi2CondPipelineConfig,
    *,
    progress: WorkflowProgress | None = None,
) -> Dwi2CondPipelineResult:
    """Run the full DAG without switching to reference or another mode on optimized failure."""

    m2m = _validate_config(config)
    root = config.output_directory.resolve()
    preprocess = root / "preprocess"
    registration = root / "registration"
    nonlinear = root / "nonlinear"
    qa_directory = root / "qa"
    fem_root = root / "fem"
    preprocess.mkdir(parents=True, exist_ok=True)
    stages: list[StageDefinition] = []
    version = str(__version__)
    raw_qa_dwi: Path | None = None
    raw_qa_mask: Path | None = None
    reuse_nomoco_preparation = (
        config.preprocessing_mode == "nomoco"
        and _can_reuse_raw_preparation(config.data)
    )
    prepared_nomoco = preprocess / "raw_dti_qa"

    def subprogress(stage: str) -> Callable[[str, int, int], None] | None:
        if progress is None:
            return None

        def report(phase: str, done: int, total: int) -> None:
            progress(f"{stage}:{phase}", done, total, "running")

        return report

    if config.preprocessing_mode == "prefit":
        preprocess_name = "import_prefit_tensor"
        dti_directory = preprocess / "prefit"

        def run_preprocess() -> dict[str, object]:
            return _import_prefit_tensor(
                config.prefit_tensor, dti_directory, component_mode=config.component_mode
            )

        preprocess_outputs = (
            ArtifactContract(
                dti_directory / "DTI_tensor.nii.gz", "nifti", ndim=4, final_axis=6
            ),
            ArtifactContract(dti_directory / "DTI_FA.nii.gz", "nifti", ndim=3),
            ArtifactContract(
                dti_directory / "DTI_valid_mask.nii.gz", "nifti", ndim=3
            ),
            ArtifactContract(dti_directory / "prefit_qa.json", "json"),
        )
        corrected_dwi = None
        fit_bvals = None
        fit_bvecs = None
        dwi_mask = dti_directory / "DTI_valid_mask.nii.gz"
    elif config.preprocessing_mode == "nomoco":
        preprocess_name = "preprocess_nomoco"

        def run_preprocess() -> dict[str, object]:
            report = run_nomoco_nifti(
                config.data,
                config.bvals,
                config.bvecs,
                preprocess,
                grad_dev_file=config.grad_dev,
                workers=config.workers,
                compatibility_mode=config.fit_compatibility_mode,
                component_mode=config.component_mode,
                progress=subprogress(preprocess_name),
                _prepared_directory=(
                    prepared_nomoco if reuse_nomoco_preparation else None
                ),
            )
            return {"status": report["status"], "mode": report["mode"]}

        preprocess_outputs = (
            ArtifactContract(preprocess / "DWIraw.nii", "nifti", ndim=4),
            ArtifactContract(preprocess / "DTI_tensor.nii.gz", "nifti", ndim=4, final_axis=6),
            ArtifactContract(preprocess / "DTI_FA.nii.gz", "nifti", ndim=3),
            ArtifactContract(preprocess / "DTI_sse.nii.gz", "nifti", ndim=3),
            ArtifactContract(preprocess / "DTI_valid_mask.nii.gz", "nifti", ndim=3),
            ArtifactContract(preprocess / "nodif_brain_mask.nii.gz", "nifti", ndim=3),
            ArtifactContract(preprocess / "nomoco_qa.json", "json"),
            ArtifactContract(preprocess / "DWIbvals", "text"),
            ArtifactContract(preprocess / "DWIbvecs", "text"),
        )
        corrected_dwi = preprocess / "DWIraw.nii"
        fit_bvals = preprocess / "DWIbvals"
        fit_bvecs = preprocess / "DWIbvecs"
        dwi_mask = preprocess / "nodif_brain_mask.nii.gz"
    elif config.preprocessing_mode == "legacy":
        preprocess_name = "preprocess_legacy"

        def run_preprocess() -> dict[str, object]:
            report = run_legacy_nifti(
                config.data,
                config.bvals,
                config.bvecs,
                preprocess,
                grad_dev_file=config.grad_dev,
                bvec_mode=config.bvec_mode,
                component_mode=config.component_mode,
                fieldmap_displacement_file=config.susceptibility_field,
                fieldmap_corrected_mask_file=config.fieldmap_corrected_mask,
                fieldmap_magnitude_file=config.fieldmap_magnitude,
                fieldmap_radians_per_second_file=config.fieldmap_radians_per_second,
                fieldmap_dwell_milliseconds=config.fieldmap_dwell_milliseconds,
                fieldmap_phase_encoding_direction=config.phase_encoding_direction,
                workers=config.workers,
                compatibility_mode=config.fit_compatibility_mode,
                progress=subprogress(preprocess_name),
            )
            return {"status": report["status"], "mode": report["mode"]}

        preprocess_outputs = (
            ArtifactContract(preprocess / "DWI_corr.nii", "nifti", ndim=4),
            ArtifactContract(preprocess / "DTI_tensor.nii.gz", "nifti", ndim=4, final_axis=6),
            ArtifactContract(preprocess / "DTI_FA.nii.gz", "nifti", ndim=3),
            ArtifactContract(preprocess / "DTI_sse.nii.gz", "nifti", ndim=3),
            ArtifactContract(preprocess / "DTI_valid_mask.nii.gz", "nifti", ndim=3),
            ArtifactContract(preprocess / "nodif_brain_mask.nii.gz", "nifti", ndim=3),
            ArtifactContract(preprocess / "legacy_qa.json", "json"),
            ArtifactContract(preprocess / "DWIbvals", "text"),
            ArtifactContract(preprocess / "DWIbvecs", "text"),
        )
        if config.fieldmap_magnitude is not None:
            preprocess_outputs += (
                ArtifactContract(
                    preprocess / "fieldmap" / "displacement_world_mm.nii.gz",
                    "nifti",
                    ndim=4,
                    final_axis=3,
                ),
                ArtifactContract(
                    preprocess / "fieldmap" / "corrected_mask.nii.gz",
                    "nifti",
                    ndim=3,
                ),
                ArtifactContract(
                    preprocess / "fieldmap" / "fieldmap_qa.json", "json"
                ),
            )
        corrected_dwi = preprocess / "DWI_corr.nii"
        fit_bvals = preprocess / "DWIbvals"
        fit_bvecs = preprocess / "DWIbvecs"
        dwi_mask = preprocess / "nodif_brain_mask.nii.gz"
    else:
        preprocess_name = (
            "preprocess_topup_eddy"
            if config.reverse_phase_encoding is not None
            else "preprocess_eddy"
        )
        eddy_directory = preprocess / "eddy"
        eddy_mask_preparation = preprocess / "eddy_mask_preparation"
        dti_directory = preprocess / "dti"

        def run_preprocess() -> dict[str, object]:
            if config.reverse_phase_encoding is not None:
                report = run_topup_eddy_nifti(
                    config.data,
                    config.bvals,
                    config.bvecs,
                    config.reverse_phase_encoding,
                    preprocess,
                    readout_seconds=float(config.readout_seconds),
                    phase_encoding_direction=str(config.phase_encoding_direction),
                    component_mode=config.component_mode,
                    random_seed=config.random_seed,
                    workers=config.workers,
                    progress=subprogress(preprocess_name),
                )
            else:
                eddy_input = config.data
                eddy_mask = config.dwi_brain_mask
                if eddy_mask is None:
                    eddy_mask_preparation.mkdir(parents=True, exist_ok=True)
                    prepared_for_mask = write_fsl_reoriented(
                        config.data,
                        eddy_mask_preparation / "DWIraw.nii",
                        float32=True,
                        nonnegative=False,
                    )
                    b0_mean = write_aligned_b0_mean(
                        prepared_for_mask,
                        config.bvals,
                        eddy_mask_preparation / "nodif.nii.gz",
                        b0_threshold=0.0,
                        workers=config.workers,
                        progress=(
                            None
                            if progress is None
                            else lambda done, total: progress(
                                f"{preprocess_name}:align_b0", done, total, "running"
                            )
                        ),
                    )
                    eddy_mask = eddy_mask_preparation / "nodif_brain_mask.nii.gz"
                    write_bet_brain_mask(
                        b0_mean,
                        eddy_mask,
                        fractional_threshold=0.2,
                        workers=config.workers,
                    )
                report = run_eddy_nifti(
                    eddy_input,
                    config.bvals,
                    config.bvecs,
                    eddy_mask,
                    eddy_directory,
                    readout_seconds=float(config.readout_seconds),
                    phase_encoding_direction=str(config.phase_encoding_direction),
                    component_mode=config.component_mode,
                    susceptibility_field_file=config.susceptibility_field,
                    random_seed=config.random_seed,
                    workers=config.workers,
                    progress=subprogress(preprocess_name),
                )
            return {"status": report["status"], "algorithm": report["algorithm"]}

        eddy_outputs = [
            ArtifactContract(eddy_directory / "DWIraw.nii", "nifti", ndim=4),
            ArtifactContract(eddy_directory / "nodif_brain_mask.nii.gz", "nifti", ndim=3),
            ArtifactContract(eddy_directory / "corrected_dwi.nii.gz", "nifti", ndim=4),
            ArtifactContract(eddy_directory / "eddy_output_mask.nii.gz", "nifti", ndim=3),
            ArtifactContract(eddy_directory / "outlier_free_data.nii.gz", "nifti", ndim=4),
            ArtifactContract(eddy_directory / "rotated_bvecs", "text"),
            ArtifactContract(eddy_directory / "bvals", "text"),
            ArtifactContract(eddy_directory / "eddy_parameters.txt", "text"),
            ArtifactContract(eddy_directory / "outlier_map.txt", "text"),
            ArtifactContract(eddy_directory / "eddy_qa.json", "json"),
        ]
        if config.susceptibility_field is not None:
            eddy_outputs.append(
                ArtifactContract(
                    eddy_directory / "susceptibility_field_hz.nii.gz",
                    "nifti",
                    ndim=3,
                )
            )
        if (
            config.reverse_phase_encoding is None
            and config.dwi_brain_mask is None
        ):
            eddy_outputs.extend(
                (
                    ArtifactContract(
                        eddy_mask_preparation / "DWIraw.nii", "nifti", ndim=4
                    ),
                    ArtifactContract(
                        eddy_mask_preparation / "nodif.nii.gz", "nifti", ndim=3
                    ),
                    ArtifactContract(
                        eddy_mask_preparation / "nodif_brain_mask.nii.gz",
                        "nifti",
                        ndim=3,
                    ),
                )
            )
        if config.reverse_phase_encoding is not None:
            eddy_outputs.extend(
                (
                    ArtifactContract(preprocess / "topup_eddy_qa.json", "json"),
                    ArtifactContract(preprocess / "topup" / "field_hz.nii.gz", "nifti", ndim=3),
                    ArtifactContract(preprocess / "topup" / "field_coefficients.nii.gz", "nifti", ndim=3),
                    ArtifactContract(preprocess / "topup" / "movement_parameters.txt", "text"),
                    ArtifactContract(preprocess / "topup" / "topup_fieldcoef.nii.gz", "nifti", ndim=3),
                    ArtifactContract(preprocess / "topup" / "topup_movpar.txt", "text"),
                    ArtifactContract(
                        preprocess
                        / "topup_preparation"
                        / "topup_corrected_b0_brain_mask.nii.gz",
                        "nifti",
                        ndim=3,
                    ),
                )
            )
        preprocess_outputs = tuple(eddy_outputs)
        corrected_dwi = eddy_directory / "corrected_dwi.nii.gz"
        dwi_for_fit = dti_directory / "DWIforfit.nii"
        fit_bvals = eddy_directory / "bvals"
        fit_bvecs = eddy_directory / "rotated_bvecs"
        dwi_mask = eddy_directory / "nodif_brain_mask.nii.gz"

        def run_fit() -> dict[str, object]:
            dti_directory.mkdir(parents=True, exist_ok=True)
            _write_nonnegative_nifti(corrected_dwi, dwi_for_fit)
            normalized_grad_dev = None
            if config.grad_dev is not None:
                normalized_grad_dev = write_fsl_reoriented(
                    config.grad_dev,
                    dti_directory / "grad_dev.nii",
                    float32=True,
                    component_kind="grad-dev",
                    component_mode=config.component_mode,
                )
            fit_dti_nifti(
                dwi_for_fit,
                fit_bvals,
                fit_bvecs,
                dwi_mask,
                dti_directory / "DTI.nii.gz",
                grad_dev_file=normalized_grad_dev,
                workers=config.workers,
                compatibility_mode=config.fit_compatibility_mode,
                valid_mask_file=dti_directory / "DTI_valid_mask.nii.gz",
                qa_file=dti_directory / "DTI_qa.json",
            )
            (dti_directory / "DTI.nii.gz").replace(
                dti_directory / "DTI_tensor.nii.gz"
            )
            return {"status": "completed"}

    preprocess_inputs = (
        [config.prefit_tensor]
        if config.preprocessing_mode == "prefit"
        else [config.data, config.bvals, config.bvecs]
    )
    for optional in (
        config.grad_dev,
        config.dwi_brain_mask if config.preprocessing_mode == "eddy" else None,
        config.reverse_phase_encoding,
        config.susceptibility_field,
        config.fieldmap_corrected_mask,
        config.fieldmap_magnitude,
        config.fieldmap_radians_per_second,
    ):
        if optional is not None:
            preprocess_inputs.append(optional)
    if reuse_nomoco_preparation:
        # Explicitly bind reused files rather than inferring completion from filenames or directories.
        preprocess_inputs.extend(
            prepared_nomoco / name for name in (
                "DWIraw.nii", "DWIbvecs", "nodif.nii.gz",
                "nodif_brain_mask.nii.gz", "nodif_qa.json", "preparation_qa.json",
            )
        )
        if config.grad_dev is not None:
            preprocess_inputs.append(prepared_nomoco / "grad_dev.nii")
    stages.append(
        StageDefinition(
            preprocess_name,
            run_preprocess,
            inputs=tuple(path for path in preprocess_inputs if path is not None),
            outputs=preprocess_outputs,
            dependencies=("fit_raw_dti_qa",) if reuse_nomoco_preparation else (),
            parameters={
                "mode": config.preprocessing_mode,
                "workers": config.workers,
                "fit_compatibility_mode": config.fit_compatibility_mode,
                "bvec_mode": config.bvec_mode,
                "component_mode": config.component_mode,
                "reuse_raw_preparation": reuse_nomoco_preparation,
                "readout_seconds": config.readout_seconds,
                "phase_encoding_direction": config.phase_encoding_direction,
                "reverse_phase_encoding": config.reverse_phase_encoding is not None,
                "susceptibility_field": config.susceptibility_field is not None,
                "fieldmap_corrected_mask": config.fieldmap_corrected_mask is not None,
                "raw_fieldmap": config.fieldmap_magnitude is not None,
                "fieldmap_dwell_milliseconds": config.fieldmap_dwell_milliseconds,
                "eddy_mask_source": (
                    "topup-corrected-b0-bet"
                    if config.reverse_phase_encoding is not None
                    else "external-extension"
                    if config.dwi_brain_mask is not None
                    else "official-exact-b0-alignment-bet-0.2"
                ),
                **(
                    {"random_seed": config.random_seed}
                    if config.preprocessing_mode == "eddy"
                    else {}
                ),
            },
            implementation_version=version,
        )
    )

    if config.preprocessing_mode == "eddy":
        fit_inputs = [corrected_dwi, fit_bvals, fit_bvecs, dwi_mask]
        fit_outputs = [
            ArtifactContract(dwi_for_fit, "nifti", ndim=4),
            ArtifactContract(dti_directory / "DTI_tensor.nii.gz", "nifti", ndim=4, final_axis=6),
            ArtifactContract(dti_directory / "DTI_FA.nii.gz", "nifti", ndim=3),
            ArtifactContract(dti_directory / "DTI_sse.nii.gz", "nifti", ndim=3),
            ArtifactContract(dti_directory / "DTI_valid_mask.nii.gz", "nifti", ndim=3),
            ArtifactContract(dti_directory / "DTI_qa.json", "json"),
        ]
        if config.grad_dev is not None:
            fit_inputs.append(config.grad_dev)
            fit_outputs.append(
                ArtifactContract(dti_directory / "grad_dev.nii", "nifti", ndim=4, final_axis=9)
            )
        stages.append(
            StageDefinition(
                "fit_dti",
                run_fit,
                inputs=tuple(fit_inputs),
                outputs=tuple(fit_outputs),
                dependencies=(preprocess_name,),
                parameters={
                    "workers": config.workers, "fit": "FSL-WLS",
                    "component_mode": config.component_mode,
                    "fit_compatibility_mode": config.fit_compatibility_mode,
                },
                implementation_version=version,
            )
        )
        dti = dti_directory
        fit_dependency = "fit_dti"
    elif config.preprocessing_mode == "prefit":
        dti = dti_directory
        fit_dependency = preprocess_name
    else:
        dti = preprocess
        fit_dependency = preprocess_name

    raw_fit_dependency: str | None = None
    raw_dti_directory: Path | None = None
    if config.preprocessing_mode != "prefit":
        raw_dti_directory = preprocess / "raw_dti_qa"
        raw_dwi = raw_dti_directory / "DWIraw.nii"
        raw_nodif = raw_dti_directory / "nodif.nii.gz"
        raw_mask = raw_dti_directory / "nodif_brain_mask.nii.gz"
        raw_bvecs = raw_dti_directory / "DWIbvecs"
        raw_qa_dwi = raw_dwi
        raw_qa_mask = raw_mask
        raw_grad_dev = (
            None if config.grad_dev is None else raw_dti_directory / "grad_dev.nii"
        )

        def run_raw_fit() -> dict[str, object]:
            raw_dti_directory.mkdir(parents=True, exist_ok=True)
            write_fsl_reoriented(
                config.data,
                raw_dwi,
                float32=True,
                nonnegative=False,
                stream_canonical=True,
            )
            _prepare_bvecs(
                config.data, config.bvals, config.bvecs, raw_bvecs,
                component_mode=config.component_mode,
            )
            write_aligned_b0_mean(
                raw_dwi,
                config.bvals,
                raw_nodif,
                fast_preparation=True,
                b0_threshold=0.0,
                workers=config.workers,
                progress=lambda _done, _total: None,
                **(
                    {"qa_file": raw_dti_directory / "nodif_qa.json"}
                    if reuse_nomoco_preparation else {}
                ),
            )
            raw_bet = write_bet_brain_mask(
                raw_nodif,
                raw_mask,
                fractional_threshold=0.2,
                workers=config.workers,
            )
            if config.grad_dev is not None and raw_grad_dev is not None:
                write_fsl_reoriented(
                    config.grad_dev,
                    raw_grad_dev,
                    float32=True,
                    component_kind="grad-dev",
                    component_mode=config.component_mode,
                )
            fit_dti_nifti(
                raw_dwi,
                config.bvals,
                raw_bvecs,
                raw_mask,
                raw_dti_directory / "DTI.nii.gz",
                grad_dev_file=raw_grad_dev,
                workers=config.workers,
                compatibility_mode=config.fit_compatibility_mode,
                valid_mask_file=raw_dti_directory / "DTI_valid_mask.nii.gz",
                qa_file=raw_dti_directory / "DTI_qa.json",
            )
            (raw_dti_directory / "DTI.nii.gz").replace(
                raw_dti_directory / "DTI_tensor.nii.gz"
            )
            if reuse_nomoco_preparation:
                _write_json(raw_dti_directory / "preparation_qa.json", {
                    "status": "completed",
                    "workers": config.workers,
                    "b0_threshold": 0.0,
                    "component_mode": config.component_mode,
                    "bet_backend": "optimized",
                    "bet_fractional_threshold": 0.2,
                    "data": str(config.data.resolve()),
                    "bvals": str(config.bvals.resolve()),
                    "bvecs": str(config.bvecs.resolve()),
                    "grad_dev": (
                        None if config.grad_dev is None else str(config.grad_dev.resolve())
                    ),
                    "bet": {
                        "backend": "optimized",
                        "passes": raw_bet.passes,
                        "mask_voxels": int(np.count_nonzero(raw_bet.mask)),
                    },
                })
            return {"status": "completed", "fit": "raw-pre-correction"}

        raw_outputs = [
            ArtifactContract(raw_dwi, "nifti", ndim=4),
            ArtifactContract(raw_nodif, "nifti", ndim=3),
            ArtifactContract(raw_mask, "nifti", ndim=3),
            ArtifactContract(raw_bvecs, "text"),
            ArtifactContract(
                raw_dti_directory / "DTI_tensor.nii.gz",
                "nifti",
                ndim=4,
                final_axis=6,
            ),
            ArtifactContract(raw_dti_directory / "DTI_FA.nii.gz", "nifti", ndim=3),
            ArtifactContract(raw_dti_directory / "DTI_sse.nii.gz", "nifti", ndim=3),
            ArtifactContract(
                raw_dti_directory / "DTI_valid_mask.nii.gz", "nifti", ndim=3
            ),
            ArtifactContract(raw_dti_directory / "DTI_qa.json", "json"),
        ]
        raw_inputs = [config.data, config.bvals, config.bvecs]
        if reuse_nomoco_preparation:
            raw_outputs.extend((
                ArtifactContract(raw_dti_directory / "nodif_qa.json", "json"),
                ArtifactContract(raw_dti_directory / "preparation_qa.json", "json"),
            ))
        if config.grad_dev is not None and raw_grad_dev is not None:
            raw_inputs.append(config.grad_dev)
            raw_outputs.append(
                ArtifactContract(raw_grad_dev, "nifti", ndim=4, final_axis=9)
            )
        stages.append(
            StageDefinition(
                "fit_raw_dti_qa",
                run_raw_fit,
                inputs=tuple(raw_inputs),
                outputs=tuple(raw_outputs),
                dependencies=(),
                parameters={
                    "workers": config.workers,
                    "fit": "official-pre-correction-FSL-WLS",
                    "b0_preparation": "projected-centers-fused-affine-v1",
                    "raw_input_io": "canonical-float32-stream-v1",
                    "fit_compatibility_mode": config.fit_compatibility_mode,
                    "component_mode": config.component_mode,
                    "nomoco_preparation": reuse_nomoco_preparation,
                },
                implementation_version=version,
            )
        )
        raw_fit_dependency = "fit_raw_dti_qa"

    def run_registration() -> dict[str, object]:
        sse_file = (
            None
            if config.preprocessing_mode == "prefit"
            else dti / "DTI_sse.nii.gz"
        )
        report = run_t1_registration_nifti(
            dti / "DTI_tensor.nii.gz",
            dti / "DTI_FA.nii.gz",
            m2m["t1"],
            m2m["labeling"],
            m2m["bias_corrected"],
            registration,
            sse_file=sse_file,
            raw_fa_file=(
                None
                if raw_dti_directory is None
                else raw_dti_directory / "DTI_FA.nii.gz"
            ),
            raw_sse_file=(
                None
                if raw_dti_directory is None
                else raw_dti_directory / "DTI_sse.nii.gz"
            ),
            degrees_of_freedom=6 if config.t1_mode == "rigid" else 12,
            workers=config.workers,
            register_tensor_output=config.t1_mode != "nonlinear",
            progress=subprogress("register_t1"),
        )
        return {"status": report["status"], "mode": report["mode"]}

    registration_outputs = [
        ArtifactContract(registration / "FA2T1.mat", "text"),
        ArtifactContract(registration / "T1_brain.nii.gz", "nifti", ndim=3),
        ArtifactContract(registration / "T1_brainmask.nii.gz", "nifti", ndim=3),
        ArtifactContract(registration / "t1_registration_qa.json", "json"),
        ArtifactContract(registration / "DTI_FA_6dof_QA.nii.gz", "nifti", ndim=3),
    ]
    if config.t1_mode != "nonlinear":
        registration_outputs.extend(
            (
                ArtifactContract(registration / "DTI_coregT1_tensor.nii.gz", "nifti", ndim=4, final_axis=6),
                ArtifactContract(registration / "DTI_coregT1_FA.nii.gz", "nifti", ndim=3),
                ArtifactContract(registration / "DTI_coregT1_V1.nii.gz", "nifti", ndim=4, final_axis=3),
                ArtifactContract(registration / "DTI_coregT1_valid_mask.nii.gz", "nifti", ndim=3),
            )
        )
    registration_inputs = [
        dti / "DTI_tensor.nii.gz",
        dti / "DTI_FA.nii.gz",
        m2m["t1"],
        m2m["labeling"],
        m2m["bias_corrected"],
    ]
    if config.preprocessing_mode != "prefit":
        registration_inputs.insert(2, dti / "DTI_sse.nii.gz")
        registration_inputs.extend(
            (
                raw_dti_directory / "DTI_FA.nii.gz",
                raw_dti_directory / "DTI_sse.nii.gz",
            )
        )
        registration_outputs.extend(
            (
                ArtifactContract(
                    registration / "DTI_SSE_6dof_QA.nii.gz", "nifti", ndim=3
                ),
                ArtifactContract(
                    registration / "DTIraw_FA_6dof_QA.nii.gz", "nifti", ndim=3
                ),
                ArtifactContract(
                    registration / "DTIraw_SSE_6dof_QA.nii.gz", "nifti", ndim=3
                ),
                ArtifactContract(registration / "FA2T1_raw_QA.mat", "text"),
            )
        )
    registration_dependencies = tuple(
        dict.fromkeys(
            dependency
            for dependency in (fit_dependency, raw_fit_dependency)
            if dependency is not None
        )
    )
    stages.append(
        StageDefinition(
            "register_t1",
            run_registration,
            inputs=tuple(registration_inputs),
            outputs=tuple(registration_outputs),
            dependencies=registration_dependencies,
            parameters={
                "mode": "rigid" if config.t1_mode == "rigid" else "affine",
                "workers": config.workers,
                "correlation_ratio_reduction": "fine-fp64-adaptive-blocks-v1",
                "register_tensor_output": config.t1_mode != "nonlinear",
            },
            implementation_version=version,
        )
    )

    final_directory = registration
    final_dependency = "register_t1"
    if config.t1_mode == "nonlinear":

        def run_nonlinear() -> dict[str, object]:
            report = register_tensor_fnirt_nifti(
                dti / "DTI_FA.nii.gz",
                dti / "DTI_tensor.nii.gz",
                registration / "T1_brain.nii.gz",
                registration / "FA2T1.mat",
                nonlinear,
                brain_mask_file=registration / "T1_brainmask.nii.gz",
                hessian_device=config.fnirt_device,
                ppd_device=config.ppd_device,
                workers=config.workers,
                compatibility_mode=config.fit_compatibility_mode,
                jacobian_mode=config.jacobian_mode,
                progress=(
                    None
                    if progress is None
                    else lambda level, phase, done, total, value: progress(
                        f"register_nonlinear:level_{level}:{phase}",
                        done,
                        total,
                        (
                            phase
                            if value is None
                            else f"{phase}; value={value:.6g}"
                        ),
                    )
                ),
            )
            return {"status": report["status"], "mode": report["mode"]}

        stages.append(
            StageDefinition(
                "register_nonlinear",
                run_nonlinear,
                inputs=(
                    dti / "DTI_FA.nii.gz",
                    dti / "DTI_tensor.nii.gz",
                    registration / "T1_brain.nii.gz",
                    registration / "T1_brainmask.nii.gz",
                    registration / "FA2T1.mat",
                ),
                outputs=(
                    ArtifactContract(nonlinear / "FA2T1_warp.nii.gz", "nifti", ndim=4, final_axis=3),
                    ArtifactContract(nonlinear / "FA2T1_field.nii.gz", "nifti", ndim=4, final_axis=3),
                    ArtifactContract(nonlinear / "FA2T1_jacobian.nii.gz", "nifti", ndim=3),
                    ArtifactContract(nonlinear / "DTI_coregT1_tensor.nii.gz", "nifti", ndim=4, final_axis=6),
                    ArtifactContract(nonlinear / "DTI_coregT1_FA.nii.gz", "nifti", ndim=3),
                    ArtifactContract(nonlinear / "DTI_coregT1_V1.nii.gz", "nifti", ndim=4, final_axis=3),
                    ArtifactContract(nonlinear / "DTI_coregT1_valid_mask.nii.gz", "nifti", ndim=3),
                    ArtifactContract(nonlinear / "DTI_FA_nonlin.nii.gz", "nifti", ndim=3),
                    ArtifactContract(nonlinear / "DTI_coregT1_jacobian.nii.gz", "nifti", ndim=3),
                    ArtifactContract(nonlinear / "DTI_coregT1_nonlinear_qa.json", "json"),
                    ArtifactContract(nonlinear / "nonlinear_registration_qa.json", "json"),
                ),
                dependencies=("register_t1",),
                parameters={
                    "workers": config.workers, "subsamp": [8, 4, 2, 2],
                    "fnirt_device": config.fnirt_device,
                    "fnirt_assembly": "batched-projection-csr-lm-v1",
                    "ppd_device": config.ppd_device,
                    "jacobian_mode": config.jacobian_mode,
                },
                implementation_version=version,
            )
        )
        final_directory = nonlinear
        final_dependency = "register_nonlinear"

    final_tensor = final_directory / "DTI_coregT1_tensor.nii.gz"
    publish_dependency: str | None = None
    if config.publish_to_m2m:
        published_tensor = config.m2m_directory / "DTI_coregT1_tensor.nii.gz"
        published_provenance = (
            config.m2m_directory / "DTI_coregT1_tensor.provenance.json"
        )

        def run_publish() -> dict[str, object]:
            return _publish_tensor_to_m2m(
                final_tensor, config.m2m_directory, version
            )

        stages.append(
            StageDefinition(
                "publish_tensor",
                run_publish,
                inputs=(final_tensor,),
                outputs=(
                    ArtifactContract(
                        published_tensor, "nifti", ndim=4, final_axis=6
                    ),
                    ArtifactContract(published_provenance, "json"),
                ),
                dependencies=(final_dependency, "pipeline_qa"),
                parameters={"official_m2m_contract": True},
                implementation_version=version,
                preserve_outputs_on_attempt=True,
            )
        )
        publish_dependency = "publish_tensor"
    fem_dependencies: list[str] = []
    fem_manifests: dict[str, Path] = {}
    if config.fem_smoke != "none":
        for mode in ("scalar", "vn", "dir", "mc"):
            stage_name = f"fem_{mode}"
            manifest_root = (
                fem_root / "dry-run"
                if config.fem_smoke == "dry-run"
                else fem_root
            )
            manifest = manifest_root / mode / "dwi2cond_xp_simulation.json"
            fem_manifests[mode] = manifest

            def run_fem(active_mode: str = mode) -> dict[str, object]:
                report = run_tdcs(
                    config.m2m_directory,
                    fem_root,
                    mode=active_mode,
                    tensor_file=None if active_mode == "scalar" else final_tensor,
                    solver=config.solver,
                    cpus=config.workers,
                    dry_run=config.fem_smoke == "dry-run",
                    basis_mode=config.basis_mode,
                    eigensystem_mode=config.eigensystem_mode,
                )
                return {"status": report["status"], "mode": active_mode}

            simnibs_runtime = _simnibs_runtime_identity(config.solver)
            stages.append(
                StageDefinition(
                    stage_name,
                    run_fem,
                    inputs=(
                        m2m["mesh"],
                        m2m["t1"],
                        m2m["final_tissues"],
                        m2m["eeg"],
                        *(() if mode == "scalar" else (final_tensor,)),
                    ),
                    outputs=(
                        ArtifactContract(
                            manifest, "json", dynamic_inventory=True
                        ),
                    ),
                    dependencies=(final_dependency,),
                    parameters={
                        "mode": mode,
                        "solver": config.solver,
                        "cpus": config.workers,
                        "dry_run": config.fem_smoke == "dry-run",
                        "basis_mode": config.basis_mode,
                        "eigensystem_mode": config.eigensystem_mode,
                        "simnibs_runtime": simnibs_runtime,
                    },
                    backend="simnibs-4.6.0",
                    implementation_version=version,
                    preserve_outputs_on_attempt=True,
                    cacheable=(
                        config.fem_smoke == "dry-run"
                        or bool(simnibs_runtime["cache_safe"])
                    ),
                )
            )
            fem_dependencies.append(stage_name)

    qa_field: Path | None = None
    if config.preprocessing_mode == "eddy":
        if config.reverse_phase_encoding is not None:
            qa_field = preprocess / "topup" / "field_hz.nii.gz"
        elif config.susceptibility_field is not None:
            qa_field = eddy_directory / "susceptibility_field_hz.nii.gz"

    geometry_modes = {
        "component_mode": config.component_mode,
        "jacobian_mode": config.jacobian_mode,
        "basis_mode": config.basis_mode,
        "eigensystem_mode": config.eigensystem_mode,
        "legacy_bvec_mode": config.bvec_mode,
    }

    def run_qa() -> dict[str, object]:
        if config.preprocessing_mode == "prefit":
            qa_directory.mkdir(parents=True, exist_ok=True)
            payload: dict[str, object] = {
                "status": "completed",
                "mode": "prefit",
                "geometry_modes": geometry_modes,
                "input_tensor": str(config.prefit_tensor.resolve()),
                "final_tensor": str(final_tensor.resolve()),
                "final_tensor_sha256": _sha256(final_tensor),
                "registered_fa": str(
                    (final_directory / "DTI_coregT1_FA.nii.gz").resolve()
                ),
                "registered_v1": str(
                    (final_directory / "DTI_coregT1_V1.nii.gz").resolve()
                ),
                "valid_mask": str(
                    (final_directory / "DTI_coregT1_valid_mask.nii.gz").resolve()
                ),
            }
            (qa_directory / "pipeline_qa.json").write_text(
                json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True)
                + "\n",
                encoding="utf-8",
            )
            return payload
        report = build_pipeline_qa(
            PipelineQaInputs(
                bvals=fit_bvals,
                original_bvecs=raw_bvecs,
                brain_mask=registration / "T1_brainmask.nii.gz",
                dwi_brain_mask=dwi_mask,
                raw_dwi_brain_mask=raw_qa_mask,
                corrected_dwi_brain_mask=dwi_mask,
                fa=final_directory / "DTI_coregT1_FA.nii.gz",
                tensor=final_tensor,
                valid_mask=final_directory / "DTI_coregT1_valid_mask.nii.gz",
                raw_dwi=raw_qa_dwi,
                corrected_dwi=corrected_dwi,
                raw_registered_fa=registration / "DTIraw_FA_6dof_QA.nii.gz",
                raw_registered_sse=registration / "DTIraw_SSE_6dof_QA.nii.gz",
                rotated_bvecs=(
                    fit_bvecs if config.preprocessing_mode in ("legacy", "eddy") else None
                ),
                t1=m2m["t1"],
                registered_fa=final_directory / "DTI_coregT1_FA.nii.gz",
                sse=registration / "DTI_SSE_6dof_QA.nii.gz",
                v1=final_directory / "DTI_coregT1_V1.nii.gz",
                field_hz=qa_field,
                jacobian=(
                    nonlinear / "FA2T1_jacobian.nii.gz"
                    if config.t1_mode == "nonlinear"
                    else None
                ),
                eddy_parameters=(
                    preprocess / "eddy" / "eddy_parameters.txt"
                    if config.preprocessing_mode == "eddy"
                    else None
                ),
                outlier_map=(
                    preprocess / "eddy" / "outlier_map.txt"
                    if config.preprocessing_mode == "eddy"
                    else None
                ),
                readout_seconds=config.readout_seconds,
                fem_manifests=fem_manifests,
            ),
            qa_directory,
            workers=config.workers,
            progress=(
                None
                if progress is None
                else lambda phase, done, total: progress(
                    f"pipeline_qa:{phase}", done, total, "running"
                )
            ),
        )
        report["geometry_modes"] = geometry_modes
        # Write orientation policy to the same QA endpoint so stage cache binds the updated file.
        qa_file = qa_directory / "pipeline_qa.json"
        temporary = qa_file.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        temporary.replace(qa_file)
        return {"status": report["status"]}

    if config.preprocessing_mode == "prefit":
        qa_inputs = [
            config.prefit_tensor,
            final_directory / "DTI_coregT1_FA.nii.gz",
            final_tensor,
            final_directory / "DTI_coregT1_valid_mask.nii.gz",
            final_directory / "DTI_coregT1_V1.nii.gz",
            *fem_manifests.values(),
        ]
        qa_outputs = (ArtifactContract(qa_directory / "pipeline_qa.json", "json"),)
    else:
        qa_inputs = [
            fit_bvals,
            raw_bvecs,
            registration / "T1_brainmask.nii.gz",
            dwi_mask,
            raw_qa_mask,
            final_directory / "DTI_coregT1_FA.nii.gz",
            final_tensor,
            final_directory / "DTI_coregT1_valid_mask.nii.gz",
            raw_qa_dwi,
            corrected_dwi,
            registration / "DTI_FA_6dof_QA.nii.gz",
            registration / "DTI_SSE_6dof_QA.nii.gz",
            registration / "DTIraw_FA_6dof_QA.nii.gz",
            registration / "DTIraw_SSE_6dof_QA.nii.gz",
            (
                fit_bvecs
                if config.preprocessing_mode in ("legacy", "eddy")
                else None
            ),
            m2m["t1"],
            final_directory / "DTI_coregT1_V1.nii.gz",
            qa_field,
            (
                nonlinear / "FA2T1_jacobian.nii.gz"
                if config.t1_mode == "nonlinear"
                else None
            ),
            (
                preprocess / "eddy" / "eddy_parameters.txt"
                if config.preprocessing_mode == "eddy"
                else None
            ),
            (
                preprocess / "eddy" / "outlier_map.txt"
                if config.preprocessing_mode == "eddy"
                else None
            ),
            *fem_manifests.values(),
        ]
        qa_outputs = (
            ArtifactContract(qa_directory / "pipeline_qa.json", "json"),
            ArtifactContract(qa_directory / "raw_b0_mean.nii.gz", "nifti", ndim=3),
            ArtifactContract(qa_directory / "raw_mean_dwi.nii.gz", "nifti", ndim=3),
            ArtifactContract(qa_directory / "corrected_b0_mean.nii.gz", "nifti", ndim=3),
            ArtifactContract(qa_directory / "corrected_mean_dwi.nii.gz", "nifti", ndim=3),
            ArtifactContract(qa_directory / "dti_fa_t1_overlay.png", "file"),
        )
    stages.append(
        StageDefinition(
            "pipeline_qa",
            run_qa,
            inputs=tuple(path for path in qa_inputs if path is not None),
            outputs=qa_outputs,
            dependencies=(
                final_dependency,
                *fem_dependencies,
            ),
            parameters={
                "fem_smoke": config.fem_smoke,
                "preprocessing_mode": config.preprocessing_mode,
                "t1_mode": config.t1_mode,
                **geometry_modes,
            },
            implementation_version=version,
        )
    )

    if publish_dependency is not None:
        # Replace published tensors and provenance under m2m only after final QA passes.
        publish_stage = next(stage for stage in stages if stage.name == publish_dependency)
        stages.remove(publish_stage)
        stages.append(publish_stage)
    package_source = Path(__file__).resolve().parents[1]
    implementation_files = tuple(sorted(package_source.rglob("*.py")))
    if raw_fit_dependency is not None:
        raw_stage_index = next(
            index for index, stage in enumerate(stages) if stage.name == raw_fit_dependency
        )
        raw_stage = stages.pop(raw_stage_index)
        preprocess_index = next(
            index for index, stage in enumerate(stages) if stage.name == preprocess_name
        )
        stages.insert(preprocess_index, raw_stage)
    runner = PipelineRunner(
        root / "manifests",
        progress=progress,
        workers=config.workers,
        implementation_files=implementation_files,
    )
    results = runner.run(stages)
    # Aggregate QA has already read the upstream arrays; here, recheck only the publication and QA endpoints to avoid decoding the large DWI again.
    final_validation_stages = [next(stage for stage in stages if stage.name == "pipeline_qa")]
    if publish_dependency is not None:
        final_validation_stages.insert(
            0, next(stage for stage in stages if stage.name == publish_dependency)
        )
    runner.validate_final_outputs(final_validation_stages)
    return Dwi2CondPipelineResult(
        stages=results,
        final_tensor=final_tensor,
        qa_manifest=qa_directory / "pipeline_qa.json",
    )


__all__ = [
    "Dwi2CondPipelineConfig",
    "Dwi2CondPipelineResult",
    "run_dwi2cond_pipeline",
]
