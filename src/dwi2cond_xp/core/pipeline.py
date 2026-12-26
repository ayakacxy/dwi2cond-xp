"""Provide a recoverable, auditable explicit stage DAG for the full dwi2cond pipeline."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import sys
import time
from typing import Literal

import nibabel as nib
import numpy as np
from threadpoolctl import threadpool_info


ArtifactKind = Literal["nifti", "json", "text", "directory", "file"]
ProgressCallback = Callable[[str, int, int, str], None]
StageAction = Callable[[], Mapping[str, object] | None]


@dataclass(frozen=True)
class ArtifactContract:
    """Describe a stage output and its minimum structural contract."""

    path: Path
    kind: ArtifactKind = "file"
    ndim: int | None = None
    final_axis: int | None = None
    allow_empty: bool = False
    dynamic_inventory: bool = False


@dataclass(frozen=True)
class StageDefinition:
    """Describe a DAG stage without implicit dependencies or fallback."""

    name: str
    action: StageAction
    inputs: tuple[Path, ...]
    outputs: tuple[ArtifactContract, ...]
    dependencies: tuple[str, ...] = ()
    parameters: Mapping[str, object] = field(default_factory=dict)
    backend: str = "python-optimized"
    implementation_version: str = "unknown"
    preserve_outputs_on_attempt: bool = False
    cacheable: bool = True


@dataclass(frozen=True)
class StageRunResult:
    """Return a summary of one stage execution or cache hit."""

    name: str
    status: Literal["completed", "cached"]
    manifest_path: Path
    fingerprint: str
    metrics: Mapping[str, object]


def _json_bytes(payload: object) -> bytes:
    """Generate a cross-platform stable JSON byte representation."""

    return json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def _sha256_file(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    """Stream file hashing in fixed-size blocks to avoid copying large NIfTI images."""

    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(chunk_bytes):
            digest.update(block)
    return digest.hexdigest()


def _sha256_directory(path: Path) -> str:
    """Hash directory topology and every regular file in stable relative-path order."""

    digest = hashlib.sha256()
    for entry in sorted(path.rglob("*"), key=lambda item: item.relative_to(path).as_posix()):
        relative = entry.relative_to(path).as_posix().encode("utf-8")
        if entry.is_dir():
            digest.update(b"directory\0" + relative + b"\0")
        elif entry.is_file():
            digest.update(b"file\0" + relative + b"\0")
            digest.update(_sha256_file(entry).encode("ascii"))
            digest.update(b"\0")
        else:
            raise ValueError(f"Output directory contains an unsupported entry: {entry}")
    return digest.hexdigest()


def fingerprint_file(path: str | Path) -> dict[str, object]:
    """Return a file's strong content fingerprint and structural metadata."""

    resolved = Path(path).resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Pipeline input is not a file: {resolved}")
    stat = resolved.stat()
    digest = _sha256_file(resolved)
    if _file_signature(stat) != _file_signature(resolved.stat()):
        raise ValueError(f"Pipeline file changed while hashing: {resolved}")
    return {
        "path": str(resolved),
        "size_bytes": int(stat.st_size),
        "sha256": digest,
    }


def _file_signature(stat: os.stat_result) -> tuple[int, ...]:
    """Detect concurrent modifications during hashing; does not replace cross-stage validation."""

    return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


def _artifact_metadata(
    contract: ArtifactContract,
    *,
    numerical: bool,
) -> dict[str, object]:
    """Validate an artifact and return a structural summary suitable for a manifest."""

    path = contract.path.resolve()
    if contract.kind == "directory":
        if not path.is_dir():
            raise FileNotFoundError(f"Missing output directory: {path}")
        entries = sum(1 for _ in path.iterdir())
        if entries == 0 and not contract.allow_empty:
            raise ValueError(f"Output directory is empty: {path}")
        return {
            "path": str(path),
            "kind": contract.kind,
            "entries": entries,
            "sha256": _sha256_directory(path),
        }

    if not path.is_file():
        raise FileNotFoundError(f"Missing output artifact: {path}")
    identity = fingerprint_file(path)
    size = int(identity["size_bytes"])
    if size == 0 and not contract.allow_empty:
        raise ValueError(f"Output artifact is empty: {path}")
    metadata: dict[str, object] = {
        "path": str(path),
        "kind": contract.kind,
        "size_bytes": size,
        "sha256": identity["sha256"],
    }
    if contract.kind == "json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError(f"JSON artifact must contain an object: {path}")
        metadata["keys"] = sorted(str(key) for key in payload)
        dynamic = payload.get("artifacts")
        if contract.dynamic_inventory:
            if not isinstance(dynamic, list):
                raise ValueError(f"JSON artifacts must contain a list: {path}")
            if payload.get("status") == "completed" and not dynamic:
                raise ValueError(
                    f"Completed dynamic artifact inventory must not be empty: {path}"
                )
            output_directory = payload.get("output_directory")
            if not isinstance(output_directory, str):
                raise ValueError(
                    f"Dynamic artifact manifest must declare output_directory: {path}"
                )
            dynamic_root = Path(output_directory).resolve()
            validated_dynamic: list[dict[str, object]] = []
            seen_paths: set[Path] = set()
            for entry in dynamic:
                if not isinstance(entry, dict) or not isinstance(
                    entry.get("path"), str
                ):
                    raise ValueError(f"Invalid dynamic artifact entry: {path}")
                dynamic_path = Path(entry["path"]).resolve()
                try:
                    relative_path = dynamic_path.relative_to(dynamic_root).as_posix()
                except ValueError as error:
                    raise ValueError(
                        f"Dynamic output artifact is outside output_directory: {dynamic_path}"
                    ) from error
                if dynamic_path in seen_paths:
                    raise ValueError(
                        f"Dynamic output artifact is listed more than once: {dynamic_path}"
                    )
                seen_paths.add(dynamic_path)
                if not dynamic_path.is_file():
                    raise FileNotFoundError(
                        f"Missing dynamic output artifact: {dynamic_path}"
                    )
                dynamic_identity = fingerprint_file(dynamic_path)
                current = {
                    "path": str(dynamic_path),
                    "relative_path": relative_path,
                    "type": entry.get("type", "file"),
                    "bytes": dynamic_identity["size_bytes"],
                    "sha256": dynamic_identity["sha256"],
                }
                if current["type"] == "nifti":
                    image = nib.load(str(dynamic_path), mmap=True)
                    affine = np.asarray(image.affine, dtype=np.float64)
                    if not np.all(np.isfinite(affine)):
                        raise ValueError(
                            f"Dynamic NIfTI affine is not finite: {dynamic_path}"
                        )
                    current.update(
                        {
                            "shape": [int(value) for value in image.shape],
                            "affine": affine.tolist(),
                            "dtype": str(image.get_data_dtype()),
                        }
                    )
                if any(current.get(key) != entry.get(key) for key in current):
                    raise ValueError(
                        f"Dynamic output artifact changed after publication: {dynamic_path}"
                    )
                validated_dynamic.append(current)
            inventory_paths = {str(item) for item in seen_paths}
            for field_name in ("outputs", "masked_subject_volumes"):
                values = payload.get(field_name, [])
                if not isinstance(values, list):
                    raise ValueError(
                        f"Dynamic artifact manifest field {field_name} must be a list: {path}"
                    )
                for value in values:
                    if not isinstance(value, str):
                        raise ValueError(
                            f"Dynamic artifact manifest field {field_name} must "
                            f"contain artifact paths only: {path}"
                        )
                    declared = Path(value)
                    if not declared.is_absolute():
                        declared = dynamic_root / declared
                    resolved_declared = str(declared.resolve())
                    if resolved_declared not in inventory_paths:
                        raise ValueError(
                            f"{field_name} artifact is missing from dynamic inventory: "
                            f"{resolved_declared}"
                        )
            metadata["dynamic_artifacts"] = validated_dynamic
    elif contract.kind == "text":
        if not path.read_text(encoding="utf-8").strip() and not contract.allow_empty:
            raise ValueError(f"Text artifact contains no values: {path}")
    elif contract.kind == "nifti":
        image = nib.load(str(path), mmap=True)
        if contract.ndim is not None and len(image.shape) != contract.ndim:
            raise ValueError(
                f"NIfTI {path} must be {contract.ndim}D; found {len(image.shape)}D"
            )
        if contract.final_axis is not None and image.shape[-1] != contract.final_axis:
            raise ValueError(
                f"NIfTI {path} final axis must be {contract.final_axis}; "
                f"found {image.shape[-1]}"
            )
        affine = np.asarray(image.affine, dtype=np.float64)
        if affine.shape != (4, 4) or not np.all(np.isfinite(affine)):
            raise ValueError(f"NIfTI affine must be finite and 4x4: {path}")
        metadata.update(
            {
                "shape": [int(value) for value in image.shape],
                "dtype": str(image.get_data_dtype()),
                "affine": affine.tolist(),
            }
        )
        if numerical:
            values = np.asarray(image.dataobj)
            # Keep full-value validation independent using bounded boolean chunks.
            flat = values.ravel(order="K")
            for start in range(0, flat.size, 1_048_576):
                if not np.all(np.isfinite(flat[start:start + 1_048_576])):
                    raise ValueError(f"NIfTI contains NaN or Inf: {path}")
            metadata["finite_values"] = int(values.size)
    return metadata


def validate_artifacts(
    contracts: Sequence[ArtifactContract],
    *,
    numerical: bool = False,
    workers: int = 1,
) -> list[dict[str, object]]:
    """Validate outputs; cache hits read structure only unless formal validation reads values."""

    if not isinstance(workers, int) or workers < 1:
        raise ValueError("workers must be a positive integer")

    def validate(contract: ArtifactContract) -> dict[str, object]:
        return _artifact_metadata(
            contract, numerical=numerical
        )

    if workers == 1 or len(contracts) < 2:
        return list(map(validate, contracts))
    # Parallelize only independent file reads and hashing while preserving return order and checks.
    with ThreadPoolExecutor(max_workers=min(workers, len(contracts))) as executor:
        return list(executor.map(validate, contracts))


def _peak_rss_bytes() -> tuple[int | None, str]:
    """Return the current process's historical peak RSS in platform-native units."""

    try:
        import resource
    except ImportError:
        return None, "unavailable"
    value = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    scale = 1 if sys.platform == "darwin" else 1024
    return value * scale, "RUSAGE_SELF"


def _atomic_json(path: Path, payload: Mapping[str, object]) -> None:
    """Publish a JSON manifest atomically within the same filesystem."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _remove_declared_outputs(contracts: Sequence[ArtifactContract]) -> None:
    """Remove only this stage's declared outputs before or after a failed attempt."""

    for contract in contracts:
        path = contract.path.resolve()
        if path.is_dir():
            shutil.rmtree(path)
        elif path.exists():
            path.unlink()


def _numerical_runtime_identity() -> dict[str, object]:
    """Capture numerical-library and threading identities that can change results."""

    distributions: dict[str, str] = {}
    for name in (
        "numpy",
        "scipy",
        "numba",
        "nibabel",
        "threadpoolctl",
        "simnibs",
    ):
        try:
            distributions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            distributions[name] = "not-installed"
    libraries = []
    for item in threadpool_info():
        libraries.append(
            {
                key: item.get(key)
                for key in (
                    "internal_api",
                    "user_api",
                    "prefix",
                    "filepath",
                    "version",
                    "threading_layer",
                    "architecture",
                    "num_threads",
                )
            }
        )
    libraries.sort(key=lambda item: str(item.get("filepath")))
    try:
        from numba import config as numba_config
        from numba import get_num_threads, threading_layer

        active_numba_threads = get_num_threads()
        active_threading_layer = threading_layer()
        numba_identity = {
            "configured_threading_layer": str(numba_config.THREADING_LAYER),
            "active_threading_layer": active_threading_layer,
            "configured_num_threads": int(numba_config.NUMBA_NUM_THREADS),
            "active_num_threads": int(active_numba_threads),
        }
    except ImportError:
        numba_identity = {"status": "not-installed"}
    except (RuntimeError, ValueError) as error:
        numba_identity = {
            "status": "unavailable",
            "error_type": type(error).__name__,
            "error": str(error),
        }
    return {
        "python": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "distributions": distributions,
        "threadpool_libraries": libraries,
        "numba": numba_identity,
    }


class PipelineRunner:
    """Run stages in deterministic topological order and preserve backend identity."""

    def __init__(
        self,
        manifest_directory: str | Path,
        *,
        progress: ProgressCallback | None = None,
        implementation_files: Sequence[str | Path] = (),
        workers: int = 1,
    ) -> None:
        self.manifest_directory = Path(manifest_directory).resolve()
        self.progress = progress
        if not isinstance(workers, int) or workers < 1:
            raise ValueError("workers must be a positive integer")
        self.workers = workers
        self.implementation_files = tuple(
            Path(path).resolve() for path in implementation_files
        )
        self._results: dict[str, StageRunResult] = {}

    def _input_fingerprints(self, paths: Sequence[Path]) -> list[dict[str, object]]:
        """Revalidate stage content in parallel across independent files to avoid mtime granularity bugs."""

        if self.workers == 1 or len(paths) < 2:
            return [fingerprint_file(path) for path in paths]
        with ThreadPoolExecutor(max_workers=min(self.workers, len(paths), 8)) as executor:
            return list(executor.map(fingerprint_file, paths))

    def _stage_identity(
        self,
        stage: StageDefinition,
        inputs: Sequence[Mapping[str, object]],
    ) -> tuple[str, dict[str, object]]:
        dependencies = {
            name: self._results[name].fingerprint for name in stage.dependencies
        }
        implementation = self._input_fingerprints(self.implementation_files)
        payload = {
            "schema_version": 1,
            "stage": stage.name,
            "inputs": list(inputs),
            "dependencies": dependencies,
            "parameters": dict(stage.parameters),
            "backend": stage.backend,
            "implementation_version": stage.implementation_version,
            "implementation_files": implementation,
            "numerical_runtime": _numerical_runtime_identity(),
        }
        return hashlib.sha256(_json_bytes(payload)).hexdigest(), payload

    def _manifest_path(self, stage_name: str) -> Path:
        return self.manifest_directory / f"{stage_name}.json"

    def _cached_result(
        self,
        stage: StageDefinition,
        manifest_path: Path,
        fingerprint: str,
    ) -> StageRunResult | None:
        if not stage.cacheable:
            return None
        if not manifest_path.is_file():
            return None
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if (
                manifest.get("status") != "completed"
                or manifest.get("fingerprint") != fingerprint
            ):
                return None
            current_artifacts = validate_artifacts(
                stage.outputs, numerical=False,
                workers=self.workers,
            )
            if manifest.get("artifacts") != current_artifacts:
                return None
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            return None
        metrics = dict(manifest.get("metrics", {}))
        metrics["cache_hit"] = True
        return StageRunResult(
            stage.name, "cached", manifest_path, fingerprint, metrics
        )

    def run_stage(self, stage: StageDefinition) -> StageRunResult:
        """Run a stage whose dependencies are met, recording failures without fallback."""

        if not stage.name or any(character in stage.name for character in "/\\"):
            raise ValueError("Stage name must be one nonempty path-safe component")
        missing_dependencies = [
            name for name in stage.dependencies if name not in self._results
        ]
        if missing_dependencies:
            raise ValueError(
                "Stage dependencies have not completed: "
                + ", ".join(missing_dependencies)
            )
        inputs = self._input_fingerprints(stage.inputs)
        fingerprint, identity = self._stage_identity(stage, inputs)
        manifest_path = self._manifest_path(stage.name)
        cached = self._cached_result(stage, manifest_path, fingerprint)
        if cached is not None:
            self._results[stage.name] = cached
            if self.progress is not None:
                self.progress(stage.name, 1, 1, "cached")
            return cached

        wall_started = time.perf_counter()
        cpu_started = time.process_time()
        if self.progress is not None:
            self.progress(stage.name, 0, 1, "running")
        if not stage.preserve_outputs_on_attempt:
            _remove_declared_outputs(stage.outputs)
        try:
            action_result = stage.action()
            artifacts = validate_artifacts(
                stage.outputs, numerical=False,
                workers=self.workers,
            )
        except Exception as error:
            if not stage.preserve_outputs_on_attempt:
                _remove_declared_outputs(stage.outputs)
            peak_rss, peak_rss_method = _peak_rss_bytes()
            failed_manifest: dict[str, object] = {
                **identity,
                "status": "failed",
                "fingerprint": fingerprint,
                "error_type": type(error).__name__,
                "error": str(error),
                "metrics": {
                    "wall_seconds": time.perf_counter() - wall_started,
                    "cpu_seconds": time.process_time() - cpu_started,
                    "peak_rss_bytes": peak_rss,
                    "peak_rss_method": peak_rss_method,
                    "cache_hit": False,
                },
            }
            producer_failure_manifest = getattr(
                error, "dwi2cond_xp_failure_manifest", None
            )
            if isinstance(producer_failure_manifest, str):
                failed_manifest["producer_failure_manifest"] = (
                    producer_failure_manifest
                )
                producer_payload = json.loads(
                    Path(producer_failure_manifest).read_text(encoding="utf-8")
                )
                failed_manifest["producer_failure"] = producer_payload
                failed_manifest["failed_phase"] = producer_payload.get(
                    "failed_phase"
                )
            _atomic_json(manifest_path, failed_manifest)
            if self.progress is not None:
                self.progress(stage.name, 0, 1, "failed")
            raise

        peak_rss, peak_rss_method = _peak_rss_bytes()
        metrics: dict[str, object] = {
            "wall_seconds": time.perf_counter() - wall_started,
            "cpu_seconds": time.process_time() - cpu_started,
            "peak_rss_bytes": peak_rss,
            "peak_rss_method": peak_rss_method,
            "cache_hit": False,
        }
        manifest: dict[str, object] = {
            **identity,
            "status": "completed",
            "fingerprint": fingerprint,
            "metrics": metrics,
            "artifacts": artifacts,
            "result": {} if action_result is None else dict(action_result),
            "runtime": {
                "python": platform.python_version(),
                "platform": platform.platform(),
            },
        }
        _atomic_json(manifest_path, manifest)
        result = StageRunResult(
            stage.name, "completed", manifest_path, fingerprint, metrics
        )
        self._results[stage.name] = result
        if self.progress is not None:
            self.progress(stage.name, 1, 1, "completed")
        return result

    def run(self, stages: Sequence[StageDefinition]) -> tuple[StageRunResult, ...]:
        """Run all stages in the deterministic topological order supplied by the caller."""

        names = [stage.name for stage in stages]
        if len(names) != len(set(names)):
            raise ValueError("Stage names must be unique")
        return tuple(self.run_stage(stage) for stage in stages)

    def validate_final_outputs(
        self, stages: Sequence[StageDefinition]
    ) -> dict[str, list[dict[str, object]]]:
        """Run formal numerical validation separately from cache structural checks."""

        return {
            stage.name: validate_artifacts(stage.outputs, numerical=True)
            for stage in stages
        }


__all__ = [
    "ArtifactContract",
    "PipelineRunner",
    "StageDefinition",
    "StageRunResult",
    "fingerprint_file",
    "validate_artifacts",
]
