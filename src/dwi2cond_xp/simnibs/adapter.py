"""SimNIBS 4.6 conductivity mesh adapter and per-instance tensor consumer binding."""

from __future__ import annotations

import functools
import hashlib
import inspect
import json
from pathlib import Path
from types import FunctionType, MethodType, SimpleNamespace
from typing import Any

import nibabel as nib
import numpy as np

from ..core.tensor import tensor6_to_matrix
from .conductivity import _sorted_eigensystem, correct_fsl_tensor_basis, fsl_tensor_basis, tensors_to_conductivity


def tensor_to_mesh_conductivity(
    tensor_file: str | Path,
    mesh_file: str | Path,
    output_mesh_file: str | Path,
    *,
    mode: str = "vn",
    anisotropic_tissues: tuple[int, ...] = (1, 2),
    scalar_conductivity: dict[int, float] | None = None,
    correct_fsl: bool = True,
    max_ratio: float = 10.0,
    max_cond: float = 2.0,
    excentricity_scaling: float | None = None,
    correct_intensity: bool = True,
    vn_singular_policy: str = "error",
    eigensystem_mode: str = "stable",
    basis_mode: str = "physical",
    qa_file: str | Path | None = None,
) -> Path:
    """Interpolate tensors to tetrahedra and write nine-component conductivity.

    SimNIBS is used only for mesh I/O and interpolation. The numerical
    ``dir/vn/mc`` conversion is implemented here with pure NumPy.
    """
    try:
        from simnibs.mesh_tools import mesh_io
        from simnibs.utils.cond_utils import standard_cond
    except ImportError as exc:
        raise RuntimeError("tensor-to-mesh requires SimNIBS; DTI fitting does not") from exc

    tensor_img = nib.load(str(tensor_file))
    if tensor_img.shape[-1:] != (6,):
        raise ValueError("The final tensor NIfTI axis must contain six components")
    mesh = mesh_io.read_msh(str(mesh_file))
    sampled = mesh_io.ElementData.from_data_grid(
        mesh,
        tensor_img.dataobj,
        tensor_img.affine,
        "sampled_diffusion_tensor",
        order=1,
        cval=0.0,
        prefilter=True,
    )
    matrices = tensor6_to_matrix(np.asarray(sampled.value, dtype=np.float64))
    if correct_fsl:
        matrices = correct_fsl_tensor_basis(
            matrices, tensor_img.affine, basis_mode=basis_mode
        )

    tetrahedra = mesh.elm.get_tetrahedra()
    tetrahedra_array = np.asarray(tetrahedra)
    tetrahedra_count = (
        int(np.count_nonzero(tetrahedra_array))
        if tetrahedra_array.dtype == np.bool_
        else int(tetrahedra_array.size)
    )
    tags = np.asarray(mesh.elm.tag1[tetrahedra], dtype=np.int32)
    volumes = np.asarray(mesh.elements_volumes_and_areas().value[tetrahedra], float)
    if scalar_conductivity is None:
        scalar_conductivity = {
            index + 1: float(item.value)
            for index, item in enumerate(standard_cond())
            if item.value is not None
        }
    conductivity, report = tensors_to_conductivity(
        matrices[tetrahedra],
        tags,
        scalar_conductivity,
        mode=mode,
        anisotropic_tissues=anisotropic_tissues,
        weights=volumes,
        max_ratio=max_ratio,
        max_cond=max_cond,
        excentricity_scaling=excentricity_scaling,
        correct_intensity=correct_intensity,
        vn_singular_policy=vn_singular_policy,
        eigensystem_mode=eigensystem_mode,
    )
    full = np.zeros((mesh.elm.nr, 9), dtype=np.float64)
    full[tetrahedra] = conductivity.reshape(-1, 9)
    field = mesh_io.ElementData(full, "conductivity", mesh=mesh)
    field.assign_triangle_values()
    mesh.elmdata.append(field)

    output_path = Path(output_mesh_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    mesh_io.write_msh(mesh, str(output_path))
    qa_path = (
        Path(qa_file)
        if qa_file is not None
        else output_path.with_suffix(".conductivity.json")
    )
    qa_path.parent.mkdir(parents=True, exist_ok=True)
    report.update(
        {
            "tensor_file": str(tensor_file),
            "mesh_file": str(mesh_file),
            "output_mesh_file": str(output_path),
            "tetrahedra": tetrahedra_count,
            "anisotropic_tissues": list(anisotropic_tissues),
            "correct_fsl": correct_fsl,
            "max_ratio": max_ratio,
            "max_cond": max_cond,
            "correct_intensity": correct_intensity,
            "vn_singular_policy": vn_singular_policy,
            "eigensystem_mode": eigensystem_mode,
            "basis_mode": basis_mode,
        }
    )
    qa_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return output_path


def _source_sha256(path: Path) -> str:
    """Compute a file digest for consumer method and source tensor provenance."""

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def describe_simnibs_tensor_consumer(
    tensor_file: str | Path, *, basis_mode: str = "physical",
    eigensystem_mode: str = "stable",
) -> dict[str, Any]:
    """Record source tensor path and explicit algorithm settings without rewriting the file."""

    if eigensystem_mode not in {"stable", "simnibs46-literal"}:
        raise ValueError("eigensystem_mode must be stable or simnibs46-literal")
    source = Path(tensor_file).resolve()
    image = nib.load(str(source))
    if len(image.shape) != 4 or image.shape[-1] != 6:
        raise ValueError("SimNIBS tensor input must be a 4-D six-component NIfTI")
    selected = fsl_tensor_basis(image.affine, basis_mode=basis_mode)
    literal = fsl_tensor_basis(image.affine, basis_mode="simnibs46-literal")
    return {
        "basis_mode": basis_mode,
        "eigensystem_mode": eigensystem_mode,
        "purpose": "simnibs46-conductivity-consumer-only",
        "original_tensor": str(source),
        "original_sha256": _source_sha256(source),
        "adapter_module_sha256": _source_sha256(Path(__file__)),
        "consumer_tensor": str(source),
        "tensor_file_rewritten": False,
        "adapter": "instance-scoped-method" if (
            basis_mode != "simnibs46-literal" or eigensystem_mode != "simnibs46-literal"
        ) else "upstream-unmodified",
        "selected_basis": selected.tolist(),
        "upstream_literal_basis": literal.tolist(),
        "formula": "D_world = B_selected @ D_FSL @ B_selected.T",
        "basis_transform_stage": "sampled-tissue-tensors-before-eigensystem",
        "component_order": ["Dxx", "Dxy", "Dxz", "Dyy", "Dyz", "Dzz"],
    }


def _clone_function(function, globals_replacements):
    """Copy one function's global namespace without mutating third-party module globals."""

    namespace = dict(function.__globals__)
    namespace.update(globals_replacements)
    clone = FunctionType(function.__code__, namespace, function.__name__,
                         function.__defaults__, function.__closure__)
    clone.__kwdefaults__ = function.__kwdefaults__
    return functools.update_wrapper(clone, function)


def bind_simnibs_tensor_consumer(
    consumer, tensor_file: str | Path, *, basis_mode: str = "physical",
    eigensystem_mode: str = "stable", leadfield: bool = False,
) -> dict[str, Any]:
    """Bind instance methods while keeping official sampling, tissue scaling, FEM, and output logic.

    TDCSLEADFIELD calls SimuList statically, so copy only its run namespace and
    redirect that single call to this instance's consumer without mutating the module.
    """

    import simnibs
    from simnibs import sim_struct
    from simnibs.utils import cond_utils

    if simnibs.__version__ != "4.6.0":
        raise RuntimeError("Tensor consumer adaptation requires SimNIBS 4.6.0")
    report = describe_simnibs_tensor_consumer(
        tensor_file, basis_mode=basis_mode, eigensystem_mode=eigensystem_mode
    )
    if report["adapter"] == "upstream-unmodified":
        return report
    upstream_cond = cond_utils.cond2elmdata
    upstream_method = sim_struct.SimuList.cond2elmdata
    report["upstream_cond2elmdata_source_sha256"] = hashlib.sha256(
        inspect.getsource(upstream_cond).encode("utf-8")
    ).hexdigest()
    if ("_get_sorted_eigenv" not in upstream_cond.__code__.co_names or
        upstream_method.__globals__.get("simnibs") is not simnibs):
        raise RuntimeError("SimNIBS 4.6 conductivity hook differs from the expected implementation")
    def selected_cond(*args, **kwargs):
        """Transform only sampled tissue tensors to avoid copying the entire head volume."""

        basis = None
        volume = kwargs.get("anisotropy_volume")
        if volume is not None and basis_mode == "physical":
            basis = fsl_tensor_basis(kwargs["affine"])
            kwargs["correct_FSL"] = False
        local_cond = upstream_cond
        if basis is not None or eigensystem_mode == "stable":
            def selected_eigensystem(tensors):
                """Apply physical orientation once per tissue before upstream decomposition."""

                if basis is not None:
                    tensors = np.einsum(
                        "ij,njk,lk->nil", basis, tensors, basis, optimize=True
                    )
                return _sorted_eigensystem(tensors, eigensystem_mode)

            local_cond = _clone_function(
                upstream_cond, {"_get_sorted_eigenv": selected_eigensystem}
            )
        return local_cond(*args, **kwargs)

    # This proxy belongs solely to the copied method; third-party simnibs stays unchanged.
    scoped_simnibs = SimpleNamespace(utils=SimpleNamespace(
        cond_utils=SimpleNamespace(cond2elmdata=selected_cond)
    ))
    local_method = _clone_function(upstream_method, {"simnibs": scoped_simnibs})
    run_clone = None
    if leadfield:
        upstream_run = type(consumer).run
        report["upstream_leadfield_run_source_sha256"] = hashlib.sha256(
            inspect.getsource(upstream_run).encode("utf-8")
        ).hexdigest()
        if ("SimuList" not in upstream_run.__code__.co_names or
            "SimuList.cond2elmdata(self, w_elec)" not in inspect.getsource(upstream_run)):
            raise RuntimeError("SimNIBS 4.6 lead-field static conductivity call differs from the expected implementation")

        class ScopedSimuList:
            """Expose the static consumer entry solely for this instance's run method."""

            @staticmethod
            def cond2elmdata(instance, *args, **kwargs):
                return instance.cond2elmdata(*args, **kwargs)

        run_clone = _clone_function(upstream_run, {"SimuList": ScopedSimuList})
    consumer.cond2elmdata = MethodType(local_method, consumer)
    if run_clone is not None:
        consumer.run = MethodType(run_clone, consumer)
    report["leadfield_static_call_adapted"] = run_clone is not None
    return report
