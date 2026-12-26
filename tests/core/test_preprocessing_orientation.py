import os
import itertools
from pathlib import Path
import shutil
import subprocess
import sys
import weakref

import nibabel as nib
import numpy as np
import pytest

from dwi2cond_xp.core import orientation as orientation_module
from dwi2cond_xp.preprocessing import (
    copy_nifti_geometry,
    decompose_tensor6,
    fsl_canonical_orientation,
    reorient_bvecs_voxel,
    reorient_spatial_array,
    reorient_tensor6_voxel,
    voxel_basis_transform,
    write_fsl_reoriented,
)
from dwi2cond_xp.preprocessing.registration.affine import matrix_to_tensor6, tensor6_to_matrix


def _permuted_affine(*, positive: bool) -> np.ndarray:
    x_sign = -2.0 if positive else 2.0
    return np.array(
        [
            [0.0, 0.0, 4.0, 10.0],
            [x_sign, 0.0, 0.0, 20.0],
            [0.0, -3.0, 0.0, 30.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )


def _write_image(path: Path, values: np.ndarray, affine: np.ndarray) -> None:
    image = nib.Nifti1Image(values, affine)
    image.set_qform(affine, 1)
    image.set_sform(affine, 2)
    nib.save(image, path)


@pytest.mark.parametrize(
    ("positive", "expected_codes"), [(True, ("R", "A", "S")), (False, ("L", "A", "S"))]
)
def test_fsl_canonical_reorientation_preserves_world_samples(
    tmp_path, positive, expected_codes
):
    values = np.arange(2 * 3 * 4 * 2, dtype=np.float32).reshape(2, 3, 4, 2)
    affine = _permuted_affine(positive=positive)
    source = tmp_path / "source.nii.gz"
    output = tmp_path / "nested" / "output.nii.gz"
    _write_image(source, values, affine)

    orientation = fsl_canonical_orientation(affine)
    write_fsl_reoriented(source, output)
    result = nib.load(output)
    new_voxel_to_old = nib.orientations.inv_ornt_aff(orientation, values.shape[:3])

    assert nib.aff2axcodes(result.affine) == expected_codes
    assert np.array_equal(
        np.asarray(result.dataobj), reorient_spatial_array(values, orientation)
    )
    assert np.allclose(result.affine, affine @ new_voxel_to_old)
    assert int(result.header["qform_code"]) == 1
    assert int(result.header["sform_code"]) == 2
    assert result.get_data_dtype() == np.dtype(np.float32)


def test_fsl_orientation_matches_newnifti_high_obliquity_counterexample():
    affine = np.array(
        [
            [0.601011634, 1.401550531, 0.942415297, 92.374305725],
            [0.538023829, -1.309910774, 1.315203071, -25.246667862],
            [-0.660363793, 0.208347276, 1.929259419, 25.766641617],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )

    assert np.array_equal(
        fsl_canonical_orientation(affine),
        np.array([[0.0, -1.0], [1.0, -1.0], [2.0, 1.0]]),
    )


def test_fsl_orientation_covers_all_signed_permutations():
    for axes in itertools.permutations(range(3)):
        for signs in itertools.product((-1.0, 1.0), repeat=3):
            affine = np.eye(4)
            affine[:3, :3] = np.eye(3)[:, axes] * np.asarray(signs)
            orientation = fsl_canonical_orientation(affine)
            target = ("R", "A", "S") if np.linalg.det(affine[:3, :3]) > 0 else ("L", "A", "S")
            transformed = affine @ nib.orientations.inv_ornt_aff(orientation, (2, 3, 4))
            assert nib.aff2axcodes(transformed) == target


def test_newnifti_orthogonalization_and_degenerate_axis_branches(monkeypatch):
    zero_first = np.eye(4)
    zero_first[:3, 0] = 0.0
    with pytest.raises(ValueError, match="zero-length"):
        orientation_module._fsl_axis_orientation(zero_first)

    zero_second = np.eye(4)
    zero_second[:3, 1] = 0.0
    with pytest.raises(ValueError, match="zero-length"):
        orientation_module._fsl_axis_orientation(zero_second)

    parallel_second = np.eye(4)
    parallel_second[:3, 1] = 2.0 * parallel_second[:3, 0]
    with pytest.raises(ValueError, match="parallel"):
        orientation_module._fsl_axis_orientation(parallel_second)

    oblique_second = np.eye(4)
    oblique_second[:3, 1] = [1.0, 1.0, 0.0]
    assert orientation_module._fsl_axis_orientation(oblique_second).shape == (3, 2)

    zero_third = np.eye(4)
    zero_third[:3, 2] = 0.0
    assert orientation_module._fsl_axis_orientation(zero_third).shape == (3, 2)

    parallel_first = np.eye(4)
    parallel_first[:3, 2] = 2.0 * parallel_first[:3, 0]
    with pytest.raises(ValueError, match="dependent"):
        orientation_module._fsl_axis_orientation(parallel_first)

    oblique_first = np.eye(4)
    oblique_first[:3, 2] = [1.0, 0.0, 1.0]
    assert orientation_module._fsl_axis_orientation(oblique_first).shape == (3, 2)

    parallel_second_after_first = np.eye(4)
    parallel_second_after_first[:3, 2] = [1.0, 1.0, 0.0]
    with pytest.raises(ValueError, match="dependent"):
        orientation_module._fsl_axis_orientation(parallel_second_after_first)

    oblique_third = np.eye(4)
    oblique_third[:3, 2] = [0.0, 1.0, 1.0]
    assert orientation_module._fsl_axis_orientation(oblique_third).shape == (3, 2)

    monkeypatch.setattr(orientation_module, "_fsl_determinant", lambda _matrix: np.float32(0.0))
    with pytest.raises(ValueError, match="singular normalized"):
        orientation_module._fsl_axis_orientation(np.eye(4))


def test_reorientation_uses_qform_when_sform_is_unset(tmp_path):
    values = np.arange(24, dtype=np.int16).reshape(2, 3, 4)
    affine = _permuted_affine(positive=True)
    source = tmp_path / "source.nii"
    image = nib.Nifti1Image(values, affine)
    image.set_qform(affine, 1)
    image.set_sform(np.eye(4), 0)
    nib.save(image, source)

    output = write_fsl_reoriented(source, tmp_path / "output.nii")
    result = nib.load(output)

    assert nib.aff2axcodes(result.affine) == ("R", "A", "S")
    assert int(result.header["qform_code"]) == 1
    assert int(result.header["sform_code"]) == 0
    assert result.get_data_dtype() == np.dtype(np.int16)


def test_reorientation_can_fuse_float_conversion_and_nonnegative_threshold(tmp_path):
    values = np.array([[[-2, 3], [4, -5]]], dtype=np.int16)
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    source = tmp_path / "source.nii.gz"
    _write_image(source, values, affine)

    output = write_fsl_reoriented(
        source,
        tmp_path / "output.nii",
        float32=True,
        nonnegative=True,
    )
    result = nib.load(output)

    assert result.get_data_dtype() == np.dtype(np.float32)
    assert np.array_equal(np.asarray(result.dataobj), np.maximum(values, 0).astype(np.float32))


@pytest.mark.parametrize("alias", ["same_path", "hardlink"])
def test_reorientation_can_overwrite_its_uncompressed_memmap(tmp_path, alias):
    """Same-file overwrite must detach memmaps first to avoid SIGBUS on truncation."""

    values = np.arange(64 * 8 * 8 * 3, dtype=np.float32).reshape(64, 8, 8, 3)
    affine = _permuted_affine(positive=True)
    source = tmp_path / "source.nii"
    _write_image(source, values, affine)
    output = source if alias == "same_path" else tmp_path / "hardlink.nii"
    if alias == "hardlink":
        os.link(source, output)
    environment = os.environ.copy()
    package_root = str(Path(orientation_module.__file__).resolve().parents[2])
    environment["PYTHONPATH"] = os.pathsep.join(
        filter(None, (package_root, environment.get("PYTHONPATH")))
    )
    # Run in an isolated subprocess so regressions fail with an exit code instead of crashing pytest.
    result = subprocess.run(
        [sys.executable, "-c", (
            "import sys; from dwi2cond_xp.core.orientation "
            "import write_fsl_reoriented; "
            "write_fsl_reoriented(sys.argv[1], sys.argv[2], float32=True)"
        ), str(source), str(output)],
        capture_output=True, text=True, env=environment,
    )
    assert result.returncode == 0, result.stderr
    expected = reorient_spatial_array(values, fsl_canonical_orientation(affine))
    np.testing.assert_array_equal(np.asarray(nib.load(output).dataobj), expected)


def test_in_place_hardlink_reorientation_has_no_live_mapping_at_write(tmp_path, monkeypatch):
    """Simulate Windows write locks: hard-link overwrites must not retain input memmaps."""
    values = np.arange(4 * 5 * 6, dtype=np.float32).reshape(4, 5, 6)
    affine = _permuted_affine(positive=True)
    source, output = tmp_path / "source.nii", tmp_path / "alias.nii"
    _write_image(source, values, affine)
    os.link(source, output)
    mappings = []
    original_read = nib.arrayproxy.ArrayProxy._get_unscaled
    original_save = nib.save

    def observe_read(self, *args, **kwargs):
        array = original_read(self, *args, **kwargs)
        if isinstance(array, np.memmap):
            mappings.append(weakref.ref(array))
        return array

    def reject_live_mapping(image, filename, **kwargs):
        assert not any(reference() is not None for reference in mappings)
        return original_save(image, filename, **kwargs)

    monkeypatch.setattr(nib.arrayproxy.ArrayProxy, "_get_unscaled", observe_read)
    monkeypatch.setattr(nib, "save", reject_live_mapping)
    write_fsl_reoriented(source, output, float32=True)
    expected = reorient_spatial_array(values, fsl_canonical_orientation(affine))
    np.testing.assert_array_equal(np.asarray(nib.load(output).dataobj), expected)
    assert source.samefile(output)


def test_voxel_basis_transform_preserves_vectors_and_tensors():
    affine = _permuted_affine(positive=True)
    orientation = fsl_canonical_orientation(affine)
    basis = voxel_basis_transform(orientation)
    bvecs = np.array([[1.0, 2.0, 3.0], [-0.5, 0.25, 0.75]])
    transformed_bvecs = reorient_bvecs_voxel(bvecs, orientation)
    assert np.allclose(transformed_bvecs, (basis @ bvecs.T).T)

    tensor_matrix = np.array([[4.0, 0.2, 0.3], [0.2, 2.0, 0.4], [0.3, 0.4, 1.0]])
    tensor = matrix_to_tensor6(tensor_matrix)
    transformed = tensor6_to_matrix(reorient_tensor6_voxel(tensor, orientation))
    assert np.allclose(transformed, basis @ tensor_matrix @ basis.T)
    assert np.allclose(np.linalg.eigvalsh(transformed), np.linalg.eigvalsh(tensor_matrix))


def test_tensor_decomposition_outputs_fsl_maps_and_respects_mask():
    tensor = np.zeros((2, 1, 1, 6), dtype=np.float32)
    tensor[0, 0, 0] = [4.0, 0.0, 0.0, 2.0, 0.0, 1.0]
    tensor[1, 0, 0] = [9.0, 0.0, 0.0, 3.0, 0.0, 1.0]
    outputs = decompose_tensor6(tensor, np.array([[[True]], [[False]]]))
    assert set(outputs) == {"FA", "MD", "MO", "L1", "L2", "L3", "V1", "V2", "V3"}
    assert outputs["L1"].ravel().tolist() == [4.0, 0.0]
    assert outputs["L2"].ravel().tolist() == [2.0, 0.0]
    assert outputs["L3"].ravel().tolist() == [1.0, 0.0]
    assert outputs["MD"][0, 0, 0] == pytest.approx(7.0 / 3.0)
    assert np.array_equal(outputs["V1"][0, 0, 0], [1.0, 0.0, 0.0])
    assert all(values.dtype == np.float32 for values in outputs.values())

    all_selected = decompose_tensor6(tensor)
    assert all_selected["L1"][1, 0, 0] == 9.0
    selected, value_range = decompose_tensor6(
        tensor,
        requested=("FA", "V1"),
        return_eigenvalue_range=True,
    )
    assert set(selected) == {"FA", "V1"}
    assert np.array_equal(selected["FA"], all_selected["FA"])
    assert np.array_equal(selected["V1"], all_selected["V1"])
    assert value_range == (1.0, 9.0)

    nonpositive = np.array([[[[-1.0, 0.0, 0.0, -2.0, 0.0, -3.0]]]])
    suppressed = decompose_tensor6(nonpositive)
    assert all(np.count_nonzero(values) == 0 for values in suppressed.values())

    low_amplitude = np.array(
        [[[[1.0e-6, 0.0, 0.0, 5.0e-7, 0.0, 2.5e-7]]]], dtype=np.float32
    )
    fslmaths = decompose_tensor6(low_amplitude, semantics="fslmaths")
    dtifit = decompose_tensor6(low_amplitude, semantics="dtifit")
    assert fslmaths["FA"][0, 0, 0] == pytest.approx(0.5773502692, rel=1e-6)
    assert dtifit["FA"][0, 0, 0] == 0.0


@pytest.mark.parametrize("workers", [1, 2])
def test_tensor6_bounded_eigh_matches_lapack(workers):
    """Chunked decomposition and primary-vector-only mode match the reference eigendecomposition."""
    from dwi2cond_xp.core.tensor import _eigh_tensor6_batched, tensor6_to_matrix

    values = np.random.default_rng(42).normal(size=(262_147, 6)).astype(np.float32)
    values[:3] = [[0, 0, 0, 0, 0, 0], [1, 0, 0, 1, 0, 1],
                  [1e-20, 0, 0, -1e-20, 0, 2e-20]]
    matrices = tensor6_to_matrix(values.astype(np.float64))
    expected_values, _ = np.linalg.eigh(matrices)
    mat_norm = np.maximum(np.linalg.norm(matrices, axis=(1, 2)), 1e-30)
    for principal_only in (False, True):
        actual_values, actual_vectors = _eigh_tensor6_batched(
            values, workers, principal_only=principal_only,
        )
        np.testing.assert_allclose(actual_values, expected_values, rtol=1e-13, atol=1e-14)
        if principal_only:
            residual = np.einsum("nij,nj->ni", matrices, actual_vectors) - (
                actual_values[:, -1:] * actual_vectors
            )
            assert np.max(np.linalg.norm(residual, axis=1) / mat_norm) < 1e-13
            assert np.max(np.abs(np.linalg.norm(actual_vectors, axis=1) - 1.0)) < 1e-13
        else:
            residual = np.einsum("nij,njk->nik", matrices, actual_vectors) - (
                actual_vectors * actual_values[:, None, :]
            )
            assert np.max(np.linalg.norm(residual, axis=(1, 2)) / mat_norm) < 1e-13
            eye = np.broadcast_to(np.eye(3), (values.shape[0], 3, 3))
            ortho = np.einsum("nji,njk->nik", actual_vectors, actual_vectors) - eye
            assert np.max(np.abs(ortho)) < 1e-13


def test_tensor_decomposition_validation_errors():
    with pytest.raises(ValueError, match="six components"):
        decompose_tensor6(np.array(1.0))
    with pytest.raises(ValueError, match="validity mask"):
        decompose_tensor6(np.zeros((2, 2, 6)), np.ones((2, 3), dtype=bool))
    with pytest.raises(ValueError, match="semantics"):
        decompose_tensor6(np.zeros((2, 2, 6)), semantics="unknown")
    with pytest.raises(ValueError, match="Unknown tensor decomposition"):
        decompose_tensor6(np.zeros((2, 2, 6)), requested=("unknown",))
    tensor = np.zeros((1, 1, 1, 6))
    tensor[..., 0] = np.nan
    with pytest.raises(ValueError, match="NaN or Inf"):
        decompose_tensor6(tensor)


def test_orientation_validation_errors(tmp_path):
    with pytest.raises(ValueError, match="finite 4x4"):
        fsl_canonical_orientation(np.eye(3))
    singular = np.eye(4)
    singular[2] = singular[1]
    with pytest.raises(ValueError, match="nonsingular"):
        fsl_canonical_orientation(singular)
    dropped_axis = np.eye(4)
    dropped_axis[2, :3] = 1e-13
    with pytest.raises(ValueError, match="nonsingular"):
        fsl_canonical_orientation(dropped_axis)
    with pytest.raises(ValueError, match="at least three"):
        reorient_spatial_array(np.zeros((2, 2)), np.array([[0, 1], [1, 1], [2, 1]]))
    with pytest.raises(ValueError, match=r"shape \(3, 2\)"):
        reorient_spatial_array(np.zeros((2, 2, 2)), np.eye(3))
    with pytest.raises(ValueError, match=r"shape \(3, 2\)"):
        voxel_basis_transform(np.eye(3))
    orientation = np.array([[0, 1], [1, 1], [2, 1]])
    with pytest.raises(ValueError, match=r"shape \(N, 3\)"):
        reorient_bvecs_voxel(np.zeros((3, 2)), orientation)
    with pytest.raises(ValueError, match="NaN or Inf"):
        reorient_bvecs_voxel(np.full((1, 3), np.nan), orientation)
    with pytest.raises(ValueError, match="six components"):
        reorient_tensor6_voxel(np.zeros((2, 5)), orientation)

    invalid = tmp_path / "invalid.nii.gz"
    image = nib.Nifti1Image(np.zeros((2, 2, 2)), np.eye(4))
    image.set_qform(np.eye(4), 0)
    image.set_sform(np.eye(4), 0)
    nib.save(image, invalid)
    with pytest.raises(ValueError, match="valid qform or sform"):
        write_fsl_reoriented(invalid, tmp_path / "output.nii.gz")


def test_copy_nifti_geometry_preserves_destination_data(tmp_path):
    source = tmp_path / "source.nii.gz"
    destination = tmp_path / "destination.nii.gz"
    output = tmp_path / "nested" / "copied.nii.gz"
    source_affine = np.array(
        [[-1.5, 0, 0, 8], [0, 2.0, 0, 9], [0, 0, 2.5, 10], [0, 0, 0, 1]],
        dtype=float,
    )
    source_image = nib.Nifti1Image(np.zeros((2, 3, 4), dtype=np.float32), source_affine)
    source_image.set_qform(source_affine, 1)
    source_image.set_sform(source_affine, 2)
    nib.save(source_image, source)
    values = np.arange(24, dtype=np.int16).reshape(2, 3, 4)
    _write_image(destination, values, np.eye(4))

    copy_nifti_geometry(source, destination, output)
    result = nib.load(output)

    assert np.array_equal(np.asarray(result.dataobj), values)
    assert np.allclose(result.get_qform(), source_affine)
    assert np.allclose(result.get_sform(), source_affine)
    assert result.header.get_zooms() == source_image.header.get_zooms()
    assert result.get_data_dtype() == np.dtype(np.int16)

    in_place = copy_nifti_geometry(source, destination)
    assert in_place == destination
    assert np.array_equal(np.asarray(nib.load(in_place).dataobj), values)


def test_copy_geometry_dimension_and_unset_form_contracts(tmp_path):
    source = tmp_path / "source.nii.gz"
    destination = tmp_path / "destination.nii.gz"
    source_image = nib.Nifti1Image(np.zeros((2, 3, 4)), np.eye(4))
    source_image.set_qform(np.eye(4), 0)
    source_image.set_sform(np.eye(4), 0)
    nib.save(source_image, source)
    destination_affine = np.diag([2.0, 2.0, 2.0, 1.0])
    nib.save(nib.Nifti1Image(np.ones((3, 3, 4)), destination_affine), destination)

    with pytest.raises(ValueError, match="matching image shapes"):
        copy_nifti_geometry(source, destination, tmp_path / "bad.nii.gz")
    output = copy_nifti_geometry(
        source, destination, tmp_path / "without_dimensions.nii.gz", copy_dimensions=False
    )
    result = nib.load(output)
    assert result.shape == (3, 3, 4)
    assert int(result.header["qform_code"]) == 0
    assert int(result.header["sform_code"]) == 0


def _fsl_program(name: str) -> Path | None:
    configured = os.environ.get("FSLMATHS")
    if configured:
        candidate = Path(configured).with_name(name)
        if candidate.is_file():
            return candidate
    resolved = shutil.which(name)
    return None if resolved is None else Path(resolved)


def _fsl_environment(program: Path) -> dict[str, str]:
    environment = os.environ.copy()
    environment["FSLDIR"] = str(program.parent.parent)
    environment["FSLOUTPUTTYPE"] = "NIFTI_GZ"
    environment["PATH"] = f"{program.parent}:{environment.get('PATH', '')}"
    return environment


def test_real_fsl_reorientation_and_geometry_ab(tmp_path):
    reorient = _fsl_program("fslreorient2std")
    cpgeom = _fsl_program("fslcpgeom")
    if reorient is None or cpgeom is None:
        pytest.skip("Set FSLMATHS or PATH to run the real FSL orientation A/B")
    values = np.arange(2 * 3 * 4 * 2, dtype=np.float32).reshape(2, 3, 4, 2)
    source = tmp_path / "source.nii.gz"
    _write_image(source, values, _permuted_affine(positive=False))
    fsl_output = tmp_path / "fsl.nii.gz"
    our_output = tmp_path / "ours.nii.gz"
    subprocess.run(
        [str(reorient), str(source), str(fsl_output)],
        check=True,
        env=_fsl_environment(reorient),
        capture_output=True,
        text=True,
    )
    write_fsl_reoriented(source, our_output)
    fsl_image = nib.load(fsl_output)
    our_image = nib.load(our_output)
    assert np.array_equal(np.asarray(our_image.dataobj), np.asarray(fsl_image.dataobj))
    assert np.allclose(our_image.get_qform(), fsl_image.get_qform())
    assert np.allclose(our_image.get_sform(), fsl_image.get_sform())
    assert our_image.header.get_zooms() == fsl_image.header.get_zooms()

    oblique_values = np.arange(3 * 4 * 5 * 2, dtype=np.float32).reshape(3, 4, 5, 2)
    oblique_affine = np.array(
        [
            [0.601011634, 1.401550531, 0.942415297, 92.374305725],
            [0.538023829, -1.309910774, 1.315203071, -25.246667862],
            [-0.660363793, 0.208347276, 1.929259419, 25.766641617],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    oblique_source = tmp_path / "oblique_source.nii.gz"
    fsl_oblique = tmp_path / "fsl_oblique.nii.gz"
    our_oblique = tmp_path / "our_oblique.nii.gz"
    _write_image(oblique_source, oblique_values, oblique_affine)
    subprocess.run(
        [str(reorient), str(oblique_source), str(fsl_oblique)],
        check=True,
        env=_fsl_environment(reorient),
        capture_output=True,
        text=True,
    )
    write_fsl_reoriented(oblique_source, our_oblique)
    fsl_oblique_image = nib.load(fsl_oblique)
    our_oblique_image = nib.load(our_oblique)
    assert np.array_equal(
        np.asarray(our_oblique_image.dataobj), np.asarray(fsl_oblique_image.dataobj)
    )
    assert np.allclose(our_oblique_image.get_qform(), fsl_oblique_image.get_qform())
    assert np.allclose(our_oblique_image.get_sform(), fsl_oblique_image.get_sform())
    fsl_pe = fsl_oblique_image.affine[:3, 1]
    our_pe = our_oblique_image.affine[:3, 1]
    assert np.allclose(
        our_pe / np.linalg.norm(our_pe),
        fsl_pe / np.linalg.norm(fsl_pe),
    )

    geometry_source = tmp_path / "geometry.nii.gz"
    destination = tmp_path / "destination.nii.gz"
    fsl_geometry = tmp_path / "fsl_geometry.nii.gz"
    our_geometry = tmp_path / "our_geometry.nii.gz"
    _write_image(geometry_source, np.zeros((2, 3, 4)), np.diag([-1.5, 2.0, 2.5, 1.0]))
    _write_image(destination, np.arange(24, dtype=np.int16).reshape(2, 3, 4), np.eye(4))
    shutil.copyfile(destination, fsl_geometry)
    subprocess.run(
        [str(cpgeom), str(geometry_source), str(fsl_geometry)],
        check=True,
        env=_fsl_environment(cpgeom),
        capture_output=True,
        text=True,
    )
    copy_nifti_geometry(geometry_source, destination, our_geometry)
    fsl_geometry_image = nib.load(fsl_geometry)
    our_geometry_image = nib.load(our_geometry)
    assert np.array_equal(
        np.asarray(our_geometry_image.dataobj), np.asarray(fsl_geometry_image.dataobj)
    )
    assert np.allclose(our_geometry_image.get_qform(), fsl_geometry_image.get_qform())
    assert np.allclose(our_geometry_image.get_sform(), fsl_geometry_image.get_sform())
    assert our_geometry_image.header.get_zooms() == fsl_geometry_image.header.get_zooms()


def test_all_signed_permutations_match_real_fsl(tmp_path):
    reorient = _fsl_program("fslreorient2std")
    if reorient is None:
        pytest.skip("Set FSLMATHS or PATH to run the real FSL orientation A/B")
    values = np.arange(2 * 3 * 4, dtype=np.float32).reshape(2, 3, 4)

    for index, (axes, signs) in enumerate(
        itertools.product(
            itertools.permutations(range(3)),
            itertools.product((-1.0, 1.0), repeat=3),
        )
    ):
        affine = np.eye(4)
        affine[:3, :3] = (
            np.eye(3)[:, axes]
            * np.asarray(signs)
            * np.asarray([1.25, 2.0, 2.5])
        )
        affine[:3, 3] = [7.0, -11.0, 13.0]
        source = tmp_path / f"source_{index}.nii.gz"
        fsl_output = tmp_path / f"fsl_{index}.nii.gz"
        our_output = tmp_path / f"ours_{index}.nii.gz"
        _write_image(source, values, affine)
        subprocess.run(
            [str(reorient), str(source), str(fsl_output)],
            check=True,
            env=_fsl_environment(reorient),
            capture_output=True,
            text=True,
        )
        write_fsl_reoriented(source, our_output)
        fsl_image = nib.load(fsl_output)
        our_image = nib.load(our_output)
        assert np.array_equal(
            np.asarray(our_image.dataobj), np.asarray(fsl_image.dataobj)
        )
        assert np.allclose(our_image.get_qform(), fsl_image.get_qform())
        assert np.allclose(our_image.get_sform(), fsl_image.get_sform())


def test_real_fsl_tensor_decomposition_ab(tmp_path):
    fslmaths = _fsl_program("fslmaths")
    if fslmaths is None:
        pytest.skip("Set FSLMATHS or PATH to run the real FSL tensor A/B")
    matrices = np.array(
        [
            [[4.0, 0.2, 0.1], [0.2, 2.0, 0.3], [0.1, 0.3, 1.0]],
            [[3.0, -0.1, 0.2], [-0.1, 1.5, 0.1], [0.2, 0.1, 0.8]],
        ],
        dtype=np.float32,
    )
    tensor = np.empty((2, 2, 2, 6), dtype=np.float32)
    tensor[0] = matrix_to_tensor6(matrices[0])
    tensor[1] = matrix_to_tensor6(matrices[1])
    tensor_file = tmp_path / "tensor.nii.gz"
    prefix = tmp_path / "fsl_tensor"
    _write_image(tensor_file, tensor, np.eye(4))
    subprocess.run(
        [str(fslmaths), str(tensor_file), "-tensor_decomp", str(prefix)],
        check=True,
        env=_fsl_environment(fslmaths),
        capture_output=True,
        text=True,
    )
    ours = decompose_tensor6(tensor)
    for suffix in ("FA", "MD", "MO", "L1", "L2", "L3"):
        reference = np.asarray(nib.load(tmp_path / f"fsl_tensor_{suffix}.nii.gz").dataobj)
        assert np.allclose(ours[suffix], reference, rtol=1e-6, atol=1e-7)
    for suffix in ("V1", "V2", "V3"):
        reference = np.asarray(nib.load(tmp_path / f"fsl_tensor_{suffix}.nii.gz").dataobj)
        dot = np.sum(ours[suffix] * reference, axis=-1)
        assert np.allclose(np.abs(dot), 1.0, rtol=1e-6, atol=1e-6)


def test_raw_canonical_stream_preserves_header_extensions_and_data(tmp_path):
    """Verify endianness, extensions, offsets, multi-member gzip, and non-finite handling on streaming reads."""
    import gzip
    for index, endian in enumerate(('<', '>')):
        values = np.arange(3*4*5*2, dtype=np.float32).reshape(3, 4, 5, 2)
        values.ravel()[:3] = [np.nan, np.inf, -np.inf]
        affine = np.diag([-1.25, 1.5, 2.0, 1.0])
        header = nib.Nifti1Header(endianness=endian)
        header.extensions.append(nib.nifti1.Nifti1Extension(6, b'raw-stream-test'))
        image = nib.Nifti1Image(values, affine, header)
        image.set_qform(affine, 1)
        image.set_sform(affine, 2 if index else 0)
        raw = image.to_bytes()
        source = tmp_path / f'source-{index}.nii.gz'
        source.write_bytes(gzip.compress(raw[:401]) + gzip.compress(raw[401:]))
        reference = tmp_path / f'reference-{index}.nii'
        candidate = tmp_path / f'candidate-{index}.nii'
        write_fsl_reoriented(source, reference, float32=True)
        write_fsl_reoriented(source, candidate, float32=True, stream_canonical=True)
        assert candidate.read_bytes() == reference.read_bytes()


def test_raw_canonical_stream_ineligible_and_truncated_input(tmp_path):
    """Scaled/reordered reads use the standard path; truncated streams must not replace valid outputs."""
    values = np.arange(120, dtype=np.int16).reshape(3, 4, 5, 2)
    affine = np.diag([-1., 2., 3., 1.])
    source = tmp_path / 'scaled.nii.gz'
    image = nib.Nifti1Image(values, affine)
    image.header.set_slope_inter(2., 3.)
    nib.save(image, source)
    reference, candidate = tmp_path/'reference.nii', tmp_path/'candidate.nii'
    write_fsl_reoriented(source, reference, float32=True)
    write_fsl_reoriented(source, candidate, float32=True, stream_canonical=True)
    assert candidate.read_bytes() == reference.read_bytes()
    _write_image(source, values.astype(np.float32), _permuted_affine(positive=True))
    write_fsl_reoriented(source, reference, float32=True)
    write_fsl_reoriented(source, candidate, float32=True, stream_canonical=True)
    assert candidate.read_bytes() == reference.read_bytes()
    _write_image(source, np.arange(8000, dtype=np.float32).reshape(20, 20, 20), affine)
    source.write_bytes(source.read_bytes()[:-12])
    accepted = candidate.read_bytes()
    with pytest.raises(EOFError):
        write_fsl_reoriented(source, candidate, float32=True, stream_canonical=True)
    assert candidate.read_bytes() == accepted
    assert not list(tmp_path.glob('*.part'))
