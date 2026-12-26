"""Compact mathematical and regression tests for refactored preprocessing kernels."""

from __future__ import annotations

import numpy as np
import pytest
from numba import get_num_threads
from scipy.sparse import csr_matrix, kron

from dwi2cond_xp.preprocessing import _spline_separable as sep, brain_mask
from dwi2cond_xp.preprocessing.distortion import eddy, fieldmap, topup
from dwi2cond_xp.preprocessing.registration import fnirt_topology, nonlinear
from dwi2cond_xp.preprocessing.workflows import legacy
from dwi2cond_xp.core.runtime import numba_threads
from dwi2cond_xp.core.tensor import _tensor_rotation_matrix_6x6
from dwi2cond_xp.preprocessing.registration.affine import _sample_source_mask_vecreg_kernel


def _dense_basis(shape: tuple[int, int, int], spacing: tuple[int, int, int], deriv_axis: int | None = None):
    axes = [
        topup.spline_design_matrix(shape[a], spacing[a], derivative=1 if a == deriv_axis else 0)
        for a in range(3)
    ]
    # Fortran voxel/coefficient flattening (x fastest) matches _spline_separable CSR ordering.
    return kron(axes[2], kron(axes[1], axes[0], format="csr"), format="csr"), tuple(axes)


@pytest.mark.parametrize("symmetric", [False, True])
def test_spline_separable_fnirt_jtj_and_jte_match_dense_oracle(symmetric: bool) -> None:
    rng = np.random.default_rng(101)
    shape = (5, 6, 4)
    left_spacing = (2, 2, 2)
    right_spacing = left_spacing if symmetric else (2, 3, 2)
    left_mat, left_axes = _dense_basis(shape, left_spacing)
    right_mat, right_axes = _dense_basis(shape, right_spacing)
    weights = rng.uniform(0.1, 2.0, size=shape + (3,))
    pattern = sep.build_separable_jtj_pattern(
        tuple(np.ascontiguousarray(m.T) for m in left_axes),
        tuple(np.ascontiguousarray(m.T) for m in right_axes),
        symmetric=symmetric,
    )
    blocks = sep.separable_jtj_csr_blocks(weights, pattern)
    flat_w = weights.reshape(-1, 3, order="F")
    for b, block in enumerate(blocks):
        expected = (left_mat.T @ right_mat.multiply(flat_w[:, b : b + 1])).toarray()
        np.testing.assert_allclose(block.toarray(), expected, rtol=1e-13, atol=1e-13)
    jte = sep.separable_jte_many(weights, *left_axes)
    expected_jte = left_mat.T @ flat_w
    np.testing.assert_allclose(jte.reshape(-1, 3, order="F"), expected_jte, rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize("phase_axis", [0, 1])
def test_spline_separable_topup_hessian_matches_dense_oracle(phase_axis: int) -> None:
    rng = np.random.default_rng(202 + phase_axis)
    shape = (5, 5, 4)
    spacing = (2, 2, 2)
    b_mat, b_axes = _dense_basis(shape, spacing)
    d_mat, d_axes = _dense_basis(shape, spacing, deriv_axis=phase_axis)
    a2 = rng.uniform(0.1, 1.5, size=shape)
    aa = rng.normal(scale=0.5, size=shape)
    ax2 = rng.uniform(0.1, 1.5, size=shape)
    pattern = sep.build_separable_topup_pattern(b_axes, d_axes, phase_axis)
    actual = sep.separable_topup_hessian_csr(a2, aa, ax2, pattern).toarray()
    expected = (
        b_mat.T @ b_mat.multiply(a2.reshape(-1, 1, order="F"))
        + b_mat.T @ d_mat.multiply(aa.reshape(-1, 1, order="F"))
        + d_mat.T @ b_mat.multiply(aa.reshape(-1, 1, order="F"))
        + d_mat.T @ d_mat.multiply(ax2.reshape(-1, 1, order="F"))
    ).toarray()
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("flip_x", [False, True])
def test_spline_separable_expand_skip_matrices_matches_full(flip_x: bool) -> None:
    rng = np.random.default_rng(303)
    shape = (6, 5, 4)
    spacing = (2, 2, 2)
    b_axes = tuple(topup.spline_design_matrix(shape[a], spacing[a]) for a in range(3))
    d_axes = tuple(
        topup.spline_design_matrix(shape[a], spacing[a], derivative=1) for a in range(3)
    )
    coeff_shape = tuple(m.shape[1] for m in b_axes)
    coeffs = rng.normal(scale=0.3, size=coeff_shape + (3,))
    disp_full, jac_full, det_full = sep.separable_expand_displacement_and_jacobian(
        coeffs,
        *b_axes,
        *d_axes,
        voxel_sizes_mm=(1.5, 2.0, 2.5),
        flip_x=flip_x,
        return_jacobian_matrices=True,
    )
    disp_lite, jac_lite, det_lite = sep.separable_expand_displacement_and_jacobian(
        coeffs,
        *b_axes,
        *d_axes,
        voxel_sizes_mm=(1.5, 2.0, 2.5),
        flip_x=flip_x,
        return_jacobian_matrices=False,
    )
    assert jac_full is not None and jac_lite is None
    np.testing.assert_allclose(disp_lite, disp_full, rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(det_lite, det_full, rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(det_full, np.linalg.det(jac_full), rtol=1e-14, atol=1e-14)


def test_numba_threads_restores_on_exception() -> None:
    original = get_num_threads()
    with pytest.raises(RuntimeError, match="boom"):
        with numba_threads(1) as active:
            assert active == 1
            assert get_num_threads() == 1
            raise RuntimeError("boom")
    assert get_num_threads() == original


@pytest.mark.parametrize("bounds", [(1.2, 2.0), (0.1, 0.8)])
def test_constrain_topology_rejects_range_excluding_identity(bounds: tuple[float, float]) -> None:
    warp = np.zeros((4, 4, 4, 3), dtype=np.float64)
    with pytest.raises(ValueError, match="1.0|identity|minimum_jacobian|maximum_jacobian"):
        fnirt_topology.fsl_constrain_topology(
            warp,
            (2.0, 2.0, 2.0),
            minimum_jacobian=bounds[0],
            maximum_jacobian=bounds[1],
        )


def test_tensor_rotation_matrix_6x6_matches_matrix_conjugation() -> None:
    rng = np.random.default_rng(404)
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1
    rot6 = _tensor_rotation_matrix_6x6(q)
    t6 = rng.normal(size=(12, 6))
    actual = t6 @ rot6.T
    expected = np.empty_like(t6)
    for i, (dxx, dxy, dxz, dyy, dyz, dzz) in enumerate(t6):
        mat = np.array([[dxx, dxy, dxz], [dxy, dyy, dyz], [dxz, dyz, dzz]])
        r = q @ mat @ q.T
        expected[i] = [r[0, 0], r[0, 1], r[0, 2], r[1, 1], r[1, 2], r[2, 2]]
    np.testing.assert_allclose(actual, expected, rtol=1e-14, atol=1e-14)


def test_sample_source_mask_vecreg_kernel_matches_inverse_mapping() -> None:
    source_mask = np.zeros((5, 6, 7), dtype=np.uint8)
    source_mask[1:4, 2:5, 1:6] = 1
    out_to_in = np.eye(4, dtype=np.float64)
    out_to_in[:3, 3] = [1.0, -0.5, 0.5]
    sampled = _sample_source_mask_vecreg_kernel(source_mask, out_to_in, (5, 6, 7))
    assert sampled.shape == (5, 6, 7)
    assert sampled.dtype == bool
    # Check an interior point mapped inside the box and a point mapped outside.
    assert sampled[1, 3, 2]
    assert not sampled[4, 5, 6]


def test_eddy_zeropad_cubic_translation_axis2_shifts_z() -> None:
    shape = (5, 5, 7)
    volume = np.zeros(shape, dtype=np.float32)
    volume[:, :, 3] = 1.0
    coeffs = topup._fsl_periodic_cubic_coefficients(volume)
    mask = np.ones(shape, dtype=np.float32)
    shifted, shifted_mask = eddy._sample_fsl_zeropad_cubic_translation(coeffs, mask, 1.0, 2)
    assert shifted.shape == shape
    assert shifted_mask.shape == shape
    # Pulling with coordinate_z -= 1.0 moves the peak at z=3 to z=4.
    assert np.argmax(shifted[2, 2]) == 4


def test_fieldmap_unwarps_b0_with_unmasked_shift_and_masks_output_shift(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    shape = (8, 8, 6)
    mag = np.full(shape, 100.0, dtype=np.float32)
    b0 = np.zeros(shape, dtype=np.float32)
    b0[2:6, 2:6, 2:4] = 100.0
    # Spatially varying field stays nonzero after median removal inside magnitude_mask.
    y_coords = np.linspace(-100.0, 100.0, shape[1], dtype=np.float32)
    field_rps = np.broadcast_to(2.0 * np.pi * y_coords[None, :, None], shape).copy()
    mag_mask = np.zeros(shape, dtype=np.uint8)
    mag_mask[3:5, 3:5, 2:4] = 1
    b0_mask = np.ones(shape, dtype=np.uint8)
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    # Fix registration to identity to isolate the unmasked-warp vs masked-saveshift behavior.
    monkeypatch.setattr(
        fieldmap,
        "register_flirt_affine",
        lambda *args, **kwargs: SimpleNamespace(matrix=np.eye(4)),
    )
    result = fieldmap.run_fieldmap(
        mag,
        field_rps,
        mag_mask,
        b0,
        b0_mask,
        affine,
        affine,
        dwell_seconds=0.001,
        phase_encoding_direction="y",
        workers=1,
        median_filter=False,
    )
    assert np.all(result.voxel_shift[:, :, 0] == 0.0)
    assert np.all(result.voxel_shift[:, :, -1] == 0.0)
    assert np.any(result.voxel_shift[:, :, 2:4] != 0.0)


def test_brain_mask_self_intersection_excludes_one_ring_and_scales_by_two() -> None:
    vertices = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.1, 0.1, 0.0]],
        dtype=np.float64,
    )
    original = vertices.copy()
    original[3] = [0.8, 0.8, 0.0]
    # Mark vertex 3 as a 1-ring neighbor of vertex 0 -> distance penalty excluded.
    neighbours = np.array([[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]], dtype=np.int64)
    valid = np.ones_like(neighbours, dtype=bool)
    excluded = brain_mask._self_intersection_score(
        vertices, original, 1.0, 1.0, neighbours=neighbours, neighbour_valid=valid
    )
    assert excluded == 0.0
    # Removing 1-ring exclusion between 0 and 3 yields a positive score scaled by 2x.
    valid_no_ring = np.array(
        [[True, True, False], [True, True, False], [True, True, False], [False, True, True]],
        dtype=bool,
    )
    included = brain_mask._self_intersection_score(
        vertices, original, 1.0, 1.0, neighbours=neighbours, neighbour_valid=valid_no_ring
    )
    assert included > 0.0


def test_legacy_mcflirt_active_indices_progress_reaches_total() -> None:
    rng = np.random.default_rng(505)
    shape = (6, 6, 6)
    base = rng.uniform(10.0, 100.0, size=shape).astype(np.float32)
    volumes = [base, base * 0.9, base * 0.8, base * 0.7]
    progress: list[tuple[int, int]] = []
    matrices, evals, costs = legacy._register_mcflirt_series(
        volumes,
        base,
        np.diag([2.0, 2.0, 2.0, 1.0]),
        degrees_of_freedom=6,
        workers=1,
        stages_mm=(8.0, 4.0),
        active_indices=(0, 2),
        progress=lambda done, total: progress.append((done, total)),
    )
    assert len(matrices) == 4
    assert progress
    assert progress[-1][0] == progress[-1][1]
    assert evals[3] == 0 and costs[3] == 0.0
    assert np.allclose(matrices[3], np.eye(4))


def test_nonlinear_ppd_skip_jacobian_matrices_preserves_tensor_and_det() -> None:
    shape = (4, 5, 4)
    affine = np.diag([-1.2, 0.8, 1.6, 1.0])
    tensor = np.broadcast_to(
        np.array([3.0, 0.1, 0.05, 2.0, 0.08, 1.0], dtype=np.float32), shape + (6,)
    ).copy()
    grid = np.indices(shape, dtype=np.float32)
    warp = np.stack((0.05 * np.sin(grid[0]), 0.03 * np.cos(grid[1]), 0.02 * grid[2]), axis=-1)
    full = nonlinear.resample_tensor_ppd_fsl(
        tensor, affine, shape, affine, warp, return_jacobian_matrices=True
    )
    lite = nonlinear.resample_tensor_ppd_fsl(
        tensor, affine, shape, affine, warp, return_jacobian_matrices=False
    )
    assert full.backward_jacobian is not None and full.forward_jacobian is not None
    assert lite.backward_jacobian is None and lite.forward_jacobian is None
    np.testing.assert_allclose(lite.tensor, full.tensor, rtol=1e-7, atol=1e-7)
    np.testing.assert_allclose(
        lite.backward_jacobian_determinant,
        full.backward_jacobian_determinant,
        rtol=1e-14,
        atol=1e-14,
    )
