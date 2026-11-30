# SimNIBS 4.6 integration

[English](../en/SIMNIBS_INTEGRATION.md) | [简体中文](../zh/SIMNIBS_INTEGRATION.md)

[Documentation](README.md) · [Project home](../../README.md)

Simulation commands operate on a complete SimNIBS 4.6 CHARM head model (`m2m_<subject>`). The tensor-processing core runs without SimNIBS, whereas mesh conductivity mapping, FEM, and lead-field workflows require SimNIBS 4.6.0.

## Head model inputs

Simulations require the head mesh, T1 image, `final_tissues.nii.gz`, and an EEG cap file. Anisotropic modes additionally require `DTI_coregT1_tensor.nii.gz` on the T1 grid. If the default subject mesh filename is absent and the directory contains a single `.msh` file, it is passed explicitly to the SimNIBS session.

## Fixed-montage tDCS

`simulate-tdcs` creates a SimNIBS `SESSION` (defaulting to the Pardiso solver) and writes each conductivity mode to its own output directory with a manifest. The selected eigensystem and tensor basis are applied via an instance-local adapter without altering installed SimNIBS modules.

The exported T1-grid vector electric field is ordered `Ex, Ey, Ez` along the last axis and masked to WM, GM, and CSF (labels 1, 2, and 3; voxels outside these tissues are zero). See [Usage](USAGE.md) for dry-run and solve examples.

## Lead field

`simulate-leadfield` configures `TDCSLEADFIELD` for `scalar`, `vn`, `dir`, or `mc`. The native HDF5 array has shape `(N_basis, N_spatial, 3)`: the first electrode in the cap serves as the reference, and each remaining electrode provides a 1 A basis.

Optional NumPy export reshapes the matrix to `(N_spatial * 3, N_basis)` and writes a JSON manifest recording electrode order, reference electrode, units, spatial sampling, component order, tensor path, mode, and solver. ROI and avoid masks are saved as separate Boolean `.npy` files while preserving mesh labels.

Interfaces and output formats are covered by automated tests; full-subject all-electrode lead-field benchmarks have not yet been collected. See [Validation](VALIDATION.md) for recorded FEM and numerical results.
