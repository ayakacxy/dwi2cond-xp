# FSL reference comparisons

[English](../en/FSL_REFERENCE.md) | [简体中文](../zh/FSL_REFERENCE.md)

[Documentation](README.md) · [Project home](../../README.md)

FSL 6.0.4 serves as an optional numerical reference for the SimNIBS 4.6 preprocessing and registration paths. It is installed separately and is not required to run `dwi2cond-xp`.

## Reference provenance

The reference shell scripts come from SimNIBS 4.6.0 (`dwi2cond` version `0.4`) paired with FSL build `6.0.4:ddd0a010`:

| Script | SHA-256 |
| --- | --- |
| `dwi2cond` | `0978b26ab1c4d4d303b10151dbe4d0da8ed0c080c3d09af0855412c7b5c46340` |
| `dwi2cond.prepro.source.sh` | `4671e6f72b0dd0da496297e722df3e3682e659dab9c06502c83907fb287f8f78` |
| `dwi2cond.functions.source.sh` | `b133dd7e41ecac773d0af983bacb3f23b62fd2c91f84379ff81df42f89ee5932` |
| `dwi2cond.t1reg.source.sh` | `539d1951621111495792c0957705494fc592579a9c0f3dc807dd6549a904205d` |
| `dwi2cond.check.source.sh` | `29c3c907cd174bc628b3770feafb69831d4f4c76b41c91a97e1cfd938b655541` |

When reproducing these comparisons, use the matching FSL build; other FSL versions should be recorded as separate references.

## Stage artifact aliases

The comparison harness identifies stage inputs and outputs using standardized aliases:

| Stage | Public aliases |
| --- | --- |
| Input normalization | `dwi_raw`, `bvals`, `bvecs` |
| `b0` and mask | `nodif`, `nodif_brain`, `nodif_brain_mask`, `raw_fa`, `raw_sse` |
| `nomoco` handoff | `dwi_for_fit`, `fit_bvals`, `fit_bvecs`, `fit_mask` |
| Tensor fit | `tensor`, `fa`, `sse` |
| T1 registration | `world_transform` or `warp`, `t1_tensor`, `registered_fa`, `registered_v1`, `registered_sse` |
| Final QA | `brain_rim`, `first_eigenvector_mesh`, `run_log` |

NIfTI summaries log shape, dtype, affine, `qform`, `sform`, finite/nonzero counts, and finite value ranges (with `grid_ref` avoiding repeated geometry blocks and masks also logging voxel counts).

## Execution semantics

Each reference command runs in an isolated subprocess and working directory. Missing external tools report `status: skipped`, while nonzero exits, timeouts, or missing required files report `status: failed`. Manifests record tool versions, source hashes, redacted commands, thread counts, runtimes, and resource usage, with numerical acceptance thresholds defined prior to evaluation.

## Public reference fixtures

`tests/fixtures/reference/` stores synthetic definitions, thresholds, and aggregate reference records:

- `synthetic_nomoco_manifest.json` and `synthetic_nomoco_reference.json`
- `synthetic_legacy_reference.json`
- `synthetic_b0_motion_manifest.json` and `synthetic_preprocessing_manifest.json`
- GRE, TOPUP, and EDDY reference JSON files
- `synthetic_eddy_interspersed_b0_reference.json`
- `synthetic_t1_registration_reference.json`
- `private_nomoco_reference.json` (aggregate statistics only)

Synthetic image fixtures are generated on demand; public files contain no raw voxel arrays, credentials, or identifying subject data. Inspect the fixture directory with:

```bash
PYTHONPATH=src python tools/audit_reference_assets.py tests/fixtures/reference
```

See [Validation](VALIDATION.md) for measured agreement and scope.
