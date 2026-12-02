# Community, security, and release guide

[English](../en/COMMUNITY.md) | [简体中文](../zh/COMMUNITY.md)

[Documentation](README.md) · [Project home](../../README.md)

## Contributing

Contributions are welcome through issues and pull requests. Discuss substantial algorithm or API changes in an issue before implementing them.

### Development setup

Follow [Reproducibility](REPRODUCIBILITY.md) to prepare Python 3.11 and the required dependencies, then install the development tools:

```bash
python -m pip install -e '.[test]'
```

SimNIBS integration needs version 4.6.0. FSL is an optional local numerical reference.

### Making changes

Keep each pull request focused. Update the English and Chinese guides together, including the full compatibility copies under `docs/`. Public source comments, docstrings, CLI help and error messages use English.

For numerical changes, describe the affected processing stage and compare the same inputs, parameters and solver settings. Include coordinate conventions, tensor differences and the relevant QA results. Performance reports should state hardware, thread count, cache state and timing scope. See [Methods](METHODS.md) and [Benchmarks](BENCHMARKS.md).

Keep patient data, credentials, caches and generated simulation results out of commits. Retain attribution and license notices for adapted code.

### Checks

Use checks that match the change. For documentation:

```bash
python scripts/check_markdown_links.py
python scripts/verify_version.py
git diff --check
```

For code, run Ruff and the relevant tests. Changes to shared numerical kernels also require the complete check in `python scripts/run_coverage.py`. Hardware-specific changes need a run on that hardware; record any checks you could not perform.

In the pull request, explain the problem, the resulting behavior and the checks performed. Add user-visible changes to [the changelog](CHANGELOG.md).

## Code of conduct

Participants in issues, discussions and pull requests are expected to communicate respectfully.

- Discuss technical decisions without personal attacks.
- Give constructive feedback and welcome contributors with different levels of experience.
- Respect privacy, attribution and data-use restrictions.

Harassment, discrimination, threats, doxxing and repeated disruption are unacceptable. Maintainers may remove content, issue warnings or restrict participation according to the severity of the behavior.

Report concerns privately to the repository owner through the contact information on their [GitHub profile](https://github.com/ayakacxy). Avoid posting personal details in a public issue. Reports will be handled as confidentially as practical.

## Security policy

Security fixes target the latest release and the `main` branch.

### Reporting a vulnerability

Use [GitHub private vulnerability reporting](https://github.com/ayakacxy/dwi2cond-xp/security/advisories/new) for security defects. Include the affected version, reproduction steps, impact and any proposed mitigation. Avoid public disclosure of an unpatched vulnerability.

Use synthetic inputs. Remove credentials, identifying information and controlled-access medical data from attachments.

### Scope

The package reads diffusion images, tensors, meshes and configuration files, and can invoke an installed SimNIBS solver. It does not upload input data or collect telemetry. Unexpected numerical results belong in a bug report unless they arise from a security defect. See [Support](COMMUNITY.md).

## Support

Use [GitHub Discussions](https://github.com/ayakacxy/dwi2cond-xp/discussions) for installation and usage questions. Use the repository's [issue templates](https://github.com/ayakacxy/dwi2cond-xp/issues/new/choose) for bugs, performance problems and feature requests.

Include the package version, operating system, Python and SimNIBS versions, selected preprocessing and registration modes, worker count, exact command and complete error text. A small synthetic example is the easiest way to reproduce a problem. For performance reports, also give image dimensions, cache state and the steps included in the timer.

Remove patient data, credentials and private paths before sharing logs or QA files. English and Chinese reports are both welcome. Security concerns should follow [the security policy](COMMUNITY.md).

For behavior of SimNIBS or FSL outside this package, contact the relevant upstream project.

## Release process

Release artifacts are published on GitHub under an annotated version tag. The title is the version itself, such as `v0.4.0`. The repository does not currently publish to PyPI.

### Prepare

1. Finalize the version's entries in [the changelog](CHANGELOG.md) and synchronize version metadata.
2. Update both languages and the full legacy-path document copies. Check examples, local links, figures and formulas.
3. Run checks appropriate to the changes. Numerical changes require the complete release check; documentation-only corrections require unchanged-source verification and package checks.
4. Build and inspect the distributions:

```bash
python scripts/verify_version.py
python scripts/check_markdown_links.py
python scripts/verify_release.py --repository .
python -m build --outdir .work/package/dist
python -m twine check .work/package/dist/*
check-wheel-contents .work/package/dist/*.whl
python scripts/build_release_metadata.py --dist .work/package/dist
python scripts/verify_release.py --dist .work/package/dist
```

For ordinary code releases, the final commit must pass the Linux, macOS, Windows, package and security checks. The full numerical check is `python scripts/run_coverage.py`. Environment and dependency-audit commands are described in [Reproducibility](REPRODUCIBILITY.md).

### Publish

Create the annotated tag from the verified commit. The release workflow builds the wheel and source archive, generates a CycloneDX SBOM and checksums, attests the distributions, and publishes the matching release notes. The changelog must contain a nonempty section for the tag.

Use a coherent release body in one language, with a link to the full translation. Keep the release title to the version number. Publishing to another registry requires a separate setup.

### Correct a historical tag

Published tags normally remain fixed. An authorized correction starts by recording the old tag object, commit, Release ID and attachment hashes, and preserving a backup ref outside `refs/tags/`.

For a documentation correction, keep computational source, dependencies and tests unchanged. Build packages containing the corrected documentation and verify them before replacing assets. Update only the intended tag using its old object ID with `--force-with-lease`. Retain the original attachments and notes for rollback.

A same-version algorithm replacement needs source review, numerical regressions and full release checks. Its release notes must describe the changed behavior. It is not a documentation correction.

### Verify the public release

Download the published wheel, source archive, SBOM and checksum file. Check that:

- the tag resolves to the intended commit and the release is public;
- downloaded SHA-256 values match `SHA256SUMS` and the upload;
- package source, README and documents match that commit;
- installation, import, version and CLI help work;
- available provenance refers to those distribution hashes and the intended workflow;
- the page title and translated documentation links are correct.

Record the commit, attachment hashes, checks and rollback location in the project ledger. A rebuilt package needs new provenance; an attestation for an older hash does not verify its replacement.
