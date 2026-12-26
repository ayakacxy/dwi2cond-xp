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

Keep each pull request focused. Update the English and Chinese guides together. Public source comments, docstrings, CLI help, and error messages use English.

For numerical changes, describe the affected processing stage and compare the same inputs, parameters and solver settings. Include coordinate conventions, tensor differences and the relevant QA results. Performance reports should state hardware, thread count, cache state and timing scope. See [Methods](METHODS.md) and [Benchmarks](BENCHMARKS.md).

Keep patient data, credentials, caches and generated simulation results out of commits. Retain attribution and license notices for adapted code.

### Checks

Use checks that match the change. For documentation:

```bash
python scripts/check_markdown_links.py
python scripts/verify_version.py
git diff --check
```

For code changes, run relevant module tests and the standard regression suite (`pytest -m "not slow" -q`); for shared numerical kernels or pre-release checks, run the full `pytest -q` suite (and optionally `python scripts/run_coverage.py` when coverage reports are needed). Hardware-specific changes should be tested on matching hardware with recorded measurements.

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

Release distributions are published through GitHub Releases under annotated version tags whose title is the version itself (for example, `v0.6.0`). Verification, building, and packaging are completed locally before publishing.

### Prepare

1. Finalize the release entries in [the changelog](CHANGELOG.md) and write matching bilingual release notes (for example, `RELEASE_NOTES_v0.6.0.md`).
2. Synchronize `pyproject.toml`, `CITATION.cff`, and both English and Chinese documentation trees. Check examples, local links, figures, and formulas.
3. Run local verification and regression checks:

```bash
python scripts/verify_version.py
python scripts/check_markdown_links.py
python scripts/verify_release.py --repository .
pytest -m "not slow" -q
```

4. Build and inspect the local distributions (wheel, source archive, CycloneDX SBOM, `SHA256SUMS`, and bilingual release notes):

```bash
python -m build --outdir .work/package/dist
python -m twine check .work/package/dist/*
python scripts/build_release_metadata.py --dist .work/package/dist
python scripts/verify_release.py --dist .work/package/dist
python scripts/extract_release_notes.py --tag v0.6.0 \
  --changelog docs/en/CHANGELOG.md \
  --chinese-changelog docs/zh/CHANGELOG.md \
  --output .work/package/release-notes-v0.6.0.md
```

Full test commands and isolated cache settings are described in [Reproducibility](REPRODUCIBILITY.md).

### Publish

From the verified commit, create an annotated tag, push it, and upload the local distributions with the `gh` CLI or the GitHub web interface:

```bash
git tag -a v0.6.0 -m "dwi2cond-xp v0.6.0"
git push origin main --follow-tags
gh release create v0.6.0 \
  .work/package/dist/*.whl \
  .work/package/dist/*.tar.gz \
  .work/package/dist/*.json \
  .work/package/dist/SHA256SUMS \
  --title v0.6.0 \
  --verify-tag \
  --notes-file .work/package/release-notes-v0.6.0.md
```

### Correct a historical tag

Published tags normally remain fixed. When an authorized correction is required, record the prior tag object and commit ID and keep a backup ref outside `refs/tags/`. Documentation corrections keep computational source unchanged; rebuild and verify all attachments before updating the tag with `--force-with-lease`.

### Verify the public release

Download the published wheel, source archive, SBOM, and checksum file. Check that:

- the tag resolves to the intended commit and the release is public;
- downloaded SHA-256 values match `SHA256SUMS` and the upload;
- package source, README, and documents match that commit;
- installation in a clean environment, import, version, and CLI help work;
- the page title and translated documentation links resolve cleanly.
