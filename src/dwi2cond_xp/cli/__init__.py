"""Command-line interface package for dwi2cond-xp."""

from __future__ import annotations

import argparse
from importlib import import_module
import sys
from typing import Any

from .dti_commands import DTI_HANDLERS, register_dti_parsers
from .preprocess_commands import PREPROCESS_HANDLERS, register_preprocess_parsers


class _NullProgress:
    """Implement the disabled progress-bar contract without importing tqdm."""

    def __init__(self, initial: int = 0) -> None:
        self.n = int(initial)

    def update(self, amount: int) -> None:
        """Track the internal count without producing terminal output."""

        self.n += int(amount)

    def set_postfix_str(self, _phase: str, *, refresh: bool = True) -> None:
        """Ignore one disabled progress label."""

        del refresh

    def close(self) -> None:
        """Close the no-op progress bar."""

    def write(self, _message: str) -> None:
        """Ignore one disabled standalone progress message."""


class _LazyTqdm:
    """Load tqdm only for a route that displays progress."""

    def __call__(self, *args: object, **kwargs: object) -> object:
        if kwargs.get("disable") is True:
            return _NullProgress(int(kwargs.get("initial", 0)))
        from tqdm.auto import tqdm as implementation

        return implementation(*args, **kwargs)


tqdm = _LazyTqdm()


class _LazyCallable:
    """Load one CLI implementation only when its route is executed."""

    def __init__(self, module: str, name: str) -> None:
        self._module = module
        self._name = name
        self._value: object | None = None

    def __call__(self, *args: object, **kwargs: object) -> object:
        value = self._value
        if value is None:
            value = getattr(import_module(self._module, "dwi2cond_xp"), self._name)
            self._value = value
        return value(*args, **kwargs)


run_tdcs_leadfield = _LazyCallable(".simnibs.leadfield", "run_tdcs_leadfield")
plot_montage_schematic = _LazyCallable(".viz.montage_plots", "plot_montage_schematic")
fit_dti_nifti = _LazyCallable(".dti.nifti", "fit_dti_nifti")
select_shell_nifti = _LazyCallable(".dti.nifti", "select_shell_nifti")
plot_field_comparison = _LazyCallable(".viz.tensor_plots", "plot_field_comparison")
run_legacy_nifti = _LazyCallable(".preprocessing.workflows.legacy", "run_legacy_nifti")
run_nomoco_nifti = _LazyCallable(".preprocessing.workflows.nomoco", "run_nomoco_nifti")
run_t1_registration_nifti = _LazyCallable(
    ".preprocessing.registration.t1", "run_t1_registration_nifti"
)
run_fieldmap_nifti = _LazyCallable(".preprocessing.distortion.fieldmap", "run_fieldmap_nifti")
run_topup_nifti = _LazyCallable(".preprocessing.distortion.topup", "run_topup_nifti")
run_eddy_nifti = _LazyCallable(".preprocessing.distortion.eddy", "run_eddy_nifti")
register_tensor_fnirt_nifti = _LazyCallable(
    ".preprocessing.registration.nonlinear", "register_tensor_fnirt_nifti"
)
make_charm_brain_mask = _LazyCallable(".preprocessing.registration.affine", "make_charm_brain_mask")
register_tensor_affine = _LazyCallable(".preprocessing.registration.affine", "register_tensor_affine")
tensor_to_mesh_conductivity = _LazyCallable(
    ".simnibs.adapter", "tensor_to_mesh_conductivity"
)
run_tdcs = _LazyCallable(".simnibs.simulation", "run_tdcs")

_COMMAND_HANDLERS = {
    **DTI_HANDLERS,
    **PREPROCESS_HANDLERS,
}


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="dwi2cond-xp")
    subparsers = parser.add_subparsers(dest="command", required=True)
    register_dti_parsers(subparsers)
    register_preprocess_parsers(subparsers)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    handler = _COMMAND_HANDLERS.get(args.command)
    if handler is None:
        raise RuntimeError("Command is not implemented")
    return handler(args, sys.modules[__name__])
