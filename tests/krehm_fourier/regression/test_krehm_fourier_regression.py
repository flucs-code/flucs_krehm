"""
Short KREHM evolution from saved single- and double-precision restarts.
"""

import pathlib as pl
import shutil

import numpy as np
import numpy.testing as npt
import pytest
from flucs.postprocessing import FlucsPostProcessing
from flucs.testing import create_test_system
from flucs.utilities.log_handler import FlucsLogHandler
from netCDF4 import Dataset

################################################################################
# Tests
################################################################################


@pytest.mark.gpu
@pytest.mark.parametrize("precision", ("single", "double"))
def test_restart_fields_and_diagnostics(tmp_path, precision, tolerances):
    """
    Reproduce the final fields and diagnostic histories of a short KREHM run.
    """
    reference_dir = (
        pl.Path(__file__).parent / "imbalanced_no_barrier" / precision
    )

    # Copy the initial restart; reference files remain read-only.
    shutil.copy2(
        reference_dir / "restart.initial.nc",
        tmp_path / "restart.initial.nc",
    )

    # Advance one time unit in 512 steps, retaining the saved output settings.
    with (
        (tmp_path / "output.log").open("x", encoding="utf-8") as log_file,
        FlucsLogHandler(log_file, keep_stdout=True),
    ):
        with create_test_system(reference_dir / "input.toml", tmp_path) as (
            _,
            solver,
            _,
        ):
            solver.run()

    # Unpack tolerances.
    rtol, atol = tolerances

    # Keep the fixed timestep and final physical time exact.
    with (
        Dataset(tmp_path / "restart.nc") as actual,
        Dataset(reference_dir / "restart.final.nc") as expected,
    ):
        for name in ("current_time", "current_dt"):
            npt.assert_array_equal(
                np.ma.filled(actual[name][...], np.nan),
                np.ma.filled(expected[name][...], np.nan),
                err_msg=name,
            )

        # Compare each complex field separately, accumulating norms in double.
        # Missing values must propagate as NaNs rather than being ignored.
        actual_fields = np.array(
            np.ma.filled(actual["fields_real"][:], np.nan),
            dtype=np.complex128,
        )
        actual_fields += 1j * np.ma.filled(actual["fields_imag"][:], np.nan)
        expected_fields = np.array(
            np.ma.filled(expected["fields_real"][:], np.nan),
            dtype=np.complex128,
        )
        expected_fields += 1j * np.ma.filled(expected["fields_imag"][:], np.nan)

        assert actual_fields.shape == expected_fields.shape
        for field, name in enumerate(("phi", "apar")):
            difference = actual_fields[field] - expected_fields[field]
            difference_norm = np.linalg.norm(difference.ravel())
            reference_norm = np.linalg.norm(expected_fields[field].ravel())
            relative_error = difference_norm / reference_norm
            assert relative_error < rtol, (
                f"Field {name}: relative L2 error {relative_error:.3e} "
                f"exceeds {rtol:.3e}"
            )

    # Compare all scalar, spectral and flux diagnostics at matching times.
    for filename in ("output.0d.nc", "output.1d.nc", "output.fluxes.nc"):
        variables = FlucsPostProcessing.get_netcdf_variables(
            reference_dir / filename,
            ignore=("time", "dt", "input_file"),
        )
        with (
            Dataset(tmp_path / filename) as actual,
            Dataset(reference_dir / filename) as expected,
        ):
            actual_output = actual.groups["0"]
            expected_output = expected.groups["0"]

            for name in ("time", "dt"):
                npt.assert_array_equal(
                    np.ma.filled(actual_output[name][:], np.nan),
                    np.ma.filled(expected_output[name][:], np.nan),
                    err_msg=f"{filename}/{name}",
                )

            # Finite differences of the invariants amplify roundoff by 1/dt.
            time_derivatives = (
                "dWdt",
                "dWpdt",
                "dWmdt",
                "dHdt",
                "dHpdt",
                "dHmdt",
            )
            dt = np.min(expected_output["dt"][:])
            for path in variables:
                variable = expected_output[path]
                diagnostic_atol = atol
                if variable.name in time_derivatives or variable.name.endswith(
                    "_error"
                ):
                    diagnostic_atol /= dt

                npt.assert_allclose(
                    np.ma.filled(actual_output[path][:], np.nan),
                    np.ma.filled(variable[:], np.nan),
                    rtol=rtol,
                    atol=diagnostic_atol,
                    equal_nan=False,
                    err_msg=f"{filename}/{path}",
                )

    # Compare the physical time, step count and timestep in the text output.
    actual_time = np.loadtxt(tmp_path / "output.time.txt", skiprows=1)
    expected_time = np.loadtxt(reference_dir / "output.time.txt", skiprows=1)
    npt.assert_array_equal(actual_time[:, :3], expected_time[:, :3])
