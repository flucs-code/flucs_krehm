"""
Short fixed-timestep comparisons of KREHM and RMHD in the RMHD limit.
"""

import pathlib as pl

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
def test_fields_and_diagnostics(tmp_path, precision, tolerance):
    """
    Compare final fields and saved diagnostics of matched KREHM and
    RMHD runs in single and double precision.
    """

    # Run the same input with each system.
    rmhd_input = (
        pl.Path(__file__).parent / "imbalanced" / precision / "input.toml"
    )
    krehm_input = tmp_path / "krehm.toml"

    # Patch the input file to use KREHMFourier instead of RMHDFourier.
    input_text = rmhd_input.read_text(encoding="utf-8")
    system_line = 'system = "RMHDFourier"'

    assert input_text.count(system_line) == 1
    krehm_input.write_text(
        input_text.replace(system_line, 'system = "KREHMFourier"'),
        encoding="utf-8",
    )

    # Run both systems and save the output in separate directories.
    (krehm_dir, rmhd_dir) = (tmp_path / "krehm", tmp_path / "rmhd")
    for source, run_dir in ((krehm_input, krehm_dir), (rmhd_input, rmhd_dir)):
        with (
            create_test_system(source, run_dir) as (flucs_input, solver, _),
            (run_dir / "output.log").open("x", encoding="utf-8") as log_file,
            FlucsLogHandler(log_file, keep_stdout=True),
        ):
            solver.run()

    # Get values from the input file
    dt = flucs_input["time.dt_max"]
    tfinal = flucs_input["time.tfinal"]

    # Set tolerances
    field_rtol = 100 * tolerance
    scalar_tol = 100 * tolerance
    spectral_tol = 500 * tolerance

    # Compare final fields in double-precision norms.
    with (
        Dataset(krehm_dir / "restart.nc") as krehm,
        Dataset(rmhd_dir / "restart.nc") as rmhd,
    ):
        # Check that the final time and timestep match the input file.
        for output in (krehm, rmhd):
            npt.assert_array_equal(output["current_time"][...], tfinal)
            npt.assert_array_equal(output["current_dt"][...], dt)

        # Check that the fields match
        for field, name in enumerate(("phi", "apar")):

            # KREHM fields
            expected = (
                krehm["fields_real"][field].filled(np.nan).astype(np.complex128)
            )
            expected += 1j * krehm["fields_imag"][field].filled(np.nan)

            # RMHD fields
            actual = (
                rmhd["fields_real"][field].filled(np.nan).astype(np.complex128)
            )
            actual += 1j * rmhd["fields_imag"][field].filled(np.nan)

            # Check relative error
            relative_error = np.linalg.norm(actual - expected)
            relative_error /= np.linalg.norm(expected)

            assert relative_error <= field_rtol, (
                f"{name}: relative L2 error {relative_error:.3e} "
                f"exceeds {field_rtol:.3e}"
            )

    # Scale finite-difference roundoff by the corresponding invariant.
    time_derivatives = {
        "dWdt": "free_energy/W",
        "dWpdt": "free_energy/Wp",
        "dWmdt": "free_energy/Wm",
        "dHdt": "helicity/H",
        "dHpdt": "helicity/Hp",
        "dHmdt": "helicity/Hm",
    }
    with Dataset(krehm_dir / "output.0d.nc") as krehm:
        time_derivative_scales = {
            rate: np.max(np.abs(krehm["0"][path][:].filled(np.nan)))
            for rate, path in time_derivatives.items()
        }

    # Compare all scalar, spectral and flux diagnostics at matching times.
    for output_name in ("0d", "1d", "fluxes"):

        # Get outputs
        filename = f"output.{output_name}.nc"

        # Check that the variables are those that are expected
        ignore = ("time", "dt", "input_file")

        variables = FlucsPostProcessing.get_netcdf_variables(
            krehm_dir / filename, ignore=ignore
        )
        assert variables == FlucsPostProcessing.get_netcdf_variables(
            rmhd_dir / filename, ignore=ignore
        ), filename

        with (
            Dataset(krehm_dir / filename) as krehm,
            Dataset(rmhd_dir / filename) as rmhd,
        ):
            # There is only one expected output group for each file
            krehm, rmhd = krehm["0"], rmhd["0"]
            for output in (krehm, rmhd):
                npt.assert_array_equal(output["dt"][:].filled(np.nan), dt)

            # Iterate over variables
            for path in variables:
                variable = krehm[path]
                expected = variable[:].filled(np.nan)
                actual = rmhd[path][:].filled(np.nan)

                # Check all variables are finite
                assert np.all(np.isfinite(expected)), f"{filename}/{path}"
                assert np.all(np.isfinite(actual)), f"{filename}/{path}"

                # Spectral and flux coordinates must match exactly.
                if variable.dimensions == (variable.name,):
                    npt.assert_array_equal(
                        actual, expected, err_msg=f"{filename}/{path}"
                    )
                    continue

                # Set tolerances
                diagnostic_tol = (
                    spectral_tol if variable.ndim > 1 else scalar_tol
                )
                diagnostic_atol = diagnostic_tol * np.max(np.abs(expected))
                rate = variable.name.removesuffix("_error")

                if rate in time_derivative_scales:
                    # Finite differences amplify invariant roundoff by 1/dt.
                    diagnostic_atol = (
                        scalar_tol * time_derivative_scales[rate] / dt
                    )

                # Check match
                npt.assert_allclose(
                    actual,
                    expected,
                    rtol=diagnostic_tol,
                    atol=diagnostic_atol,
                    equal_nan=False,
                    err_msg=f"{filename}/{path}",
                )

    # Compare physical time, step count and timestep in the text output.
    rmhd_time = np.loadtxt(rmhd_dir / "output.time.txt", skiprows=1)
    krehm_time = np.loadtxt(krehm_dir / "output.time.txt", skiprows=1)
    npt.assert_array_equal(rmhd_time[:, :3], krehm_time[:, :3])
