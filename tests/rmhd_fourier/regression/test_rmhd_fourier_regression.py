"""
Regression tests for reduced magnetohydrodynamics.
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
# Helpers
################################################################################


def check_fields(fields, expected, rtol):
    """
    Compare Fourier fields with an analytical real-space solution.
    """

    # Compute expected Fourier coefficients from the real-space fields.
    expected_fields = np.fft.rfftn(expected, axes=(1, 2, 3), norm="forward")
    assert fields.shape == expected_fields.shape

    # Compute the relative error of the Fourier coefficients.
    relative_error = np.linalg.norm(fields - expected_fields) / np.linalg.norm(
        expected_fields
    )
    assert relative_error < rtol, f"Relative field error: {relative_error:.3e}"


################################################################################
# Tests
################################################################################


@pytest.mark.gpu
@pytest.mark.parametrize("precision", ("single", "double"))
@pytest.mark.parametrize("elsasser_sign", (1, -1))
def test_elsasser_wave(
    tmp_path, precision, elsasser_sign, tolerance, monkeypatch
):
    """
    Check that a pure Elsasser state propagates at the Alfvén speed.
    """

    # Get input path
    input_path = pl.Path(__file__).parent / "analytic_flows" / "input.toml"

    # Set input parameters
    override = {"setup.precision": precision}

    with create_test_system(input_path, tmp_path, override=override) as (
        flucs_input,
        solver,
        system,
    ):
        # Real-space grid
        z, x, y = np.meshgrid(
            *(2 * np.pi * np.arange(size) / size for size in system.full_tuple),
            indexing="ij",
        )

        # Set the initial condition
        amplitude = flucs_input["init.amplitude"]
        phi = amplitude * (np.cos(x + z) + 0.5 * np.sin(2 * (y + z)))

        def set_initial_conditions():
            initial = np.stack((phi, elsasser_sign * phi))
            system.fields_initial = np.fft.rfftn(
                initial, axes=(1, 2, 3), norm="forward"
            ).astype(system.complex)

        monkeypatch.setattr(
            system, "_set_initial_conditions", set_initial_conditions
        )

        # Run with the nonlinear terms enabled.
        solver.run()

        # Check that we reached the final time
        time = float(system.current_time)
        assert time == flucs_input["time.tfinal"]

        # Compute propagated fields
        z_shifted = z - elsasser_sign * time
        phi = amplitude * (
            np.cos(x + z_shifted) + 0.5 * np.sin(2 * (y + z_shifted))
        )
        expected = np.stack((phi, elsasser_sign * phi))

        # Check that the final fields match the expected solution
        check_fields(system.get_fields().get(), expected, 100 * tolerance)


@pytest.mark.gpu
@pytest.mark.parametrize("precision", ("single", "double"))
def test_stationary_equilibrium(tmp_path, precision, tolerance, monkeypatch):
    """
    Check that a state with both Elsasser fields and vanishing brackets
    remains stationary.
    """

    # Get input path
    input_path = pl.Path(__file__).parent / "analytic_flows" / "input.toml"

    # Set input parameters
    override = {"setup.precision": precision}

    with create_test_system(input_path, tmp_path, override=override) as (
        flucs_input,
        solver,
        system,
    ):
        # Real-space grid
        _, x, y = np.meshgrid(
            *(2 * np.pi * np.arange(size) / size for size in system.full_tuple),
            indexing="ij",
        )

        # Both fields and their perpendicular Laplacians are proportional
        # to the same function, so all Poisson brackets vanish.
        phi = flucs_input["init.amplitude"] * (np.cos(x) + np.sin(y))
        expected = np.stack((phi, 0.5 * phi))

        def set_initial_conditions():
            system.fields_initial = np.fft.rfftn(
                expected, axes=(1, 2, 3), norm="forward"
            ).astype(system.complex)

        monkeypatch.setattr(
            system, "_set_initial_conditions", set_initial_conditions
        )

        # Run with the nonlinear terms enabled.
        solver.run()

        # The fields are independent of z and should remain fixed.
        assert float(system.current_time) == flucs_input["time.tfinal"]
        
        check_fields(system.get_fields().get(), expected, 100 * tolerance)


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

    krehm_input.write_text(
        input_text.replace('system = "RMHDFourier"', 'system = "KREHMFourier"'),
        encoding="utf-8",
    )

    # Run both systems and save the output in separate directories.
    krehm_dir, rmhd_dir = tmp_path / "krehm", tmp_path / "rmhd"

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
