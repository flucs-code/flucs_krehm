"""
Average Elsasser energies, helicity, spectra and fluxes in KREHM turbulence.
"""

import pathlib as pl

import numpy as np
import numpy.testing as npt
import pytest
from flucs.postprocessing import FlucsPostProcessing
from flucs.testing import create_test_system
from flucs.utilities.log_handler import FlucsLogHandler
from flucs.utilities.messages import flucsprint
from netCDF4 import Dataset

TRANSIENT_TIME = 100.0
EXCLUDE_FORCING = True

################################################################################
# Helpers
################################################################################


def read_values(variable):
    """
    Read in double precision, preserving missing data as NaNs. This ensures that
    discrepancies are due to the output data, rather than making comparisons in
    single precision.
    """
    return np.asarray(np.ma.filled(variable[:], np.nan), dtype=np.float64)


################################################################################
# Tests
################################################################################


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.parametrize("precision", ("single",))
def test_average_outputs(tmp_path, precision, tolerances):
    """
    Test internal consistency in the new run, and compare to the reference
    statistics from the original single-precision run.
    """
    reference_dir = pl.Path(__file__).parent / "imbalanced_no_barrier"
    rtol, atol = tolerances

    # Run the original single-precision input in an empty directory.
    with (
        (tmp_path / "output.log").open("x", encoding="utf-8") as log_file,
        FlucsLogHandler(log_file, keep_stdout=True),
    ):
        with create_test_system(reference_dir / "input.toml", tmp_path) as (
            flucs_input,
            solver,
            _,
        ):
            # Reference final time
            final_time = flucs_input["time.tfinal"]

            # Reference forcing upper bounds
            forcing_kperp_max = flucs_input["forcing.range_kperp"][1]
            forcing_kz_max = flucs_input["forcing.range_kz"][1]

            # Run the solver
            solver.run()

    # -------------------------------------------------------------------------
    # Internal consistency checks
    # -------------------------------------------------------------------------
    variables = FlucsPostProcessing.get_netcdf_variables(
        tmp_path / "output.1d.nc", ignore=("time", "dt", "input_file")
    )
    with (
        Dataset(tmp_path / "output.0d.nc") as scalars,
        Dataset(tmp_path / "output.1d.nc") as spectra,
        Dataset(tmp_path / "output.fluxes.nc") as fluxes,
    ):
        # Extract data from the 0th output group (only one new run)
        scalars = scalars.groups["0"]
        spectra = spectra.groups["0"]
        fluxes = fluxes.groups["0"]

        # Get time values
        scalar_time = read_values(scalars["time"])
        spectral_time = read_values(spectra["time"])
        flux_time = read_values(fluxes["time"])

        # Match the less frequent outputs to saved scalar samples.
        spectral_indices = np.searchsorted(scalar_time, spectral_time)
        flux_indices = np.searchsorted(scalar_time, flux_time)
        npt.assert_array_equal(scalar_time[spectral_indices], spectral_time)
        npt.assert_array_equal(scalar_time[flux_indices], flux_time)

        for path in variables:
            variable = spectra[path]
            if variable.dimensions[0] != "time":
                continue
            diagnostic, spectrum, name = path.split("/")
            scalar_group = scalars[diagnostic.removesuffix("_1d")]
            values = read_values(variable)

            # Restore the missing negative ky half before summing.
            if spectrum == "ky_spectra":
                values[:, 1:] *= 2

            # Scalar output separates the hyperdissipation components.
            scalar_names = [name]
            if name.endswith("_hyperdissipation"):
                scalar_names = [
                    f"{name}_{axis}"
                    for axis in ("kz", "kx", "ky", "kperp", "kmod")
                ]
            scalar_values = sum(
                read_values(scalar_group[n]) for n in scalar_names
            )

            # Compare summed values at all times
            matches = np.isclose(
                np.sum(values, axis=1),
                scalar_values[spectral_indices],
                rtol=rtol,
                atol=atol * np.sum(np.abs(values), axis=1),
                equal_nan=False,
            )
            assert np.all(matches), f"Scalar and shell sum: {path}"

        # Check budgets (including nonlinear terms)
        time_mask = (flux_time >= TRANSIENT_TIME) & (flux_time <= final_time)
        dt = read_values(fluxes["dt"])
        fluxes = fluxes["fluxes/kperp_fluxes"]  # re-alias for clarity

        # Iterate over the free energy and helicity budgets
        for diagnostic, invariant, rate in (
            ("free_energy", "W", "dWdt"),
            ("free_energy", "Wp", "dWpdt"),
            ("free_energy", "Wm", "dWmdt"),
            ("helicity", "H", "dHdt"),
            ("helicity", "Hp", "dHpdt"),
            ("helicity", "Hm", "dHmdt"),
        ):
            scalar_group = scalars[diagnostic]

            # Get forcing
            forcing = read_values(scalar_group[f"{rate}_forcing"])[flux_indices]
            injection = abs(np.average(forcing[time_mask]))

            # Compute the roundoff noise floor allowed for the budget residuals
            energy = read_values(scalar_group[invariant])[flux_indices]
            roundoff = atol * np.abs(energy) / dt

            # Construct budgets
            names = [rate, f"{rate}_forcing", f"{rate}_hyperdissipation"]
            if invariant in ("W", "H"):
                names.append(f"{rate}_error")
            for name in names:
                scalar_names = [name]
                if name.endswith("_hyperdissipation"):
                    scalar_names = [
                        f"{name}_{axis}"
                        for axis in ("kz", "kx", "ky", "kperp", "kmod")
                    ]
                scalar_values = sum(
                    read_values(scalar_group[n]) for n in scalar_names
                )

                # Finite differences and their residual amplify noise by 1/dt.
                diagnostic_atol = atol * np.max(
                    np.abs(scalar_values[flux_indices])
                )
                if name in (rate, f"{rate}_error"):
                    diagnostic_atol = roundoff
                matches = np.isclose(
                    read_values(fluxes[name])[:, -1],
                    scalar_values[flux_indices],
                    rtol=rtol,
                    atol=diagnostic_atol,
                    equal_nan=False,
                )
                assert np.all(matches), f"Scalar and flux endpoint: {name}"

            # Check that the free energy and helicity both have no nonlinear
            # transfer in their total budget (nonlinear invariants)
            if invariant in ("W", "H"):
                nonlinear = read_values(fluxes[f"{rate}_nonlinear"])[:, -1]
                npt.assert_allclose(
                    nonlinear[time_mask],
                    0,
                    rtol=0,
                    atol=atol * injection,
                    equal_nan=False,
                    err_msg=f"Total nonlinear transfer: {invariant}",
                )

            # Bound the residual magnitude, not its signed average.
            residual = read_values(fluxes[f"{rate}_error"])
            npt.assert_allclose(
                np.average(np.abs(residual[time_mask]), axis=0),
                0,
                rtol=0,
                atol=0.01 * injection + np.average(roundoff[time_mask]),
                equal_nan=False,
                err_msg=f"Budget residual: {invariant}",
            )

    # -------------------------------------------------------------------------
    # Reference statistics checks
    # -------------------------------------------------------------------------
    # Scale finite-difference roundoff by the corresponding invariant and dt.
    time_derivatives = {
        "dWdt": "free_energy/W",
        "dWpdt": "free_energy/Wp",
        "dWmdt": "free_energy/Wm",
        "dHdt": "helicity/H",
        "dHpdt": "helicity/Hp",
        "dHmdt": "helicity/Hm",
    }
    with Dataset(reference_dir / "output.0d.nc") as expected:
        expected_output = expected.groups["0"]
        expected_time = read_values(expected_output["time"])
        expected_mask = (expected_time >= TRANSIENT_TIME) & (
            expected_time <= final_time
        )
        expected_dt = read_values(expected_output["dt"])[expected_mask]
        time_derivative_scales = {
            rate: np.average(
                np.abs(read_values(expected_output[path])[expected_mask])
                / expected_dt
            )
            for rate, path in time_derivatives.items()
        }

    for filename in ("output.1d.nc", "output.fluxes.nc"):
        # Get all variables
        variables = FlucsPostProcessing.get_netcdf_variables(
            reference_dir / filename, ignore=("time", "dt", "input_file")
        )
        with (
            Dataset(tmp_path / filename) as actual,
            Dataset(reference_dir / filename) as expected,
        ):
            # Get both sets of data
            actual = actual.groups["0"]
            expected = expected.groups["0"]

            # Get time values
            actual_time = read_values(actual["time"])
            expected_time = read_values(expected["time"])

            # Require complete, matching physical-time averaging intervals.
            assert (
                actual_time[0] <= TRANSIENT_TIME < final_time <= actual_time[-1]
            )
            assert (
                expected_time[0]
                <= TRANSIENT_TIME
                < final_time
                <= expected_time[-1]
            )

            # Construct masks
            actual_mask = (actual_time >= TRANSIENT_TIME) & (
                actual_time <= final_time
            )
            expected_mask = (expected_time >= TRANSIENT_TIME) & (
                expected_time <= final_time
            )

            # Normalise fluxes by each run's measured energy injection.
            if filename == "output.fluxes.nc":
                actual_injection = np.average(
                    read_values(actual["fluxes/kperp_fluxes/dWdt_forcing"])[
                        actual_mask, -1
                    ]
                )
                expected_injection = np.average(
                    read_values(expected["fluxes/kperp_fluxes/dWdt_forcing"])[
                        expected_mask, -1
                    ]
                )

            for path in variables:
                variable = expected[path]
                if variable.dimensions[0] != "time":
                    continue
                diagnostic, reduction, name = path.split("/")

                # Budget errors are handled above by the diagnostics
                if name.endswith("_error"):
                    continue

                direction = reduction.removesuffix("_spectra").removesuffix(
                    "_fluxes"
                )
                coordinate = f"{diagnostic}/{direction}"
                k = read_values(expected[coordinate])
                npt.assert_array_equal(read_values(actual[coordinate]), k)

                # Exclude forced modes. This is very conservative for kx and ky
                # spectra, and exact for kperp and kz spectra
                forcing_k_max = (
                    forcing_kz_max if direction == "kz" else forcing_kperp_max
                )
                shell_mask = (
                    np.abs(k) > forcing_k_max
                    if EXCLUDE_FORCING
                    else np.ones_like(k, dtype=bool)
                )
                assert np.any(shell_mask)

                actual_values = read_values(actual[path])[actual_mask][
                    :, shell_mask
                ]
                expected_values = read_values(variable)[expected_mask][
                    :, shell_mask
                ]
                actual_average = np.average(actual_values, axis=0)
                expected_average = np.average(expected_values, axis=0)

                # Weight linear-k bins equally per logarithmic interval.
                # If included, give k=0 the fundamental mode's weight.
                fundamental = np.min(np.abs(k[k != 0]))
                weights = 1 / np.maximum(np.abs(k[shell_mask]), fundamental)

                if filename == "output.1d.nc":
                    # Symmetric relative RMS error over the whole spectrum.
                    difference = actual_average - expected_average
                    error = np.sqrt(np.average(difference**2, weights=weights))
                    mean_squared = np.average(
                        (actual_average**2 + expected_average**2) / 2,
                        weights=weights,
                    )

                    # Handle identically zero outputs
                    if mean_squared != 0:
                        error /= np.sqrt(mean_squared)

                    # The error is normalised by the spectrum's RMS amplitude.
                    tolerance = rtol + atol
                elif filename == "output.fluxes.nc":
                    # Absolute RMS error in units of total energy injection.
                    difference = (
                        actual_average / actual_injection
                        - expected_average / expected_injection
                    )
                    error = np.sqrt(np.average(difference**2, weights=weights))
                    # Scale the absolute tolerance in energy-injection units.
                    scale = np.max(
                        np.abs(expected_average / expected_injection)
                    )
                    tolerance = (rtol + atol) * scale
                    if name in time_derivative_scales:
                        # Time derivatives retain their 1/dt roundoff floor.
                        tolerance += (
                            atol
                            * time_derivative_scales[name]
                            / abs(expected_injection)
                        )
                else:
                    pass

                flucsprint(
                    f"RMS error = {error:.3e}, tolerance = {tolerance:.3e} "
                    f"({filename}: {path})",
                    source=test_average_outputs,
                )
                assert error <= tolerance, (
                    f"{path}: RMS error = {error:.3e} "
                    f"exceeds tolerance = {tolerance:.3e}"
                )
