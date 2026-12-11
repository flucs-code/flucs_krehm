"""
Average Elsasser energies, helicity, spectra and fluxes in KREHM turbulence.
"""

import pathlib as pl
import shutil

import numpy as np
import numpy.testing as npt
import pytest
from flucs.postprocessing import FlucsPostProcessing
from flucs.testing import create_test_system
from flucs.utilities.log_handler import FlucsLogHandler
from flucs.utilities.messages import flucsprint
from netCDF4 import Dataset

RTOL = 0.05
ATOL = 0.001
EXCLUDE_FORCING = True

################################################################################
# Helpers
################################################################################


def _sampling_window(output, duration):
    """
    Return the selection mask and selected elapsed times for either clock.
    """
    # Check that the time array is positive
    time = read_values(output["time"])
    assert time.ndim == 1 and time.size >= 2
    assert np.all(np.isfinite(time))
    assert np.all(np.diff(time) > 0)

    # Check that the output covers the complete sampling period
    elapsed_time = time - time[0]
    assert elapsed_time[-1] >= duration, (
        f"Output does not cover the complete {duration}-unit sampling period."
    )
    mask = (elapsed_time >= 0.0) & (elapsed_time <= duration)
    assert np.count_nonzero(mask) >= 2
    return mask, elapsed_time[mask]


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
def test_average_outputs(tmp_path, precision, tolerance):
    """
    Test internal consistency in the new run, and compare to the reference
    physical-time statistics from the saturated-state continuation.
    """
    reference_dir = pl.Path(__file__).parent / "imbalanced_no_barrier"
    # Internal consistency remains a roundoff check, independent of statistics.
    consistency_rtol = tolerance
    consistency_atol = 10 * tolerance

    # Copy the saturated initial state; reference files remain read-only.
    shutil.copy2(
        reference_dir / "restart.initial.nc",
        tmp_path / "restart.initial.nc",
    )

    with (
        (tmp_path / "output.log").open("x", encoding="utf-8") as log_file,
        FlucsLogHandler(log_file, keep_stdout=True),
    ):
        with create_test_system(reference_dir / "input.toml", tmp_path) as (
            flucs_input,
            solver,
            _,
        ):
            # Reference duration
            duration = flucs_input["time.tfinal"]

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
                rtol=consistency_rtol,
                atol=consistency_atol * np.sum(np.abs(values), axis=1),
                equal_nan=False,
            )
            assert np.all(matches), f"Scalar and shell sum: {path}"

        # Check budgets (including nonlinear terms)
        time_mask, selected_flux_time = _sampling_window(fluxes, duration)
        # The initial finite difference has no previous evolved sample.
        residual_time = selected_flux_time[1:]
        assert residual_time.size >= 2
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
            injection = abs(
                FlucsPostProcessing.avg(forcing[time_mask], selected_flux_time)
            )

            # Compute the roundoff noise floor allowed for the budget residuals
            energy = read_values(scalar_group[invariant])[flux_indices]
            roundoff = consistency_atol * np.abs(energy) / dt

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
                diagnostic_atol = consistency_atol * np.max(
                    np.abs(scalar_values[flux_indices])
                )
                if name in (rate, f"{rate}_error"):
                    diagnostic_atol = roundoff
                matches = np.isclose(
                    read_values(fluxes[name])[:, -1],
                    scalar_values[flux_indices],
                    rtol=consistency_rtol,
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
                    atol=consistency_atol * injection,
                    equal_nan=False,
                    err_msg=f"Total nonlinear transfer: {invariant}",
                )

            # Bound the residual magnitude, not its signed average.
            residual = read_values(fluxes[f"{rate}_error"])
            npt.assert_allclose(
                FlucsPostProcessing.avg(
                    np.abs(residual[time_mask])[1:], residual_time
                ),
                0,
                rtol=0,
                atol=0.01 * injection
                + FlucsPostProcessing.avg(
                    roundoff[time_mask][1:], residual_time
                ),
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
        expected_output = expected.groups[max(expected.groups, key=int)]
        expected_mask, expected_time = _sampling_window(
            expected_output, duration
        )
        expected_dt = read_values(expected_output["dt"])[expected_mask]
        time_derivative_scales = {
            rate: FlucsPostProcessing.avg(
                np.abs(read_values(expected_output[path])[expected_mask])
                / expected_dt,
                expected_time,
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
            expected = expected.groups[max(expected.groups, key=int)]

            # Weight each output by its own saved elapsed-time intervals.
            actual_mask, actual_time = _sampling_window(actual, duration)
            expected_mask, expected_time = _sampling_window(expected, duration)

            # Normalise fluxes by each run's measured energy injection.
            if filename == "output.fluxes.nc":
                actual_injection = FlucsPostProcessing.avg(
                    read_values(actual["fluxes/kperp_fluxes/dWdt_forcing"])[
                        actual_mask, -1
                    ],
                    actual_time,
                )
                expected_injection = FlucsPostProcessing.avg(
                    read_values(expected["fluxes/kperp_fluxes/dWdt_forcing"])[
                        expected_mask, -1
                    ],
                    expected_time,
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
                assert np.all(np.isfinite(actual_values))
                assert np.all(np.isfinite(expected_values))
                # Exclude the undefined initial sample of finite differences.
                start = 1 if name in time_derivatives else 0
                assert actual_time[start:].size >= 2
                assert expected_time[start:].size >= 2
                actual_average = FlucsPostProcessing.avg(
                    actual_values[start:], actual_time[start:]
                )
                expected_average = FlucsPostProcessing.avg(
                    expected_values[start:], expected_time[start:]
                )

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
                    comparison_tolerance = RTOL + ATOL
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
                    comparison_tolerance = ATOL + RTOL * scale
                    if name in time_derivative_scales:
                        # Time derivatives retain their 1/dt roundoff floor.
                        comparison_tolerance += (
                            consistency_atol
                            * time_derivative_scales[name]
                            / abs(expected_injection)
                        )
                else:
                    pass

                flucsprint(
                    f"RMS error = {error:.3e}, "
                    f"tolerance = {comparison_tolerance:.3e} "
                    f"({filename}: {path})",
                    source=test_average_outputs,
                )
                assert error <= comparison_tolerance, (
                    f"{path}: RMS error = {error:.3e} "
                    f"exceeds tolerance = {comparison_tolerance:.3e}"
                )
