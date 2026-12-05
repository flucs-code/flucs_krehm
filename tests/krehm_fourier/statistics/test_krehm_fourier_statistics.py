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
from netCDF4 import Dataset

TRANSIENT_TIME = 100.0
EXCLUDE_FORCING = True

################################################################################
# Tests
################################################################################


@pytest.mark.gpu
@pytest.mark.slow
def test_average_outputs(tmp_path):
    """
    Reproduce invariant averages, spectra and fluxes after the initial transient
    """
    reference_dir = pl.Path(__file__).parent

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
            final_time = flucs_input["time.tfinal"]
            forcing_kperp_max = flucs_input["forcing.range_kperp"][1]
            solver.run()

    # -------------------------------------------------------------------------
    # Internal consistency: use all modes, including the forcing scales.
    # -------------------------------------------------------------------------
    spectral_variables = FlucsPostProcessing.get_netcdf_variables(
        tmp_path / "output.1d.nc", ignore=("time", "dt", "input_file")
    )
    with (
        Dataset(tmp_path / "output.0d.nc") as scalars,
        Dataset(tmp_path / "output.1d.nc") as spectra,
        Dataset(tmp_path / "output.fluxes.nc") as fluxes,
    ):
        scalar_output = scalars.groups["0"]
        spectral_output = spectra.groups["0"]
        flux_output = fluxes.groups["0"]
        scalar_time = np.ma.filled(scalar_output["time"][:], np.nan)
        spectral_time = np.ma.filled(spectral_output["time"][:], np.nan)
        flux_time = np.ma.filled(flux_output["time"][:], np.nan)

        # Match the less frequent spectra and fluxes to saved scalar samples.
        spectral_indices = np.searchsorted(scalar_time, spectral_time)
        flux_indices = np.searchsorted(scalar_time, flux_time)
        npt.assert_array_equal(scalar_time[spectral_indices], spectral_time)
        npt.assert_array_equal(scalar_time[flux_indices], flux_time)

        for path in spectral_variables:
            variable = spectral_output[path]
            if variable.dimensions[0] != "time":
                continue

            diagnostic, spectrum_name, name = path.split("/")
            scalar_diagnostic = diagnostic.removesuffix("_1d")
            values = np.array(
                np.ma.filled(variable[:], np.nan), dtype=np.float64
            )

            # ky stores only the non-negative half of the Fourier spectrum.
            if spectrum_name == "ky_spectra":
                values[:, 1:] *= 2

            # Spectra combine the separately saved dissipation components.
            scalar_group = scalar_output[scalar_diagnostic]
            if name.endswith("_hyperdissipation"):
                scalar_values = np.zeros_like(scalar_time)
                for component in ("kz", "kx", "ky", "kperp", "kmod"):
                    scalar_values += np.ma.filled(
                        scalar_group[f"{name}_{component}"][:], np.nan
                    )
            else:
                scalar_values = np.ma.filled(scalar_group[name][:], np.nan)

            # Allow reduction roundoff and cancellation in signed spectra.
            eps = np.finfo(variable.dtype).eps
            matches = np.isclose(
                np.sum(values, axis=1),
                scalar_values[spectral_indices],
                rtol=10 * eps,
                atol=10 * eps * np.sum(np.abs(values), axis=1),
                equal_nan=False,
            )
            assert np.all(matches), f"Scalar and shell sum: {path}"

        # Check the cumulative endpoints and budgets for each invariant.
        flux_mask = (flux_time >= TRANSIENT_TIME) & (flux_time <= final_time)
        cumulative = flux_output["fluxes/kperp_fluxes"]
        for diagnostic, invariant, rate in (
            ("free_energy", "W", "dWdt"),
            ("free_energy", "Wp", "dWpdt"),
            ("free_energy", "Wm", "dWmdt"),
            ("helicity", "H", "dHdt"),
            ("helicity", "Hp", "dHpdt"),
            ("helicity", "Hm", "dHmdt"),
        ):
            scalar_group = scalar_output[diagnostic]
            forcing = np.ma.filled(
                scalar_group[f"{rate}_forcing"][:], np.nan
            )[flux_indices]
            injection_rate = np.average(forcing[flux_mask])
            eps = np.finfo(cumulative[rate].dtype).eps

            # Differencing two invariant reductions amplifies roundoff by 1/dt.
            invariant_values = np.ma.filled(
                scalar_group[invariant][:], np.nan
            )[flux_indices]
            dt = np.ma.filled(flux_output["dt"][:], np.nan)
            roundoff = 10 * eps * np.abs(invariant_values) / dt

            for term in ("forcing", "hyperdissipation", "", "error"):
                # Scalar budget errors are saved only for the total invariants.
                if term == "error" and invariant not in ("W", "H"):
                    continue
                name = rate if term == "" else f"{rate}_{term}"
                endpoint = np.ma.filled(cumulative[name][:, -1], np.nan)
                if term == "hyperdissipation":
                    scalar_values = np.zeros_like(scalar_time)
                    for component in ("kz", "kx", "ky", "kperp", "kmod"):
                        scalar_values += np.ma.filled(
                            scalar_group[f"{name}_{component}"][:], np.nan
                        )
                else:
                    scalar_values = np.ma.filled(scalar_group[name][:], np.nan)

                # Only finite differences and their residual need the dt factor.
                atol = roundoff if term in ("", "error") else 0
                matches = np.isclose(
                    endpoint, scalar_values[flux_indices],
                    rtol=10 * eps, atol=atol, equal_nan=False,
                )
                assert np.all(matches), (
                    f"Scalar and cumulative endpoint: {name}"
                )

            # Only total free energy and helicity are nonlinear invariants.
            # The Elsasser contributions can exchange energy/helicity.
            if invariant in ("W", "H"):
                nonlinear = np.ma.filled(
                    cumulative[f"{rate}_nonlinear"][:, -1], np.nan
                )
                npt.assert_allclose(
                    nonlinear[flux_mask], 0,
                    rtol=0, atol=100 * eps * abs(injection_rate),
                    equal_nan=False,
                    err_msg=f"Total nonlinear transfer: {invariant}",
                )

            # The budget residual includes timestepping error and roundoff.
            # Check its average magnitude at every cumulative cutoff.
            residual = np.ma.filled(
                cumulative[f"{rate}_error"][:], np.nan
            )
            npt.assert_allclose(
                np.average(np.abs(residual[flux_mask]), axis=0), 0,
                rtol=0,
                atol=(
                    0.01 * abs(injection_rate)
                    + np.average(roundoff[flux_mask])
                ),
                equal_nan=False,
                err_msg=f"Average absolute budget residual: {invariant}",
            )

    # -------------------------------------------------------------------------
    # Reference statistics: average over the same physical-time interval.
    # -------------------------------------------------------------------------
    for filename in ("output.0d.nc", "output.1d.nc", "output.fluxes.nc"):
        # Retained scalar quantities must be formed from perpendicular spectra.
        # Other 1D projections cannot be filtered by perpendicular wavenumber.
        if EXCLUDE_FORCING and filename == "output.0d.nc":
            continue

        variables = FlucsPostProcessing.get_netcdf_variables(
            reference_dir / filename, ignore=("time", "dt", "input_file")
        )
        with (
            Dataset(tmp_path / filename) as actual,
            Dataset(reference_dir / filename) as expected,
            Dataset(reference_dir / "output.0d.nc") as scalar_reference,
        ):
            actual_output = actual.groups["0"]
            expected_output = expected.groups["0"]
            scalar_output = scalar_reference.groups["0"]
            actual_time = np.ma.filled(actual_output["time"][:], np.nan)
            expected_time = np.ma.filled(expected_output["time"][:], np.nan)
            scalar_time = np.ma.filled(scalar_output["time"][:], np.nan)

            # Both runs must cover the complete averaging interval.
            assert (
                actual_time[0] <= TRANSIENT_TIME < final_time <= actual_time[-1]
            )
            assert (
                expected_time[0] <= TRANSIENT_TIME
                < final_time <= expected_time[-1]
            )
            actual_mask = (actual_time >= TRANSIENT_TIME) & (
                actual_time <= final_time
            )
            expected_mask = (expected_time >= TRANSIENT_TIME) & (
                expected_time <= final_time
            )
            scalar_mask = (scalar_time >= TRANSIENT_TIME) & (
                scalar_time <= final_time
            )

            for path in variables:
                variable = expected_output[path]
                if variable.dimensions[0] != "time":
                    continue
                name = variable.name

                # Bound budget errors above rather than matching their noise.
                if name.endswith("_error"):
                    continue
                if EXCLUDE_FORCING and "/kperp_" not in path:
                    continue

                actual_values = np.array(
                    np.ma.filled(actual_output[path][:], np.nan),
                    dtype=np.float64,
                )
                expected_values = np.array(
                    np.ma.filled(variable[:], np.nan), dtype=np.float64
                )
                shell_mask = None
                if variable.ndim == 2:
                    # Spectra and cumulative fluxes keep their own shell grids.
                    coordinate_path = path.rsplit("/", 1)[0]
                    coordinate_path = coordinate_path.removesuffix("_spectra")
                    coordinate_path = coordinate_path.removesuffix("_fluxes")
                    actual_k = np.ma.filled(
                        actual_output[coordinate_path][:], np.nan
                    )
                    expected_k = np.ma.filled(
                        expected_output[coordinate_path][:], np.nan
                    )
                    npt.assert_array_equal(actual_k, expected_k)
                    shell_mask = np.ones_like(expected_k, dtype=bool)
                    if EXCLUDE_FORCING:
                        shell_mask = expected_k > forcing_kperp_max
                    assert np.any(shell_mask)

                actual_average = np.average(
                    actual_values[actual_mask], axis=0
                )
                expected_average = np.average(
                    expected_values[expected_mask], axis=0
                )

                # Compare full curves, allowing cancellation in signed spectra.
                rtol = 0.15
                atol = 0
                if name.startswith("H"):
                    rtol = 0
                    atol = 0.15 * np.average(
                        np.abs(expected_values[expected_mask]), axis=0
                    )
                elif name.startswith("d"):
                    rate = name.split("_")[0]
                    diagnostic = (
                        "helicity" if rate.startswith("dH") else "free_energy"
                    )
                    forcing = np.ma.filled(
                        scalar_output[f"{diagnostic}/{rate}_forcing"][:],
                        np.nan,
                    )
                    injection_rate = np.average(forcing[scalar_mask])
                    atol = 0.01 * abs(injection_rate)

                    # Finite differences also carry eps * invariant / dt.
                    if name == rate:
                        invariant = rate[1:-2]
                        invariant_values = np.ma.filled(
                            scalar_output[f"{diagnostic}/{invariant}"][:],
                            np.nan,
                        )
                        dt = np.ma.filled(scalar_output["dt"][:], np.nan)
                        atol += 10 * np.finfo(variable.dtype).eps * np.average(
                            np.abs(invariant_values[scalar_mask])
                            / dt[scalar_mask]
                        )

                # Integrals detect systematic shifts within pointwise bounds.
                if filename == "output.1d.nc":
                    weights = np.ones(expected_values.shape[1])
                    if "/ky_spectra/" in path:
                        weights[1:] = 2
                    if shell_mask is not None:
                        weights = weights * shell_mask
                    integral_rtol = (
                        0.05 if name in ("Wp", "Wm", "H") else 0.10
                    )
                    npt.assert_allclose(
                        np.sum(actual_average * weights),
                        np.sum(expected_average * weights),
                        rtol=0.15 if name.startswith("d") else integral_rtol,
                        atol=atol if name.startswith("d") else 0,
                        equal_nan=False,
                        err_msg=f"Integrated average: {path}",
                    )

                if shell_mask is not None:
                    actual_average = actual_average[shell_mask]
                    expected_average = expected_average[shell_mask]
                    if np.ndim(atol):
                        atol = atol[shell_mask]
                matches = np.isclose(
                    actual_average, expected_average,
                    rtol=rtol, atol=atol, equal_nan=False,
                )
                assert np.all(matches), f"Average {path}"
