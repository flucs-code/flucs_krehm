"""
Compare KREHM and RMHD turbulence statistics in the RMHD limit.
"""

import pathlib as pl

import numpy as np
import pytest
from flucs.postprocessing import FlucsPostProcessing
from flucs.testing import create_test_system
from flucs.utilities.log_handler import FlucsLogHandler
from netCDF4 import Dataset

RTOL = 0.05
ATOL = 0.001

################################################################################
# Tests
################################################################################


@pytest.mark.gpu
@pytest.mark.slow
def test_balanced_statistics(tmp_path):
    """
    Compare mean energies, total dissipation, perpendicular spectra and
    Elsasser fluxes over the last 90% of matched KREHM and RMHD runs.
    """

    # Run the same input with each system.
    rmhd_input = pl.Path(__file__).parent / "balanced" / "input.toml"
    krehm_input = tmp_path / "krehm.toml"

    # Patch the input file to use KREHMFourier instead of RMHDFourier.
    input_text = rmhd_input.read_text(encoding="utf-8")

    krehm_input.write_text(
        input_text.replace('system = "RMHDFourier"', 'system = "KREHMFourier"'),
        encoding="utf-8",
    )

    # Iterate over KREHM and RMHD instances.
    krehm_dir, rmhd_dir = tmp_path / "krehm", tmp_path / "rmhd"

    for source, run_dir in ((krehm_input, krehm_dir), (rmhd_input, rmhd_dir)):
        with (
            create_test_system(source, run_dir) as (flucs_input, solver, _),
            (run_dir / "output.log").open("x", encoding="utf-8") as log_file,
            FlucsLogHandler(log_file, keep_stdout=True),
        ):
            solver.run()

    # -------------------------------------------------------------------------
    # Statistics checks
    # -------------------------------------------------------------------------
    tfinal = flucs_input["time.tfinal"]
    tavg = 0.1 * tfinal

    for filename in ("output.0d.nc", "output.1d.nc", "output.fluxes.nc"):
        # Get all variables.
        variables = FlucsPostProcessing.get_netcdf_variables(
            krehm_dir / filename, ignore=("time", "dt", "input_file")
        )

        with (
            Dataset(rmhd_dir / filename) as actual,
            Dataset(krehm_dir / filename) as expected,
        ):
            # Get both sets of data.
            actual, expected = actual.groups["0"], expected.groups["0"]

            # Construct masks
            actual_time = actual["time"][:].filled(np.nan)
            expected_time = expected["time"][:].filled(np.nan)

            actual_mask = (actual_time >= tavg) & (actual_time <= tfinal)
            expected_mask = (expected_time >= tavg) & (expected_time <= tfinal)

            # Compare the total dissipation from the two active components.
            if filename == "output.0d.nc":

                # Alias longer keys
                key_kz = "free_energy/dWdt_hyperdissipation_kz"
                key_kperp = "free_energy/dWdt_hyperdissipation_kperp"

                # Calculate total dissipations
                actual_dissipation = FlucsPostProcessing.avg(
                    (actual[key_kz][:] + actual[key_kperp][:]).filled(np.nan)[
                        actual_mask
                    ],
                    actual_time[actual_mask],
                )
                expected_dissipation = FlucsPostProcessing.avg(
                    (
                        expected[key_kz][:] + expected[key_kperp][:]
                    ).filled(np.nan)[
                        expected_mask
                    ],
                    expected_time[expected_mask],
                )

                # Define scale and error
                scale = np.sqrt(
                    (actual_dissipation**2 + expected_dissipation**2) / 2
                )
                error = abs(actual_dissipation - expected_dissipation)

                # Compare
                assert error <= (RTOL + ATOL) * scale, (
                    f"Total dissipation: RMHD {actual_dissipation:.3e}, "
                    f"KREHM {expected_dissipation:.3e}"
                )

            # Normalise fluxes by each run's measured energy injection.
            if filename == "output.fluxes.nc":

                # Alias longer key
                key_forcing = "fluxes/kperp_fluxes/dWdt_forcing"

                # Calculate average energy injection
                actual_injection = FlucsPostProcessing.avg(
                    actual[key_forcing][:, -1].filled(np.nan)[actual_mask],
                    actual_time[actual_mask],
                )
                expected_injection = FlucsPostProcessing.avg(
                    expected[key_forcing][:, -1].filled(np.nan)[expected_mask],
                    expected_time[expected_mask],
                )

            for path in variables:
                variable = expected[path]

                # Skip non-time-dependent variables
                if variable.dimensions[0] != "time":
                    continue

                # Check onlinear nonlinear terms
                if filename == "output.fluxes.nc":
                    if variable.name not in (
                        "dWpdt_nonlinear",
                        "dWmdt_nonlinear",
                    ):
                        continue
                else:
                    if variable.name not in ("W", "Wp", "Wm"):
                        continue
                    if (
                        filename == "output.1d.nc"
                        and "/kperp_spectra/" not in path
                    ):
                        continue

                # Compute averages
                actual_average = FlucsPostProcessing.avg(
                    actual[path][:].filled(np.nan)[actual_mask],
                    actual_time[actual_mask],
                )
                expected_average = FlucsPostProcessing.avg(
                    variable[:].filled(np.nan)[expected_mask],
                    expected_time[expected_mask],
                )

                if filename == "output.fluxes.nc":
                    # Absolute RMS error in units of total energy injection.
                    difference = (
                        actual_average / actual_injection
                        - expected_average / expected_injection
                    )
                    error = np.sqrt(np.mean(difference**2))

                    scale = np.max(
                        np.abs(expected_average / expected_injection)
                    )

                    # Define tolerance
                    comparison_tolerance = ATOL + RTOL * scale
                else:
                    # Symmetric relative RMS error for scalars and spectra.
                    difference = actual_average - expected_average
                    error = np.sqrt(np.mean(difference**2))

                    mean_squared = np.mean(
                        (actual_average**2 + expected_average**2) / 2
                    )

                    # Handle identically zero outputs.
                    if mean_squared != 0:
                        error /= np.sqrt(mean_squared)

                    # Define tolerance
                    comparison_tolerance = RTOL + ATOL

                # Check match
                assert error <= comparison_tolerance, (
                    f"{filename}/{path}: RMS error = {error:.3e} "
                    f"exceeds tolerance = {comparison_tolerance:.3e}"
                )
