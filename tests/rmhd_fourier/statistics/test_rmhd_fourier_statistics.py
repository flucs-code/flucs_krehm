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
    Compare mean scalar diagnostics, perpendicular spectra and fluxes
    over the last 90% of matched KREHM and RMHD runs.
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

    time_derivatives = {"dWdt", "dWpdt", "dWmdt", "dHdt", "dHpdt", "dHmdt"}

    # Net helicity nearly cancels in the balanced case, so need another
    # reference scale for these values
    helicity_scales = {
        "H": "W",
        "H_apar": "W_bperp",
        "H_upar": "W_upar",
        "dHdt_forcing": "dWdt_forcing",
        "dHdt_hyperdissipation": "dWdt_hyperdissipation",
        **{
            f"dHdt_hyperdissipation_{axis}": f"dWdt_hyperdissipation_{axis}"
            for axis in ("kz", "kx", "ky", "kperp", "kmod")
        },
    }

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

            # Normalise fluxes by each run's measured energy injection.
            if filename == "output.fluxes.nc":
                forcing = "fluxes/kperp_fluxes/dWdt_forcing"

                actual_injection = FlucsPostProcessing.avg(
                    actual[forcing][:, -1].filled(np.nan)[actual_mask],
                    actual_time[actual_mask],
                )
                expected_injection = FlucsPostProcessing.avg(
                    expected[forcing][:, -1].filled(np.nan)[expected_mask],
                    expected_time[expected_mask],
                )

            for path in variables:
                variable = expected[path]
                if variable.dimensions[0] != "time":
                    continue
                if filename == "output.1d.nc" and "/kperp_spectra/" not in path:
                    continue

                # Skip finite differences and budget errors.
                name = variable.name
                if name in time_derivatives or name.endswith("_error"):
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

                    actual_scale, expected_scale = (
                        actual_average,
                        expected_average,
                    )

                    # Need to handle helicity separately as close to zero
                    if name in helicity_scales:
                        energy_group = path.rsplit("/", 1)[0].replace(
                            "helicity", "free_energy", 1
                        )
                        energy_path = f"{energy_group}/{helicity_scales[name]}"

                        # Normalise to the energy scales
                        actual_scale = FlucsPostProcessing.avg(
                            actual[energy_path][:].filled(np.nan)[actual_mask],
                            actual_time[actual_mask],
                        )
                        expected_scale = FlucsPostProcessing.avg(
                            expected[energy_path][:].filled(np.nan)[
                                expected_mask
                            ],
                            expected_time[expected_mask],
                        )

                    # Compute mean squared average of the two scales
                    mean_squared = np.mean(
                        (actual_scale**2 + expected_scale**2) / 2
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
