"""
Compare KREHM and RMHD turbulence statistics in the RMHD limit.
"""

import pathlib as pl

import numpy as np
import numpy.testing as npt
import pytest
from flucs.testing import create_test_system
from flucs.utilities.log_handler import FlucsLogHandler
from netCDF4 import Dataset

################################################################################
# Tests
################################################################################


@pytest.mark.gpu
@pytest.mark.slow
def test_balanced_statistics(tmp_path):
    """
    Compare mean total and Elsasser free energies over the last 90% of
    matched KREHM and RMHD runs.
    """

    # Run the same input with each system.
    rmhd_input = pl.Path(__file__).parent / "balanced" / "input.toml"
    krehm_input = tmp_path / "krehm.toml"

    # Patch the input file to use KREHMFourier instead of RMHDFourier.
    input_text = rmhd_input.read_text(encoding="utf-8")
    system_line = 'system = "RMHDFourier"'

    assert input_text.count(system_line) == 1
    krehm_input.write_text(
        input_text.replace(system_line, 'system = "KREHMFourier"'),
        encoding="utf-8",
    )

    # Iterate over RMHD and KREHM instances
    mean_energies = []
    for source, run_dir in (
        (krehm_input, tmp_path / "krehm"),
        (rmhd_input, tmp_path / "rmhd"),
    ):
        with (
            create_test_system(source, run_dir) as (flucs_input, solver, _),
            (run_dir / "output.log").open("x", encoding="utf-8") as log_file,
            FlucsLogHandler(log_file, keep_stdout=True),
        ):
            solver.run()

        # Average the saved samples from the last 90% of the simulation.
        tfinal = flucs_input["time.tfinal"]
        with Dataset(run_dir / "output.0d.nc") as output:

            # A single output group is expected
            group = output["0"]

            # Average over the last 90% of the simulation time
            time = group["time"][:].filled(np.nan)
            mask = (time >= 0.1 * tfinal) & (time <= tfinal)

            mean_energies.append(
                [
                    np.mean(
                        group[f"free_energy/{name}"][:].filled(np.nan)[mask]
                    )
                    for name in ("W", "Wp", "Wm")
                ]
            )

    # Check that the mean energies are consistent
    krehm, rmhd = mean_energies

    npt.assert_allclose(
        rmhd,
        krehm,
        rtol=0.05,
        atol=0.001,
        equal_nan=False,
        err_msg="Time-averaged free energies (W, Wp, Wm)",
    )
