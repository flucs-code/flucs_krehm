# KREHM runtime references

Regression tests use core's `tolerance(precision)` fixture for machine epsilon.
The case applies `100 * eps` to fields and scalar diagnostics and `500 * eps`
to spectra and fluxes. Finite-difference absolute tolerances retain the
corresponding invariant scale divided by the timestep. Times, timesteps, and
coordinates are compared exactly.

The statistics test copies `statistics/imbalanced_no_barrier/restart.initial.nc`
into its temporary run directory. This initial condition was preserved from
the original statistics run's final `restart.nc`, at time approximately
500.0027391212061. Keep it fixed when replacing reference outputs.

The statistics input now requests a fresh 500-unit continuation from that
restart with its clock reset to zero. The existing reference outputs describe
the original noise-start run; replace them with outputs from the continuation
before assessing statistical agreement. Preserve authentic inputs and logs.
The test uses the latest group in each reference output and accepts retained
reference clocks through elapsed-time selection.

Time means use `FlucsPostProcessing.avg` with each output's own saved times.
Finite-difference means and residual-budget means omit the initial output,
which has no preceding evolved state. Spectral-bin weighting and forcing-mode
exclusion remain unchanged.

Reference comparisons use file-wide `RTOL = 0.05` and `ATOL = 0.001` as initial
settings for the existing normalized RMS metrics. These values need validation
with KREHM continuation data. Internal scalar/spectrum and budget consistency
checks retain their separate roundoff budgets from core's epsilon fixture.

The tests do not regenerate baseline files. Generate replacement statistics
separately, using the saved initial condition and the maintained input settings.
