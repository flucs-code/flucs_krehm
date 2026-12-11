# flucs_krehm
A collection of $\texttt{flucs}$ `systems` for models related to the kinetic reduced electron heating model (KREHM, [[1](https://doi.org/10.1063/1.3628639), [2](https://doi.org/10.1016/j.cpc.2016.05.004)]). The currently supported `systems` are:

- `KREHMFourier`: isothermal KREHM (see [2](https://doi.org/10.1017/S0022377824000771))
- `RMHDFourier`: RMHD (the `rhoi = de = 0` limit of `KREHMFourier`)

This package is a plugin for `flucs`. Installation instructions can be found at the [core flucs repository](https://github.com/flucs-code/flucs).
