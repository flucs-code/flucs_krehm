from flucs.input import InvalidFlucsInputFileError

from ..krehm_fourier.krehm_fourier import KREHMFourier


class RMHDFourier(KREHMFourier):
    """
    Fourier isothermal KREHM in the exact RMHD (rhoi = de = 0) limit.

    """

    number_of_dft_derivatives = 4
    number_of_dft_bits = 3

    def _interpret_physical_parameters(self):

        # Let KREHM handle the interpretation of the physical parameters first
        super()._interpret_physical_parameters()

        if self.rhoi != 0.0 or self.de != 0.0 or self.input["parameters.ermhd"]:
            raise InvalidFlucsInputFileError(
                "RMHDFourier requires rhoi = de = 0 and ermhd = false."
            )
