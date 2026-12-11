#include "flucs_krehm/krehm_fourier/krehm_fourier.cuh"

extern "C" {

////////////////////////////////////////////////////////////////////////////////
// Core solver functions
////////////////////////////////////////////////////////////////////////////////

// Finds the derivatives (in Fourier space) required to construct the nonlinear
// terms entering through the poisson brackets
__global__ void find_derivatives(
    const FLUCS_COMPLEX fields_global[NUMBER_OF_FIELDS][HALFSIZE],
    FLUCS_COMPLEX dft_derivatives_global[NUMBER_OF_DFT_DERIVATIVES][HALFSIZE]
){
    const size_t index = blockDim.x * blockIdx.x + threadIdx.x;

    // Check if we are within bounds
    if (!(index < HALFSIZE))
        return;

    // Indices
    indices3d_t indices = get_indices3d<NZ, NX, HALF_NY>(index);
    const size_t ikx = indices.ikx;
    const size_t iky = indices.iky;
    const size_t ikz = indices.ikz;

    // Check if mode should be zeroed
    if (is_mode_padded(ikz, ikx, iky)){

        dft_derivatives_global[0][index] = 0;
        dft_derivatives_global[1][index] = 0;
        dft_derivatives_global[2][index] = 0;
        dft_derivatives_global[3][index] = 0;
        return;
    }

    // Perpendicular derivatives
    const FLUCS_COMPLEX dx = dx_from_ikx(ikx);
    const FLUCS_COMPLEX dy = dy_from_iky(iky);

    // Fields
    const FLUCS_COMPLEX phi = fields_global[0][index];
    const FLUCS_COMPLEX apar = fields_global[1][index];

    dft_derivatives_global[0][index] = dx * phi;
    dft_derivatives_global[1][index] = dy * phi;
    dft_derivatives_global[2][index] = dx * apar;
    dft_derivatives_global[3][index] = dy * apar;
}

// Finds the nonlinear combinations of (real-space) derivatives required to
// construct the nonlinear terms
__global__ void find_nonlinear_bits(
    const FLUCS_FLOAT real_derivatives_global
        [NUMBER_OF_DFT_DERIVATIVES][FULLSIZE],
    FLUCS_FLOAT real_bits_global[NUMBER_OF_DFT_BITS][FULLSIZE],
    const bool calculate_cfl,
    FLUCS_FLOAT* cfl_rate_global
){
    const size_t index = blockDim.x * blockIdx.x + threadIdx.x;
    const bool in_bounds = index < FULLSIZE;

    // Inactive threads contribute zero but must participate in the
    // block-wide CFL reduction.
    const FLUCS_FLOAT dxphi = in_bounds
        ? real_derivatives_global[0][index]
        : (FLUCS_FLOAT)0;

    const FLUCS_FLOAT dyphi = in_bounds
        ? real_derivatives_global[1][index]
        : (FLUCS_FLOAT)0;

    const FLUCS_FLOAT dxapar = in_bounds
        ? real_derivatives_global[2][index]
        : (FLUCS_FLOAT)0;

    const FLUCS_FLOAT dyapar = in_bounds
        ? real_derivatives_global[3][index]
        : (FLUCS_FLOAT)0;

    if (calculate_cfl) {
        const FLUCS_FLOAT cfl_phi =
              flucs_fabs(dxphi) * (NY_UNPADDED / LY)
            + flucs_fabs(dyphi) * (NX_UNPADDED / LX);

        const FLUCS_FLOAT cfl_apar =
              flucs_fabs(dxapar) * (NY_UNPADDED / LY)
            + flucs_fabs(dyapar) * (NX_UNPADDED / LX);

        update_cfl(cfl_phi + cfl_apar, cfl_rate_global);
    }

    if (!in_bounds)
        return;

    // All four aliased inputs were loaded above before writing products.
    // RMHD stress form: 
    //   {phi,-laplacian(phi)} - {apar,-laplacian(apar)}
    //   = (dxdx-dydy) A - dxdy B,
    // where
    //   A = dxphi * dyphi - dxapar * dyapar
    //   B = dxphi * dxphi - dyphi * dyphi - dxapar * dxapar + dyapar * dyapar
    real_bits_global[0][index] = dxphi * dyphi - dxapar * dyapar;
    real_bits_global[1][index] = (
        dxphi * dxphi - dyphi * dyphi
        - dxapar * dxapar + dyapar * dyapar
    );
    real_bits_global[2][index] = dxphi * dyapar - dyphi * dxapar;
}

// Returns the nonlinear terms for a given mode
__device__ void add_nonlinear_terms(
    const size_t index,
    const FLUCS_FLOAT dt,
    const double current_time,
    const long long current_step,
    const FLUCS_COMPLEX dft_bits_global[NUMBER_OF_DFT_BITS][HALFSIZE],
    FLUCS_COMPLEX explicit_terms[NUMBER_OF_FIELDS]
){
    // Indices
    indices3d_t indices = get_indices3d<NZ, NX, HALF_NY>(index);
    const size_t ikx = indices.ikx;
    const size_t iky = indices.iky;

    // Ignore kperp2 = 0 modes
    if (ikx == 0 && iky == 0)
        return;

    // Wavenumbers
    const FLUCS_FLOAT kx = kx_from_ikx(ikx);
    const FLUCS_FLOAT ky = ky_from_iky(iky);

    const FLUCS_FLOAT kperp2 = kx*kx + ky*ky;

    // Nonlinear terms
    const FLUCS_COMPLEX stress_term_A = dft_bits_global[0][index];
    const FLUCS_COMPLEX stress_term_B = dft_bits_global[1][index];
    const FLUCS_COMPLEX poisson_phi_apar = dft_bits_global[2][index];

    explicit_terms[0] += DFT_FULLSIZE_FACTOR * (
        (ky*ky - kx*kx) * stress_term_A + kx*ky * stress_term_B
    ) / kperp2;

    explicit_terms[1] += DFT_FULLSIZE_FACTOR * poisson_phi_apar;
}

} // extern "C"
