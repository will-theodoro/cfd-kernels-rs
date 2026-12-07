#ifndef CFD_KERNELS_H
#define CFD_KERNELS_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct CfdTbnnHandle CfdTbnnHandle;

/**
 * Return packed ABI version (101 = v1.1).
 */
uint32_t cfd_kernels_abi_version(void);

/**
 * Load a TBNN model from a tbnn_weights.json (ABI v1.0 / v1.1) file exported by cfd-torch-labs.
 * Returns NULL on failure. Caller must free with cfd_tbnn_free().
 */
CfdTbnnHandle* cfd_tbnn_load(const char* json_path);

/**
 * Release a model handle previously created by cfd_tbnn_load().
 */
void cfd_tbnn_free(CfdTbnnHandle* handle);

/**
 * ABI v1.1 parallel batch TBNN inference over n_cells with optional u_mean,
 * scaling-consistent nut_eff (ling2016 vs wu2018), and UQ standard deviations.
 *   grad_u_in:       n_cells * 9 row-major doubles
 *   k_in, eps_in:    n_cells doubles
 *   grad_p_in,
 *   grad_k_in,
 *   u_mean_in:       optional (NULL allowed), n_cells * 3 doubles
 *   b_total_out,
 *   b_linear_out,
 *   b_nonlinear_out: n_cells * 9 row-major doubles
 *   g1_out,
 *   nut_eff_out,
 *   sigma_epi_out,
 *   sigma_alea_out:  optional (NULL allowed), n_cells doubles
 * Returns 0 on success.
 */
int32_t cfd_tbnn_predict_batch_v2(
    const CfdTbnnHandle* handle,
    size_t n_cells,
    const double* grad_u_in,
    const double* k_in,
    const double* eps_in,
    const double* grad_p_in,
    const double* grad_k_in,
    const double* u_mean_in,
    bool enforce_realizability,
    double* b_total_out,
    double* b_linear_out,
    double* b_nonlinear_out,
    double* g1_out,
    double* nut_eff_out,
    double* sigma_epi_out,
    double* sigma_alea_out
);

/**
 * ABI v1.0 backward-compatible parallel batch TBNN inference over n_cells.
 */
int32_t cfd_tbnn_predict_batch(
    const CfdTbnnHandle* handle,
    size_t n_cells,
    const double* grad_u_in,
    const double* k_in,
    const double* eps_in,
    const double* grad_p_in,
    const double* grad_k_in,
    bool enforce_realizability,
    double* b_total_out,
    double* b_linear_out,
    double* b_nonlinear_out,
    double* g1_out
);

/**
 * Isotropically contract unrealizable anisotropy tensors into the Lumley triangle.
 */
int32_t cfd_project_realizable_batch(
    size_t n_cells,
    const double* b_in,
    double* b_out
);

#ifdef __cplusplus
}
#endif

#endif /* CFD_KERNELS_H */
