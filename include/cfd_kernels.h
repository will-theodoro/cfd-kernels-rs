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
 * Load a TBNN model from a tbnn_weights.json (ABI v1.0) file exported by cfd-torch-labs.
 * Returns NULL on failure. Caller must free with cfd_tbnn_free().
 */
CfdTbnnHandle* cfd_tbnn_load(const char* json_path);

/**
 * Release a model handle previously created by cfd_tbnn_load().
 */
void cfd_tbnn_free(CfdTbnnHandle* handle);

/**
 * Run parallel batch TBNN inference over n_cells.
 *   grad_u_in:       n_cells * 9 row-major doubles
 *   k_in, eps_in:    n_cells doubles
 *   grad_p_in,
 *   grad_k_in:       optional (NULL for Pope 5-invariant models), n_cells * 3 doubles
 *   b_total_out,
 *   b_linear_out,
 *   b_nonlinear_out: n_cells * 9 row-major doubles
 *   g1_out:          optional (NULL allowed), n_cells doubles
 * Returns 0 on success.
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
