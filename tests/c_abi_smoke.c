#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include "cfd_kernels.h"

int main(void) {
    /* Verify realizability projection via C-ABI */
    double b_in[9] = {
        1.2, 0.0, 0.0,
        0.0, -0.4, 0.0,
        0.0, 0.0, -0.8
    };
    double b_out[9] = {0};

    int32_t rc = cfd_project_realizable_batch(1, b_in, b_out);
    if (rc != 0) {
        fprintf(stderr, "cfd_project_realizable_batch failed: %d\n", rc);
        return 1;
    }

    double trace = b_out[0] + b_out[4] + b_out[8];
    if (fabs(trace) > 1e-9 || b_out[8] < -1.0 / 3.0 - 1e-6 || b_out[0] > 2.0 / 3.0 + 1e-6) {
        fprintf(stderr, "Invalid projected tensor: diag=(%g, %g, %g)\n", b_out[0], b_out[4], b_out[8]);
        return 1;
    }

    /* Verify JSON ABI v1.0 loading & batch prediction via C-ABI */
    const char* tmp_json = "c_abi_test_boussinesq.json";
    FILE* f = fopen(tmp_json, "w");
    if (!f) return 2;
    fputs(
        "{"
        "\"schema_version\":\"1.0\","
        "\"model_name\":\"boussinesq\","
        "\"invariant_set\":\"pope5\","
        "\"n_invariants\":5,"
        "\"n_basis\":10,"
        "\"scaling\":\"ling2016\","
        "\"invariant_norm\":\"rational\","
        "\"max_norm\":10.0,"
        "\"standardize\":false,"
        "\"expect_openfoam_grad\":false,"
        "\"c_mu\":0.09,"
        "\"feature_stats\":{\"mean\":[0,0,0,0,0],\"std\":[1,1,1,1,1]},"
        "\"state_dict\":{}"
        "}",
        f
    );
    fclose(f);

    CfdTbnnHandle* handle = cfd_tbnn_load(tmp_json);
    if (!handle) {
        fprintf(stderr, "cfd_tbnn_load returned NULL\n");
        return 3;
    }

    double grad_u[9] = {0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    double k_in[1] = {0.05};
    double eps_in[1] = {0.05};
    double bt[9], bl[9], bn[9], g1[1];
    rc = cfd_tbnn_predict_batch(handle, 1, grad_u, k_in, eps_in, NULL, NULL, true, bt, bl, bn, g1);
    cfd_tbnn_free(handle);
    remove(tmp_json);

    if (rc != 0 || fabs(g1[0] - (-0.09)) > 1e-12 || fabs(bt[1] - (-0.045)) > 1e-9) {
        fprintf(stderr, "Unexpected C-ABI TBNN output: rc=%d g1=%g bt[1]=%g\n", rc, g1[0], bt[1]);
        return 4;
    }

    printf("C-ABI smoke test passed cleanly! (g1=%.4f, b_xy=%.6f)\n", g1[0], bt[1]);
    return 0;
}
