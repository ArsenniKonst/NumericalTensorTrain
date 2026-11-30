#ifndef CALC_TENSORS_C_H
#define CALC_TENSORS_C_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#define QTTM_NOEXCEPT noexcept
#else
#define QTTM_NOEXCEPT
#endif

/* Calls the same heis_2D routines as calc_tensors.cpp, with isotropic J.
 * n = (l_max + 1)^2. All arrays are caller-owned, contiguous doubles.
 * First-index-fastest shapes (right bond, row, left bond, column):
 *   first:  (n, n, 1, n)   first_len == n^3
 *   middle: (n, n, n, n)   middle_len == n^4
 *   last:   (1, n, n, n)   last_len == n^3
 * Returns 0 on success, 1 on error. Exceptions never cross this boundary.
 * error receives a null-terminated message if error_len > 0 and error != NULL.
 * Buffers must not overlap; their contents are unspecified on error.
 * Current upstream factorial implementation requires 0 <= l_max <= 10.
 */
int qttm_calc_cores(int l_max, int n_theta, double J, double H, double temperature,
                   double integration_eps,
                   double *first, size_t first_len,
                   double *middle, size_t middle_len,
                   double *last, size_t last_len,
                   char *error, size_t error_len) QTTM_NOEXCEPT;

#ifdef __cplusplus
}
#endif
#undef QTTM_NOEXCEPT
#endif
