#include "calc_tensors_c.h"
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include "tensors_build.hpp"

namespace {
void error_message(char *buffer, size_t length, const char *message) noexcept {
    if (buffer && length) std::snprintf(buffer, length, "%s", message);
}

void copy_core(const Tensor<double> &source, double *destination,
               const std::vector<int64_t> &shape) {
    if (source.get_size() != shape)
        throw std::runtime_error("Unexpected core shape from heis_2D");
    for (int64_t i = 0; i < source.get_sz(); ++i) {
        const double value = source[i];
        if (!std::isfinite(value))
            throw std::runtime_error("heis_2D generated a nonfinite core entry");
        destination[i] = value;
    }
}
}

extern "C" int qttm_calc_cores(
    int l_max, int n_theta, double J, double H, double temperature,
    double integration_eps,
    double *first, size_t first_len,
    double *middle, size_t middle_len,
    double *last, size_t last_len,
    char *error, size_t error_len) noexcept {
    error_message(error, error_len, "");
    try {
        // factorial(l+m) in COP.hpp uses unsigned long long: 20! fits, 21! does not.
        if (l_max < 0 || l_max > 10)
            throw std::invalid_argument("l_max must be in 0:10 (upstream factorial limit)");
        if (n_theta < 2)
            throw std::invalid_argument("n_theta must be at least 2");
        if (!std::isfinite(J) || J <= 0 || !std::isfinite(temperature) || temperature <= 0)
            throw std::invalid_argument("J and temperature must be finite and positive");
        if (!std::isfinite(H) || !std::isfinite(J / temperature) ||
            !std::isfinite(H / temperature) || J / temperature == 0)
            throw std::invalid_argument("H and the parameter ratios must be finite; J/temperature must be positive");
        if (!std::isfinite(integration_eps) || integration_eps <= 0)
            throw std::invalid_argument("integration_eps must be finite and positive");
        const int64_t n = (l_max + 1) * (l_max + 1);
        const size_t boundary_count = static_cast<size_t>(n * n * n);
        const size_t middle_count = boundary_count * static_cast<size_t>(n);
        if (!first || !middle || !last || first_len != boundary_count ||
            middle_len != middle_count || last_len != boundary_count)
            throw std::invalid_argument("Core buffers must have lengths n^3, n^4, n^3");

        heis_2D<double> model;
        model.eps = integration_eps;
        model.init(l_max, n_theta);
        const Tensor<double> bulk = model.heis_2D_tensor4(J, J, J, J, H, temperature);
        const auto borders = model.heis_2D_tensor3(J, J, J, H, temperature);
        if (borders.size() != 2)
            throw std::runtime_error("Expected two boundary cores from heis_2D");
        copy_core(borders[0], first, {n, n, 1, n});
        copy_core(bulk, middle, {n, n, n, n});
        copy_core(borders[1], last, {1, n, n, n});
        return 0;
    } catch (const std::exception &exception) {
        error_message(error, error_len, exception.what());
    } catch (...) {
        error_message(error, error_len, "Unknown exception while constructing tensor cores");
    }
    return 1;
}
