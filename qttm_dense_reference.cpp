// Independent dense oracle for tests: contract native C++ cores directly.
// Usage: qttm_dense_reference [n_theta=300]
// stdout is the 729-by-729 matrix as column-major native Float64 binary data.
// No Julia bridge, Julia axis permutation, or MATRIX.dat is used.
#include <cstdio>
#include <cstdlib>
#include "tensors_build.hpp"

int main(int argc, char **argv) {
    const int n_theta = argc > 1 ? std::atoi(argv[1]) : 300;
    if (n_theta < 2) return 2;
    heis_2D<double> model;
    model.init(2, n_theta);
    const auto middle = model.heis_2D_tensor4(1, 1, 1, 1, 0, 0.8);
    const auto border = model.heis_2D_tensor3(1, 1, 1, 0, 0.8);
    constexpr int n = 9, N = n*n*n;
    std::vector<int64_t> f(4), m(4), l(4);
    for (int column = 0; column < N; ++column) {
        const int j1 = column%n, j2 = (column/n)%n, j3 = column/(n*n);
        for (int row = 0; row < N; ++row) {
            const int i1 = row%n, i2 = (row/n)%n, i3 = row/(n*n);
            double value = 0;
            f[1] = i1; f[2] = 0; f[3] = j1;
            m[1] = i2; m[3] = j2;
            l[0] = 0; l[1] = i3; l[3] = j3;
            for (int b = 0; b < n; ++b) {
                double state = 0;
                m[0] = b; l[2] = b;
                for (int a = 0; a < n; ++a) {
                    f[0] = a; m[2] = a;
                    state += border[0][f] * middle[m];
                }
                value += state * border[1][l];
            }
            if (std::fwrite(&value, sizeof(value), 1, stdout) != 1) return 1;
        }
    }
    return 0;
}
