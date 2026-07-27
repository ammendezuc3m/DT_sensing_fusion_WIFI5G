#include "fftw3.h"

#include <cmath>
#include <complex>
#include <numbers>

struct fftwf_plan_s {
    int n;
    fftwf_complex* input;
    fftwf_complex* output;
    int sign;
};

extern "C" fftwf_plan fftwf_plan_dft_1d(
    const int n,
    fftwf_complex* input,
    fftwf_complex* output,
    const int sign,
    const unsigned int
) {
    return new fftwf_plan_s{n, input, output, sign};
}

extern "C" void fftwf_execute(const fftwf_plan plan) {
    for (int k = 0; k < plan->n; ++k) {
        std::complex<float> sum{0.0F, 0.0F};
        for (int n = 0; n < plan->n; ++n) {
            const float angle = static_cast<float>(plan->sign)
                * 2.0F * std::numbers::pi_v<float>
                * static_cast<float>(k * n)
                / static_cast<float>(plan->n);
            const std::complex<float> sample{
                plan->input[n][0], plan->input[n][1]
            };
            sum += sample * std::complex<float>{std::cos(angle), std::sin(angle)};
        }
        plan->output[k][0] = sum.real();
        plan->output[k][1] = sum.imag();
    }
}

extern "C" void fftwf_destroy_plan(fftwf_plan plan) {
    delete plan;
}
