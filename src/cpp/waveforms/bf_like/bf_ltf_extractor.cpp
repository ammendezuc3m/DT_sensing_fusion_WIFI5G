#include "waveforms/bf_like/bf_ltf_extractor.hpp"

#include <fftw3.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace sensing::bf_like {

namespace {

constexpr std::size_t kFftLength = 64U;
constexpr std::size_t kCpLength = 16U;
constexpr std::size_t kSymbolLength = 80U;
constexpr std::array<int,kActiveSubcarriers> kSubcarriers = {
    -26,-25,-24,-23,-22,-21,-20,-19,-18,-17,-16,-15,-14,
    -13,-12,-11,-10,-9,-8,-7,-6,-5,-4,-3,-2,-1,
    1,2,3,4,5,6,7,8,9,10,11,12,13,
    14,15,16,17,18,19,20,21,22,23,24,25,26
};

constexpr std::array<float,kActiveSubcarriers> kGolayA52 = {
    1,1,1,1,-1,1,1,-1,-1,1,-1,1,-1,
    1,-1,-1,1,-1,1,1,1,-1,-1,1,1,1,
    1,1,1,1,-1,1,1,-1,-1,1,-1,1,1,
    1,1,1,-1,1,-1,-1,-1,1,1,-1,-1,-1
};

constexpr std::array<float,kActiveSubcarriers> kGolayB52 = {
    1,1,1,1,-1,1,1,-1,-1,1,-1,1,-1,
    1,-1,-1,1,-1,1,1,1,-1,-1,1,1,1,
    -1,-1,-1,-1,1,-1,-1,1,1,-1,1,-1,-1,
    -1,-1,-1,1,-1,1,1,1,-1,-1,1,1,1
};

std::size_t fft_index(const int subcarrier) {
    return subcarrier < 0
        ? static_cast<std::size_t>(static_cast<int>(kFftLength) + subcarrier)
        : static_cast<std::size_t>(subcarrier);
}

std::array<std::complex<float>,kFftLength> fft64(
    const std::array<std::complex<float>,kFftLength>& input
) {
    std::array<std::complex<float>,kFftLength> output{};
    auto* input_pointer = reinterpret_cast<fftwf_complex*>(
        const_cast<std::complex<float>*>(input.data())
    );
    auto* output_pointer = reinterpret_cast<fftwf_complex*>(output.data());
    fftwf_plan plan = fftwf_plan_dft_1d(
        static_cast<int>(kFftLength),
        input_pointer,
        output_pointer,
        FFTW_FORWARD,
        FFTW_ESTIMATE
    );
    if (plan == nullptr) {
        throw std::runtime_error("No se pudo crear FFT BF-LTF");
    }
    fftwf_execute(plan);
    fftwf_destroy_plan(plan);
    return output;
}

float next_training_value(std::uint16_t& state) {
    const std::uint16_t feedback = static_cast<std::uint16_t>(
        ((state >> 0U) ^ (state >> 2U) ^ (state >> 3U) ^ (state >> 5U)) & 1U
    );
    state = static_cast<std::uint16_t>((state >> 1U) | (feedback << 15U));
    return (state & 1U) != 0U ? 1.0F : -1.0F;
}

}  // namespace

BfLtfResult BfLtfExtractor::extract(
    const std::span<const std::complex<float>> samples,
    const std::size_t bf_ltf_start,
    const std::uint8_t profile_id,
    const std::uint16_t training_sequence_id,
    const std::span<const std::complex<float>> phase_reference_csi,
    const std::size_t num_bf_ltf
) const {
    BfLtfResult result;
    if ((profile_id != kLfsrProfileId && profile_id != kGolay52ProfileId)
        || training_sequence_id == 0U
        || (profile_id == kGolay52ProfileId
            && training_sequence_id != kGolay52TrainingSequenceId)
        || num_bf_ltf != kNumBfLtf
        || phase_reference_csi.size() != kActiveSubcarriers) {
        return result;
    }
    if (bf_ltf_start + num_bf_ltf * kSymbolLength > samples.size()) {
        return result;
    }

    result.csi.reserve(num_bf_ltf * kActiveSubcarriers);
    std::uint16_t lfsr_state = training_sequence_id;
    for (std::size_t symbol = 0U; symbol < num_bf_ltf; ++symbol) {
        std::array<std::complex<float>,kFftLength> time{};
        const std::size_t fft_start =
            bf_ltf_start + symbol * kSymbolLength + kCpLength;
        for (std::size_t index = 0U; index < kFftLength; ++index) {
            time[index] = samples[fft_start + index];
        }
        const auto frequency = fft64(time);
        std::array<std::complex<float>,kActiveSubcarriers> symbol_csi{};
        std::complex<float> phase_accumulator{0.0F, 0.0F};
        std::size_t carrier = 0U;
        for (const int subcarrier : kSubcarriers) {
            const float known = profile_id == kGolay52ProfileId
                ? (symbol % 2U == 0U
                    ? kGolayA52[carrier]
                    : kGolayB52[carrier])
                : next_training_value(lfsr_state);
            symbol_csi[carrier] = frequency[fft_index(subcarrier)] / known;
            phase_accumulator +=
                symbol_csi[carrier] * std::conj(phase_reference_csi[carrier]);
            ++carrier;
        }
        const float phase_magnitude = std::abs(phase_accumulator);
        if (phase_magnitude < 1.0e-8F) {
            return BfLtfResult{};
        }
        const std::complex<float> phase_correction =
            std::conj(phase_accumulator) / phase_magnitude;
        for (const auto value : symbol_csi) {
            result.csi.push_back(value * phase_correction);
        }
    }

    std::array<std::complex<float>,kActiveSubcarriers> mean{};
    for (std::size_t symbol = 0U; symbol < num_bf_ltf; ++symbol) {
        for (std::size_t carrier = 0U; carrier < kActiveSubcarriers; ++carrier) {
            mean[carrier] += result.csi[symbol * kActiveSubcarriers + carrier];
        }
    }
    for (auto& value : mean) {
        value /= static_cast<float>(num_bf_ltf);
        result.signal_power += std::norm(value);
    }
    for (std::size_t symbol = 0U; symbol < num_bf_ltf; ++symbol) {
        for (std::size_t carrier = 0U; carrier < kActiveSubcarriers; ++carrier) {
            result.noise_power += std::norm(
                result.csi[symbol * kActiveSubcarriers + carrier] - mean[carrier]
            );
        }
    }
    result.signal_power /= static_cast<float>(kActiveSubcarriers);
    result.noise_power /= static_cast<float>(num_bf_ltf * kActiveSubcarriers);
    result.snr_db = 10.0F * std::log10(
        std::max(result.signal_power, 1.0e-20F)
        / std::max(result.noise_power, 1.0e-20F)
    );
    result.valid = result.csi.size() == kNumBfLtf * kActiveSubcarriers;
    return result;
}

}  // namespace sensing::bf_like
