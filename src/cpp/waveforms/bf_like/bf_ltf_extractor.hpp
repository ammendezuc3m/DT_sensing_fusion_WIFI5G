#pragma once

#include "waveforms/bf_like/bf_like_parser.hpp"

#include <complex>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace sensing::bf_like {

struct BfLtfResult {
    bool valid{false};
    std::vector<std::complex<float>> csi;
    float signal_power{0.0F};
    float noise_power{0.0F};
    float snr_db{0.0F};
};

class BfLtfExtractor {
public:
    [[nodiscard]] BfLtfResult extract(
        std::span<const std::complex<float>> samples,
        std::size_t bf_ltf_start,
        std::uint8_t profile_id,
        std::uint16_t training_sequence_id,
        std::span<const std::complex<float>> phase_reference_csi,
        std::size_t num_bf_ltf = kNumBfLtf
    ) const;
};

}  // namespace sensing::bf_like
