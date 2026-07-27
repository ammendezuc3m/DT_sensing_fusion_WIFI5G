#include "common/iq_block.hpp"
#include "pipeline/waveform_processor.hpp"
#include "waveforms/bf_like/bf_like_processor.hpp"

#include <array>
#include <cassert>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iterator>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

std::vector<std::complex<float>> read_cf32(const std::string& path) {
    std::ifstream input(path, std::ios::binary);
    assert(input);
    input.seekg(0, std::ios::end);
    const auto bytes = input.tellg();
    input.seekg(0, std::ios::beg);
    assert(bytes > 0);
    assert(static_cast<std::size_t>(bytes) % sizeof(std::complex<float>) == 0U);
    std::vector<std::complex<float>> samples(
        static_cast<std::size_t>(bytes) / sizeof(std::complex<float>)
    );
    input.read(
        reinterpret_cast<char*>(samples.data()),
        static_cast<std::streamsize>(samples.size() * sizeof(std::complex<float>))
    );
    assert(input);
    return samples;
}

std::vector<std::complex<float>> lltf_frequency_reference() {
    constexpr std::array<int,53> values = {
        1,1,-1,-1,1,1,-1,1,-1,1,1,1,1,
        1,1,-1,-1,1,1,-1,1,-1,1,1,1,1,
        0,
        1,-1,-1,1,1,-1,1,-1,1,-1,-1,-1,-1,
        -1,1,1,-1,-1,1,-1,1,-1,1,1,1,1
    };
    std::vector<std::complex<float>> output(64U, {0.0F, 0.0F});
    for (int subcarrier = -26; subcarrier <= 26; ++subcarrier) {
        if (subcarrier == 0) {
            continue;
        }
        const std::size_t source = static_cast<std::size_t>(subcarrier + 26);
        const std::size_t bin = subcarrier < 0
            ? static_cast<std::size_t>(64 + subcarrier)
            : static_cast<std::size_t>(subcarrier);
        output[bin] = {static_cast<float>(values[source]), 0.0F};
    }
    return output;
}

}  // namespace

int main(int argc, char** argv) {
    assert(argc == 2 || argc == 3);
    const auto profile_id = argc == 3
        ? static_cast<std::uint16_t>(std::strtoul(argv[2], nullptr, 0))
        : static_cast<std::uint16_t>(1U);
    assert(profile_id == 1U || profile_id == 2U);
    auto samples = read_cf32(argv[1]);
    constexpr std::size_t guard = 160U;
    assert(samples.size() == 4960U);

    sensing::bf_like::BfLikeProcessorConfig config;
    config.profile_id = profile_id;
    config.detector.sample_rate_hz = 20.0e6;
    config.detector.metric_threshold = 0.70F;
    config.detector.minimum_plateau = 32U;
    config.detector.minimum_power = 1.0e-9F;
    config.detector.minimum_packet_spacing = 2000U;
    config.synchronizer.sample_rate_hz = 20.0e6;
    config.synchronizer.minimum_preamble_metric = 0.55F;
    config.preamble_reference.assign(
        samples.begin() + static_cast<std::ptrdiff_t>(guard),
        samples.begin() + static_cast<std::ptrdiff_t>(guard + 320U)
    );
    config.lltf_frequency_reference = lltf_frequency_reference();
    config.filters.require_experiment_id = true;
    config.filters.experiment_id = 1U;
    config.filters.require_transmitter_id = true;
    config.filters.transmitter_id = 1U;
    config.filters.require_receiver_group_id = true;
    config.filters.receiver_group_id = 0U;

    sensing::bf_like::BfLikeProcessor processor{config, 20.0e6};
    sensing::IqBlock block;
    block.samples = std::move(samples);
    block.first_sample_index = 0U;
    block.timestamp_ns = 1'000'000'000U;
    block.sample_rate_hz = 20.0e6;
    block.center_frequency_hz = 2.462e9;
    sensing::ProcessingStats stats;
    const auto frames = processor.process(block, stats);
    assert(frames.size() == 1U);
    const auto& frame = frames.front();
    assert(frame.waveform_type == sensing::WaveformType::BeamformingTraining);
    assert(frame.schema == (profile_id == 2U
        ? "alb_bf_like_golay52_sounding_v2"
        : "alb_bf_like_sounding_v1"));
    assert(frame.packet_counter == 0U);
    assert(frame.experiment_id == 1U);
    assert(frame.transmitter_id == 1U);
    assert(frame.feature_shape == std::vector<std::size_t>({8U, 52U}));
    assert(frame.complex_features.size() == 416U);
    assert(frame.numeric_metadata.at("header_crc_valid") == 1.0);
    assert(frame.numeric_metadata.at("frame_fcs_valid") == 1.0);
    assert(frame.numeric_metadata.at("golay_pair_length")
        == (profile_id == 2U ? 52.0 : 0.0));
    assert(frame.text_metadata.at("training_family") == (profile_id == 2U
        ? "golay_complementary_52_subcarrier"
        : "lfsr_bpsk_subcarrier"));
    assert(stats.published == 1U);
    return 0;
}
