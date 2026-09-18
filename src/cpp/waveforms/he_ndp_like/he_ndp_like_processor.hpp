#pragma once

#include "pipeline/waveform_processor.hpp"
#include "waveforms/wifi_nonht/packet_detector.hpp"
#include "waveforms/wifi_nonht/synchronizer.hpp"

#include <complex>
#include <cstdint>
#include <vector>

namespace sensing::he_ndp_like {

struct Filters {
    bool require_experiment_id{false};
    std::uint32_t experiment_id{0U};
    bool require_transmitter_id{false};
    std::uint16_t transmitter_id{0U};
    bool require_receiver_group_id{false};
    std::uint16_t receiver_group_id{0U};
};

struct ProcessorConfig {
    wifi_nonht::DetectorConfig detector;
    wifi_nonht::SynchronizerConfig synchronizer;
    float minimum_lltf_timing_metric{0.0F};
    float minimum_he_ltf_repetition_metric{0.0F};
    std::vector<std::complex<float>> preamble_reference;
    Filters filters;
    std::uint64_t duplicate_tolerance_samples{1024U};
    bool include_alb_data{false};
    bool log_synchronized_candidates{false};
};

class HeNdpLikeProcessor final : public IWaveformProcessor {
public:
    HeNdpLikeProcessor(ProcessorConfig config, double sample_rate_hz);
    [[nodiscard]] std::string name() const override;
    std::vector<FeatureFrame> process(const IqBlock& block, ProcessingStats& stats) override;
    void reset() override;

private:
    ProcessorConfig config_;
    double sample_rate_hz_;
    wifi_nonht::PacketDetector detector_;
    bool has_last_detection_{false};
    std::uint64_t last_global_detection_{0U};
    bool has_last_packet_counter_{false};
    std::uint32_t last_packet_counter_{0U};
};

class HeNdpLike20Processor final : public IWaveformProcessor {
public:
    HeNdpLike20Processor(ProcessorConfig config, double sample_rate_hz);
    [[nodiscard]] std::string name() const override;
    std::vector<FeatureFrame> process(const IqBlock& block, ProcessingStats& stats) override;
    void reset() override;

private:
    ProcessorConfig config_;
    double sample_rate_hz_;
    wifi_nonht::PacketDetector detector_;
    bool has_last_detection_{false};
    std::uint64_t last_global_detection_{0U};
    bool has_last_packet_counter_{false};
    std::uint32_t last_packet_counter_{0U};
};

}  // namespace sensing::he_ndp_like
