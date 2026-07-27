#pragma once

#include "pipeline/waveform_processor.hpp"
#include "waveforms/bf_like/bf_like_parser.hpp"
#include "waveforms/bf_like/bf_ltf_extractor.hpp"
#include "waveforms/wifi_nonht/channel_estimator.hpp"
#include "waveforms/wifi_nonht/data_decoder.hpp"
#include "waveforms/wifi_nonht/data_symbol_extractor.hpp"
#include "waveforms/wifi_nonht/legacy_signal_decoder.hpp"
#include "waveforms/wifi_nonht/packet_detector.hpp"
#include "waveforms/wifi_nonht/synchronizer.hpp"

#include <complex>
#include <cstdint>
#include <vector>

namespace sensing::bf_like {

struct BfLikeFilters {
    bool require_experiment_id{false};
    std::uint32_t experiment_id{0U};
    bool require_transmitter_id{false};
    std::uint16_t transmitter_id{0U};
    bool require_receiver_group_id{false};
    std::uint16_t receiver_group_id{0U};
};

struct BfLikeProcessorConfig {
    std::uint16_t profile_id{1U};
    wifi_nonht::DetectorConfig detector;
    wifi_nonht::SynchronizerConfig synchronizer;
    wifi_nonht::DataDecoderConfig data_decoder;
    std::vector<std::complex<float>> preamble_reference;
    std::vector<std::complex<float>> lltf_frequency_reference;
    BfLikeFilters filters;
    std::uint64_t duplicate_tolerance_samples{512U};
    bool include_bf_data{false};
};

class BfLikeProcessor final : public IWaveformProcessor {
public:
    BfLikeProcessor(BfLikeProcessorConfig config, double sample_rate_hz);

    [[nodiscard]] std::string name() const override;

    std::vector<FeatureFrame> process(
        const IqBlock& block,
        ProcessingStats& stats
    ) override;

    void reset() override;

private:
    [[nodiscard]] bool is_duplicate(std::uint64_t global_detection_offset);
    [[nodiscard]] bool passes_filters(const ParsedBfData& data) const;
    [[nodiscard]] FeatureFrame make_feature_frame(
        const IqBlock& block,
        std::uint64_t global_packet_start,
        const wifi_nonht::Detection& detection,
        const wifi_nonht::SyncResult& sync,
        const wifi_nonht::ChannelEstimate& legacy_channel,
        const ParsedBfSig& sig,
        const ParsedBfData& data,
        const BfLtfResult& bf_ltf,
        const std::vector<std::uint8_t>& bf_data_bytes
    ) const;

    BfLikeProcessorConfig config_;
    wifi_nonht::PacketDetector detector_;
    wifi_nonht::Synchronizer synchronizer_;
    wifi_nonht::ChannelEstimator channel_estimator_;
    wifi_nonht::LegacySignalDecoder legacy_signal_decoder_;
    wifi_nonht::DataSymbolExtractor data_symbol_extractor_;
    wifi_nonht::DataDecoder data_decoder_;
    BfLikeParser parser_;
    BfLtfExtractor bf_ltf_extractor_;
    bool has_last_detection_{false};
    std::uint64_t last_global_detection_{0U};
};

}  // namespace sensing::bf_like
