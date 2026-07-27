#include "waveforms/bf_like/bf_like_processor.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

namespace sensing::bf_like {

namespace {

constexpr std::size_t kLegacyPreambleAndSignalSamples = 400U;
constexpr std::size_t kOfdmSymbolSamples = 80U;

wifi_nonht::LegacySignalResult segment_description(
    const std::uint16_t length_bytes,
    const std::size_t number_of_symbols
) {
    wifi_nonht::LegacySignalResult result;
    result.valid = true;
    result.parity_valid = true;
    result.tail_valid = true;
    result.rate_valid = true;
    result.length_valid = true;
    result.length_bytes = length_bytes;
    result.data_rate_mbps = 6;
    result.number_of_data_symbols = number_of_symbols;
    return result;
}

}  // namespace

BfLikeProcessor::BfLikeProcessor(
    BfLikeProcessorConfig config,
    const double sample_rate_hz
)
    : config_(std::move(config)),
      detector_(config_.detector),
      synchronizer_(config_.synchronizer, config_.preamble_reference),
      channel_estimator_(sample_rate_hz, config_.lltf_frequency_reference),
      legacy_signal_decoder_(),
      data_symbol_extractor_(),
      data_decoder_(config_.data_decoder),
      parser_(),
      bf_ltf_extractor_() {
}

std::string BfLikeProcessor::name() const {
    return "bf_like";
}

std::vector<FeatureFrame> BfLikeProcessor::process(
    const IqBlock& block,
    ProcessingStats& stats
) {
    std::vector<FeatureFrame> frames;
    const auto detections = detector_.detect(block.samples);
    frames.reserve(detections.size());

    for (const auto& detection : detections) {
        ++stats.candidates;
        const std::uint64_t global_detection_offset =
            block.first_sample_index
            + static_cast<std::uint64_t>(detection.sample_offset);
        if (is_duplicate(global_detection_offset)) {
            ++stats.rejected;
            continue;
        }

        const auto sync = synchronizer_.synchronize(block.samples, detection);
        if (!sync.valid) {
            ++stats.rejected;
            continue;
        }
        ++stats.synchronized;

        const auto legacy_channel = channel_estimator_.estimate(block.samples, sync);
        if (!legacy_channel.valid) {
            ++stats.rejected;
            continue;
        }
        const auto lsig = legacy_signal_decoder_.decode(
            block.samples, sync, legacy_channel
        );
        if (!lsig.valid
            || lsig.data_rate_mbps != 6
            || lsig.length_bytes != kLsigVirtualLengthBytes
            || lsig.number_of_data_symbols
                != kBfSigOfdmSymbols + kBfStfOfdmSymbols
                    + kNumBfLtf + kBfDataOfdmSymbols) {
            ++stats.rejected;
            continue;
        }

        const std::size_t sig_start =
            sync.packet_start + kLegacyPreambleAndSignalSamples;
        const auto sig_symbols = data_symbol_extractor_.extract_at(
            block.samples,
            sig_start,
            kBfSigOfdmSymbols,
            legacy_channel,
            true,
            1U
        );
        const auto decoded_sig = data_decoder_.decode(
            sig_symbols,
            segment_description(
                static_cast<std::uint16_t>(kBfSigBytes),
                kBfSigOfdmSymbols
            )
        );
        if (!decoded_sig.valid) {
            ++stats.rejected;
            continue;
        }
        const auto sig = parser_.parse_sig(decoded_sig.psdu_bytes);
        if (!sig.valid || sig.profile_id != config_.profile_id) {
            ++stats.rejected;
            continue;
        }

        const std::size_t bf_stf_start =
            sig_start + kBfSigOfdmSymbols * kOfdmSymbolSamples;
        const std::size_t bf_ltf_start =
            bf_stf_start + kBfStfOfdmSymbols * kOfdmSymbolSamples;
        const auto bf_ltf = bf_ltf_extractor_.extract(
            block.samples,
            bf_ltf_start,
            sig.profile_id,
            sig.training_sequence_id,
            legacy_channel.used_subcarrier_csi,
            sig.num_bf_ltf
        );
        if (!bf_ltf.valid) {
            ++stats.rejected;
            continue;
        }

        const std::size_t data_start =
            bf_ltf_start + kNumBfLtf * kOfdmSymbolSamples;
        const auto data_symbols = data_symbol_extractor_.extract_at(
            block.samples,
            data_start,
            kBfDataOfdmSymbols,
            legacy_channel,
            true,
            1U
        );
        const auto decoded_data = data_decoder_.decode(
            data_symbols,
            segment_description(
                static_cast<std::uint16_t>(kBfDataBytes),
                kBfDataOfdmSymbols
            )
        );
        if (!decoded_data.valid) {
            ++stats.rejected;
            continue;
        }
        ++stats.decoded;

        const auto data = parser_.parse_data(decoded_data.psdu_bytes);
        if (!data.valid
            || (data.flags & 0xFFU) != sig.flags
            || data.num_bf_ltf != sig.num_bf_ltf
            || data.training_sequence_id != sig.training_sequence_id
            || data.num_tx_antennas != sig.num_tx_antennas
            || data.num_spatial_streams != sig.num_spatial_streams
            || !passes_filters(data)) {
            ++stats.rejected;
            continue;
        }

        const std::uint64_t global_packet_start =
            block.first_sample_index
            + static_cast<std::uint64_t>(sync.packet_start);
        frames.push_back(make_feature_frame(
            block,
            global_packet_start,
            detection,
            sync,
            legacy_channel,
            sig,
            data,
            bf_ltf,
            decoded_data.psdu_bytes
        ));
        has_last_detection_ = true;
        last_global_detection_ = global_detection_offset;
        ++stats.published;
    }
    return frames;
}

void BfLikeProcessor::reset() {
    has_last_detection_ = false;
    last_global_detection_ = 0U;
}

bool BfLikeProcessor::is_duplicate(const std::uint64_t global_detection_offset) {
    if (!has_last_detection_) {
        return false;
    }
    return
        global_detection_offset
        <= last_global_detection_ + config_.duplicate_tolerance_samples;
}

bool BfLikeProcessor::passes_filters(const ParsedBfData& data) const {
    const auto& filters = config_.filters;
    if (filters.require_experiment_id
        && data.experiment_id != filters.experiment_id) {
        return false;
    }
    if (filters.require_transmitter_id
        && data.transmitter_id != filters.transmitter_id) {
        return false;
    }
    if (filters.require_receiver_group_id
        && data.receiver_group_id != filters.receiver_group_id) {
        return false;
    }
    return true;
}

FeatureFrame BfLikeProcessor::make_feature_frame(
    const IqBlock& block,
    const std::uint64_t global_packet_start,
    const wifi_nonht::Detection& detection,
    const wifi_nonht::SyncResult& sync,
    const wifi_nonht::ChannelEstimate& legacy_channel,
    const ParsedBfSig& sig,
    const ParsedBfData& data,
    const BfLtfResult& bf_ltf,
    const std::vector<std::uint8_t>& bf_data_bytes
) const {
    FeatureFrame frame;
    frame.waveform_type = WaveformType::BeamformingTraining;
    frame.protocol_version = data.protocol_version;
    frame.profile_id = config_.profile_id;
    frame.transmitter_id = data.transmitter_id;
    frame.experiment_id = data.experiment_id;
    frame.session_id = data.session_id;
    frame.receiver_group_id = data.receiver_group_id;
    frame.packet_counter = data.packet_counter;
    frame.sample_offset = global_packet_start;
    frame.sample_rate_hz = block.sample_rate_hz;
    frame.center_frequency_hz = block.center_frequency_hz;
    frame.tx_timestamp_ns = data.tx_timestamp_ns;
    frame.scheduled_tx_time_ns = data.scheduled_tx_time_ns;
    const std::uint64_t relative_samples =
        global_packet_start - block.first_sample_index;
    if (block.has_timestamp) {
        frame.has_rx_device_time = true;
        frame.rx_block_start_ticks = block.timestamp_ticks;
        frame.rx_timestamp_ticks =
            block.timestamp_ticks + relative_samples;
        frame.rx_tick_rate_hz = static_cast<std::uint64_t>(
            std::llround(block.sample_rate_hz)
        );
        const auto relative_ns = static_cast<std::uint64_t>(
            static_cast<double>(relative_samples) / block.sample_rate_hz * 1.0e9
        );
        frame.rx_timestamp_ns = block.timestamp_ns + relative_ns;
    } else {
        frame.rx_timestamp_ns = static_cast<std::uint64_t>(
            static_cast<double>(global_packet_start) / block.sample_rate_hz * 1.0e9
        );
    }
    frame.snr_db = bf_ltf.snr_db;
    frame.cfo_hz = detection.coarse_cfo_hz + legacy_channel.fine_cfo_hz;
    frame.power_dbfs = 10.0F * std::log10(std::max(detection.power, 1.0e-20F));

    const bool golay52 = sig.profile_id == kGolay52ProfileId;
    frame.schema = golay52
        ? "alb_bf_like_golay52_sounding_v2"
        : "alb_bf_like_sounding_v1";
    frame.waveform_type_name = "bf_like";
    frame.profile_name = golay52
        ? "alb_bf_like_golay52_siso_20mhz_v2"
        : "alb_bf_like_siso_20mhz_v1";
    frame.feature_name = "bf_ltf_csi";
    frame.feature_dtype = "complex64";
    frame.feature_shape = {kNumBfLtf, kActiveSubcarriers};
    frame.feature_flatten_order = "C";
    frame.valid = true;

    frame.numeric_metadata["burst_id"] = static_cast<double>(data.burst_id);
    frame.numeric_metadata["sounding_index"] =
        static_cast<double>(data.sounding_index);
    frame.numeric_metadata["beam_id"] = static_cast<double>(data.beam_id);
    frame.numeric_metadata["codebook_id"] = static_cast<double>(data.codebook_id);
    frame.numeric_metadata["antenna_mask"] =
        static_cast<double>(data.antenna_mask);
    frame.numeric_metadata["num_tx_antennas"] =
        static_cast<double>(data.num_tx_antennas);
    frame.numeric_metadata["num_rx_antennas_expected"] =
        static_cast<double>(sig.num_rx_antennas_expected);
    frame.numeric_metadata["num_spatial_streams"] =
        static_cast<double>(data.num_spatial_streams);
    frame.numeric_metadata["num_bf_ltf"] = static_cast<double>(data.num_bf_ltf);
    frame.numeric_metadata["training_sequence_id"] =
        static_cast<double>(data.training_sequence_id);
    frame.numeric_metadata["training_seed"] =
        static_cast<double>(data.training_seed);
    frame.numeric_metadata["bandwidth_hz"] =
        static_cast<double>(data.bandwidth_hz);
    frame.numeric_metadata["tx_gain_db"] =
        static_cast<double>(data.tx_gain_db_x100) / 100.0;
    frame.numeric_metadata["tx_channel"] = static_cast<double>(data.tx_channel);
    frame.numeric_metadata["tx_antenna_id"] =
        static_cast<double>(data.tx_antenna_id);
    frame.numeric_metadata["frame_period_us"] =
        static_cast<double>(data.frame_period_us);
    /* L-STF start through the end of BF-DATA; guards are not processing input. */
    frame.numeric_metadata["packet_duration_samples"] = 4640.0;
    frame.numeric_metadata["header_crc_valid"] = data.header_crc_valid ? 1.0 : 0.0;
    frame.numeric_metadata["frame_fcs_valid"] = data.frame_fcs_valid ? 1.0 : 0.0;
    frame.numeric_metadata["stf_metric"] = static_cast<double>(detection.metric);
    frame.numeric_metadata["preamble_metric"] =
        static_cast<double>(sync.preamble_metric);
    frame.numeric_metadata["coarse_cfo_hz"] =
        static_cast<double>(detection.coarse_cfo_hz);
    frame.numeric_metadata["fine_cfo_hz"] =
        static_cast<double>(legacy_channel.fine_cfo_hz);
    frame.numeric_metadata["bf_ltf_signal_power"] =
        static_cast<double>(bf_ltf.signal_power);
    frame.numeric_metadata["bf_ltf_noise_power"] =
        static_cast<double>(bf_ltf.noise_power);
    frame.numeric_metadata["bf_ltf_common_phase_aligned"] = 1.0;
    frame.numeric_metadata["golay_pair_length"] = golay52 ? 52.0 : 0.0;
    frame.numeric_metadata["golay_pair_repetitions"] = golay52 ? 4.0 : 0.0;
    frame.text_metadata["magic"] = "ALBBFLK1";
    frame.text_metadata["bf_sig_magic"] = "ABFS";
    frame.text_metadata["training_family"] = golay52
        ? "golay_complementary_52_subcarrier"
        : "lfsr_bpsk_subcarrier";
    frame.complex_features = bf_ltf.csi;
    if (config_.include_bf_data) {
        frame.payload = bf_data_bytes;
    }
    return frame;
}

}  // namespace sensing::bf_like
