#pragma once

#include "common/feature_frame.hpp"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <string>

namespace sensing {

inline nlohmann::json feature_frame_to_json(
    const FeatureFrame& frame
) {
    nlohmann::json output;

    output["protocol_version"] =
        frame.protocol_version;

    output["waveform_type"] =
        static_cast<std::uint32_t>(
            frame.waveform_type
        );

    output["profile_id"] =
        frame.profile_id;

    output["transmitter_id"] =
        frame.transmitter_id;

    output["experiment_id"] =
        frame.experiment_id;

    if (!frame.schema.empty()) {
        output["schema"] = frame.schema;
        output["waveform_type_name"] = frame.waveform_type_name;
        output["profile_name"] = frame.profile_name;
        output["session_id"] = frame.session_id;
        output["receiver_group_id"] = frame.receiver_group_id;
        output["tx_timestamp_ns"] = frame.tx_timestamp_ns;
        output["scheduled_tx_time_ns"] = frame.scheduled_tx_time_ns;
        output["feature_name"] = frame.feature_name;
        output["feature_dtype"] = frame.feature_dtype;
        output["feature_shape"] = frame.feature_shape;
        output["feature_flatten_order"] = frame.feature_flatten_order;
        output["feature_count"] = frame.complex_features.size();
        output["valid"] = frame.valid;
        output["error"] = frame.error;
    }

    output["packet_counter"] =
        frame.packet_counter;

    output["sample_offset"] =
        frame.sample_offset;

    output["has_rx_device_time"] =
        frame.has_rx_device_time;

    output["rx_block_start_ticks"] =
        frame.rx_block_start_ticks;

    output["rx_timestamp_ticks"] =
        frame.rx_timestamp_ticks;

    output["rx_tick_rate_hz"] =
        frame.rx_tick_rate_hz;

    output["rx_timestamp_ns"] =
        frame.rx_timestamp_ns;

    output["sample_rate_hz"] =
        frame.sample_rate_hz;

    output["center_frequency_hz"] =
        frame.center_frequency_hz;

    output["snr_db"] =
        frame.snr_db;

    output["cfo_hz"] =
        frame.cfo_hz;

    output["power_dbfs"] =
        frame.power_dbfs;

    output["numeric_metadata"] =
        frame.numeric_metadata;

    output["text_metadata"] =
        frame.text_metadata;

    output["real_features"] =
        frame.real_features;

    nlohmann::json complex_features =
        nlohmann::json::array();

    for (
        const auto& value :
        frame.complex_features
    ) {
        complex_features.push_back({
            {"real", value.real()},
            {"imag", value.imag()},
        });
    }

    output["complex_features"] =
        std::move(complex_features);

    if (!frame.payload.empty()) {
        output["payload"] =
            frame.payload;
    }

    return output;
}

inline std::string feature_frame_to_json_string(
    const FeatureFrame& frame
) {
    return feature_frame_to_json(frame).dump();
}

}  // namespace sensing
