#include "io/feature_jsonl_writer.hpp"

#include <nlohmann/json.hpp>

#include <complex>
#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <vector>

namespace sensing::io {

FeatureJsonlWriter::FeatureJsonlWriter(
    const std::filesystem::path& path,
    const bool asynchronous
) : asynchronous_(asynchronous) {
    if (
        path.has_parent_path()
        && !path.parent_path().empty()
    ) {
        std::filesystem::create_directories(
            path.parent_path()
        );
    }

    output_.open(path);

    if (!output_) {
        throw std::runtime_error(
            "No se pudo crear el fichero JSONL: "
            + path.string()
        );
    }

    if (asynchronous_) {
        writer_thread_ = std::thread{
            &FeatureJsonlWriter::writer_loop,
            this
        };
    }
}

FeatureJsonlWriter::~FeatureJsonlWriter() {
    try {
        close();
    } catch (...) {
    }
}

void FeatureJsonlWriter::write(
    const FeatureFrame& frame
) {
    nlohmann::json object;

    object["protocol_version"] =
        frame.protocol_version;

    object["waveform_type"] =
        static_cast<std::uint8_t>(
            frame.waveform_type
        );

    object["profile_id"] =
        frame.profile_id;

    object["transmitter_id"] =
        frame.transmitter_id;

    object["experiment_id"] =
        frame.experiment_id;

    if (!frame.schema.empty()) {
        object["schema"] = frame.schema;
        object["waveform_type_name"] = frame.waveform_type_name;
        object["profile_name"] = frame.profile_name;
        object["session_id"] = frame.session_id;
        object["receiver_group_id"] = frame.receiver_group_id;
        object["tx_timestamp_ns"] = frame.tx_timestamp_ns;
        object["scheduled_tx_time_ns"] = frame.scheduled_tx_time_ns;
        object["feature_name"] = frame.feature_name;
        object["feature_dtype"] = frame.feature_dtype;
        object["feature_shape"] = frame.feature_shape;
        object["feature_flatten_order"] = frame.feature_flatten_order;
        object["feature_count"] = frame.complex_features.size();
        object["valid"] = frame.valid;
        object["error"] = frame.error;
    }

    object["packet_counter"] =
        frame.packet_counter;

    object["sample_offset"] =
        frame.sample_offset;

    object["has_rx_device_time"] =
        frame.has_rx_device_time;

    object["rx_block_start_ticks"] =
        frame.rx_block_start_ticks;

    object["rx_timestamp_ticks"] =
        frame.rx_timestamp_ticks;

    object["rx_tick_rate_hz"] =
        frame.rx_tick_rate_hz;

    object["rx_timestamp_ns"] =
        frame.rx_timestamp_ns;

    object["sample_rate_hz"] =
        frame.sample_rate_hz;

    object["center_frequency_hz"] =
        frame.center_frequency_hz;

    object["snr_db"] =
        frame.snr_db;

    object["cfo_hz"] =
        frame.cfo_hz;

    object["power_dbfs"] =
        frame.power_dbfs;

    object["numeric_metadata"] =
        frame.numeric_metadata;

    object["text_metadata"] =
        frame.text_metadata;

    nlohmann::json complex_features =
        nlohmann::json::array();

    for (const auto& value :
         frame.complex_features) {

        complex_features.push_back({
            {"real", value.real()},
            {"imag", value.imag()}
        });
    }

    object["complex_features"] =
        std::move(complex_features);

    object["real_features"] =
        frame.real_features;

    object["payload"] =
        frame.payload;

    std::string line = object.dump();
    line.push_back('\n');

    if (asynchronous_) {
        std::lock_guard lock{mutex_};
        if (writer_error_) {
            std::rethrow_exception(writer_error_);
        }
        if (closing_) {
            throw std::logic_error(
                "FeatureJsonlWriter cerrado"
            );
        }
        pending_.push_back(std::move(line));
        condition_.notify_one();
        return;
    }

    output_ << line;
    output_.flush();

    if (!output_) {
        throw std::runtime_error(
            "Error escribiendo FeatureFrame"
        );
    }
}

void FeatureJsonlWriter::writer_loop() {
    try {
        while (true) {
            std::string line;
            {
                std::unique_lock lock{mutex_};
                condition_.wait(lock, [&] {
                    return closing_ || !pending_.empty();
                });
                if (pending_.empty()) {
                    break;
                }
                line = std::move(pending_.front());
                pending_.pop_front();
            }

            output_ << line;
            output_.flush();
            if (!output_) {
                throw std::runtime_error(
                    "Error escribiendo FeatureFrame"
                );
            }
        }
    } catch (...) {
        std::lock_guard lock{mutex_};
        writer_error_ = std::current_exception();
    }
}

void FeatureJsonlWriter::close() {
    if (closed_) {
        return;
    }

    if (asynchronous_) {
        {
            std::lock_guard lock{mutex_};
            closing_ = true;
        }
        condition_.notify_one();
        if (writer_thread_.joinable()) {
            writer_thread_.join();
        }
    }

    output_.flush();
    closed_ = true;

    if (writer_error_) {
        std::rethrow_exception(writer_error_);
    }
    if (!output_) {
        throw std::runtime_error(
            "Error cerrando FeatureJsonlWriter"
        );
    }
}

}  // namespace sensing::io
