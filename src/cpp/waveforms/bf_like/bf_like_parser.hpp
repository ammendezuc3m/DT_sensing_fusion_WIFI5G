#pragma once

#include <array>
#include <cstdint>
#include <span>
#include <string>

namespace sensing::bf_like {

constexpr std::size_t kBfSigBytes = 16U;
constexpr std::size_t kBfDataBytes = 108U;
constexpr std::size_t kNumBfLtf = 8U;
constexpr std::size_t kActiveSubcarriers = 52U;
constexpr std::size_t kBfSigOfdmSymbols = 7U;
constexpr std::size_t kBfStfOfdmSymbols = 1U;
constexpr std::size_t kBfDataOfdmSymbols = 37U;
constexpr std::uint16_t kLsigVirtualLengthBytes = 154U;
constexpr std::uint8_t kLfsrProfileId = 1U;
constexpr std::uint8_t kGolay52ProfileId = 2U;
constexpr std::uint16_t kGolay52TrainingSequenceId = 0x5201U;

struct ParsedBfSig {
    bool valid{false};
    std::uint8_t protocol_version{0U};
    std::uint8_t profile_id{0U};
    std::uint8_t frame_type{0U};
    std::uint8_t flags{0U};
    std::uint8_t num_tx_antennas{0U};
    std::uint8_t num_rx_antennas_expected{0U};
    std::uint8_t num_spatial_streams{0U};
    std::uint8_t num_bf_ltf{0U};
    std::uint16_t training_sequence_id{0U};
    std::uint16_t bf_data_length_bytes{0U};
};

struct ParsedBfData {
    bool valid{false};
    bool header_crc_valid{false};
    bool frame_fcs_valid{false};
    std::string error;

    std::uint8_t protocol_version{0U};
    std::uint8_t frame_type{0U};
    std::uint16_t header_length_bytes{0U};
    std::uint32_t flags{0U};
    std::uint32_t experiment_id{0U};
    std::uint32_t session_id{0U};
    std::uint16_t transmitter_id{0U};
    std::uint16_t receiver_group_id{0U};
    std::uint64_t packet_counter{0U};
    std::uint32_t burst_id{0U};
    std::uint16_t sounding_index{0U};
    std::uint16_t beam_id{0U};
    std::uint16_t codebook_id{0U};
    std::uint16_t antenna_mask{0U};
    std::uint8_t num_tx_antennas{0U};
    std::uint8_t num_spatial_streams{0U};
    std::uint8_t num_bf_ltf{0U};
    std::uint16_t training_sequence_id{0U};
    std::uint32_t training_seed{0U};
    std::uint64_t center_frequency_hz{0U};
    std::uint32_t sample_rate_hz{0U};
    std::uint32_t bandwidth_hz{0U};
    std::int16_t tx_gain_db_x100{0};
    std::uint8_t tx_channel{0U};
    std::uint8_t tx_antenna_id{0U};
    std::uint32_t frame_period_us{0U};
    std::uint64_t tx_timestamp_ns{0U};
    std::uint64_t scheduled_tx_time_ns{0U};
    std::uint32_t header_crc32{0U};
    std::uint32_t frame_fcs32{0U};
};

class BfLikeParser {
public:
    [[nodiscard]] ParsedBfSig parse_sig(
        std::span<const std::uint8_t> bytes
    ) const;

    [[nodiscard]] ParsedBfData parse_data(
        std::span<const std::uint8_t> bytes
    ) const;
};

}  // namespace sensing::bf_like
