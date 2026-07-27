#include "waveforms/bf_like/bf_like_parser.hpp"

#include "waveforms/wifi_nonht/wifi_fcs.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace sensing::bf_like {

namespace {

constexpr std::array<std::uint8_t,4> kSigMagic = {
    'A', 'B', 'F', 'S'
};
constexpr std::array<std::uint8_t,8> kDataMagic = {
    'A', 'L', 'B', 'B', 'F', 'L', 'K', '1'
};

template<typename Integer>
Integer read_little_endian(
    const std::span<const std::uint8_t> bytes,
    const std::size_t offset
) {
    using Unsigned = std::make_unsigned_t<Integer>;
    Unsigned result = 0U;
    for (std::size_t index = 0U;
         index < sizeof(Integer);
         ++index) {
        result |= static_cast<Unsigned>(bytes[offset + index])
            << static_cast<unsigned int>(8U * index);
    }
    return static_cast<Integer>(result);
}

}  // namespace

ParsedBfSig BfLikeParser::parse_sig(
    const std::span<const std::uint8_t> bytes
) const {
    ParsedBfSig result;
    if (bytes.size() != kBfSigBytes
        || !std::equal(kSigMagic.begin(), kSigMagic.end(), bytes.begin())) {
        return result;
    }
    result.protocol_version = bytes[4U];
    result.profile_id = bytes[5U];
    result.frame_type = bytes[6U];
    result.flags = bytes[7U];
    result.num_tx_antennas = bytes[8U];
    result.num_rx_antennas_expected = bytes[9U];
    result.num_spatial_streams = bytes[10U];
    result.num_bf_ltf = bytes[11U];
    result.training_sequence_id =
        read_little_endian<std::uint16_t>(bytes, 12U);
    result.bf_data_length_bytes =
        read_little_endian<std::uint16_t>(bytes, 14U);
    result.valid =
        result.protocol_version == 1U
        && (result.profile_id == kLfsrProfileId
            || result.profile_id == kGolay52ProfileId)
        && result.frame_type == 1U
        && result.num_tx_antennas == 1U
        && result.num_rx_antennas_expected == 1U
        && result.num_spatial_streams == 1U
        && result.num_bf_ltf == kNumBfLtf
        && result.training_sequence_id != 0U
        && (result.profile_id != kGolay52ProfileId
            || result.training_sequence_id == kGolay52TrainingSequenceId)
        && result.bf_data_length_bytes == kBfDataBytes;
    return result;
}

ParsedBfData BfLikeParser::parse_data(
    const std::span<const std::uint8_t> bytes
) const {
    ParsedBfData result;
    if (bytes.size() != kBfDataBytes) {
        result.error = "bf_data_length";
        return result;
    }
    if (!std::equal(kDataMagic.begin(), kDataMagic.end(), bytes.begin())) {
        result.error = "bf_data_magic";
        return result;
    }

    result.protocol_version = bytes[8U];
    result.frame_type = bytes[9U];
    result.header_length_bytes =
        read_little_endian<std::uint16_t>(bytes, 10U);
    result.flags = read_little_endian<std::uint32_t>(bytes, 12U);
    result.experiment_id = read_little_endian<std::uint32_t>(bytes, 16U);
    result.session_id = read_little_endian<std::uint32_t>(bytes, 20U);
    result.transmitter_id = read_little_endian<std::uint16_t>(bytes, 24U);
    result.receiver_group_id = read_little_endian<std::uint16_t>(bytes, 26U);
    result.packet_counter = read_little_endian<std::uint64_t>(bytes, 28U);
    result.burst_id = read_little_endian<std::uint32_t>(bytes, 36U);
    result.sounding_index = read_little_endian<std::uint16_t>(bytes, 40U);
    result.beam_id = read_little_endian<std::uint16_t>(bytes, 42U);
    result.codebook_id = read_little_endian<std::uint16_t>(bytes, 44U);
    result.antenna_mask = read_little_endian<std::uint16_t>(bytes, 46U);
    result.num_tx_antennas = bytes[48U];
    result.num_spatial_streams = bytes[49U];
    result.num_bf_ltf = bytes[50U];
    result.training_sequence_id =
        read_little_endian<std::uint16_t>(bytes, 52U);
    result.training_seed = read_little_endian<std::uint32_t>(bytes, 56U);
    result.center_frequency_hz = read_little_endian<std::uint64_t>(bytes, 60U);
    result.sample_rate_hz = read_little_endian<std::uint32_t>(bytes, 68U);
    result.bandwidth_hz = read_little_endian<std::uint32_t>(bytes, 72U);
    result.tx_gain_db_x100 = read_little_endian<std::int16_t>(bytes, 76U);
    result.tx_channel = bytes[78U];
    result.tx_antenna_id = bytes[79U];
    result.frame_period_us = read_little_endian<std::uint32_t>(bytes, 80U);
    result.tx_timestamp_ns = read_little_endian<std::uint64_t>(bytes, 84U);
    result.scheduled_tx_time_ns = read_little_endian<std::uint64_t>(bytes, 92U);
    result.header_crc32 = read_little_endian<std::uint32_t>(bytes, 100U);
    result.frame_fcs32 = read_little_endian<std::uint32_t>(bytes, 104U);

    result.header_crc_valid =
        wifi_nonht::calculate_wifi_crc32(bytes.first(100U))
        == result.header_crc32;
    result.frame_fcs_valid =
        wifi_nonht::calculate_wifi_crc32(bytes.first(104U))
        == result.frame_fcs32;

    if (result.protocol_version != 1U) {
        result.error = "protocol_version";
    } else if (result.frame_type != 1U) {
        result.error = "frame_type";
    } else if (result.header_length_bytes != kBfDataBytes) {
        result.error = "header_length";
    } else if (!result.header_crc_valid) {
        result.error = "header_crc32";
    } else if (!result.frame_fcs_valid) {
        result.error = "frame_fcs32";
    } else if (result.num_tx_antennas != 1U
               || result.num_spatial_streams != 1U
               || result.num_bf_ltf != kNumBfLtf
               || result.training_sequence_id == 0U) {
        result.error = "profile_parameters";
    } else {
        result.valid = true;
    }
    return result;
}

}  // namespace sensing::bf_like
