#include "waveforms/bf_like/bf_like_parser.hpp"
#include "waveforms/wifi_nonht/wifi_fcs.hpp"

#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <span>
#include <type_traits>
#include <vector>

namespace {

template<typename Integer>
void write_little_endian(
    std::span<std::uint8_t> bytes,
    const std::size_t offset,
    const Integer value
) {
    using Unsigned = std::make_unsigned_t<Integer>;
    const auto unsigned_value = static_cast<Unsigned>(value);
    for (std::size_t index = 0U; index < sizeof(Integer); ++index) {
        bytes[offset + index] = static_cast<std::uint8_t>(
            unsigned_value >> static_cast<unsigned int>(8U * index)
        );
    }
}

}  // namespace

int main() {
    sensing::bf_like::BfLikeParser parser;

    const std::array<std::uint8_t,16> sig = {
        'A','B','F','S', 1U,1U,1U,0U, 1U,1U,1U,8U, 1U,0U,108U,0U
    };
    const auto parsed_sig = parser.parse_sig(sig);
    assert(parsed_sig.valid);
    assert(parsed_sig.num_bf_ltf == 8U);
    assert(parsed_sig.bf_data_length_bytes == 108U);

    const std::array<std::uint8_t,16> golay_sig = {
        'A','B','F','S', 1U,2U,1U,0U, 1U,1U,1U,8U, 1U,82U,108U,0U
    };
    const auto parsed_golay_sig = parser.parse_sig(golay_sig);
    assert(parsed_golay_sig.valid);
    assert(parsed_golay_sig.profile_id == 2U);
    assert(parsed_golay_sig.training_sequence_id == 0x5201U);

    auto invalid_golay_sig = golay_sig;
    invalid_golay_sig[12U] = 1U;
    invalid_golay_sig[13U] = 0U;
    assert(!parser.parse_sig(invalid_golay_sig).valid);

    std::vector<std::uint8_t> data(108U, 0U);
    const std::array<std::uint8_t,8> magic = {
        'A','L','B','B','F','L','K','1'
    };
    for (std::size_t index = 0U; index < magic.size(); ++index) {
        data[index] = magic[index];
    }
    data[8U] = 1U;
    data[9U] = 1U;
    write_little_endian<std::uint16_t>(data, 10U, 108U);
    write_little_endian<std::uint32_t>(data, 16U, 0x10203040U);
    write_little_endian<std::uint32_t>(data, 20U, 0x50607080U);
    write_little_endian<std::uint16_t>(data, 24U, 0x1234U);
    write_little_endian<std::uint16_t>(data, 26U, 0x5678U);
    write_little_endian<std::uint64_t>(data, 28U, 0x0102030405060708ULL);
    data[48U] = 1U;
    data[49U] = 1U;
    data[50U] = 8U;
    write_little_endian<std::uint16_t>(data, 52U, 1U);
    write_little_endian<std::uint32_t>(
        data,
        100U,
        sensing::wifi_nonht::calculate_wifi_crc32(
            std::span<const std::uint8_t>{data}.first(100U)
        )
    );
    write_little_endian<std::uint32_t>(
        data,
        104U,
        sensing::wifi_nonht::calculate_wifi_crc32(
            std::span<const std::uint8_t>{data}.first(104U)
        )
    );

    const auto parsed_data = parser.parse_data(data);
    assert(parsed_data.valid);
    assert(parsed_data.header_crc_valid);
    assert(parsed_data.frame_fcs_valid);
    assert(parsed_data.experiment_id == 0x10203040U);
    assert(parsed_data.session_id == 0x50607080U);
    assert(parsed_data.transmitter_id == 0x1234U);
    assert(parsed_data.receiver_group_id == 0x5678U);
    assert(parsed_data.packet_counter == 0x0102030405060708ULL);

    data[42U] ^= 1U;
    const auto corrupted = parser.parse_data(data);
    assert(!corrupted.valid);
    assert(!corrupted.header_crc_valid);
    return 0;
}
