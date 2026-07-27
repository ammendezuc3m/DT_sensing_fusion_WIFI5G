#include "waveforms/bf_like/bf_like_parser.hpp"
#include "waveforms/bf_like/bf_ltf_extractor.hpp"
#include "waveforms/wifi_nonht/channel_estimator.hpp"
#include "waveforms/wifi_nonht/data_decoder.hpp"
#include "waveforms/wifi_nonht/data_symbol_extractor.hpp"
#include "waveforms/wifi_nonht/legacy_signal_decoder.hpp"
#include "waveforms/wifi_nonht/synchronizer.hpp"

#include <algorithm>
#include <array>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <span>
#include <string>
#include <vector>

namespace {

constexpr std::size_t kWindowPrefix = 256U;
constexpr std::size_t kWindowSamples = 5500U;
constexpr std::size_t kLegacyPreambleAndSignal = 400U;
constexpr std::size_t kSymbolSamples = 80U;

std::vector<std::complex<float>> read_cf32(
    const std::string& path,
    const std::size_t count
) {
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        throw std::runtime_error("cannot open CF32 reference: " + path);
    }
    std::vector<std::complex<float>> values(count);
    input.read(
        reinterpret_cast<char*>(values.data()),
        static_cast<std::streamsize>(count * sizeof(std::complex<float>))
    );
    if (!input) {
        throw std::runtime_error("short CF32 reference: " + path);
    }
    return values;
}

std::vector<std::complex<float>> read_sc16_window(
    const std::string& path,
    const std::uint64_t first_sample,
    const std::size_t count
) {
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        throw std::runtime_error("cannot open SC16 capture: " + path);
    }
    input.seekg(
        static_cast<std::streamoff>(first_sample * 4U),
        std::ios::beg
    );
    std::vector<std::int16_t> interleaved(count * 2U);
    input.read(
        reinterpret_cast<char*>(interleaved.data()),
        static_cast<std::streamsize>(interleaved.size() * sizeof(std::int16_t))
    );
    if (!input) {
        throw std::runtime_error("short SC16 window");
    }
    std::vector<std::complex<float>> values(count);
    constexpr float scale = 1.0F / 32768.0F;
    for (std::size_t index = 0U; index < count; ++index) {
        values[index] = {
            static_cast<float>(interleaved[2U * index]) * scale,
            static_cast<float>(interleaved[2U * index + 1U]) * scale
        };
    }
    return values;
}

sensing::wifi_nonht::LegacySignalResult segment(
    const std::uint16_t bytes,
    const std::size_t symbols
) {
    sensing::wifi_nonht::LegacySignalResult result;
    result.valid = true;
    result.parity_valid = true;
    result.tail_valid = true;
    result.rate_valid = true;
    result.length_valid = true;
    result.length_bytes = bytes;
    result.data_rate_mbps = 6;
    result.number_of_data_symbols = symbols;
    return result;
}

struct Attempt {
    int delta{0};
    bool channel{false};
    bool lsig{false};
    bool sig_decode{false};
    bool sig_parse{false};
    bool ltf{false};
    float ltf_snr_db{0.0F};
    bool data_decode{false};
    bool data_crc{false};
    std::uint64_t packet_counter{0U};

    [[nodiscard]] int score() const {
        return static_cast<int>(channel)
            + static_cast<int>(lsig)
            + static_cast<int>(sig_decode)
            + static_cast<int>(sig_parse)
            + static_cast<int>(ltf)
            + static_cast<int>(data_decode)
            + 2 * static_cast<int>(data_crc);
    }
};

Attempt decode_at(
    const std::span<const std::complex<float>> samples,
    const std::size_t packet_start,
    const int delta,
    sensing::wifi_nonht::ChannelEstimator& channel_estimator
) {
    Attempt attempt;
    attempt.delta = delta;

    sensing::wifi_nonht::SyncResult sync;
    sync.valid = true;
    sync.packet_start = packet_start;
    sync.lltf_start = packet_start + 160U;

    const auto channel = channel_estimator.estimate(samples, sync);
    attempt.channel = channel.valid;
    if (!channel.valid) {
        return attempt;
    }

    sensing::wifi_nonht::LegacySignalDecoder lsig_decoder;
    const auto lsig = lsig_decoder.decode(samples, sync, channel);
    attempt.lsig = lsig.valid
        && lsig.data_rate_mbps == 6
        && lsig.length_bytes == sensing::bf_like::kLsigVirtualLengthBytes;

    sensing::wifi_nonht::DataSymbolExtractor extractor;
    sensing::wifi_nonht::DataDecoder decoder;
    sensing::bf_like::BfLikeParser parser;

    const std::size_t sig_start = packet_start + kLegacyPreambleAndSignal;
    const auto sig_symbols = extractor.extract_at(
        samples,
        sig_start,
        sensing::bf_like::kBfSigOfdmSymbols,
        channel,
        true,
        1U
    );
    const auto decoded_sig = decoder.decode(
        sig_symbols,
        segment(
            static_cast<std::uint16_t>(sensing::bf_like::kBfSigBytes),
            sensing::bf_like::kBfSigOfdmSymbols
        )
    );
    attempt.sig_decode = decoded_sig.valid;
    const auto sig = parser.parse_sig(decoded_sig.psdu_bytes);
    attempt.sig_parse = sig.valid
        && sig.profile_id == sensing::bf_like::kGolay52ProfileId
        && sig.training_sequence_id
            == sensing::bf_like::kGolay52TrainingSequenceId;

    const std::size_t bf_ltf_start = sig_start
        + (sensing::bf_like::kBfSigOfdmSymbols + 1U) * kSymbolSamples;
    sensing::bf_like::BfLtfExtractor ltf_extractor;
    const auto ltf = ltf_extractor.extract(
        samples,
        bf_ltf_start,
        sensing::bf_like::kGolay52ProfileId,
        sensing::bf_like::kGolay52TrainingSequenceId,
        channel.used_subcarrier_csi,
        sensing::bf_like::kNumBfLtf
    );
    attempt.ltf = ltf.valid;
    attempt.ltf_snr_db = ltf.snr_db;

    const std::size_t data_start = bf_ltf_start
        + sensing::bf_like::kNumBfLtf * kSymbolSamples;
    const auto data_symbols = extractor.extract_at(
        samples,
        data_start,
        sensing::bf_like::kBfDataOfdmSymbols,
        channel,
        true,
        1U
    );
    const auto decoded_data = decoder.decode(
        data_symbols,
        segment(
            static_cast<std::uint16_t>(sensing::bf_like::kBfDataBytes),
            sensing::bf_like::kBfDataOfdmSymbols
        )
    );
    attempt.data_decode = decoded_data.valid;
    const auto data = parser.parse_data(decoded_data.psdu_bytes);
    attempt.data_crc = data.valid
        && data.header_crc_valid
        && data.frame_fcs_valid;
    attempt.packet_counter = data.packet_counter;
    return attempt;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 5) {
        std::cerr
            << "usage: forced_timing_decode CAPTURE.sc16 LLTF.cf32 "
            << "EXPECTED_SAMPLE COUNTER\n";
        return 2;
    }

    const std::string capture_path = argv[1];
    const std::string lltf_path = argv[2];
    const auto expected = std::strtoull(argv[3], nullptr, 0);
    const auto expected_counter = std::strtoull(argv[4], nullptr, 0);
    if (expected < kWindowPrefix) {
        return 2;
    }

    auto samples = read_sc16_window(
        capture_path,
        expected - kWindowPrefix,
        kWindowSamples
    );
    auto lltf = read_cf32(lltf_path, 64U);
    sensing::wifi_nonht::ChannelEstimator channel_estimator{20.0e6, lltf};

    Attempt best;
    best.delta = -128;
    for (int delta = -96; delta <= 96; ++delta) {
        const auto packet_start = static_cast<std::size_t>(
            static_cast<int>(kWindowPrefix) + delta
        );
        const auto attempt = decode_at(
            samples,
            packet_start,
            delta,
            channel_estimator
        );
        if (attempt.score() > best.score()
            || (attempt.score() == best.score()
                && attempt.ltf_snr_db > best.ltf_snr_db)) {
            best = attempt;
        }
        if (attempt.data_crc
            && attempt.packet_counter == expected_counter) {
            best = attempt;
            break;
        }
    }

    std::cout
        << "expected_counter=" << expected_counter
        << " expected_sample=" << expected
        << " best_delta=" << best.delta
        << " channel=" << best.channel
        << " lsig=" << best.lsig
        << " sig_decode=" << best.sig_decode
        << " sig_parse=" << best.sig_parse
        << " ltf=" << best.ltf
        << " ltf_snr_db=" << best.ltf_snr_db
        << " data_decode=" << best.data_decode
        << " data_crc=" << best.data_crc
        << " decoded_counter=" << best.packet_counter
        << '\n';

    return best.data_crc && best.packet_counter == expected_counter ? 0 : 1;
}
