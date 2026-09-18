#include "waveforms/he_ndp_like/he_ndp_like_processor.hpp"

#include "waveforms/wifi_nonht/wifi_fcs.hpp"

#include <fftw3.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <iostream>
#include <numbers>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace sensing::he_ndp_like {
namespace {

constexpr std::size_t kFft = 256U;
constexpr std::size_t kGi = 64U;
constexpr std::size_t kSymbol = 320U;
constexpr std::size_t kHeLtfStart = 1440U;
constexpr std::size_t kNumHeLtf = 8U;
constexpr std::size_t kUsedTones = 242U;
constexpr std::size_t kDataStart = 4000U;
constexpr std::size_t kDataSymbols = 4U;
constexpr std::size_t kPacketSamples = 5440U;
constexpr std::size_t kDecodedBits = 242U;
constexpr std::size_t kCodedBits = 484U;
constexpr std::size_t kControlBytes = 27U;
constexpr std::size_t kServiceBits = 16U;
constexpr std::size_t kTailBits = 6U;
constexpr std::size_t kDiversityMultiplier = 123U;
constexpr std::size_t kLegacyLtfStart = 320U;
constexpr std::size_t kLegacyLtfGi = 64U;
constexpr std::size_t kLegacyLtfSymbol = 128U;
constexpr std::size_t kLegacyLtfSamples = 320U;
constexpr std::array<float,8> kLtfPolarity{1,1,1,-1,1,1,1,-1};

constexpr std::array<float,245> kHeLtf = {
    +1,-1,-1,-1,-1,-1,+1,+1,-1,-1,+1,-1,+1,-1,-1,-1,-1,-1,-1,+1,
    +1,+1,+1,-1,+1,-1,+1,+1,-1,-1,-1,-1,-1,+1,+1,-1,-1,+1,-1,+1,
    -1,+1,+1,+1,+1,+1,-1,-1,-1,-1,+1,-1,+1,-1,+1,+1,+1,+1,+1,-1,
    +1,-1,-1,+1,-1,+1,-1,-1,+1,+1,+1,+1,+1,-1,-1,+1,+1,-1,+1,-1,
    +1,+1,+1,+1,+1,+1,-1,-1,-1,-1,+1,-1,+1,-1,-1,-1,-1,-1,-1,-1,
    +1,+1,-1,-1,+1,-1,+1,-1,+1,+1,+1,+1,+1,-1,-1,-1,-1,+1,-1,+1,
    -1,0,0,0,-1,-1,-1,-1,-1,+1,+1,-1,-1,+1,-1,+1,-1,-1,-1,-1,
    -1,-1,+1,-1,+1,+1,-1,+1,-1,+1,+1,+1,+1,+1,+1,+1,-1,-1,+1,+1,
    -1,+1,-1,+1,-1,-1,-1,-1,-1,+1,-1,+1,+1,-1,+1,-1,+1,+1,+1,+1,
    +1,+1,+1,-1,-1,+1,+1,-1,+1,-1,+1,-1,-1,-1,-1,-1,+1,+1,-1,-1,
    +1,-1,+1,-1,-1,-1,-1,-1,-1,+1,-1,+1,+1,-1,+1,-1,+1,+1,-1,-1,
    -1,-1,-1,+1,+1,-1,-1,+1,-1,+1,-1,+1,+1,+1,+1,+1,-1,+1,-1,-1,
    +1,-1,+1,-1,+1
};

struct Parsed {
    bool valid{false};
    std::uint8_t version{0U};
    std::uint32_t experiment_id{0U};
    std::uint32_t session_id{0U};
    std::uint16_t transmitter_id{0U};
    std::uint16_t receiver_group_id{0U};
    std::uint32_t packet_counter{0U};
};

struct HeSyncResult {
    bool valid{false};
    std::size_t packet_start{0U};
    float coarse_cfo_hz{0.0F};
    float repetition_metric{0.0F};
    float timing_metric{0.0F};
};

HeSyncResult synchronize_l_ltf(
    const std::span<const std::complex<float>> samples,
    const wifi_nonht::Detection& detection,
    const wifi_nonht::SynchronizerConfig& config,
    const std::span<const std::complex<float>> preamble,
    const float minimum_timing_metric
) {
    HeSyncResult result;
    if (samples.size() < kPacketSamples || preamble.size() < 640U) {
        return result;
    }

    const std::size_t search_start = detection.sample_offset > config.search_before
        ? detection.sample_offset - config.search_before : 0U;
    const std::size_t search_end = std::min(
        samples.size() - kPacketSamples,
        detection.sample_offset + config.search_after);
    if (search_start > search_end) {
        return result;
    }

    // The two 3.2 us legacy L-LTF symbols see the same unknown channel.
    // Their normalized repetition is therefore robust to multipath, unlike
    // matching the complete preamble against a flat-channel reference.
    float best_repetition = 0.0F;
    std::size_t repetition_start = search_start;
    std::complex<float> repetition_correlation{0.0F, 0.0F};
    for (std::size_t candidate = search_start; candidate <= search_end; ++candidate) {
        std::complex<float> correlation{0.0F, 0.0F};
        float first_energy = 0.0F;
        float second_energy = 0.0F;
        const std::size_t first = candidate + kLegacyLtfStart + kLegacyLtfGi;
        const std::size_t second = first + kLegacyLtfSymbol;
        for (std::size_t n = 0; n < kLegacyLtfSymbol; ++n) {
            correlation += samples[second+n] * std::conj(samples[first+n]);
            first_energy += std::norm(samples[first+n]);
            second_energy += std::norm(samples[second+n]);
        }
        const float metric = std::abs(correlation) /
            (std::sqrt(first_energy*second_energy) + 1.0e-20F);
        if (metric > best_repetition) {
            best_repetition = metric;
            repetition_start = candidate;
            repetition_correlation = correlation;
        }
    }
    if (best_repetition < config.minimum_preamble_metric) {
        return result;
    }

    float cfo = std::arg(repetition_correlation)
        * static_cast<float>(config.sample_rate_hz)
        / (2.0F * std::numbers::pi_v<float>
           * static_cast<float>(kLegacyLtfSymbol));
    if (std::abs(cfo) > config.maximum_absolute_coarse_cfo_hz) {
        return result;
    }

    // Repetition alone has a timing plateau. Resolve the exact packet start
    // by correlating only the L-LTF against its known sequence after CFO
    // correction. The repetition metric, not this flat-channel match, is the
    // acceptance criterion.
    const auto lltf_reference = preamble.subspan(kLegacyLtfStart, kLegacyLtfSamples);
    float reference_energy = 0.0F;
    for (const auto value : lltf_reference) reference_energy += std::norm(value);
    float best_timing_metric = 0.0F;
    std::size_t best_start = repetition_start;
    for (std::size_t candidate = search_start; candidate <= search_end; ++candidate) {
        std::complex<float> correlation{0.0F, 0.0F};
        float received_energy = 0.0F;
        for (std::size_t n = 0; n < kLegacyLtfSamples; ++n) {
            const std::size_t relative = kLegacyLtfStart + n;
            const float phase = -2.0F * std::numbers::pi_v<float> * cfo
                * static_cast<float>(relative)
                / static_cast<float>(config.sample_rate_hz);
            const std::complex<float> correction{std::cos(phase), std::sin(phase)};
            const auto value = samples[candidate+relative] * correction;
            correlation += value * std::conj(lltf_reference[n]);
            received_energy += std::norm(value);
        }
        const float metric = std::abs(correlation) /
            (std::sqrt(received_energy*reference_energy) + 1.0e-20F);
        if (metric > best_timing_metric) {
            best_timing_metric = metric;
            best_start = candidate;
        }
    }

    // Re-estimate CFO at the selected timing position.
    std::complex<float> final_correlation{0.0F, 0.0F};
    const std::size_t first = best_start + kLegacyLtfStart + kLegacyLtfGi;
    const std::size_t second = first + kLegacyLtfSymbol;
    for (std::size_t n = 0; n < kLegacyLtfSymbol; ++n) {
        final_correlation += samples[second+n] * std::conj(samples[first+n]);
    }
    cfo = std::arg(final_correlation)
        * static_cast<float>(config.sample_rate_hz)
        / (2.0F * std::numbers::pi_v<float>
           * static_cast<float>(kLegacyLtfSymbol));

    result.valid = std::abs(cfo) <= config.maximum_absolute_coarse_cfo_hz
        && best_timing_metric >= minimum_timing_metric;
    result.packet_start = best_start;
    result.coarse_cfo_hz = cfo;
    result.repetition_metric = best_repetition;
    result.timing_metric = best_timing_metric;
    return result;
}

std::uint16_t read_u16(const std::span<const std::uint8_t> b, const std::size_t p) {
    return static_cast<std::uint16_t>(b[p]) |
        static_cast<std::uint16_t>(static_cast<std::uint16_t>(b[p+1U]) << 8U);
}

std::uint32_t read_u32(const std::span<const std::uint8_t> b, const std::size_t p) {
    return static_cast<std::uint32_t>(b[p]) |
        (static_cast<std::uint32_t>(b[p+1U]) << 8U) |
        (static_cast<std::uint32_t>(b[p+2U]) << 16U) |
        (static_cast<std::uint32_t>(b[p+3U]) << 24U);
}

std::array<std::complex<float>,kFft> fft256(
    const std::array<std::complex<float>,kFft>& input
) {
    std::array<std::complex<float>,kFft> output{};
    auto* in = reinterpret_cast<fftwf_complex*>(
        const_cast<std::complex<float>*>(input.data()));
    auto* out = reinterpret_cast<fftwf_complex*>(output.data());
    const fftwf_plan plan = fftwf_plan_dft_1d(
        static_cast<int>(kFft), in, out, FFTW_FORWARD, FFTW_ESTIMATE);
    if (plan == nullptr) {
        throw std::runtime_error("No se pudo crear FFT HE NDP-like");
    }
    fftwf_execute(plan);
    fftwf_destroy_plan(plan);
    return output;
}

std::size_t fft_index(const int subcarrier) {
    // The 512-point HE frequency index is even. After taking one half of the
    // 2x waveform, it maps to a 256-point bin k/2.
    const int reduced = subcarrier / 2;
    return reduced < 0 ? static_cast<std::size_t>(256 + reduced)
                       : static_cast<std::size_t>(reduced);
}

std::vector<std::pair<int,float>> used_tones() {
    std::vector<std::pair<int,float>> tones;
    tones.reserve(kUsedTones);
    for (std::size_t index = 0; index < kHeLtf.size(); ++index) {
        if (kHeLtf[index] == 0.0F) {
            continue;
        }
        tones.emplace_back(-244 + static_cast<int>(2U * index), kHeLtf[index]);
    }
    return tones;
}

std::vector<std::uint8_t> viterbi_soft(const std::span<const float> soft) {
    constexpr std::size_t states = 64U;
    constexpr float infinity = std::numeric_limits<float>::infinity();
    std::array<float,states> metrics{};
    std::array<float,states> next{};
    metrics.fill(infinity);
    metrics[0] = 0;
    std::vector<std::array<std::uint8_t,states>> predecessor(kDecodedBits);
    std::vector<std::array<std::uint8_t,states>> decision(kDecodedBits);
    const auto parity = [](const std::uint8_t value) {
        return static_cast<std::uint8_t>(__builtin_parity(static_cast<unsigned int>(value)));
    };
    for (std::size_t time = 0; time < kDecodedBits; ++time) {
        next.fill(infinity);
        for (std::size_t state = 0; state < states; ++state) {
            if (!std::isfinite(metrics[state])) continue;
            for (std::uint8_t bit = 0U; bit <= 1U; ++bit) {
                const auto reg = static_cast<std::uint8_t>(((bit << 6U) | state) & 0x7FU);
                const float expected0 = parity(reg & 0133) != 0U ? 1.0F : -1.0F;
                const float expected1 = parity(reg & 0171) != 0U ? 1.0F : -1.0F;
                const float distance = -expected0*soft[2U*time]
                    - expected1*soft[2U*time+1U];
                const std::size_t ns = reg >> 1U;
                if (metrics[state] + distance < next[ns]) {
                    next[ns] = metrics[state] + distance;
                    predecessor[time][ns] = static_cast<std::uint8_t>(state);
                    decision[time][ns] = bit;
                }
            }
        }
        metrics = next;
    }
    std::size_t state = static_cast<std::size_t>(
        std::distance(metrics.begin(), std::min_element(metrics.begin(), metrics.end())));
    std::vector<std::uint8_t> bits(kDecodedBits);
    for (std::size_t reverse = kDecodedBits; reverse > 0U; --reverse) {
        const std::size_t time = reverse - 1U;
        bits[time] = decision[time][state];
        state = predecessor[time][state];
    }
    return bits;
}

std::vector<std::uint8_t> descramble(const std::span<const std::uint8_t> bits) {
    std::array<std::uint8_t,7> state{};
    constexpr std::uint8_t seed = 0x5DU;
    for (std::size_t i = 0; i < 7U; ++i) state[i] = (seed >> i) & 1U;
    std::vector<std::uint8_t> out;
    out.reserve(bits.size());
    for (const auto bit : bits) {
        const std::uint8_t feedback = state[6] ^ state[3];
        out.push_back(bit ^ feedback);
        for (std::size_t i = 6U; i > 0U; --i) state[i] = state[i-1U];
        state[0] = feedback;
    }
    return out;
}

std::vector<std::uint8_t> bits_to_bytes(const std::span<const std::uint8_t> bits) {
    std::vector<std::uint8_t> bytes(bits.size()/8U, 0U);
    for (std::size_t i = 0; i < bytes.size(); ++i) {
        for (std::size_t b = 0; b < 8U; ++b) {
            bytes[i] = static_cast<std::uint8_t>(
                bytes[i] | static_cast<std::uint8_t>(bits[8U*i+b] << b));
        }
    }
    return bytes;
}

Parsed parse(const std::span<const std::uint8_t> control) {
    Parsed p;
    if (control.size() != kControlBytes
        || !wifi_nonht::validate_wifi_fcs(control)) return p;
    if (std::memcmp(control.data(), "ALBF", 4U) != 0
        || control[5U] != 3U) return p;
    p.version = control[4U];
    p.experiment_id = read_u32(control, 7U);
    p.session_id = read_u32(control, 11U);
    p.transmitter_id = read_u16(control, 15U);
    p.receiver_group_id = read_u16(control, 17U);
    p.packet_counter = read_u32(control, 19U);
    p.valid = p.version == 1U;
    return p;
}

}  // namespace

HeNdpLikeProcessor::HeNdpLikeProcessor(ProcessorConfig config, const double sample_rate_hz)
    : config_(std::move(config)), sample_rate_hz_(sample_rate_hz),
      detector_(config_.detector) {
    if (std::abs(sample_rate_hz_ - 40.0e6) > 1.0) {
        throw std::invalid_argument("HE NDP-like requiere 40 Msps");
    }
}

std::string HeNdpLikeProcessor::name() const { return "he_ndp_like"; }

std::vector<FeatureFrame> HeNdpLikeProcessor::process(
    const IqBlock& block, ProcessingStats& stats
) {
    std::vector<FeatureFrame> frames;
    const auto tones = used_tones();
    for (const auto& detection : detector_.detect(block.samples)) {
        ++stats.candidates;
        const std::uint64_t gd = block.first_sample_index + detection.sample_offset;
        if (has_last_detection_ && gd <= last_global_detection_ + config_.duplicate_tolerance_samples) {
            ++stats.rejected;
            continue;
        }
        const auto sync = synchronize_l_ltf(
            block.samples, detection, config_.synchronizer,
            config_.preamble_reference, config_.minimum_lltf_timing_metric);
        if (!sync.valid || sync.packet_start + kPacketSamples > block.samples.size()) {
            ++stats.rejected;
            continue;
        }
        std::complex<float> he_ltf_repetition_correlation{0.0F, 0.0F};
        float he_ltf_first_energy = 0.0F;
        float he_ltf_second_energy = 0.0F;
        for (std::size_t n = 0; n < kSymbol; ++n) {
            const auto first = block.samples[
                sync.packet_start + kHeLtfStart + n];
            const auto second = block.samples[
                sync.packet_start + kHeLtfStart + kSymbol + n];
            he_ltf_repetition_correlation += second * std::conj(first);
            he_ltf_first_energy += std::norm(first);
            he_ltf_second_energy += std::norm(second);
        }
        const float he_ltf_repetition_metric =
            std::abs(he_ltf_repetition_correlation)
            / (std::sqrt(he_ltf_first_energy * he_ltf_second_energy) + 1.0e-20F);
        if (config_.log_synchronized_candidates) {
            const std::uint64_t detector_global =
                block.first_sample_index + detection.sample_offset;
            const std::uint64_t packet_global =
                block.first_sample_index + sync.packet_start;
            const auto timing_delta = static_cast<std::int64_t>(sync.packet_start)
                - static_cast<std::int64_t>(detection.sample_offset);
            std::cerr
                << "SYNC_CANDIDATE | global_sample=" << packet_global
                << " | detector_global_sample=" << detector_global
                << " | detection_offset=" << detection.sample_offset
                << " | packet_start=" << sync.packet_start
                << " | timing_delta_samples=" << timing_delta
                << " | repetition_metric=" << sync.repetition_metric
                << " | timing_metric=" << sync.timing_metric
                << " | coarse_cfo_hz=" << sync.coarse_cfo_hz
                << " | he_ltf_repetition_metric=" << he_ltf_repetition_metric
                << " | rx_timestamp_ticks=";
            if (block.has_timestamp) {
                std::cerr << block.timestamp_ticks
                    + static_cast<std::uint64_t>(sync.packet_start);
            } else {
                std::cerr << "unavailable";
            }
            std::cerr << '\n';
        }
        if (he_ltf_repetition_metric
            < config_.minimum_he_ltf_repetition_metric) {
            ++stats.rejected;
            continue;
        }
        ++stats.synchronized;
        const float coarse = sync.coarse_cfo_hz;
        const auto corrected = [&](const std::size_t relative, const float cfo) {
            const float phase = -2.0F * std::numbers::pi_v<float> * cfo
                * static_cast<float>(relative) / static_cast<float>(sample_rate_hz_);
            return block.samples[sync.packet_start + relative]
                * std::complex<float>{std::cos(phase), std::sin(phase)};
        };

        std::array<std::array<std::complex<float>,kUsedTones>,kNumHeLtf> first_csi{};
        std::array<std::complex<float>,kNumHeLtf> phase_track{};
        for (std::size_t symbol = 0; symbol < kNumHeLtf; ++symbol) {
            std::array<std::complex<float>,kFft> time{};
            const std::size_t start = kHeLtfStart + symbol*kSymbol + kGi;
            for (std::size_t n = 0; n < kFft; ++n) time[n] = corrected(start+n, coarse);
            const auto frequency = fft256(time);
            for (std::size_t carrier = 0; carrier < tones.size(); ++carrier) {
                const auto [k, known] = tones[carrier];
                const auto value = frequency[fft_index(k)] / (known * kLtfPolarity[symbol]);
                first_csi[symbol][carrier] = value;
                phase_track[symbol] += value * std::conj(first_csi[0][carrier]);
            }
        }
        std::complex<float> phase_step{0,0};
        for (std::size_t s = 1; s < kNumHeLtf; ++s) {
            phase_step += phase_track[s] * std::conj(phase_track[s-1U]);
        }
        const float fine = std::arg(phase_step) /
            (2.0F * std::numbers::pi_v<float> * 8.0e-6F);
        const float total_cfo = coarse + fine;

        std::array<std::array<std::complex<float>,kUsedTones>,kNumHeLtf> csi{};
        std::array<std::complex<float>,kUsedTones> mean{};
        float signal = 0.0F;
        float noise = 0.0F;
        for (std::size_t symbol = 0; symbol < kNumHeLtf; ++symbol) {
            std::array<std::complex<float>,kFft> time{};
            const std::size_t start = kHeLtfStart + symbol*kSymbol + kGi;
            for (std::size_t n = 0; n < kFft; ++n) time[n] = corrected(start+n, total_cfo);
            const auto frequency = fft256(time);
            for (std::size_t carrier = 0; carrier < tones.size(); ++carrier) {
                const auto [k, known] = tones[carrier];
                csi[symbol][carrier] = frequency[fft_index(k)] / (known*kLtfPolarity[symbol]);
                mean[carrier] += csi[symbol][carrier] / static_cast<float>(kNumHeLtf);
            }
        }
        for (const auto value : mean) signal += std::norm(value);
        for (const auto& row : csi) for (std::size_t c = 0; c < kUsedTones; ++c)
            noise += std::norm(row[c]-mean[c]);
        signal /= static_cast<float>(kUsedTones);
        noise /= static_cast<float>(kUsedTones*kNumHeLtf);

        std::vector<std::complex<float>> equalized;
        equalized.reserve(kDataSymbols*kUsedTones);
        for (std::size_t symbol = 0; symbol < kDataSymbols; ++symbol) {
            std::array<std::complex<float>,kFft> time{};
            const std::size_t start = kDataStart + symbol*kSymbol + kGi;
            for (std::size_t n = 0; n < kFft; ++n) time[n] = corrected(start+n, total_cfo);
            const auto frequency = fft256(time);
            std::complex<float> squared_sum{0,0};
            std::array<std::complex<float>,kUsedTones> values{};
            for (std::size_t carrier = 0; carrier < tones.size(); ++carrier) {
                const auto received = frequency[fft_index(tones[carrier].first)];
                const auto normalized = received / mean[carrier];
                squared_sum += normalized * normalized;
                // Preserve the equalized BPSK scale here.  On the measured
                // N310 -> B210 link the per-tone channel magnitudes span a
                // wide range; using Y*conj(H) made a few strong interfered
                // tones dominate the Viterbi metric.  Y/H gives each coded
                // bit the same nominal reliability, while combining the two
                // frequency-permuted replicas below still provides diversity.
                values[carrier] = normalized;
            }
            const float cpe = 0.5F * std::arg(squared_sum);
            const std::complex<float> rotation{std::cos(-cpe), std::sin(-cpe)};
            for (const auto value : values) equalized.push_back(value*rotation);
        }
        // Decode the maximal-ratio combination first, but also try each
        // frequency-permuted replica independently.  A narrow interferer or
        // a transient phase error can corrupt one replica while the other
        // still carries an intact CRC-protected control header.
        auto try_decode = [&](const unsigned int polarity_mask, const int replica_mode) {
            std::array<float,kCodedBits> combined{};
            if (replica_mode != 2) {
                for (std::size_t physical = 0U; physical < kCodedBits; ++physical) {
                    const std::size_t symbol = physical / kUsedTones;
                    const float polarity = ((polarity_mask >> symbol) & 1U) != 0U
                        ? -1.0F : 1.0F;
                    combined[physical] += polarity * equalized[physical].real();
                }
            }
            if (replica_mode != 1) {
                for (std::size_t physical = 0U; physical < kCodedBits; ++physical) {
                    const std::size_t symbol = 2U + physical / kUsedTones;
                    const float polarity = ((polarity_mask >> symbol) & 1U) != 0U
                        ? -1.0F : 1.0F;
                    const std::size_t coded_index =
                        (physical * kDiversityMultiplier) % kCodedBits;
                    combined[coded_index] += polarity
                        * equalized[kCodedBits+physical].real();
                }
            }
            auto decoded = viterbi_soft(combined);
            auto clear = descramble(decoded);
            auto bytes = bits_to_bytes(std::span<const std::uint8_t>{clear}.subspan(kServiceBits, 8U*kControlBytes));
            return bytes;
        };
        bool coding_ok = false;
        Parsed parsed;
        std::vector<std::uint8_t> control;
        for (const int replica_mode : {0, 1, 2}) {
            for (unsigned int polarity_mask = 0U; polarity_mask < 16U; ++polarity_mask) {
                auto candidate = try_decode(polarity_mask, replica_mode);
                const auto candidate_parsed = parse(candidate);
                if (!candidate_parsed.valid) continue;
                coding_ok = true;
                parsed = candidate_parsed;
                control = std::move(candidate);
                break;
            }
            if (coding_ok) break;
        }
        const auto& f = config_.filters;
        if (!coding_ok || !parsed.valid
            || (f.require_experiment_id && parsed.experiment_id != f.experiment_id)
            || (f.require_transmitter_id && parsed.transmitter_id != f.transmitter_id)
            || (f.require_receiver_group_id && parsed.receiver_group_id != f.receiver_group_id)) {
            ++stats.rejected;
            continue;
        }
        if (
            has_last_packet_counter_
            && parsed.packet_counter == last_packet_counter_
        ) {
            ++stats.rejected;
            continue;
        }
        has_last_packet_counter_ = true;
        last_packet_counter_ = parsed.packet_counter;
        ++stats.decoded;

        FeatureFrame frame;
        frame.waveform_type = WaveformType::WifiNdp;
        frame.protocol_version = parsed.version;
        frame.profile_id = 3U;
        frame.transmitter_id = parsed.transmitter_id;
        frame.experiment_id = parsed.experiment_id;
        frame.session_id = parsed.session_id;
        frame.receiver_group_id = parsed.receiver_group_id;
        frame.packet_counter = parsed.packet_counter;
        frame.sample_offset = block.first_sample_index + sync.packet_start;
        frame.sample_rate_hz = block.sample_rate_hz;
        frame.center_frequency_hz = block.center_frequency_hz;
        const std::uint64_t relative = frame.sample_offset - block.first_sample_index;
        if (block.has_timestamp) {
            frame.has_rx_device_time = true;
            frame.rx_block_start_ticks = block.timestamp_ticks;
            frame.rx_timestamp_ticks = block.timestamp_ticks + relative;
            frame.rx_tick_rate_hz = static_cast<std::uint64_t>(std::llround(block.sample_rate_hz));
            frame.rx_timestamp_ns = block.timestamp_ns + static_cast<std::uint64_t>(
                static_cast<double>(relative)/block.sample_rate_hz*1.0e9);
        }
        frame.snr_db = 10.0F*std::log10(std::max(signal,1.0e-20F)/std::max(noise,1.0e-20F));
        frame.cfo_hz = total_cfo;
        frame.power_dbfs = 10.0F*std::log10(std::max(detection.power,1.0e-20F));
        frame.schema = "alb_he_ndp_like_sounding_v1";
        frame.waveform_type_name = "he_ndp_like";
        frame.profile_name = "alb_he_ndp_like_siso_40mhz_v1";
        frame.feature_name = "he_ltf_csi";
        frame.feature_dtype = "complex64";
        frame.feature_shape = {kNumHeLtf,kUsedTones};
        frame.feature_flatten_order = "C";
        frame.numeric_metadata["num_he_ltf"] = 8.0;
        frame.numeric_metadata["he_ltf_tones"] = 242.0;
        frame.numeric_metadata["alb_control_bytes"] = 27.0;
        frame.numeric_metadata["alb_codeword_repetitions"] = 2.0;
        frame.numeric_metadata["packet_duration_samples"] = 5440.0;
        frame.numeric_metadata["fcs_valid"] = 1.0;
        frame.numeric_metadata["coarse_cfo_hz"] = coarse;
        frame.numeric_metadata["fine_cfo_hz"] = fine;
        frame.numeric_metadata["preamble_metric"] = sync.repetition_metric;
        frame.numeric_metadata["lltf_timing_metric"] = sync.timing_metric;
        frame.numeric_metadata["he_ltf_repetition_metric"] =
            he_ltf_repetition_metric;
        frame.text_metadata["magic"] = "ALBF";
        frame.text_metadata["training_family"] = "he_ltf_2x_40mhz";
        frame.complex_features.reserve(kNumHeLtf*kUsedTones);
        for (const auto& row : csi) frame.complex_features.insert(frame.complex_features.end(), row.begin(), row.end());
        if (config_.include_alb_data) frame.payload = control;
        frames.push_back(std::move(frame));
        has_last_detection_ = true;
        last_global_detection_ = gd;
        ++stats.published;
    }
    return frames;
}

void HeNdpLikeProcessor::reset() {
    has_last_detection_ = false;
    last_global_detection_ = 0U;
    has_last_packet_counter_ = false;
    last_packet_counter_ = 0U;
}

}  // namespace sensing::he_ndp_like
