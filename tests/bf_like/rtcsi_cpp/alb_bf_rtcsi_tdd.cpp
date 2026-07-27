#include <uhd/stream.hpp>
#include <uhd/types/metadata.hpp>
#include <uhd/types/stream_cmd.hpp>
#include <uhd/types/tune_request.hpp>
#include <uhd/usrp/multi_usrp.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <map>
#include <mutex>
#include <numbers>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using Sample = std::complex<float>;
constexpr std::size_t kFrameSamples = 4960;
constexpr std::size_t kCapturePre = 20000;
constexpr std::size_t kCaptureSamples = 30000;
constexpr std::size_t kScheduledResponsePre = 20000;
constexpr std::size_t kScheduledResponseSamples = 30000;
constexpr double kObservedResponseOffsetSeconds = 0.00038;
constexpr std::size_t kTxLeadGuardSamples = 4000;
constexpr std::size_t kTxTailGuardSamples = 1000;
constexpr double kAcquisitionSpacingSeconds = 0.002;

struct Args {
    std::string role;
    std::string serial;
    std::filesystem::path bank;
    std::filesystem::path output_prefix;
    std::filesystem::path arm_file;
    std::uint64_t start_unix_ns = 0;
    std::size_t rounds = 0;
    double rate = 20.0e6;
    double frequency = 2.462e9;
    double bandwidth = 20.0e6;
    double tx_gain = 76.0;
    double rx_gain = 35.0;
    double period_ms = 20.0;
    double response_delay_ms = 4.0;
    double detector_threshold = 0.72;
    double minimum_power = 1.0e-7;
};

Args parse_args(int argc, char** argv) {
    if (argc < 2) {
        throw std::runtime_error("role initiator|responder is required");
    }
    Args args;
    args.role = argv[1];
    std::map<std::string, std::string*> strings{
        {"--serial", &args.serial},
    };
    for (int i = 2; i < argc; ++i) {
        const std::string key = argv[i];
        if (i + 1 >= argc) {
            throw std::runtime_error("missing value for " + key);
        }
        const std::string value = argv[++i];
        if (key == "--bank") args.bank = value;
        else if (key == "--output-prefix") args.output_prefix = value;
        else if (key == "--arm-file") args.arm_file = value;
        else if (key == "--serial") args.serial = value;
        else if (key == "--rounds") args.rounds = std::stoull(value);
        else if (key == "--start-unix-ns") {
            args.start_unix_ns = std::stoull(value);
        }
        else if (key == "--rate") args.rate = std::stod(value);
        else if (key == "--freq") args.frequency = std::stod(value);
        else if (key == "--bandwidth") args.bandwidth = std::stod(value);
        else if (key == "--tx-gain") args.tx_gain = std::stod(value);
        else if (key == "--rx-gain") args.rx_gain = std::stod(value);
        else if (key == "--period-ms") args.period_ms = std::stod(value);
        else if (key == "--response-delay-ms") args.response_delay_ms = std::stod(value);
        else if (key == "--detector-threshold") args.detector_threshold = std::stod(value);
        else if (key == "--minimum-power") args.minimum_power = std::stod(value);
        else throw std::runtime_error("unknown argument " + key);
    }
    if ((args.role != "initiator" && args.role != "responder")
        || args.serial.empty() || args.bank.empty()
        || args.output_prefix.empty() || args.rounds == 0) {
        throw std::runtime_error("invalid or incomplete arguments");
    }
    return args;
}

std::uint64_t wait_for_arm(const Args& args) {
    if (args.arm_file.empty()) return 0;
    const auto deadline = std::chrono::steady_clock::now()
        + std::chrono::seconds(90);
    while (!std::filesystem::exists(args.arm_file)) {
        if (std::chrono::steady_clock::now() >= deadline) {
            throw std::runtime_error("timed out waiting for arm file");
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    std::ifstream input(args.arm_file);
    std::uint64_t shared_start_unix_ns = 0;
    input >> shared_start_unix_ns;
    return shared_start_unix_ns;
}

std::vector<Sample> read_bank(const Args& args) {
    std::ifstream input(args.bank, std::ios::binary);
    if (!input) throw std::runtime_error("cannot open waveform bank");
    const std::size_t count = args.rounds * kFrameSamples;
    std::vector<Sample> bank(count);
    input.read(
        reinterpret_cast<char*>(bank.data()),
        static_cast<std::streamsize>(count * sizeof(Sample))
    );
    if (input.gcount() != static_cast<std::streamsize>(count * sizeof(Sample))) {
        throw std::runtime_error("waveform bank is shorter than requested");
    }
    return bank;
}

struct Radio {
    uhd::usrp::multi_usrp::sptr usrp;
    uhd::rx_streamer::sptr rx;
    uhd::tx_streamer::sptr tx;
};

Radio make_radio(const Args& args) {
    Radio radio;
    radio.usrp = uhd::usrp::multi_usrp::make("serial=" + args.serial);
    radio.usrp->set_rx_rate(args.rate, 0);
    radio.usrp->set_tx_rate(args.rate, 0);
    radio.usrp->set_rx_freq(uhd::tune_request_t(args.frequency), 0);
    radio.usrp->set_tx_freq(uhd::tune_request_t(args.frequency), 0);
    radio.usrp->set_rx_gain(args.rx_gain, 0);
    radio.usrp->set_tx_gain(args.tx_gain, 0);
    radio.usrp->set_rx_bandwidth(args.bandwidth, 0);
    radio.usrp->set_tx_bandwidth(args.bandwidth, 0);
    radio.usrp->set_rx_antenna("TX/RX", 0);
    radio.usrp->set_tx_antenna("TX/RX", 0);
    uhd::stream_args_t stream_args("fc32", "sc16");
    stream_args.channels = {0};
    radio.rx = radio.usrp->get_rx_stream(stream_args);
    radio.tx = radio.usrp->get_tx_stream(stream_args);
    radio.usrp->set_time_now(uhd::time_spec_t(0.0));
    return radio;
}

double wall_time_to_device_time(
    const Radio& radio,
    const std::uint64_t unix_ns
) {
    const auto now_wall = std::chrono::system_clock::now();
    const auto target_wall = std::chrono::system_clock::time_point(
        std::chrono::nanoseconds(unix_ns)
    );
    const double remaining =
        std::chrono::duration<double>(target_wall - now_wall).count();
    if (remaining < 0.5) {
        throw std::runtime_error("shared start time is less than 0.5 s away");
    }
    return radio.usrp->get_time_now().get_real_secs() + remaining;
}

bool send_at(
    const uhd::tx_streamer::sptr& tx,
    const Sample* samples,
    const std::size_t count,
    const double device_time
) {
    uhd::tx_metadata_t metadata;
    metadata.has_time_spec = true;
    metadata.time_spec = uhd::time_spec_t(device_time);
    metadata.start_of_burst = true;
    metadata.end_of_burst = false;
    std::size_t sent_total = 0;
    while (sent_total < count) {
        const std::size_t sent = tx->send(
            samples + sent_total,
            count - sent_total,
            metadata,
            1.0
        );
        if (sent == 0) return false;
        sent_total += sent;
        metadata.has_time_spec = false;
        metadata.start_of_burst = false;
    }
    uhd::tx_metadata_t end;
    end.end_of_burst = true;
    tx->send("", 0, end, 0.1);
    return true;
}

bool send_now(
    const uhd::tx_streamer::sptr& tx,
    const Sample* samples,
    const std::size_t count
) {
    uhd::tx_metadata_t metadata;
    metadata.has_time_spec = false;
    metadata.start_of_burst = true;
    metadata.end_of_burst = false;
    std::size_t sent_total = 0;
    while (sent_total < count) {
        const std::size_t sent = tx->send(
            samples + sent_total,
            count - sent_total,
            metadata,
            1.0
        );
        if (sent == 0) return false;
        sent_total += sent;
        metadata.start_of_burst = false;
    }
    uhd::tx_metadata_t end;
    end.end_of_burst = true;
    tx->send("", 0, end, 0.1);
    return true;
}

class EventDetector {
public:
    using Callback = std::function<void(std::uint64_t, double)>;

    EventDetector(
        const double rate,
        const double threshold,
        const double minimum_power,
        const std::uint64_t refractory_samples,
        Callback callback
    ) : rate_(rate),
        threshold_(threshold),
        minimum_power_(minimum_power),
        refractory_samples_(refractory_samples),
        callback_(std::move(callback)) {}

    void feed(
        const Sample* samples,
        const std::size_t count,
        const std::uint64_t global_start,
        const double block_time
    ) {
        std::vector<Sample> data;
        data.reserve(tail_.size() + count);
        data.insert(data.end(), tail_.begin(), tail_.end());
        data.insert(data.end(), samples, samples + count);
        const std::uint64_t data_start = global_start - tail_.size();
        if (data.size() >= 144) {
            Sample correlation{0.0F, 0.0F};
            double e1 = 0.0;
            double e2 = 0.0;
            for (std::size_t j = 0; j < 128; ++j) {
                correlation += std::conj(data[j]) * data[j + 16];
                e1 += std::norm(data[j]);
                e2 += std::norm(data[j + 16]);
            }
            const std::size_t windows = data.size() - 143;
            for (std::size_t n = 0; n < windows; ++n) {
                const std::uint64_t global_n = data_start + n;
                if (global_n >= next_metric_index_) {
                    const double metric =
                        std::norm(correlation) / std::max(e1 * e2, 1.0e-30);
                    const double power = e2 / 128.0;
                    if (global_n >= refractory_until_
                        && metric >= threshold_
                        && power >= minimum_power_) {
                        if (plateau_ == 0) plateau_start_ = global_n;
                        ++plateau_;
                        if (plateau_ == 32) {
                            const double relative_samples =
                                static_cast<double>(plateau_start_)
                                - static_cast<double>(global_start);
                            const double time =
                                block_time + relative_samples / rate_;
                            callback_(plateau_start_, time);
                            refractory_until_ =
                                plateau_start_ + refractory_samples_;
                            plateau_ = 0;
                        }
                    } else {
                        plateau_ = 0;
                    }
                    next_metric_index_ = global_n + 1;
                }
                if (n + 1 < windows) {
                    correlation -= std::conj(data[n]) * data[n + 16];
                    correlation += std::conj(data[n + 128]) * data[n + 144];
                    e1 -= std::norm(data[n]);
                    e1 += std::norm(data[n + 128]);
                    e2 -= std::norm(data[n + 16]);
                    e2 += std::norm(data[n + 144]);
                }
            }
        }
        const std::size_t keep = std::min<std::size_t>(143, data.size());
        tail_.assign(data.end() - static_cast<std::ptrdiff_t>(keep), data.end());
    }

    void resume_after_rx_gap(const std::uint64_t next_index) {
        // The refractory counter is expressed in received samples.  Samples
        // do not advance while half-duplex RX is stopped, so carrying the
        // previous refractory limit across the gap would suppress the next
        // legitimate request.  Start the new continuous-RX segment cleanly.
        tail_.clear();
        plateau_ = 0;
        plateau_start_ = 0;
        refractory_until_ = next_index + static_cast<std::uint64_t>(
            std::llround(rate_ * 0.002)
        );
        next_metric_index_ = next_index;
    }

private:
    double rate_;
    double threshold_;
    double minimum_power_;
    std::uint64_t refractory_samples_;
    Callback callback_;
    std::vector<Sample> tail_;
    std::uint64_t next_metric_index_ = 0;
    std::uint64_t refractory_until_ = 0;
    std::uint64_t plateau_start_ = 0;
    std::size_t plateau_ = 0;
};

class CaptureWriter {
public:
    explicit CaptureWriter(const std::filesystem::path& prefix)
        : cf32_(prefix.string() + ".cf32", std::ios::binary),
          jsonl_(prefix.string() + ".jsonl") {
        if (!cf32_ || !jsonl_) throw std::runtime_error("cannot create outputs");
    }

    void feed(const Sample* samples, std::size_t count, std::uint64_t start) {
        if (ring_.empty()) ring_first_ = start;
        const std::uint64_t expected = ring_first_ + ring_.size();
        if (!ring_.empty() && start != expected) {
            ring_.clear();
            pending_.clear();
            ring_first_ = start;
        }
        for (std::size_t i = 0; i < count; ++i) ring_.push_back(samples[i]);
        flush();
        while (ring_.size() > 40000) {
            ring_.pop_front();
            ++ring_first_;
        }
    }

    void add(std::uint64_t round, std::uint64_t event_index, double event_time) {
        add_window(
            round, event_index, event_time, kCapturePre, kCaptureSamples
        );
    }

    void add_window(
        std::uint64_t round,
        std::uint64_t event_index,
        double event_time,
        std::size_t pre,
        std::size_t count
    ) {
        const std::uint64_t start =
            event_index > pre ? event_index - pre : 0;
        pending_.push_back({round, start, event_time, count});
        flush();
    }

    std::size_t records() const { return records_; }
    std::uint64_t available_start() const { return ring_first_; }
    std::uint64_t available_end() const {
        return ring_first_ + ring_.size();
    }

    bool copy(
        const std::uint64_t start,
        const std::size_t count,
        std::vector<Sample>& output
    ) const {
        if (start < ring_first_
            || start + count > ring_first_ + ring_.size()) {
            return false;
        }
        const auto offset = static_cast<std::size_t>(start - ring_first_);
        output.resize(count);
        for (std::size_t index = 0; index < count; ++index) {
            output[index] = ring_[offset + index];
        }
        return true;
    }

private:
    struct Pending {
        std::uint64_t round;
        std::uint64_t start;
        double event_time;
        std::size_t count;
    };

    void flush() {
        while (!pending_.empty()) {
            const auto item = pending_.front();
            if (item.start < ring_first_) {
                pending_.pop_front();
                continue;
            }
            const std::uint64_t available_end = ring_first_ + ring_.size();
            if (item.start + item.count > available_end) break;
            const std::size_t offset =
                static_cast<std::size_t>(item.start - ring_first_);
            std::vector<Sample> capture(item.count);
            for (std::size_t i = 0; i < item.count; ++i) {
                capture[i] = ring_[offset + i];
            }
            const std::uint64_t cf32_offset = cf32_complex_offset_;
            cf32_.write(
                reinterpret_cast<const char*>(capture.data()),
                static_cast<std::streamsize>(capture.size() * sizeof(Sample))
            );
            jsonl_ << "{\"schema\":\"alb_bf_rtcsi_cpp_capture_v2\","
                   << "\"round_index\":" << item.round << ","
                   << "\"event_device_time_s\":" << item.event_time << ","
                   << "\"cf32_offset_complex\":" << cf32_offset << ","
                   << "\"capture_samples\":" << item.count << "}\n";
            cf32_complex_offset_ += item.count;
            ++records_;
            pending_.pop_front();
        }
    }

    std::ofstream cf32_;
    std::ofstream jsonl_;
    std::deque<Sample> ring_;
    std::deque<Pending> pending_;
    std::uint64_t ring_first_ = 0;
    std::uint64_t cf32_complex_offset_ = 0;
    std::size_t records_ = 0;
};

using ActiveVector = std::array<Sample, 52>;

ActiveVector active_dft(const Sample* samples) {
    static const auto twiddles = [] {
        std::array<std::array<Sample, 64>, 52> values{};
        std::size_t output_index = 0;
        for (int subcarrier = -26; subcarrier <= 26; ++subcarrier) {
            if (subcarrier == 0) continue;
            const int bin = (subcarrier + 64) % 64;
            for (int sample = 0; sample < 64; ++sample) {
                const double angle =
                    -2.0 * std::numbers::pi
                    * static_cast<double>(bin * sample) / 64.0;
                values[output_index][sample] = Sample{
                    static_cast<float>(std::cos(angle)),
                    static_cast<float>(std::sin(angle))
                };
            }
            ++output_index;
        }
        return values;
    }();
    ActiveVector output{};
    for (std::size_t output_index = 0;
         output_index < output.size(); ++output_index) {
        Sample value{0.0F, 0.0F};
        for (int sample = 0; sample < 64; ++sample) {
            value += samples[sample] * twiddles[output_index][sample];
        }
        output[output_index] = value;
    }
    return output;
}

double bf_ltf_coherence(
    const std::vector<Sample>& window,
    const std::vector<Sample>& bank
) {
    constexpr std::size_t kEventInWindow = 64;
    constexpr std::size_t kBfLtfAfterStf = 1040;
    constexpr std::size_t kBfLtfInFrame = 1200;
    std::array<ActiveVector, 8> known{};
    for (std::size_t symbol = 0; symbol < known.size(); ++symbol) {
        known[symbol] = active_dft(
            bank.data() + kBfLtfInFrame + symbol * 80 + 16
        );
    }
    double best = 0.0;
    for (int shift = -60; shift <= 60; shift += 4) {
        std::array<ActiveVector, 8> channel{};
        bool usable = true;
        for (std::size_t symbol = 0; symbol < channel.size(); ++symbol) {
            const auto begin = static_cast<std::ptrdiff_t>(
                kEventInWindow + kBfLtfAfterStf + symbol * 80 + 16
            ) + shift;
            if (begin < 0
                || begin + 64
                    > static_cast<std::ptrdiff_t>(window.size())) {
                usable = false;
                break;
            }
            const auto received = active_dft(
                window.data() + begin
            );
            for (std::size_t bin = 0; bin < 52; ++bin) {
                const float power = std::norm(known[symbol][bin]);
                channel[symbol][bin] = power > 1.0e-10F
                    ? received[bin] / known[symbol][bin]
                    : Sample{0.0F, 0.0F};
            }
        }
        if (!usable) continue;
        double total = 0.0;
        for (std::size_t symbol = 1; symbol < channel.size(); ++symbol) {
            Sample inner{0.0F, 0.0F};
            double reference_power = 0.0;
            double symbol_power = 0.0;
            for (std::size_t bin = 0; bin < 52; ++bin) {
                inner += std::conj(channel[0][bin])
                    * channel[symbol][bin];
                reference_power += std::norm(channel[0][bin]);
                symbol_power += std::norm(channel[symbol][bin]);
            }
            total += std::abs(inner) / std::sqrt(
                std::max(reference_power * symbol_power, 1.0e-30)
            );
        }
        best = std::max(best, total / 7.0);
    }
    return best;
}

void start_rx(const uhd::rx_streamer::sptr& rx) {
    uhd::stream_cmd_t command(
        uhd::stream_cmd_t::STREAM_MODE_START_CONTINUOUS
    );
    command.stream_now = true;
    rx->issue_stream_cmd(command);
}

void stop_rx(const uhd::rx_streamer::sptr& rx) {
    uhd::stream_cmd_t command(
        uhd::stream_cmd_t::STREAM_MODE_STOP_CONTINUOUS
    );
    rx->issue_stream_cmd(command);
}

int run_responder(const Args& args, Radio& radio, const std::vector<Sample>& bank) {
    CaptureWriter writer(args.output_prefix);
    struct PendingResponse {
        std::uint64_t round;
        double event_time;
    };
    struct CandidateRequest {
        std::uint64_t index;
        std::uint64_t round;
        double event_time;
    };
    std::optional<PendingResponse> pending_response;
    std::deque<CandidateRequest> candidate_requests;
    const double period = args.period_ms / 1000.0;
    const double response_delay = args.response_delay_ms / 1000.0;
    bool locked = false;
    double locked_phase = 0.0;
    std::array<std::size_t, 40> phase_counts{};
    std::optional<double> acquisition_last_event;
    std::size_t acquisition_streak = 0;
    bool acquisition_marker_seen = true;
    bool main_phase_search = true;
    bool phase_refined = false;
    std::optional<double> refinement_start_device;
    std::optional<double> shared_start_device;
    std::vector<double> refinement_errors;
    double applied_phase_refinement = 0.0;
    std::int64_t last_round = -1;
    std::vector<bool> request_seen(args.rounds, false);
    std::vector<bool> request_candidate_pending(args.rounds, false);
    std::size_t sent = 0;
    std::size_t detected = 0;
    std::size_t bf_verified = 0;
    std::size_t bf_rejected = 0;
    std::size_t stale_responses_dropped = 0;
    std::optional<std::int64_t> next_request_cycle;
    std::uint64_t scheduled_sequence = 0;
    double minimum_tx_lead = std::numeric_limits<double>::infinity();
    double maximum_tx_lead = -std::numeric_limits<double>::infinity();
    double minimum_turnaround_error =
        std::numeric_limits<double>::infinity();
    double maximum_turnaround_error =
        -std::numeric_limits<double>::infinity();
    const std::uint64_t refractory = static_cast<std::uint64_t>(
        std::llround(args.rate * 0.0003)
    );
    EventDetector detector(
        args.rate,
        args.detector_threshold,
        args.minimum_power,
        refractory,
        [&](const std::uint64_t index, const double event_time) {
            ++detected;
            double phase = std::fmod(event_time, period);
            if (phase < 0.0) phase += period;
            if (!locked) {
                if (!acquisition_marker_seen) {
                    if (acquisition_last_event.has_value()) {
                        const double delta =
                            event_time - *acquisition_last_event;
                        const auto intervals = static_cast<long long>(
                            std::llround(
                                delta / kAcquisitionSpacingSeconds
                            )
                        );
                        if (intervals >= 1 && intervals <= 4
                            && std::abs(
                                delta
                                - static_cast<double>(intervals)
                                    * kAcquisitionSpacingSeconds
                            ) < 0.0005) {
                            ++acquisition_streak;
                            acquisition_last_event = event_time;
                        } else if (delta > 0.010) {
                            acquisition_streak = 1;
                            acquisition_last_event = event_time;
                        }
                    } else {
                        acquisition_streak = 1;
                        acquisition_last_event = event_time;
                    }
                    if (acquisition_streak >= 8) {
                        acquisition_marker_seen = true;
                    }
                    return;
                }
                if (!main_phase_search) {
                    const double delta =
                        event_time - *acquisition_last_event;
                    const auto intervals = static_cast<long long>(
                        std::llround(
                            delta / kAcquisitionSpacingSeconds
                        )
                    );
                    if (delta <= 0.010 && intervals >= 1
                        && std::abs(
                            delta
                            - static_cast<double>(intervals)
                                * kAcquisitionSpacingSeconds
                        ) < 0.0005) {
                        ++acquisition_streak;
                        acquisition_last_event = event_time;
                        return;
                    }
                    if (delta <= 0.010) return;
                    main_phase_search = true;
                    phase_counts.fill(0);
                }
                const std::size_t bin = std::min<std::size_t>(
                    phase_counts.size() - 1,
                    static_cast<std::size_t>(
                        std::floor(
                            phase / period * phase_counts.size()
                        )
                    )
                );
                ++phase_counts[bin];
                const std::size_t previous =
                    (bin + phase_counts.size() - 1)
                    % phase_counts.size();
                const std::size_t next =
                    (bin + 1) % phase_counts.size();
                const std::size_t local_support =
                    phase_counts[previous]
                    + phase_counts[bin]
                    + phase_counts[next];
                std::size_t remote_max = 0;
                for (std::size_t candidate = 0;
                     candidate < phase_counts.size(); ++candidate) {
                    const std::size_t distance = std::min(
                        (candidate + phase_counts.size() - bin)
                            % phase_counts.size(),
                        (bin + phase_counts.size() - candidate)
                            % phase_counts.size()
                    );
                    if (distance > 2) {
                        remote_max = std::max(
                            remote_max, phase_counts[candidate]
                        );
                    }
                }
                if (local_support >= 8
                    && local_support >= remote_max + 4) {
                    // Use the current detector timestamp, not the 0.5 ms
                    // histogram centre, so the scheduled capture remains
                    // sample-accurate.
                    locked_phase = phase;
                    locked = true;
                } else {
                    return;
                }
            }
            double phase_error = phase - locked_phase;
            if (phase_error > period / 2.0) phase_error -= period;
            if (phase_error < -period / 2.0) phase_error += period;
            if (shared_start_device.has_value()) {
                const auto round = static_cast<std::int64_t>(
                    std::llround(
                        (event_time - *shared_start_device) / period
                    )
                );
                if (round < 0
                    || round >= static_cast<std::int64_t>(args.rounds)) {
                    return;
                }
                const auto value = static_cast<std::size_t>(round);
                if (request_seen[value]
                    || request_candidate_pending[value]) return;
                request_candidate_pending[value] = true;
                candidate_requests.push_back(
                    CandidateRequest{index, value, event_time}
                );
                return;
            }
            if (std::abs(phase_error) > 0.0025) return;
            if (!phase_refined
                && refinement_start_device.has_value()
                && event_time >= *refinement_start_device - 0.001) {
                refinement_errors.push_back(phase_error);
                if (refinement_errors.size() >= 40) {
                    constexpr std::size_t kBins = 50;
                    constexpr double kBinWidth = 0.0001;
                    std::array<std::size_t, kBins> counts{};
                    for (const double error : refinement_errors) {
                        const auto bin = std::clamp<long long>(
                            static_cast<long long>(
                                std::floor((error + 0.0025) / kBinWidth)
                            ),
                            0,
                            static_cast<long long>(kBins - 1)
                        );
                        ++counts[static_cast<std::size_t>(bin)];
                    }
                    const auto best = static_cast<std::size_t>(
                        std::distance(
                            counts.begin(),
                            std::max_element(counts.begin(), counts.end())
                        )
                    );
                    const std::size_t previous =
                        best == 0 ? 0 : best - 1;
                    const std::size_t next =
                        std::min(best + 1, kBins - 1);
                    const std::size_t support =
                        counts[previous] + counts[best] + counts[next];
                    if (support >= 8) {
                        const double centre =
                            -0.0025
                            + (static_cast<double>(best) + 0.5) * kBinWidth;
                        double sum = 0.0;
                        std::size_t selected = 0;
                        for (const double error : refinement_errors) {
                            if (std::abs(error - centre) <= 0.00015) {
                                sum += error;
                                ++selected;
                            }
                        }
                        applied_phase_refinement =
                            sum / static_cast<double>(selected);
                        locked_phase = std::fmod(
                            locked_phase + applied_phase_refinement,
                            period
                        );
                        if (locked_phase < 0.0) locked_phase += period;
                        phase_refined = true;
                    }
                }
            }
            // Do not move the scheduled phase using an STF-only candidate.
            // Ambient WiFi frames can satisfy this coarse detector and used
            // to pull the schedule away from the real request.  The initial
            // multi-event circular estimate is stable for a bounded capture;
            // any future tracking must use a fully matched preamble.
        }
    );
    std::vector<Sample> buffer(radio.rx->get_max_num_samps());
    std::uint64_t global = 0;
    const auto deadline = std::chrono::steady_clock::now()
        + std::chrono::milliseconds(
            static_cast<long long>(args.rounds * args.period_ms + 5000.0)
        );
    std::size_t overflows = 0;
    std::cout << "READY responder_cpp\n" << std::flush;
    const auto armed_start_unix_ns = wait_for_arm(args);
    const auto shared_start_unix_ns = args.start_unix_ns != 0
        ? args.start_unix_ns : armed_start_unix_ns;
    if (shared_start_unix_ns != 0) {
        const double shared_start = wall_time_to_device_time(
            radio, shared_start_unix_ns
        );
        locked_phase = std::fmod(shared_start, period);
        if (locked_phase < 0.0) locked_phase += period;
        next_request_cycle = static_cast<std::int64_t>(
            std::llround((shared_start - locked_phase) / period)
        );
        shared_start_device = shared_start;
        refinement_start_device = shared_start;
        locked = true;
    }
    start_rx(radio.rx);
    while (std::chrono::steady_clock::now() < deadline
        && last_round < static_cast<std::int64_t>(args.rounds) - 1) {
        uhd::rx_metadata_t metadata;
        const std::size_t received = radio.rx->recv(
            buffer.data(), buffer.size(), metadata, 0.2, false
        );
        if (metadata.error_code == uhd::rx_metadata_t::ERROR_CODE_OVERFLOW) {
            ++overflows;
            global += received;
            continue;
        }
        if (metadata.error_code == uhd::rx_metadata_t::ERROR_CODE_TIMEOUT) continue;
        if (metadata.error_code != uhd::rx_metadata_t::ERROR_CODE_NONE) {
            throw std::runtime_error(metadata.strerror());
        }
        const double time = metadata.time_spec.get_real_secs();
        const std::uint64_t block_global_start = global;
        writer.feed(buffer.data(), received, global);
        detector.feed(buffer.data(), received, global, time);
        global += received;
        while (!candidate_requests.empty()) {
            const auto candidate = candidate_requests.front();
            if (candidate.index < 64) {
                request_candidate_pending[candidate.round] = false;
                candidate_requests.pop_front();
                ++bf_rejected;
                continue;
            }
            std::vector<Sample> verification_window;
            if (!writer.copy(
                    candidate.index - 64,
                    1900,
                    verification_window
                )) {
                if (candidate.index - 64 < writer.available_start()) {
                    request_candidate_pending[candidate.round] = false;
                    candidate_requests.pop_front();
                    ++bf_rejected;
                    continue;
                }
                // The BF-LTFs may lie in the next UHD receive block.
                break;
            }
            request_candidate_pending[candidate.round] = false;
            candidate_requests.pop_front();
            const double coherence = bf_ltf_coherence(
                verification_window, bank
            );
            if (coherence < 0.75) {
                ++bf_rejected;
                continue;
            }
            if (request_seen[candidate.round]) continue;
            request_seen[candidate.round] = true;
            ++bf_verified;
            writer.add(
                candidate.round,
                candidate.index,
                candidate.event_time
            );
            if (!pending_response.has_value()) {
                pending_response = PendingResponse{
                    candidate.round, candidate.event_time
                };
            }
        }
        if (locked && !shared_start_device.has_value()) {
            const double block_end_time =
                time + static_cast<double>(received) / args.rate;
            if (!next_request_cycle.has_value()) {
                next_request_cycle = static_cast<std::int64_t>(
                    std::floor(
                        (block_end_time - locked_phase) / period
                    )
                ) + 1;
            }
            while (scheduled_sequence < args.rounds) {
                const double expected_event_time =
                    static_cast<double>(*next_request_cycle) * period
                    + locked_phase;
                if (expected_event_time < time) {
                    ++(*next_request_cycle);
                    ++scheduled_sequence;
                    continue;
                }
                if (expected_event_time > block_end_time) break;
                const std::uint64_t event_index =
                    block_global_start
                    + static_cast<std::uint64_t>(
                        std::llround(
                            (expected_event_time - time) * args.rate
                        )
                    );
                writer.add(
                    scheduled_sequence,
                    event_index,
                    expected_event_time
                );
                if (!pending_response.has_value()) {
                    pending_response = PendingResponse{
                        scheduled_sequence, expected_event_time
                    };
                }
                ++(*next_request_cycle);
                ++scheduled_sequence;
            }
        }
        if (pending_response.has_value()) {
            // Do not leave RX when the STF is detected: the BF-LTFs and the
            // post-event capture still have to arrive.  Once the complete
            // capture window is in host memory, stop and drain RX before
            // queueing the reply.  The UHD build on the responder host does
            // not reliably drive the shared TX/RX port while continuous RX
            // remains active, so this is an explicit half-duplex transition.
            const double capture_complete_time =
                pending_response->event_time
                + static_cast<double>(kCaptureSamples - kCapturePre)
                    / args.rate
                + 0.0001;
            const double now =
                radio.usrp->get_time_now().get_real_secs();
            if (now >= capture_complete_time) {
                const std::uint64_t round = pending_response->round;
                const double response_time =
                    pending_response->event_time + response_delay;
                const Sample* response =
                    bank.data() + round * kFrameSamples;
                std::vector<Sample> guarded_response(
                    kTxLeadGuardSamples
                        + kFrameSamples
                        + kTxTailGuardSamples,
                    Sample{0.0F, 0.0F}
                );
                std::copy(
                    response,
                    response + kFrameSamples,
                    guarded_response.begin()
                        + static_cast<std::ptrdiff_t>(kTxLeadGuardSamples)
                );
                stop_rx(radio.rx);
                // Drain residual samples and wait until the stop command has
                // reached the device.  Do not pass them to the detector:
                // this interval belongs to the request already accepted.
                for (std::size_t attempt = 0; attempt < 2; ++attempt) {
                    uhd::rx_metadata_t drain_metadata;
                    const std::size_t drained = radio.rx->recv(
                        buffer.data(), buffer.size(), drain_metadata, 0.001, false
                    );
                    if (drained > 0) {
                        writer.feed(buffer.data(), drained, global);
                        global += drained;
                    }
                    if (drain_metadata.error_code
                        == uhd::rx_metadata_t::ERROR_CODE_TIMEOUT) {
                        break;
                    }
                }
                const double tx_lead =
                    response_time
                    - radio.usrp->get_time_now().get_real_secs();
                if (tx_lead < 0.0
                    || tx_lead > response_delay + 0.005) {
                    ++stale_responses_dropped;
                    start_rx(radio.rx);
                    detector.resume_after_rx_gap(global);
                    pending_response.reset();
                    continue;
                }
                minimum_tx_lead = std::min(minimum_tx_lead, tx_lead);
                maximum_tx_lead = std::max(maximum_tx_lead, tx_lead);
                const auto wait_deadline =
                    std::chrono::steady_clock::now()
                    + std::chrono::duration<double>(
                        response_delay + 0.005
                    );
                while (radio.usrp->get_time_now().get_real_secs()
                        < response_time
                    && std::chrono::steady_clock::now() < wait_deadline) {
                    std::this_thread::sleep_for(
                        std::chrono::microseconds(25)
                    );
                }
                const bool queued = send_now(
                    radio.tx,
                    guarded_response.data(),
                    guarded_response.size()
                );
                const double actual_send_time =
                    radio.usrp->get_time_now().get_real_secs();
                const double turnaround_error =
                    actual_send_time - response_time;
                minimum_turnaround_error = std::min(
                    minimum_turnaround_error, turnaround_error
                );
                maximum_turnaround_error = std::max(
                    maximum_turnaround_error, turnaround_error
                );
                if (queued) {
                    ++sent;
                    last_round = static_cast<std::int64_t>(round);
                }
                const double resume_time =
                    actual_send_time
                    + static_cast<double>(guarded_response.size()) / args.rate
                    + 0.0002;
                while (radio.usrp->get_time_now().get_real_secs()
                    < resume_time) {
                    std::this_thread::sleep_for(
                        std::chrono::microseconds(50)
                    );
                }
                start_rx(radio.rx);
                detector.resume_after_rx_gap(global);
                pending_response.reset();
            }
        }
    }
    stop_rx(radio.rx);
    std::size_t tx_burst_acks = 0;
    std::size_t tx_time_errors = 0;
    std::size_t tx_underflows = 0;
    std::size_t tx_other_events = 0;
    uhd::async_metadata_t async_metadata;
    while (radio.tx->recv_async_msg(async_metadata, 0.05)) {
        switch (async_metadata.event_code) {
            case uhd::async_metadata_t::EVENT_CODE_BURST_ACK:
                ++tx_burst_acks;
                break;
            case uhd::async_metadata_t::EVENT_CODE_TIME_ERROR:
                ++tx_time_errors;
                break;
            case uhd::async_metadata_t::EVENT_CODE_UNDERFLOW:
            case uhd::async_metadata_t::EVENT_CODE_UNDERFLOW_IN_PACKET:
                ++tx_underflows;
                break;
            default:
                ++tx_other_events;
                break;
        }
    }
    std::cout << "SUMMARY role=responder_cpp sent=" << sent
              << " captures=" << writer.records()
              << " detected=" << detected
              << " bf_verified=" << bf_verified
              << " bf_rejected=" << bf_rejected
              << " overflows=" << overflows
              << " last_round=" << last_round
              << " locked=" << (locked ? 1 : 0)
              << " phase_refined=" << (phase_refined ? 1 : 0)
              << " phase_refinement_ms="
              << applied_phase_refinement * 1000.0
              << " locked_phase_ms=" << locked_phase * 1000.0
              << " min_tx_lead_ms=" << minimum_tx_lead * 1000.0
              << " max_tx_lead_ms=" << maximum_tx_lead * 1000.0
              << " min_turnaround_error_ms="
              << minimum_turnaround_error * 1000.0
              << " max_turnaround_error_ms="
              << maximum_turnaround_error * 1000.0
              << " tx_burst_acks=" << tx_burst_acks
              << " tx_time_errors=" << tx_time_errors
              << " tx_underflows=" << tx_underflows
              << " tx_other_events=" << tx_other_events
              << " stale_responses_dropped="
              << stale_responses_dropped << "\n";
    std::cout << "ACQUISITION_PHASE_HISTOGRAM";
    for (const auto value : phase_counts) std::cout << " " << value;
    std::cout << "\n";
    return sent > 0 ? 0 : 5;
}

int run_initiator(const Args& args, Radio& radio, const std::vector<Sample>& bank) {
    CaptureWriter writer(args.output_prefix);
    const double period = args.period_ms / 1000.0;
    const double response_delay = args.response_delay_ms / 1000.0;
    double start_time = 0.0;
    std::mutex writer_mutex;
    std::atomic<bool> done{false};
    std::atomic<bool> rx_paused{false};
    std::vector<bool> seen(args.rounds, false);
    std::atomic<std::size_t> detected{0};
    std::atomic<std::size_t> scheduled_captures{0};
    std::array<std::size_t, 20> phase_histogram{};
    std::array<double, 20> phase_power_sum{};
    std::array<std::size_t, 20> phase_power_count{};
    // The initiator must see the response only a few milliseconds after its
    // own request. A short refractory suppresses duplicate STF plateaus
    // without hiding that response.
    const std::uint64_t refractory = static_cast<std::uint64_t>(
        std::llround(args.rate * 0.001)
    );
    EventDetector detector(
        args.rate,
        args.detector_threshold,
        args.minimum_power,
        refractory,
        [&](const std::uint64_t index, const double event_time) {
            detected.fetch_add(1);
            double phase = std::fmod(event_time - start_time, period);
            if (phase < 0.0) phase += period;
            const std::size_t bin = std::min<std::size_t>(
                phase_histogram.size() - 1,
                static_cast<std::size_t>(
                    std::floor(phase / period * phase_histogram.size())
                )
            );
            ++phase_histogram[bin];
            const double relative = event_time - start_time - response_delay;
            const auto round = static_cast<std::int64_t>(std::llround(relative / period));
            if (round < 0 || round >= static_cast<std::int64_t>(args.rounds)) return;
            const double expected =
                start_time + static_cast<double>(round) * period + response_delay;
            if (std::abs(event_time - expected) > 0.003) return;
            const std::size_t value = static_cast<std::size_t>(round);
            if (seen[value]) return;
            seen[value] = true;
            std::lock_guard<std::mutex> lock(writer_mutex);
            writer.add(value, index, event_time);
        }
    );
    std::cout << "READY initiator_cpp\n" << std::flush;
    const auto armed_start_unix_ns = wait_for_arm(args);
    const auto shared_start_unix_ns = args.start_unix_ns != 0
        ? args.start_unix_ns : armed_start_unix_ns;
    start_time = shared_start_unix_ns != 0
        ? wall_time_to_device_time(radio, shared_start_unix_ns)
        : radio.usrp->get_time_now().get_real_secs() + 2.0;
    std::thread receiver([&] {
        start_rx(radio.rx);
        std::vector<Sample> buffer(radio.rx->get_max_num_samps());
        std::uint64_t global = 0;
        std::size_t next_response_round = 0;
        while (!done.load()) {
            if (rx_paused.load()) {
                std::this_thread::sleep_for(std::chrono::microseconds(100));
                continue;
            }
            uhd::rx_metadata_t metadata;
            const std::size_t received = radio.rx->recv(
                buffer.data(), buffer.size(), metadata, 0.2, false
            );
            if (metadata.error_code == uhd::rx_metadata_t::ERROR_CODE_TIMEOUT) continue;
            if (metadata.error_code == uhd::rx_metadata_t::ERROR_CODE_OVERFLOW) {
                global += received;
                continue;
            }
            if (metadata.error_code != uhd::rx_metadata_t::ERROR_CODE_NONE) continue;
            const double time = metadata.time_spec.get_real_secs();
            double block_power = 0.0;
            for (std::size_t i = 0; i < received; ++i) {
                block_power += std::norm(buffer[i]);
            }
            block_power /= std::max<std::size_t>(received, 1);
            double power_phase = std::fmod(
                time - start_time
                    + 0.5 * static_cast<double>(received) / args.rate,
                period
            );
            if (power_phase < 0.0) power_phase += period;
            const std::size_t power_bin = std::min<std::size_t>(
                phase_power_sum.size() - 1,
                static_cast<std::size_t>(
                    std::floor(
                        power_phase / period * phase_power_sum.size()
                    )
                )
            );
            phase_power_sum[power_bin] += block_power;
            ++phase_power_count[power_bin];
            {
                std::lock_guard<std::mutex> lock(writer_mutex);
                writer.feed(buffer.data(), received, global);
                const double block_end =
                    time + static_cast<double>(received) / args.rate;
                while (next_response_round < args.rounds) {
                    const double capture_center =
                        start_time
                        + static_cast<double>(next_response_round) * period
                        + response_delay
                        + kObservedResponseOffsetSeconds;
                    if (capture_center >= block_end) break;
                    if (capture_center >= time) {
                        const auto event_index =
                            global
                            + static_cast<std::uint64_t>(
                                std::llround(
                                    (capture_center - time) * args.rate
                                )
                            );
                        // Keep the expected-grid counter for diagnostics.
                        // The actual response window is written by the RF
                        // detector callback above, avoiding any residual
                        // inter-host clock offset.
                        scheduled_captures.fetch_add(1);
                    }
                    ++next_response_round;
                }
            }
            detector.feed(buffer.data(), received, global, time);
            global += received;
        }
        stop_rx(radio.rx);
    });
    std::size_t sent = 0;
    for (std::size_t round = 0; round < args.rounds; ++round) {
        const double scheduled = start_time + static_cast<double>(round) * period;
        while (radio.usrp->get_time_now().get_real_secs() < scheduled - 0.01) {
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        const Sample* request = bank.data() + round * kFrameSamples;
        const bool queued = send_at(
            radio.tx, request, kFrameSamples, scheduled
        );
        while (radio.usrp->get_time_now().get_real_secs()
            < scheduled - 0.001) {
            std::this_thread::sleep_for(std::chrono::microseconds(100));
        }
        rx_paused.store(true);
        stop_rx(radio.rx);
        const double request_end =
            scheduled + static_cast<double>(kFrameSamples) / args.rate
            + 0.0002;
        while (radio.usrp->get_time_now().get_real_secs() < request_end) {
            std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
        start_rx(radio.rx);
        rx_paused.store(false);
        if (queued) ++sent;
    }
    while (radio.usrp->get_time_now().get_real_secs()
        < start_time + args.rounds * period + response_delay + 0.2) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    done.store(true);
    receiver.join();
    const std::size_t captures = std::count(seen.begin(), seen.end(), true);
    std::cout << "SUMMARY role=initiator_cpp sent=" << sent
              << " captures=" << writer.records()
              << " detector_captures=" << captures
              << " scheduled_captures=" << scheduled_captures.load()
              << " detected=" << detected.load() << "\n";
    std::cout << "PHASE_HISTOGRAM";
    for (const auto value : phase_histogram) std::cout << " " << value;
    std::cout << "\n";
    std::cout << "PHASE_POWER_DBFS";
    for (std::size_t i = 0; i < phase_power_sum.size(); ++i) {
        const double mean = phase_power_sum[i]
            / std::max<std::size_t>(phase_power_count[i], 1);
        std::cout << " " << 10.0 * std::log10(std::max(mean, 1.0e-20));
    }
    std::cout << "\n";
    return sent == args.rounds ? 0 : 4;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const Args args = parse_args(argc, argv);
        auto bank = read_bank(args);
        auto radio = make_radio(args);
        if (args.role == "initiator") return run_initiator(args, radio, bank);
        return run_responder(args, radio, bank);
    } catch (const std::exception& error) {
        std::cerr << "ERROR: " << error.what() << "\n";
        return 2;
    }
}
