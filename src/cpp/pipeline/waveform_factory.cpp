#include "pipeline/waveform_factory.hpp"

#include "io/cf32_reader.hpp"
#include "waveforms/bf_like/bf_like_processor.hpp"
#include "waveforms/he_ndp_like/he_ndp_like_processor.hpp"
#include "waveforms/wifi_nonht/wifi_nonht_processor.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

namespace sensing {

namespace {

std::array<std::uint8_t,3> parse_oui(
    const std::string& text
) {
    std::array<std::uint8_t,3> oui{};

    unsigned int first = 0U;
    unsigned int second = 0U;
    unsigned int third = 0U;

    const int matched = std::sscanf(
        text.c_str(),
        "%x:%x:%x",
        &first,
        &second,
        &third
    );

    if (
        matched != 3
        || first > 0xFFU
        || second > 0xFFU
        || third > 0xFFU
    ) {
        throw std::invalid_argument(
            "OUI inválido: " + text
            + ". Formato esperado: 02:11:22"
        );
    }

    oui[0] = static_cast<std::uint8_t>(first);
    oui[1] = static_cast<std::uint8_t>(second);
    oui[2] = static_cast<std::uint8_t>(third);

    return oui;
}

}  // namespace

std::unique_ptr<IWaveformProcessor>
create_waveform_processor(
    const std::string& waveform_name,
    const nlohmann::json& config,
    const double sample_rate_hz
) {
    if (waveform_name == "wifi_nonht") {
        wifi_nonht::WifiNonHtProcessorConfig
            wifi_config;

        wifi_config.profile_id =
            config.value(
                "profile_id",
                static_cast<std::uint16_t>(1U)
            );

        /*
         * Detector.
         */
        wifi_config.detector.sample_rate_hz =
            sample_rate_hz;

        if (config.contains("detector")) {
            const auto& detector =
                config.at("detector");

            wifi_config.detector.lag_samples =
                detector.value(
                    "lag_samples",
                    std::size_t{16U}
                );

            wifi_config.detector.correlation_window =
                detector.value(
                    "correlation_window",
                    std::size_t{64U}
                );

            wifi_config.detector.metric_threshold =
                detector.value(
                    "metric_threshold",
                    0.70F
                );

            wifi_config.detector.minimum_plateau =
                detector.value(
                    "minimum_plateau",
                    std::size_t{32U}
                );

            wifi_config.detector.minimum_power =
                detector.value(
                    "minimum_power",
                    1.0e-7F
                );

            wifi_config.detector.minimum_packet_spacing =
                detector.value(
                    "minimum_packet_spacing",
                    std::size_t{2000U}
                );
        }

        /*
         * Sincronizador.
         */
        wifi_config.synchronizer.sample_rate_hz =
            sample_rate_hz;

        if (config.contains("synchronizer")) {
            const auto& synchronizer =
                config.at("synchronizer");

            wifi_config.synchronizer.search_before =
                synchronizer.value(
                    "search_before",
                    std::size_t{256U}
                );

            wifi_config.synchronizer.search_after =
                synchronizer.value(
                    "search_after",
                    std::size_t{640U}
                );

            wifi_config.synchronizer
                .minimum_preamble_metric =
                synchronizer.value(
                    "minimum_preamble_metric",
                    0.55F
                );

            wifi_config.synchronizer
                .maximum_absolute_coarse_cfo_hz =
                synchronizer.value(
                    "maximum_absolute_cfo_hz",
                    200000.0F
                );
        }

        /*
         * Referencias PHY.
         */
        wifi_config.preamble_reference =
            io::read_cf32_file(
                config.at("preamble_reference")
                    .get<std::string>()
            );

        wifi_config.lltf_frequency_reference =
            io::read_cf32_file(
                config.at("lltf_frequency_reference")
                    .get<std::string>()
            );

        /*
         * Decoder DATA.
         */
        if (config.contains("data_decoder")) {
            const auto& decoder =
                config.at("data_decoder");

            const unsigned int seed =
                decoder.value(
                    "scrambler_seed",
                    0x5DU
                );

            if (seed == 0U || seed > 0x7FU) {
                throw std::invalid_argument(
                    "scrambler_seed debe estar "
                    "entre 1 y 127"
                );
            }

            wifi_config.data_decoder.scrambler_seed =
                static_cast<std::uint8_t>(seed);

            wifi_config.data_decoder
                .require_zero_service =
                decoder.value(
                    "require_zero_service",
                    true
                );

            wifi_config.data_decoder
                .require_zero_encoded_tail =
                decoder.value(
                    "require_zero_encoded_tail",
                    true
                );
        }

        wifi_config.duplicate_tolerance_samples =
            config.value(
                "duplicate_tolerance_samples",
                std::uint64_t{512U}
            );

        wifi_config.include_psdu =
            config.value(
                "include_psdu",
                false
            );

        /*
         * Filtros WiFi. Todos son configurables.
         * Un campo vacío o ausente desactiva ese filtro.
         */
        if (config.contains("filters")) {
            const auto& filters =
                config.at("filters");

            wifi_config.filters.require_valid_fcs =
                filters.value(
                    "require_valid_fcs",
                    true
                );

            wifi_config.filters.require_beacon =
                filters.value(
                    "require_beacon",
                    true
                );

            wifi_config.filters.ssid =
                filters.value(
                    "ssid",
                    std::string{}
                );

            wifi_config.filters.bssid =
                filters.value(
                    "bssid",
                    std::string{}
                );

            const std::string oui_text =
                filters.value(
                    "vendor_oui",
                    std::string{}
                );

            if (!oui_text.empty()) {
                wifi_config.filters
                    .require_vendor_oui = true;

                wifi_config.filters.vendor_oui =
                    parse_oui(oui_text);
            }

            if (filters.contains("vendor_type")) {
                const unsigned int value =
                    filters.at("vendor_type")
                        .get<unsigned int>();

                if (value > 0xFFU) {
                    throw std::invalid_argument(
                        "vendor_type fuera de rango"
                    );
                }

                wifi_config.filters
                    .require_vendor_type = true;

                wifi_config.filters.vendor_type =
                    static_cast<std::uint8_t>(
                        value
                    );
            }

            wifi_config.filters.vendor_magic =
                filters.value(
                    "vendor_magic",
                    std::string{}
                );

            if (filters.contains("vendor_version")) {
                const unsigned int value =
                    filters.at("vendor_version")
                        .get<unsigned int>();

                if (value > 0xFFU) {
                    throw std::invalid_argument(
                        "vendor_version fuera de rango"
                    );
                }

                wifi_config.filters
                    .require_vendor_version = true;

                wifi_config.filters.vendor_version =
                    static_cast<std::uint8_t>(
                        value
                    );
            }

            if (
                filters.contains("transmitter_id")
            ) {
                const unsigned int value =
                    filters.at("transmitter_id")
                        .get<unsigned int>();

                if (value > 0xFFFFU) {
                    throw std::invalid_argument(
                        "transmitter_id fuera de rango"
                    );
                }

                wifi_config.filters
                    .require_transmitter_id = true;

                wifi_config.filters.transmitter_id =
                    static_cast<std::uint16_t>(
                        value
                    );
            }

            if (
                filters.contains("experiment_id")
            ) {
                const unsigned int value =
                    filters.at("experiment_id")
                        .get<unsigned int>();

                if (value > 0xFFFFU) {
                    throw std::invalid_argument(
                        "experiment_id fuera de rango"
                    );
                }

                wifi_config.filters
                    .require_experiment_id = true;

                wifi_config.filters.experiment_id =
                    static_cast<std::uint16_t>(
                        value
                    );
            }
        }

        return std::make_unique<
            wifi_nonht::WifiNonHtProcessor
        >(
            std::move(wifi_config),
            sample_rate_hz
        );
    }

    if (
        waveform_name == "bf_like"
        || waveform_name == "beamforming"
        || waveform_name
            == "beamforming_training"
    ) {
        bf_like::BfLikeProcessorConfig bf_config;
        bf_config.profile_id = config.value(
            "profile_id", static_cast<std::uint16_t>(1U)
        );
        bf_config.detector.sample_rate_hz = sample_rate_hz;
        if (config.contains("detector")) {
            const auto& detector = config.at("detector");
            bf_config.detector.lag_samples = detector.value(
                "lag_samples", std::size_t{16U}
            );
            bf_config.detector.correlation_window = detector.value(
                "correlation_window", std::size_t{64U}
            );
            bf_config.detector.metric_threshold = detector.value(
                "metric_threshold", 0.70F
            );
            bf_config.detector.minimum_plateau = detector.value(
                "minimum_plateau", std::size_t{32U}
            );
            bf_config.detector.minimum_power = detector.value(
                "minimum_power", 1.0e-7F
            );
            bf_config.detector.minimum_packet_spacing = detector.value(
                "minimum_packet_spacing", std::size_t{2000U}
            );
        }
        bf_config.synchronizer.sample_rate_hz = sample_rate_hz;
        if (config.contains("synchronizer")) {
            const auto& synchronizer = config.at("synchronizer");
            bf_config.synchronizer.search_before = synchronizer.value(
                "search_before", std::size_t{256U}
            );
            bf_config.synchronizer.search_after = synchronizer.value(
                "search_after", std::size_t{640U}
            );
            bf_config.synchronizer.minimum_preamble_metric = synchronizer.value(
                "minimum_preamble_metric", 0.55F
            );
            bf_config.synchronizer.maximum_absolute_coarse_cfo_hz =
                synchronizer.value("maximum_absolute_cfo_hz", 200000.0F);
        }
        bf_config.preamble_reference = io::read_cf32_file(
            config.at("preamble_reference").get<std::string>()
        );
        bf_config.lltf_frequency_reference = io::read_cf32_file(
            config.at("lltf_frequency_reference").get<std::string>()
        );
        if (config.contains("data_decoder")) {
            const auto& decoder = config.at("data_decoder");
            const unsigned int seed = decoder.value("scrambler_seed", 0x5DU);
            if (seed == 0U || seed > 0x7FU) {
                throw std::invalid_argument(
                    "scrambler_seed debe estar entre 1 y 127"
                );
            }
            bf_config.data_decoder.scrambler_seed =
                static_cast<std::uint8_t>(seed);
            bf_config.data_decoder.require_zero_service = decoder.value(
                "require_zero_service", true
            );
            bf_config.data_decoder.require_zero_encoded_tail = decoder.value(
                "require_zero_encoded_tail", true
            );
        }
        bf_config.duplicate_tolerance_samples = config.value(
            "duplicate_tolerance_samples", std::uint64_t{512U}
        );
        bf_config.include_bf_data = config.value("include_bf_data", false);
        if (config.contains("filters")) {
            const auto& filters = config.at("filters");
            if (filters.contains("experiment_id")) {
                const auto value = filters.at("experiment_id").get<std::uint64_t>();
                if (value > 0xFFFFFFFFULL) {
                    throw std::invalid_argument("experiment_id fuera de rango");
                }
                bf_config.filters.require_experiment_id = true;
                bf_config.filters.experiment_id = static_cast<std::uint32_t>(value);
            }
            if (filters.contains("transmitter_id")) {
                const auto value = filters.at("transmitter_id").get<unsigned int>();
                if (value > 0xFFFFU) {
                    throw std::invalid_argument("transmitter_id fuera de rango");
                }
                bf_config.filters.require_transmitter_id = true;
                bf_config.filters.transmitter_id = static_cast<std::uint16_t>(value);
            }
            if (filters.contains("receiver_group_id")) {
                const auto value =
                    filters.at("receiver_group_id").get<unsigned int>();
                if (value > 0xFFFFU) {
                    throw std::invalid_argument("receiver_group_id fuera de rango");
                }
                bf_config.filters.require_receiver_group_id = true;
                bf_config.filters.receiver_group_id =
                    static_cast<std::uint16_t>(value);
            }
        }
        return std::make_unique<bf_like::BfLikeProcessor>(
            std::move(bf_config), sample_rate_hz
        );
    }

    if (waveform_name == "he_ndp_like") {
        he_ndp_like::ProcessorConfig he_config;
        he_config.detector.sample_rate_hz = sample_rate_hz;
        if (config.contains("detector")) {
            const auto& detector = config.at("detector");
            he_config.detector.lag_samples = detector.value("lag_samples", std::size_t{32U});
            he_config.detector.correlation_window = detector.value("correlation_window", std::size_t{128U});
            he_config.detector.metric_threshold = detector.value("metric_threshold", 0.70F);
            he_config.detector.minimum_plateau = detector.value("minimum_plateau", std::size_t{64U});
            he_config.detector.minimum_power = detector.value("minimum_power", 1.0e-7F);
            he_config.detector.minimum_packet_spacing = detector.value("minimum_packet_spacing", std::size_t{5000U});
        } else {
            he_config.detector.lag_samples = 32U;
            he_config.detector.correlation_window = 128U;
            he_config.detector.minimum_plateau = 64U;
            he_config.detector.minimum_packet_spacing = 5000U;
        }
        he_config.synchronizer.sample_rate_hz = sample_rate_hz;
        if (config.contains("synchronizer")) {
            const auto& synchronizer = config.at("synchronizer");
            he_config.synchronizer.search_before = synchronizer.value("search_before", std::size_t{512U});
            he_config.synchronizer.search_after = synchronizer.value("search_after", std::size_t{1280U});
            he_config.synchronizer.minimum_preamble_metric = synchronizer.value("minimum_preamble_metric", 0.50F);
            he_config.synchronizer.maximum_absolute_coarse_cfo_hz = synchronizer.value("maximum_absolute_cfo_hz", 300000.0F);
            he_config.minimum_lltf_timing_metric =
                synchronizer.value("minimum_lltf_timing_metric", 0.0F);
            he_config.minimum_he_ltf_repetition_metric =
                synchronizer.value("minimum_he_ltf_repetition_metric", 0.0F);
        }
        he_config.preamble_reference = io::read_cf32_file(
            config.at("preamble_reference").get<std::string>());
        he_config.duplicate_tolerance_samples = config.value(
            "duplicate_tolerance_samples", std::uint64_t{1024U});
        he_config.include_alb_data = config.value("include_alb_data", false);
        he_config.log_synchronized_candidates =
            config.value("log_synchronized_candidates", false);
        if (config.contains("filters")) {
            const auto& filters = config.at("filters");
            if (filters.contains("experiment_id")) {
                const auto value = filters.at("experiment_id").get<std::uint64_t>();
                if (value > 0xFFFFFFFFULL) throw std::invalid_argument("experiment_id fuera de rango");
                he_config.filters.require_experiment_id = true;
                he_config.filters.experiment_id = static_cast<std::uint32_t>(value);
            }
            if (filters.contains("transmitter_id")) {
                const auto value = filters.at("transmitter_id").get<unsigned int>();
                if (value > 0xFFFFU) throw std::invalid_argument("transmitter_id fuera de rango");
                he_config.filters.require_transmitter_id = true;
                he_config.filters.transmitter_id = static_cast<std::uint16_t>(value);
            }
            if (filters.contains("receiver_group_id")) {
                const auto value = filters.at("receiver_group_id").get<unsigned int>();
                if (value > 0xFFFFU) throw std::invalid_argument("receiver_group_id fuera de rango");
                he_config.filters.require_receiver_group_id = true;
                he_config.filters.receiver_group_id = static_cast<std::uint16_t>(value);
            }
        }
        if (std::abs(sample_rate_hz - 20.0e6) <= 1.0) {
            return std::make_unique<he_ndp_like::HeNdpLike20Processor>(
                std::move(he_config), sample_rate_hz);
        }
        if (std::abs(sample_rate_hz - 40.0e6) <= 1.0) {
            return std::make_unique<he_ndp_like::HeNdpLikeProcessor>(
                std::move(he_config), sample_rate_hz);
        }
        throw std::invalid_argument(
            "HE NDP-like requires 20 Msps or 40 Msps");
    }

    if (waveform_name == "wifi_ndp") {
        throw std::runtime_error(
            "El procesador WiFi NDP todavía "
            "no está implementado"
        );
    }

    if (waveform_name == "custom_ofdm") {
        throw std::runtime_error(
            "El procesador Custom OFDM todavía "
            "no está implementado"
        );
    }

    if (waveform_name == "nr_ssb") {
        throw std::runtime_error(
            "El procesador NR SSB todavía "
            "no está implementado"
        );
    }

    if (waveform_name == "raw_reference") {
        throw std::runtime_error(
            "El procesador Raw Reference todavía "
            "no está implementado"
        );
    }

    throw std::invalid_argument(
        "Waveform desconocida: "
        + waveform_name
    );
}

}  // namespace sensing
