#pragma once

#include "waveforms/wifi_nonht/channel_estimator.hpp"
#include "waveforms/wifi_nonht/legacy_signal_decoder.hpp"
#include "waveforms/wifi_nonht/synchronizer.hpp"

#include <complex>
#include <cstddef>
#include <span>
#include <vector>

namespace sensing::wifi_nonht {

struct DataSymbolsResult {
    bool valid{false};

    std::size_t number_of_symbols{0};

    std::vector<std::complex<float>>
        equalized_data_subcarriers;
};

class DataSymbolExtractor {
public:
    [[nodiscard]]
    DataSymbolsResult extract(
        std::span<const std::complex<float>> samples,
        const SyncResult& sync,
        const ChannelEstimate& channel,
        const LegacySignalResult& lsig
    ) const;

    /*
     * Variante reutilizable por waveforms WiFi-like que insertan campos
     * propios después de L-SIG. ``data_start`` apunta al CP del primer símbolo.
     */
    [[nodiscard]]
    DataSymbolsResult extract_at(
        std::span<const std::complex<float>> samples,
        std::size_t data_start,
        std::size_t number_of_symbols,
        const ChannelEstimate& channel,
        bool correct_pilot_phase = false,
        std::size_t pilot_symbol_index_offset = 1U
    ) const;
};

}  // namespace sensing::wifi_nonht
