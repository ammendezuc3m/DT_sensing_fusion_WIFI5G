#pragma once

#include <complex>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>

namespace sensing {

struct IqReadResult {
    std::size_t samples_received{0};

    /*
     * Tiempo UHD exacto de la primera muestra recibida.
     *
     * timestamp_ticks usa el reloj local del dispositivo y
     * no es comparable con el de otro USRP sin una referencia
     * común. timestamp_ns se conserva por compatibilidad.
     */
    bool has_timestamp{false};
    std::uint64_t timestamp_ticks{0};
    std::uint64_t timestamp_ns{0};

    bool timeout{false};
    bool overflow{false};
    bool discontinuity{false};
};

class IIqSource {
public:
    virtual ~IIqSource() = default;

    [[nodiscard]]
    virtual std::string name() const = 0;

    virtual void start() = 0;
    virtual void stop() = 0;

    virtual IqReadResult read(
        std::span<std::complex<float>> output
    ) = 0;

    [[nodiscard]]
    virtual double sample_rate_hz() const = 0;

    [[nodiscard]]
    virtual double center_frequency_hz() const = 0;
};

}  // namespace sensing
