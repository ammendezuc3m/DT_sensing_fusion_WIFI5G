#include "io/csi_raw_writer.hpp"

#include <complex>
#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <vector>

namespace sensing::io {

CsiRawWriter::CsiRawWriter(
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

    output_.open(
        path,
        std::ios::binary | std::ios::trunc
    );

    if (!output_) {
        throw std::runtime_error(
            "No se pudo crear el fichero CSI raw: "
            + path.string()
        );
    }

    if (asynchronous_) {
        writer_thread_ = std::thread{
            &CsiRawWriter::writer_loop,
            this
        };
    }
}

CsiRawWriter::~CsiRawWriter() {
    try {
        close();
    } catch (...) {
    }
}

void CsiRawWriter::write(
    const FeatureFrame& frame
) {
    static_assert(
        sizeof(ComplexFloat32) == 2 * sizeof(float)
    );

    if (frame.complex_features.empty()) {
        return;
    }

    std::vector<ComplexFloat32> values;
    values.reserve(frame.complex_features.size());

    for (const auto& value :
         frame.complex_features) {
        values.push_back({
            value.real(),
            value.imag()
        });
    }

    if (asynchronous_) {
        std::lock_guard lock{mutex_};
        if (writer_error_) {
            std::rethrow_exception(writer_error_);
        }
        if (closing_) {
            throw std::logic_error("CsiRawWriter cerrado");
        }
        pending_.push_back(std::move(values));
        ++frames_written_;
        condition_.notify_one();
        return;
    }

    output_.write(
        reinterpret_cast<const char*>(
            values.data()
        ),
        static_cast<std::streamsize>(
            values.size()
            * sizeof(ComplexFloat32)
        )
    );

    output_.flush();

    if (!output_) {
        throw std::runtime_error(
            "Error escribiendo CSI raw"
        );
    }

    ++frames_written_;
}

void CsiRawWriter::writer_loop() {
    try {
        while (true) {
            std::vector<ComplexFloat32> values;
            {
                std::unique_lock lock{mutex_};
                condition_.wait(lock, [&] {
                    return closing_ || !pending_.empty();
                });
                if (pending_.empty()) {
                    break;
                }
                values = std::move(pending_.front());
                pending_.pop_front();
            }

            output_.write(
                reinterpret_cast<const char*>(values.data()),
                static_cast<std::streamsize>(
                    values.size() * sizeof(ComplexFloat32)
                )
            );
            output_.flush();
            if (!output_) {
                throw std::runtime_error(
                    "Error escribiendo CSI raw"
                );
            }
        }
    } catch (...) {
        std::lock_guard lock{mutex_};
        writer_error_ = std::current_exception();
    }
}

void CsiRawWriter::close() {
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
            "Error cerrando CsiRawWriter"
        );
    }
}

std::size_t CsiRawWriter::frames_written()
    const noexcept {
    return frames_written_;
}

}  // namespace sensing::io
