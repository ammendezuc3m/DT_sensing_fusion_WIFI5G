#pragma once

#include "common/feature_frame.hpp"

#include <cstddef>
#include <condition_variable>
#include <deque>
#include <exception>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <thread>
#include <vector>

namespace sensing::io {

class CsiRawWriter {
public:
    explicit CsiRawWriter(
        const std::filesystem::path& path,
        bool asynchronous = false
    );

    ~CsiRawWriter();

    void write(const FeatureFrame& frame);
    void close();

    [[nodiscard]]
    std::size_t frames_written() const noexcept;

private:
    struct ComplexFloat32 {
        float real;
        float imag;
    };

    void writer_loop();

    std::ofstream output_;
    std::size_t frames_written_{0};
    bool asynchronous_{false};
    bool closing_{false};
    bool closed_{false};
    std::mutex mutex_;
    std::condition_variable condition_;
    std::deque<std::vector<ComplexFloat32>> pending_;
    std::exception_ptr writer_error_;
    std::thread writer_thread_;
};

}  // namespace sensing::io
