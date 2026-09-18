#pragma once

#include "common/feature_frame.hpp"

#include <condition_variable>
#include <deque>
#include <exception>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <string>
#include <thread>

namespace sensing::io {

class FeatureJsonlWriter {
public:
    explicit FeatureJsonlWriter(
        const std::filesystem::path& path,
        bool asynchronous = false
    );

    ~FeatureJsonlWriter();

    void write(const FeatureFrame& frame);
    void close();

private:
    void writer_loop();

    std::ofstream output_;
    bool asynchronous_{false};
    bool closing_{false};
    bool closed_{false};
    std::mutex mutex_;
    std::condition_variable condition_;
    std::deque<std::string> pending_;
    std::exception_ptr writer_error_;
    std::thread writer_thread_;
};

}  // namespace sensing::io
