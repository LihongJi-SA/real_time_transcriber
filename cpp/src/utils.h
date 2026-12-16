#pragma once

#include <chrono>
#include <cstddef>
#include <filesystem>
#include <cstdint>
#include <iostream>
#include <string>
#include <unordered_map>
#include <vector>

inline constexpr int kSampleRate = 16000;

// Index of the maximum value in [data, data + length). Throws on empty input.
size_t argmax(const float* data, size_t length);

std::unordered_map<int, std::string> load_vocab_id_to_token(const std::string& file_path);
std::unordered_map<std::string, int> load_vocab_token_to_id(const std::string& file_path);

std::string read_file_string(const std::string& file_path);

// Locates the repository root containing models/whisper/kv or models/whisper/legacy,
// searching relative to the executable path and the current directory.
std::filesystem::path find_project_root(const char* argv0);
std::vector<float> load_audio_data(const std::string& filename);

bool endsWith(const std::string& str, const std::string& suffix = "@@");

class Timer {
public:
    explicit Timer(const std::string& model_type)
        : start_(std::chrono::steady_clock::now()), model_(model_type) {}

    ~Timer() {
        auto end = std::chrono::steady_clock::now();
        float ms = std::chrono::duration<float, std::milli>(end - start_).count();
        std::cout << model_ << " took " << ms << " ms.\n";
    }

private:
    std::chrono::steady_clock::time_point start_;
    std::string model_;
};
