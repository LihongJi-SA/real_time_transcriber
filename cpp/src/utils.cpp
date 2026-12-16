#include "utils.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <sstream>
#include <stdexcept>

#include <samplerate.h>
#include <sndfile.h>

size_t argmax(const float* data, size_t length) {
    if (length == 0) {
        throw std::runtime_error("argmax called with empty input");
    }
    return static_cast<size_t>(std::max_element(data, data + length) - data);
}

static std::unordered_map<int, std::string> parse_vocab_file(const std::string& file_path) {
    std::ifstream file(file_path);
    if (!file.is_open()) {
        throw std::runtime_error("Failed to open vocab file: " + file_path);
    }

    std::unordered_map<int, std::string> vocab;
    std::string line;
    while (std::getline(file, line)) {
        std::istringstream iss(line);
        std::string word;
        int index;
        if (std::getline(iss, word, '\t') && (iss >> index)) {
            vocab[index] = word;
        }
    }
    return vocab;
}

std::unordered_map<int, std::string> load_vocab_id_to_token(const std::string& file_path) {
    return parse_vocab_file(file_path);
}

std::unordered_map<std::string, int> load_vocab_token_to_id(const std::string& file_path) {
    auto id_to_token = parse_vocab_file(file_path);
    std::unordered_map<std::string, int> token_to_id;
    token_to_id.reserve(id_to_token.size());
    for (auto& [id, token] : id_to_token) {
        token_to_id[token] = id;
    }
    return token_to_id;
}

std::filesystem::path find_project_root(const char* argv0) {
    std::error_code ec;
    std::vector<std::filesystem::path> candidates;
    if (argv0 != nullptr) {
        auto exe = std::filesystem::weakly_canonical(std::filesystem::path(argv0), ec);
        if (!ec && !exe.empty()) {
            candidates.push_back(exe.parent_path());
            candidates.push_back(exe.parent_path().parent_path());
        }
    }
    auto cwd = std::filesystem::current_path(ec);
    if (!ec) {
        candidates.push_back(cwd);
        candidates.push_back(cwd / "..");
    }
    for (const auto& candidate : candidates) {
        std::error_code exists_ec;
        const bool has_kv =
            std::filesystem::exists(candidate / "models/whisper/kv/encoder_model.onnx", exists_ec);
        const bool has_legacy =
            std::filesystem::exists(candidate / "models/whisper/legacy/whisper.onnx", exists_ec);
        if (has_kv || has_legacy) {
            auto canonical = std::filesystem::weakly_canonical(candidate, ec);
            return ec ? candidate : canonical;
        }
    }
    throw std::runtime_error("Could not locate project root (models/whisper/kv or models/whisper/legacy)");
}

std::string read_file_string(const std::string& file_path) {
    std::ifstream file(file_path);
    if (!file.is_open()) {
        throw std::runtime_error("Could not open file: " + file_path);
    }
    std::ostringstream buffer;
    buffer << file.rdbuf();
    return buffer.str();
}

std::vector<float> load_audio_data(const std::string& filename) {
    SF_INFO sfinfo{};
    SNDFILE* file = sf_open(filename.c_str(), SFM_READ, &sfinfo);
    if (!file) {
        throw std::runtime_error("Error opening audio file: " + filename);
    }
    if (sfinfo.channels <= 0 || sfinfo.frames <= 0) {
        sf_close(file);
        throw std::runtime_error("Audio file has no samples: " + filename);
    }

    // Read interleaved float samples; libsndfile converts any PCM subtype to
    // normalized float [-1, 1].
    const size_t total_samples = static_cast<size_t>(sfinfo.frames) * static_cast<size_t>(sfinfo.channels);
    std::vector<float> interleaved(total_samples);
    sf_count_t read = sf_readf_float(file, interleaved.data(), sfinfo.frames);
    sf_close(file);
    if (read <= 0) {
        throw std::runtime_error("Failed to read audio file: " + filename);
    }
    interleaved.resize(static_cast<size_t>(read) * static_cast<size_t>(sfinfo.channels));

    // Downmix to mono by averaging channels.
    std::vector<float> mono(static_cast<size_t>(read));
    if (sfinfo.channels == 1) {
        mono = std::move(interleaved);
    } else {
        for (size_t i = 0; i < mono.size(); ++i) {
            float sum = 0.0f;
            for (int c = 0; c < sfinfo.channels; ++c) {
                sum += interleaved[i * sfinfo.channels + c];
            }
            mono[i] = sum / static_cast<float>(sfinfo.channels);
        }
    }

    if (sfinfo.samplerate == kSampleRate) {
        return mono;
    }

    // Resample with libsamplerate (band-limited sinc interpolation).
    SRC_DATA src_data{};
    const double ratio = static_cast<double>(kSampleRate) / static_cast<double>(sfinfo.samplerate);
    std::vector<float> resampled(static_cast<size_t>(std::ceil(mono.size() * ratio)) + 16);
    src_data.data_in = mono.data();
    src_data.input_frames = static_cast<long>(mono.size());
    src_data.data_out = resampled.data();
    src_data.output_frames = static_cast<long>(resampled.size());
    src_data.src_ratio = ratio;
    src_data.end_of_input = 1;

    int err = src_simple(&src_data, SRC_SINC_MEDIUM_QUALITY, 1);
    if (err != 0) {
        throw std::runtime_error(std::string("Resampling failed: ") + src_strerror(err));
    }
    resampled.resize(static_cast<size_t>(src_data.output_frames_gen));
    return resampled;
}

bool endsWith(const std::string& str, const std::string& suffix) {
    if (str.size() < suffix.size()) {
        return false;
    }
    return str.compare(str.size() - suffix.size(), suffix.size(), suffix) == 0;
}
