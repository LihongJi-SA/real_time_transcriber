#include "recorder.h"

#include <iostream>

#include "utils.h"

namespace {

constexpr int kFramesPerBuffer = 1024;
constexpr PaSampleFormat kSampleFormat = paFloat32;
constexpr float kEnergyThreshold = 3.0e-5f;
constexpr int kSilenceSamples = kSampleRate * 1;       // 1 second of silence ends an utterance
constexpr size_t kMaxChunkSamples = 30 * kSampleRate;  // Whisper only consumes 30 s

}  // namespace

Recorder::~Recorder() {
    stop();
}

void Recorder::start() {
    if (is_recording_) return;

    PaError err = Pa_Initialize();
    if (err != paNoError) throw PortAudioException(err);
    pa_initialized_ = true;

    err = Pa_OpenDefaultStream(&stream_,
                               1,  // mono input
                               0,  // no output
                               kSampleFormat,
                               kSampleRate,
                               kFramesPerBuffer,
                               nullptr,
                               nullptr);
    if (err != paNoError) {
        Pa_Terminate();
        pa_initialized_ = false;
        throw PortAudioException(err);
    }

    err = Pa_StartStream(stream_);
    if (err != paNoError) {
        Pa_CloseStream(stream_);
        stream_ = nullptr;
        Pa_Terminate();
        pa_initialized_ = false;
        throw PortAudioException(err);
    }

    is_recording_ = true;
    recording_thread_ = std::thread(&Recorder::recording_loop, this);
    std::cout << "Recording started, press <Enter> to stop." << std::endl;
}

void Recorder::stop() {
    if (!is_recording_) return;

    is_recording_ = false;
    if (recording_thread_.joinable()) {
        recording_thread_.join();
    }

    if (stream_) {
        Pa_StopStream(stream_);
        Pa_CloseStream(stream_);
        stream_ = nullptr;
    }
    if (pa_initialized_) {
        Pa_Terminate();
        pa_initialized_ = false;
    }
    std::cout << "Recording stopped..." << std::endl;
}

std::vector<float> Recorder::getChunk() {
    std::vector<float> chunk;
    std::lock_guard<std::mutex> lock(buffer_mutex_);
    if (!audio_buffer_.empty()) {
        chunk = std::move(audio_buffer_.front());
        audio_buffer_.pop();
    }
    return chunk;
}

std::vector<float> Recorder::waitChunk(std::chrono::milliseconds timeout) {
    std::unique_lock<std::mutex> lock(buffer_mutex_);
    buffer_cv_.wait_for(lock, timeout, [this] { return !audio_buffer_.empty(); });
    if (audio_buffer_.empty()) {
        return {};
    }
    std::vector<float> chunk = std::move(audio_buffer_.front());
    audio_buffer_.pop();
    return chunk;
}

void Recorder::recording_loop() {
    std::vector<float> buffer(kFramesPerBuffer);
    bool is_active = false;
    current_chunk_.reserve(kSampleRate * 4);

    while (is_recording_) {
        PaError err = Pa_ReadStream(stream_, buffer.data(), kFramesPerBuffer);
        if (err != paNoError) {
            std::cerr << "PortAudio error: " << Pa_GetErrorText(err) << std::endl;
            return;
        }
        const bool currently_active = detect_voice_activity(buffer);

        if (currently_active) {
            if (!is_active) {
                is_active = true;
                current_chunk_.clear();
            }
            silence_counter_ = 0;
            current_chunk_.insert(current_chunk_.end(), buffer.begin(), buffer.end());
        } else if (is_active) {
            silence_counter_ += kFramesPerBuffer;
            current_chunk_.insert(current_chunk_.end(), buffer.begin(), buffer.end());

            if (silence_counter_ >= kSilenceSamples) {
                is_active = false;
                process_audio_chunk(current_chunk_);
                current_chunk_.clear();
                silence_counter_ = 0;
            }
        }

        // Flush very long utterances so the queue cannot hold >30 s chunks
        // (Whisper truncates to 30 s anyway).
        if (is_active && current_chunk_.size() >= kMaxChunkSamples) {
            process_audio_chunk(current_chunk_);
            current_chunk_.clear();
            silence_counter_ = 0;
        }
    }

    if (!current_chunk_.empty()) {
        process_audio_chunk(current_chunk_);
    }
}

bool Recorder::detect_voice_activity(const std::vector<float>& buffer) {
    float energy = 0.0f;
    for (float sample : buffer) {
        energy += sample * sample;
    }
    energy /= static_cast<float>(buffer.size());
    return energy > kEnergyThreshold;
}

void Recorder::process_audio_chunk(std::vector<float>& chunk) {
    {
        std::lock_guard<std::mutex> lock(buffer_mutex_);
        audio_buffer_.push(std::move(chunk));
        while (audio_buffer_.size() > 100) {
            audio_buffer_.pop();
        }
    }
    buffer_cv_.notify_one();
}
