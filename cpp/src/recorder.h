#pragma once

#ifndef RECORDER_H
#define RECORDER_H

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <queue>
#include <stdexcept>
#include <thread>
#include <vector>

#include "portaudio.h"

class PortAudioException : public std::runtime_error {
public:
    explicit PortAudioException(PaError err) : std::runtime_error(Pa_GetErrorText(err)), error(err) {}
    PaError error;
};

class Recorder {
public:
    Recorder() = default;
    ~Recorder();

    void start();
    void stop();

    // Non-blocking pop of the next completed utterance chunk (empty if none).
    std::vector<float> getChunk();

    // Blocks until a chunk is available or the timeout expires.
    std::vector<float> waitChunk(std::chrono::milliseconds timeout);

private:
    PaStream* stream_ = nullptr;
    bool pa_initialized_ = false;
    std::atomic<bool> is_recording_{false};
    std::thread recording_thread_;

    std::queue<std::vector<float>> audio_buffer_;
    std::mutex buffer_mutex_;
    std::condition_variable buffer_cv_;

    std::vector<float> current_chunk_;
    int silence_counter_ = 0;

    void recording_loop();
    static bool detect_voice_activity(const std::vector<float>& buffer);
    void process_audio_chunk(std::vector<float>& chunk);
};

#endif  // RECORDER_H
