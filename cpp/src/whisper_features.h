#pragma once

#include <vector>

// Whisper log-mel feature extraction (matches transformers'
// WhisperFeatureExtractor; tokenizer/config files live in models/whisper/kv).
//
// Input: mono float32 audio at 16 kHz, any length.
// Output: 80 * 3000 floats, row-major [80 mels][3000 frames] (flattened
// shape [1, 80, 3000] expected by whisper.onnx). Audio shorter than 30 s is
// zero-padded, longer audio is truncated.
inline constexpr int kWhisperSampleRate = 16000;
inline constexpr int kWhisperNMels = 80;
inline constexpr int kWhisperFFT = 400;
inline constexpr int kWhisperHop = 160;
inline constexpr int kWhisperChunkSamples = 30 * kWhisperSampleRate;  // 480000
inline constexpr int kWhisperFrames = 3000;

std::vector<float> extract_whisper_features(const std::vector<float>& audio);
