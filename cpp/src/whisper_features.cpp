#include "whisper_features.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <stdexcept>
#include <vector>

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr int kNumFreqBins = kWhisperFFT / 2 + 1;  // 201

// ---------------------------------------------------------------------------
// FFT: radix-2 Cooley-Tukey plus Bluestein for the 400-point transform.
// ---------------------------------------------------------------------------

void fft_radix2(std::vector<std::complex<double>>& a, bool inverse) {
    const size_t n = a.size();
    for (size_t i = 1, j = 0; i < n; ++i) {
        size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) {
            j ^= bit;
        }
        j ^= bit;
        if (i < j) {
            std::swap(a[i], a[j]);
        }
    }
    for (size_t len = 2; len <= n; len <<= 1) {
        const double angle = 2.0 * kPi / static_cast<double>(len) * (inverse ? 1.0 : -1.0);
        const std::complex<double> wlen(std::cos(angle), std::sin(angle));
        const size_t half = len >> 1;
        for (size_t i = 0; i < n; i += len) {
            std::complex<double> w(1.0, 0.0);
            for (size_t j = 0; j < half; ++j) {
                const std::complex<double> u = a[i + j];
                const std::complex<double> v = a[i + j + half] * w;
                a[i + j] = u + v;
                a[i + j + half] = u - v;
                w *= wlen;
            }
        }
    }
    if (inverse) {
        const double inv_n = 1.0 / static_cast<double>(n);
        for (auto& x : a) {
            x *= inv_n;
        }
    }
}

// Bluestein FFT plan for a fixed transform length N (used for N = 400).
struct BluesteinPlan {
    int n = 0;
    int m = 1;
    std::vector<std::complex<double>> chirp;   // length n
    std::vector<std::complex<double>> kernel;  // FFT of b, length m
    std::vector<std::complex<double>> buffer;  // scratch, length m

    explicit BluesteinPlan(int length) : n(length), chirp(length), buffer(m) {
        while (m < 2 * n - 1) {
            m <<= 1;
        }
        buffer.assign(m, {0.0, 0.0});
        kernel.assign(m, {0.0, 0.0});
        for (int k = 0; k < n; ++k) {
            const double angle = -kPi * static_cast<double>(k) * static_cast<double>(k) / static_cast<double>(n);
            chirp[k] = std::complex<double>(std::cos(angle), std::sin(angle));
        }
        kernel[0] = std::conj(chirp[0]);
        for (int k = 1; k < n; ++k) {
            const std::complex<double> b = std::conj(chirp[k]);
            kernel[k] = b;
            kernel[m - k] = b;
        }
        fft_radix2(kernel, false);
    }

    // Computes the full n-point DFT of a real input of length n (in `frame`).
    // Writes the first kNumFreqBins power values |X[k]|^2 into `power`.
    void power_spectrum(const double* frame, double* power) {
        std::fill(buffer.begin(), buffer.end(), std::complex<double>(0.0, 0.0));
        for (int k = 0; k < n; ++k) {
            buffer[k] = frame[k] * chirp[k];
        }
        fft_radix2(buffer, false);
        for (int k = 0; k < m; ++k) {
            buffer[k] *= kernel[k];
        }
        fft_radix2(buffer, true);
        for (int k = 0; k < kNumFreqBins; ++k) {
            const std::complex<double> x = buffer[k] * chirp[k];
            power[k] = x.real() * x.real() + x.imag() * x.imag();
        }
    }
};

// ---------------------------------------------------------------------------
// Mel filter bank (Slaney scale + Slaney area normalization), matching
// transformers.audio_utils.mel_filter_bank.
// ---------------------------------------------------------------------------

double hertz_to_mel_slaney(double freq) {
    constexpr double kMinLogHertz = 1000.0;
    constexpr double kMinLogMel = 15.0;
    const double logstep = 27.0 / std::log(6.4);
    if (freq >= kMinLogHertz) {
        return kMinLogMel + std::log(freq / kMinLogHertz) * logstep;
    }
    return 3.0 * freq / 200.0;
}

double mel_to_hertz_slaney(double mel) {
    constexpr double kMinLogHertz = 1000.0;
    constexpr double kMinLogMel = 15.0;
    const double logstep = std::log(6.4) / 27.0;
    if (mel >= kMinLogMel) {
        return kMinLogHertz * std::exp(logstep * (mel - kMinLogMel));
    }
    return 200.0 * mel / 3.0;
}

// Returns [num_frequency_bins][num_mel_filters] row-major.
std::vector<double> create_mel_filter_bank() {
    constexpr int kNumFilters = kWhisperNMels;
    const double mel_min = hertz_to_mel_slaney(0.0);
    const double mel_max = hertz_to_mel_slaney(8000.0);

    std::vector<double> mel_freqs(kNumFilters + 2);
    std::vector<double> filter_freqs(kNumFilters + 2);
    for (int i = 0; i < kNumFilters + 2; ++i) {
        mel_freqs[i] = mel_min + (mel_max - mel_min) * static_cast<double>(i) / static_cast<double>(kNumFilters + 1);
        filter_freqs[i] = mel_to_hertz_slaney(mel_freqs[i]);
    }

    std::vector<double> fft_freqs(kNumFreqBins);
    for (int bin = 0; bin < kNumFreqBins; ++bin) {
        fft_freqs[bin] = static_cast<double>(bin) * 8000.0 / static_cast<double>(kNumFreqBins - 1);
    }

    std::vector<double> filters(static_cast<size_t>(kNumFreqBins) * kNumFilters, 0.0);
    std::vector<double> filter_diff(kNumFilters + 1);
    for (int j = 0; j <= kNumFilters; ++j) {
        filter_diff[j] = filter_freqs[j + 1] - filter_freqs[j];
    }
    for (int bin = 0; bin < kNumFreqBins; ++bin) {
        for (int j = 0; j < kNumFilters; ++j) {
            // down_slopes = -(filter_freqs[j] - fft_freq) / diff[j]
            // up_slopes   = (filter_freqs[j+2] - fft_freq) / diff[j+1]
            const double down = (fft_freqs[bin] - filter_freqs[j]) / filter_diff[j];
            const double up = (filter_freqs[j + 2] - fft_freqs[bin]) / filter_diff[j + 1];
            const double value = std::max(0.0, std::min(down, up));
            // Slaney area normalization.
            const double enorm = 2.0 / (filter_freqs[j + 2] - filter_freqs[j]);
            filters[static_cast<size_t>(bin) * kNumFilters + j] = value * enorm;
        }
    }
    return filters;
}

}  // namespace

std::vector<float> extract_whisper_features(const std::vector<float>& audio) {
    // 1. Pad/truncate to 30 seconds.
    std::vector<double> waveform(kWhisperChunkSamples, 0.0);
    const size_t copy_n = std::min<size_t>(audio.size(), static_cast<size_t>(kWhisperChunkSamples));
    for (size_t i = 0; i < copy_n; ++i) {
        waveform[i] = static_cast<double>(audio[i]);
    }

    // 2. Periodic Hann window: np.hanning(n_fft + 1)[:-1].
    std::vector<double> window(kWhisperFFT);
    for (int i = 0; i < kWhisperFFT; ++i) {
        window[i] = 0.5 - 0.5 * std::cos(2.0 * kPi * static_cast<double>(i) / static_cast<double>(kWhisperFFT));
    }

    // 3. Center reflect padding of n_fft / 2 samples on both sides.
    constexpr int kPad = kWhisperFFT / 2;  // 200
    const int padded_len = kWhisperChunkSamples + 2 * kPad;
    std::vector<double> padded(padded_len);
    for (int i = 0; i < kPad; ++i) {
        padded[i] = waveform[kPad - i];
        // Right pad index (padded_len - 1 - i) mirrors waveform[N - 1 - kPad + i].
        padded[padded_len - 1 - i] = waveform[kWhisperChunkSamples - 1 - kPad + i];
    }
    for (int i = 0; i < kWhisperChunkSamples; ++i) {
        padded[kPad + i] = waveform[i];
    }

    static const std::vector<double> mel_filters = create_mel_filter_bank();

    // 4. STFT power + mel projection, into [80][3000] layout.
    std::vector<double> log_mel(static_cast<size_t>(kWhisperNMels) * kWhisperFrames, 0.0);
    BluesteinPlan plan(kWhisperFFT);
    std::vector<double> frame(kWhisperFFT);
    std::vector<double> power(kNumFreqBins);

    for (int t = 0; t < kWhisperFrames; ++t) {
        // Total frames produced by the centered STFT is 3001; the reference
        // drops the last one, so frames 0..2999 are used.
        const int offset = t * kWhisperHop;
        for (int i = 0; i < kWhisperFFT; ++i) {
            frame[i] = padded[offset + i] * window[i];
        }
        plan.power_spectrum(frame.data(), power.data());
        for (int m = 0; m < kWhisperNMels; ++m) {
            double acc = 0.0;
            for (int bin = 0; bin < kNumFreqBins; ++bin) {
                acc += power[bin] * mel_filters[static_cast<size_t>(bin) * kWhisperNMels + m];
            }
            // spectrogram(): np.maximum(mel_floor, ...), log10.
            log_mel[static_cast<size_t>(m) * kWhisperFrames + t] = std::log10(std::max(acc, 1e-10));
        }
    }

    // 5. Whisper dynamic-range compression and scaling.
    double max_log = log_mel[0];
    for (double v : log_mel) {
        max_log = std::max(max_log, v);
    }
    const double floor = max_log - 8.0;
    std::vector<float> result(log_mel.size());
    for (size_t i = 0; i < log_mel.size(); ++i) {
        const double v = std::max(log_mel[i], floor);
        result[i] = static_cast<float>((v + 4.0) / 4.0);
    }
    return result;
}
