#include <atomic>
#include <chrono>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>

#include "models.h"
#include "recorder.h"
#include "utils.h"
#include "whisper_features.h"
#include "whisper_tokenizer.h"

namespace {

std::string transcribe(const std::vector<float>& audio_data,
                       Transcriber& transcriber,
                       const WhisperTokenizer& whisper_tokenizer) {
    Timer timer("whisper");
    const std::vector<float> features = extract_whisper_features(audio_data);
    const std::vector<int64_t> token_ids = transcriber.infer(features);
    return whisper_tokenizer.decode(token_ids);
}

std::string translate(const std::string& src_sentence,
                      Translator& translator,
                      Tokenizer& tokenizer) {
    Timer timer("transformer");
    if (src_sentence == "<|nocaptions|>") {
        return "...";
    }

    const std::string preprocessed = tokenizer.preprocessing(src_sentence);
    const std::vector<int64_t> encoder_input = tokenizer.convert_token_to_id(preprocessed);
    const std::vector<int> output = translator.infer(encoder_input);
    return tokenizer.decode(output);
}

void print_sentence(const std::string& sentence) {
    if (sentence.empty()) return;
    std::cout << "******************************************\n";
    std::cout << sentence << std::endl;
    std::cout << "******************************************\n";
}

void run_file_mode(const std::filesystem::path& wav_path,
                   Transcriber& transcriber,
                   const WhisperTokenizer& whisper_tokenizer,
                   Translator& translator,
                   Tokenizer& tokenizer) {
    const std::vector<float> audio_data = load_audio_data(wav_path.string());
    const std::string src_sentence = transcribe(audio_data, transcriber, whisper_tokenizer);
    const std::string trg_sentence = translate(src_sentence, translator, tokenizer);
    print_sentence(trg_sentence);
}

void run_live_mode(Transcriber& transcriber,
                   const WhisperTokenizer& whisper_tokenizer,
                   Translator& translator,
                   Tokenizer& tokenizer) {
    Recorder recorder;
    std::atomic<bool> should_exit(false);
    std::thread input_thread([&should_exit]() {
        std::cin.get();
        should_exit = true;
    });

    recorder.start();
    while (!should_exit) {
        auto chunk = recorder.waitChunk(std::chrono::milliseconds(100));
        if (chunk.empty()) continue;
        const std::string src_sentence = transcribe(chunk, transcriber, whisper_tokenizer);
        const std::string trg_sentence = translate(src_sentence, translator, tokenizer);
        print_sentence(trg_sentence);
    }
    recorder.stop();
    input_thread.join();
}

}  // namespace

int main(int argc, char** argv) {
    try {
        bool live_mode = false;
        std::filesystem::path wav_path;
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--live") {
                live_mode = true;
            } else {
                wav_path = arg;
            }
        }

        const std::filesystem::path root = find_project_root(argc > 0 ? argv[0] : nullptr);

        Transcriber transcriber((root / "models/whisper/kv").string());
        std::cout << "whisper onnx model is loaded... ";
        const WhisperTokenizer whisper_tokenizer(root / "models/whisper/kv");

        Translator translator((root / "models/translator/No-En-Transformer.onnx").string());
        std::cout << "transformer onnx model is loaded..." << std::endl;
        Tokenizer tokenizer(root, "no", "en");

        if (live_mode) {
            run_live_mode(transcriber, whisper_tokenizer, translator, tokenizer);
        } else {
            if (wav_path.empty()) {
                wav_path = root / "samples/demo.wav";
            }
            run_file_mode(wav_path, transcriber, whisper_tokenizer, translator, tokenizer);
        }
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }
    return 0;
}
