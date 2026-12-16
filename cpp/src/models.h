#pragma once

#include <filesystem>
#include <string>
#include <unordered_map>
#include <vector>

#include "onnxruntime_cxx_api.h"

#include "moses_tokenizer.h"

class Transcriber {
public:
    // model_path may be:
    //  - a directory containing the split KV-cache ONNX graphs:
    //      encoder_model.onnx, decoder_model.onnx, decoder_with_past_model.onnx
    //  - a legacy single-graph whisper.onnx file
    explicit Transcriber(const std::string& model_path);

    // encoder_input: 80 * 3000 log-mel features.
    // Returns generated token ids (excluding prompt tokens and EOS).
    std::vector<int64_t> infer(const std::vector<float>& encoder_input);

private:
    struct SessionIO {
        Ort::Session session{nullptr};
        std::vector<std::string> input_name_storage;
        std::vector<std::string> output_name_storage;
        std::vector<const char*> input_names;
        std::vector<const char*> output_names;
    };

    void load_session(SessionIO& io, const std::string& path);
    std::vector<int64_t> infer_kv(const std::vector<float>& encoder_input);
    std::vector<int64_t> infer_legacy(const std::vector<float>& encoder_input);
    static const float* find_logits(std::vector<Ort::Value>& outputs, const SessionIO& io);

    Ort::Env& ort_env_;
    Ort::RunOptions run_options_;
    bool use_kv_ = false;
    SessionIO encoder_;
    SessionIO decoder_;
    SessionIO decoder_with_past_;
    SessionIO legacy_;
};

struct InferenceStats {
    int onnx_run_calls = 0;
    int generated_tokens = 0;
};

class Translator {
public:
    explicit Translator(const std::string& model_path);

    // encoder_input: MAX_LENGTH padded token ids.
    // Returns generated target token ids (excluding EOS).
    std::vector<int> infer(const std::vector<int64_t>& encoder_input,
                           InferenceStats* stats = nullptr);

private:
    Ort::Env& ort_env_;
    Ort::RunOptions run_options_;
    Ort::Session session_{nullptr};

    std::vector<std::string> input_name_storage_;
    std::vector<std::string> output_name_storage_;
    std::vector<const char*> input_names_;
    std::vector<const char*> output_names_;
};

class Tokenizer {
public:
    Tokenizer(const std::filesystem::path& project_root,
              const std::string& src_lang,
              const std::string& trg_lang);

    std::string preprocessing(const std::string& lines_to_translate);
    std::vector<int64_t> convert_token_to_id(const std::string& token_string) const;
    std::vector<std::string> convert_id_to_token(const std::vector<int>& token_ids) const;
    std::string postprocessing(const std::vector<std::string>& tokens) const;
    std::string decode(const std::vector<int>& token_ids);

private:
    std::string src_lang_;
    std::string trg_lang_;
    std::string src_sentence_;

    MosesTokenizer moses_;
    std::unordered_map<int, std::string> trg_voc_;
    std::unordered_map<std::string, int> reverse_src_voc_;
};
