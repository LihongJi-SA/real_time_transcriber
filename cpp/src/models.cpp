#include "models.h"

#include <array>
#include <memory>
#include <stdexcept>
#include <unordered_set>

#include "utils.h"
#include "whisper_features.h"

namespace {

constexpr int MAX_LENGTH = 128;
constexpr int TRANSFORMER_EOS = 2;
constexpr int TRANSFORMER_VOC_SIZE = 16000;
constexpr int WHISPER_EOS = 50257;
constexpr int WHISPER_VOC_SIZE = 51865;
constexpr int WHISPER_PROMPT_TOKEN_NUM = 3;
constexpr int WHISPER_MAX_LENGTH = 448;
constexpr int64_t DECODER_START_TOKEN = 1;
// <|startoftranscript|>, <|no|>, <|transcribe|>, <|notimestamps|>
constexpr std::array<int64_t, 4> WHISPER_PROMPT_TOKENS{50258, 50288, 50359, 50363};

struct TensorBuffer {
    std::vector<int64_t> shape;
    std::vector<float> data;
};

TensorBuffer copy_float_tensor(Ort::Value& value) {
    const auto info = value.GetTensorTypeAndShapeInfo();
    TensorBuffer buffer;
    buffer.shape = info.GetShape();
    const size_t count = info.GetElementCount();
    const float* data = value.GetTensorMutableData<float>();
    buffer.data.assign(data, data + count);
    return buffer;
}

Ort::Value wrap_float_tensor(Ort::MemoryInfo& memory_info,
                             const std::vector<float>& data,
                             const std::vector<int64_t>& shape) {
    return Ort::Value::CreateTensor<float>(
        memory_info, const_cast<float*>(data.data()), data.size(),
        shape.data(), shape.size());
}

bool starts_with(const std::string& value, const char* prefix) {
    return value.rfind(prefix, 0) == 0;
}

std::string present_to_past(const std::string& present_name) {
    constexpr const char* kPresentPrefix = "present.";
    constexpr size_t kPresentPrefixLen = 8;
    if (!starts_with(present_name, kPresentPrefix)) {
        throw std::runtime_error("Unexpected KV-cache output name: " + present_name);
    }
    return "past_key_values." + present_name.substr(kPresentPrefixLen);
}

Ort::Env& shared_ort_env() {
    static Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "transcriber_cpp");
    return env;
}

Ort::SessionOptions make_session_options() {
    Ort::SessionOptions options;
    options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    options.SetInterOpNumThreads(1);
    return options;
}

void load_io_names(Ort::Session& session,
                   std::vector<std::string>& input_storage,
                   std::vector<const char*>& input_names,
                   std::vector<std::string>& output_storage,
                   std::vector<const char*>& output_names) {
    Ort::AllocatorWithDefaultOptions allocator;

    const size_t num_inputs = session.GetInputCount();
    const size_t num_outputs = session.GetOutputCount();
    input_storage.reserve(num_inputs);
    output_storage.reserve(num_outputs);

    for (size_t i = 0; i < num_inputs; ++i) {
        Ort::AllocatedStringPtr name = session.GetInputNameAllocated(i, allocator);
        input_storage.emplace_back(name.get());
    }
    for (size_t i = 0; i < num_outputs; ++i) {
        Ort::AllocatedStringPtr name = session.GetOutputNameAllocated(i, allocator);
        output_storage.emplace_back(name.get());
    }
    input_names.reserve(input_storage.size());
    for (const auto& s : input_storage) input_names.push_back(s.c_str());
    output_names.reserve(output_storage.size());
    for (const auto& s : output_storage) output_names.push_back(s.c_str());
}

}  // namespace

Transcriber::Transcriber(const std::string& model_path)
    : ort_env_(shared_ort_env()), run_options_() {
    const std::filesystem::path path(model_path);
    if (!std::filesystem::exists(path)) {
        throw std::runtime_error("Whisper model not found: " + model_path);
    }
    if (std::filesystem::is_directory(path)) {
        load_session(encoder_, (path / "encoder_model.onnx").string());
        load_session(decoder_, (path / "decoder_model.onnx").string());
        load_session(decoder_with_past_, (path / "decoder_with_past_model.onnx").string());
        use_kv_ = true;
    } else {
        load_session(legacy_, path.string());
        use_kv_ = false;
    }
}

void Transcriber::load_session(SessionIO& io, const std::string& path) {
    if (!std::filesystem::exists(path)) {
        throw std::runtime_error("Whisper ONNX file not found: " + path);
    }
    auto options = make_session_options();
    io.session = Ort::Session(ort_env_, path.c_str(), options);
    load_io_names(io.session, io.input_name_storage, io.input_names,
                  io.output_name_storage, io.output_names);
}

const float* Transcriber::find_logits(std::vector<Ort::Value>& outputs, const SessionIO& io) {
    size_t logits_index = io.output_name_storage.size();
    for (size_t i = 0; i < io.output_name_storage.size(); ++i) {
        if (io.output_name_storage[i] == "logits") {
            logits_index = i;
            break;
        }
    }
    if (logits_index == io.output_name_storage.size()) {
        throw std::runtime_error("Whisper ONNX graph has no 'logits' output");
    }
    Ort::Value& output_tensor = outputs[logits_index];
    const size_t total_elements = output_tensor.GetTensorTypeAndShapeInfo().GetElementCount();
    if (total_elements < static_cast<size_t>(WHISPER_VOC_SIZE)) {
        throw std::runtime_error("Whisper model output is smaller than the vocabulary");
    }
    return output_tensor.GetTensorMutableData<float>() + total_elements - WHISPER_VOC_SIZE;
}

std::vector<int64_t> Transcriber::infer(const std::vector<float>& encoder_input) {
    constexpr size_t kExpectedFeatures =
        static_cast<size_t>(kWhisperNMels) * static_cast<size_t>(kWhisperFrames);
    if (encoder_input.size() != kExpectedFeatures) {
        throw std::runtime_error("Whisper encoder input has unexpected size");
    }
    if (use_kv_) {
        return infer_kv(encoder_input);
    }
    return infer_legacy(encoder_input);
}

std::vector<int64_t> Transcriber::infer_kv(const std::vector<float>& encoder_input) {
    auto memory_info = Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeCPU);

    // 1. Encoder: run once per utterance.
    const std::array<int64_t, 3> feature_shape{1, kWhisperNMels, kWhisperFrames};
    std::vector<Ort::Value> encoder_inputs;
    encoder_inputs.reserve(encoder_.input_name_storage.size());
    for (const auto& name : encoder_.input_name_storage) {
        if (name != "input_features") {
            throw std::runtime_error("Unexpected Whisper encoder input: " + name);
        }
        encoder_inputs.emplace_back(Ort::Value::CreateTensor<float>(
            memory_info, const_cast<float*>(encoder_input.data()), encoder_input.size(),
            feature_shape.data(), feature_shape.size()));
    }
    std::vector<Ort::Value> encoder_outputs = encoder_.session.Run(
        run_options_, encoder_.input_names.data(), encoder_inputs.data(), encoder_inputs.size(),
        encoder_.output_names.data(), encoder_.output_names.size());
    if (encoder_outputs.size() != 1) {
        throw std::runtime_error("Unexpected Whisper encoder output count");
    }
    const TensorBuffer encoded = copy_float_tensor(encoder_outputs[0]);

    // 2. Prefill decoder with the Whisper prompt tokens.
    std::vector<int64_t> prompt_ids(WHISPER_PROMPT_TOKENS.begin(), WHISPER_PROMPT_TOKENS.end());
    const int64_t prompt_len = static_cast<int64_t>(prompt_ids.size());
    const std::array<int64_t, 2> prompt_shape{1, prompt_len};
    std::vector<int64_t> prompt_positions(static_cast<size_t>(prompt_len));
    for (int64_t i = 0; i < prompt_len; ++i) {
        prompt_positions[static_cast<size_t>(i)] = i;
    }
    const std::array<int64_t, 1> prompt_pos_shape{prompt_len};

    std::vector<Ort::Value> prefill_inputs;
    prefill_inputs.reserve(decoder_.input_name_storage.size());
    for (const auto& name : decoder_.input_name_storage) {
        if (name == "input_ids") {
            prefill_inputs.emplace_back(Ort::Value::CreateTensor<int64_t>(
                memory_info, prompt_ids.data(), prompt_ids.size(),
                prompt_shape.data(), prompt_shape.size()));
        } else if (name == "encoder_hidden_states") {
            prefill_inputs.emplace_back(wrap_float_tensor(memory_info, encoded.data, encoded.shape));
        } else if (name == "cache_position") {
            prefill_inputs.emplace_back(Ort::Value::CreateTensor<int64_t>(
                memory_info, prompt_positions.data(), prompt_positions.size(),
                prompt_pos_shape.data(), prompt_pos_shape.size()));
        } else {
            throw std::runtime_error("Unexpected Whisper decoder input: " + name);
        }
    }

    std::vector<Ort::Value> prefill_outputs = decoder_.session.Run(
        run_options_, decoder_.input_names.data(), prefill_inputs.data(), prefill_inputs.size(),
        decoder_.output_names.data(), decoder_.output_names.size());
    int64_t next_token = static_cast<int64_t>(argmax(find_logits(prefill_outputs, decoder_), WHISPER_VOC_SIZE));

    // Collect the KV cache produced by prefill; map present.* -> past_key_values.*
    const std::unordered_set<std::string> past_input_names(
        decoder_with_past_.input_name_storage.begin(), decoder_with_past_.input_name_storage.end());
    std::unordered_map<std::string, TensorBuffer> past;
    for (size_t i = 0; i < prefill_outputs.size(); ++i) {
        const std::string& name = decoder_.output_name_storage[i];
        if (!starts_with(name, "present.")) {
            continue;
        }
        const std::string past_name = present_to_past(name);
        if (past_input_names.count(past_name) != 0) {
            past.emplace(past_name, copy_float_tensor(prefill_outputs[i]));
        }
    }
    for (const auto& name : decoder_with_past_.input_name_storage) {
        if (name == "input_ids" || name == "cache_position" || name == "encoder_hidden_states") {
            continue;
        }
        if (past.find(name) == past.end()) {
            throw std::runtime_error("Prefill did not produce KV-cache input: " + name);
        }
    }

    // 3. Cached decoding: feed only the newest token + past KV tensors.
    std::vector<int64_t> generated;
    generated.reserve(WHISPER_MAX_LENGTH);
    if (next_token != WHISPER_EOS && WHISPER_MAX_LENGTH > 0) {
        generated.push_back(next_token);
    }

    int64_t position = prompt_len;
    while (!generated.empty() && static_cast<int>(generated.size()) < WHISPER_MAX_LENGTH) {
        const int64_t step_token = generated.back();
        const int64_t step_position = position;
        const std::array<int64_t, 2> token_shape{1, 1};
        const std::array<int64_t, 1> position_shape{1};

        std::vector<Ort::Value> step_inputs;
        step_inputs.reserve(decoder_with_past_.input_name_storage.size());
        for (const auto& name : decoder_with_past_.input_name_storage) {
            if (name == "input_ids") {
                step_inputs.emplace_back(Ort::Value::CreateTensor<int64_t>(
                    memory_info, const_cast<int64_t*>(&step_token), 1,
                    token_shape.data(), token_shape.size()));
            } else if (name == "cache_position") {
                step_inputs.emplace_back(Ort::Value::CreateTensor<int64_t>(
                    memory_info, const_cast<int64_t*>(&step_position), 1,
                    position_shape.data(), position_shape.size()));
            } else if (name == "encoder_hidden_states") {
                step_inputs.emplace_back(wrap_float_tensor(memory_info, encoded.data, encoded.shape));
            } else {
                auto it = past.find(name);
                if (it == past.end()) {
                    throw std::runtime_error("Missing KV-cache tensor: " + name);
                }
                const TensorBuffer& buffer = it->second;
                step_inputs.emplace_back(wrap_float_tensor(memory_info, buffer.data, buffer.shape));
            }
        }

        std::vector<Ort::Value> step_outputs = decoder_with_past_.session.Run(
            run_options_, decoder_with_past_.input_names.data(), step_inputs.data(), step_inputs.size(),
            decoder_with_past_.output_names.data(), decoder_with_past_.output_names.size());
        next_token = static_cast<int64_t>(argmax(find_logits(step_outputs, decoder_with_past_), WHISPER_VOC_SIZE));
        if (next_token == WHISPER_EOS) {
            break;
        }
        generated.push_back(next_token);
        for (size_t i = 0; i < step_outputs.size(); ++i) {
            const std::string& name = decoder_with_past_.output_name_storage[i];
            if (!starts_with(name, "present.")) {
                continue;
            }
            const std::string past_name = present_to_past(name);
            auto it = past.find(past_name);
            if (it != past.end()) {
                it->second = copy_float_tensor(step_outputs[i]);
            }
        }
        ++position;
    }
    return generated;
}

std::vector<int64_t> Transcriber::infer_legacy(const std::vector<float>& encoder_input) {
    auto memory_info = Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeCPU);
    const std::array<int64_t, 3> encoder_shape{1, kWhisperNMels, kWhisperFrames};

    std::array<Ort::Value, 2> inputs{Ort::Value(nullptr), Ort::Value(nullptr)};
    inputs[0] = Ort::Value::CreateTensor<float>(
        memory_info, const_cast<float*>(encoder_input.data()), encoder_input.size(),
        encoder_shape.data(), encoder_shape.size());

    std::vector<int64_t> decoder_input;
    decoder_input.reserve(MAX_LENGTH + 1);
    decoder_input.push_back(DECODER_START_TOKEN);

    std::vector<int64_t> output;
    output.reserve(MAX_LENGTH);

    while (true) {
        const std::array<int64_t, 2> decoder_shape{
            1, static_cast<int64_t>(decoder_input.size())};
        inputs[1] = Ort::Value::CreateTensor<int64_t>(
            memory_info, decoder_input.data(), decoder_input.size(),
            decoder_shape.data(), decoder_shape.size());

        std::vector<Ort::Value> output_tensors = legacy_.session.Run(
            run_options_, legacy_.input_names.data(), inputs.data(), inputs.size(),
            legacy_.output_names.data(), legacy_.output_names.size());

        const float* logits = find_logits(output_tensors, legacy_);
        // Greedy decoding only needs argmax of the logits; softmax is unnecessary.
        const size_t next_token = argmax(logits, WHISPER_VOC_SIZE);

        const int64_t step = static_cast<int64_t>(decoder_input.size());
        if (next_token != WHISPER_EOS && step > WHISPER_PROMPT_TOKEN_NUM) {
            output.push_back(static_cast<int64_t>(next_token));
        }
        decoder_input.push_back(static_cast<int64_t>(next_token));

        if (next_token == WHISPER_EOS || step >= MAX_LENGTH) {
            break;
        }
    }
    return output;
}

Translator::Translator(const std::string& model_path)
    : ort_env_(shared_ort_env()), run_options_() {
    if (!std::filesystem::exists(model_path)) {
        throw std::runtime_error("Transformer model not found: " + model_path);
    }
    auto options = make_session_options();
    session_ = Ort::Session(ort_env_, model_path.c_str(), options);
    load_io_names(session_, input_name_storage_, input_names_, output_name_storage_, output_names_);
}

std::vector<int> Translator::infer(const std::vector<int64_t>& encoder_input,
                                   InferenceStats* stats) {
    if (encoder_input.size() != static_cast<size_t>(MAX_LENGTH)) {
        throw std::runtime_error("Transformer encoder input has unexpected size");
    }

    auto memory_info = Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeCPU);
    const std::array<int64_t, 2> encoder_shape{1, MAX_LENGTH};

    std::array<Ort::Value, 2> inputs{Ort::Value(nullptr), Ort::Value(nullptr)};
    inputs[0] = Ort::Value::CreateTensor<int64_t>(
        memory_info, const_cast<int64_t*>(encoder_input.data()), encoder_input.size(),
        encoder_shape.data(), encoder_shape.size());

    std::vector<int64_t> decoder_input;
    decoder_input.reserve(MAX_LENGTH + 1);
    decoder_input.push_back(DECODER_START_TOKEN);

    std::vector<int> output;
    output.reserve(MAX_LENGTH);

    while (true) {
        const std::array<int64_t, 2> decoder_shape{
            1, static_cast<int64_t>(decoder_input.size())};
        inputs[1] = Ort::Value::CreateTensor<int64_t>(
            memory_info, decoder_input.data(), decoder_input.size(),
            decoder_shape.data(), decoder_shape.size());

        std::vector<Ort::Value> output_tensors = session_.Run(
            run_options_, input_names_.data(), inputs.data(), inputs.size(),
            output_names_.data(), output_names_.size());
        if (stats) ++stats->onnx_run_calls;

        Ort::Value& output_tensor = output_tensors[0];
        const size_t total_elements = output_tensor.GetTensorTypeAndShapeInfo().GetElementCount();
        if (total_elements < static_cast<size_t>(TRANSFORMER_VOC_SIZE)) {
            throw std::runtime_error("Transformer model output is smaller than the vocabulary");
        }
        const float* logits =
            output_tensor.GetTensorMutableData<float>() + total_elements - TRANSFORMER_VOC_SIZE;
        const size_t next_token = argmax(logits, TRANSFORMER_VOC_SIZE);
        if (stats) ++stats->generated_tokens;

        const int64_t step = static_cast<int64_t>(decoder_input.size());
        if (next_token != TRANSFORMER_EOS) {
            output.push_back(static_cast<int>(next_token));
        }
        decoder_input.push_back(static_cast<int64_t>(next_token));

        if (next_token == TRANSFORMER_EOS || step >= MAX_LENGTH) {
            break;
        }
    }
    return output;
}

Tokenizer::Tokenizer(const std::filesystem::path& project_root,
                     const std::string& src_lang,
                     const std::string& trg_lang)
    : src_lang_(src_lang),
      trg_lang_(trg_lang),
      moses_(project_root, src_lang, trg_lang) {
    const std::filesystem::path voc_dir = project_root / "models/translator/voc";
    reverse_src_voc_ = load_vocab_token_to_id((voc_dir / ("voc_" + src_lang_ + ".txt")).string());
    trg_voc_ = load_vocab_id_to_token((voc_dir / ("voc_" + trg_lang_ + ".txt")).string());
}

std::string Tokenizer::preprocessing(const std::string& lines_to_translate) {
    src_sentence_ = lines_to_translate;
    return moses_.preprocess(lines_to_translate);
}

std::vector<int64_t> Tokenizer::convert_token_to_id(const std::string& token_string) const {
    std::vector<int64_t> token_ids;
    token_ids.reserve(16);
    token_ids.push_back(1);  // SOS

    size_t start = 0;
    while (start < token_string.size()) {
        size_t end = token_string.find(' ', start);
        if (end == std::string::npos) end = token_string.size();
        if (end > start) {
            std::string token = token_string.substr(start, end - start);
            auto it = reverse_src_voc_.find(token);
            if (it == reverse_src_voc_.end()) {
                auto unk = reverse_src_voc_.find("<unk>");
                if (unk == reverse_src_voc_.end()) {
                    throw std::runtime_error("Token not found in source vocabulary: " + token);
                }
                token_ids.push_back(unk->second);
            } else {
                token_ids.push_back(it->second);
            }
        }
        start = end + 1;
    }

    token_ids.push_back(2);  // EOS
    if (token_ids.size() >= static_cast<size_t>(MAX_LENGTH)) {
        token_ids.resize(MAX_LENGTH);
        token_ids.back() = 2;  // keep EOS as the last token
    }
    while (token_ids.size() < static_cast<size_t>(MAX_LENGTH)) {
        token_ids.push_back(0);  // PAD
    }
    return token_ids;
}

std::vector<std::string> Tokenizer::convert_id_to_token(const std::vector<int>& token_ids) const {
    std::vector<std::string> tokens;
    tokens.reserve(token_ids.size());
    for (int id : token_ids) {
        auto it = trg_voc_.find(id);
        if (it != trg_voc_.end()) {
            tokens.push_back(it->second);
        }
    }
    return tokens;
}

std::string Tokenizer::postprocessing(const std::vector<std::string>& tokens) const {
    return moses_.postprocess(tokens);
}

namespace {

uint32_t last_codepoint(const std::string& s, size_t& start_index) {
    start_index = s.size() - 1;
    while (start_index > 0 && (static_cast<unsigned char>(s[start_index]) & 0xC0) == 0x80) {
        --start_index;
    }
    const unsigned char c = static_cast<unsigned char>(s[start_index]);
    uint32_t cp = c;
    const size_t len = s.size() - start_index;
    if (len == 2) {
        cp = ((c & 0x1F) << 6) | (static_cast<unsigned char>(s[start_index + 1]) & 0x3F);
    } else if (len == 3) {
        cp = ((c & 0x0F) << 12) | ((static_cast<unsigned char>(s[start_index + 1]) & 0x3F) << 6) |
             (static_cast<unsigned char>(s[start_index + 2]) & 0x3F);
    } else if (len == 4) {
        cp = ((c & 0x07) << 18) | ((static_cast<unsigned char>(s[start_index + 1]) & 0x3F) << 12) |
             ((static_cast<unsigned char>(s[start_index + 2]) & 0x3F) << 6) |
             (static_cast<unsigned char>(s[start_index + 3]) & 0x3F);
    }
    return cp;
}

bool is_word_codepoint(uint32_t cp) {
    if ((cp >= 'a' && cp <= 'z') || (cp >= 'A' && cp <= 'Z') || (cp >= '0' && cp <= '9') || cp == '_') {
        return true;
    }
    if (cp >= 0xC0 && cp <= 0x2AF && cp != 0xD7 && cp != 0xF7) return true;  // Latin letters
    if (cp >= 0x370 && cp <= 0x52F) return true;                               // Greek/Cyrillic
    if (cp >= 0x1E00 && cp <= 0x1EFF) return true;
    return false;
}

}  // namespace

std::string Tokenizer::decode(const std::vector<int>& token_ids) {
    std::vector<std::string> tokens = convert_id_to_token(token_ids);
    std::string string = postprocessing(tokens);

    if (!src_sentence_.empty() && !string.empty()) {
        // Match the Python reference (translator/model.py): append the source
        // sentence's final punctuation only when the translation does not
        // already end with [.!?] and ends with a word character.
        size_t pos = 0;
        const uint32_t last = last_codepoint(string, pos);
        const bool ends_with_sentence_punct = (last == '.' || last == '!' || last == '?');
        if (!ends_with_sentence_punct && is_word_codepoint(last)) {
            size_t src_pos = 0;
            last_codepoint(src_sentence_, src_pos);
            string += src_sentence_.substr(src_pos);
        }
    }
    return string;
}
