#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <unordered_map>
#include <vector>

// Pure C++ Whisper tokenizer decoder. Mirrors
// transformers.WhisperTokenizer.decode(token_ids) (skip_special_tokens=False)
// using the byte-level BPE vocab stored in models/whisper/kv.
class WhisperTokenizer {
public:
    explicit WhisperTokenizer(const std::filesystem::path& processor_dir);

    std::string decode(const std::vector<int64_t>& token_ids) const;

private:
    // id -> byte-level BPE token string (from vocab.json)
    std::unordered_map<int, std::string> id_to_token_;
    // id -> literal special token content (from added_tokens/tokenizer_config)
    std::unordered_map<int, std::string> special_tokens_;
    // GPT-2 unicode codepoint -> raw byte
    std::unordered_map<uint32_t, uint8_t> byte_decoder_;

    void append_token_bytes(std::string& out, const std::string& token) const;
};
