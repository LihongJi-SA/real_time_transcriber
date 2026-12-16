#pragma once

#include <filesystem>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

// Pure C++ port of the Moses preprocessing / postprocessing pipeline used by
// the Norwegian->English translation model:
//   preprocess : normalize-punctuation -> tokenizer -> truecase -> subword-nmt BPE
//   postprocess: detruecase -> detokenizer
// The original pipeline spawned 4 Perl/Python processes for preprocessing and
// 2 Perl processes for postprocessing on every sentence.
class MosesTokenizer {
public:
    MosesTokenizer(const std::filesystem::path& project_root,
                   std::string src_lang,
                   std::string trg_lang);

    // Returns the tokenized + truecased + BPE-encoded source string (single line).
    std::string preprocess(const std::string& sentence);

    // Post-processing stages applied to the space separated target tokens.
    std::string postprocess(const std::vector<std::string>& target_tokens) const;

private:
    std::string src_lang_;
    std::string trg_lang_;

    std::unordered_map<std::string, int> nonbreaking_prefixes_;

    // truecase model
    std::unordered_map<std::string, std::string> truecase_best_;
    std::unordered_set<std::string> truecase_known_;

    // BPE merges
    std::unordered_map<std::string, int> bpe_ranks_;
    std::unordered_map<std::string, std::vector<std::string>> bpe_cache_;

    std::string normalize_punctuation(const std::string& line) const;
    std::string tokenize(const std::string& text) const;
    std::string truecase(const std::string& line) const;
    std::string bpe_encode(const std::string& line);
    std::vector<std::string> bpe_encode_word(const std::string& word);
    std::string detruecase(const std::string& line) const;
    std::string detokenize(const std::string& line) const;
};
