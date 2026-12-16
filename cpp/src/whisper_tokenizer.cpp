#include "whisper_tokenizer.h"

#include <algorithm>
#include <cctype>
#include <utility>
#include <fstream>
#include <sstream>
#include <stdexcept>

#include "utils.h"

namespace {

// ---------------------------------------------------------------------------
// Minimal JSON reader (only what is needed for vocab/tokenizer config files)
// ---------------------------------------------------------------------------

class JsonReader {
public:
    explicit JsonReader(const std::string& data) : data_(data) {}

    void skip_ws() {
        while (pos_ < data_.size() && std::isspace(static_cast<unsigned char>(data_[pos_]))) ++pos_;
    }
    char peek() {
        skip_ws();
        if (pos_ >= data_.size()) throw std::runtime_error("Unexpected end of JSON");
        return data_[pos_];
    }
    void expect(char c) {
        if (peek() != c) {
            throw std::runtime_error(std::string("JSON parse error: expected '") + c + "'");
        }
        ++pos_;
    }
    bool consume(char c) {
        skip_ws();
        if (pos_ < data_.size() && data_[pos_] == c) {
            ++pos_;
            return true;
        }
        return false;
    }

    std::string parse_string() {
        expect('"');
        std::string out;
        while (pos_ < data_.size()) {
            char c = data_[pos_++];
            if (c == '"') return out;
            if (c == '\\') {
                if (pos_ >= data_.size()) throw std::runtime_error("Bad JSON escape");
                char e = data_[pos_++];
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        if (pos_ + 4 > data_.size()) throw std::runtime_error("Bad JSON \\u escape");
                        unsigned cp = 0;
                        for (int i = 0; i < 4; ++i) {
                            char h = data_[pos_ + i];
                            cp <<= 4;
                            if (h >= '0' && h <= '9') cp |= static_cast<unsigned>(h - '0');
                            else if (h >= 'a' && h <= 'f') cp |= static_cast<unsigned>(h - 'a' + 10);
                            else if (h >= 'A' && h <= 'F') cp |= static_cast<unsigned>(h - 'A' + 10);
                            else throw std::runtime_error("Bad JSON \\u escape");
                        }
                        pos_ += 4;
                        if (cp < 0x80) {
                            out.push_back(static_cast<char>(cp));
                        } else if (cp < 0x800) {
                            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
                            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                        } else {
                            out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
                            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                        }
                        break;
                    }
                    default: out.push_back(e); break;
                }
            } else {
                out.push_back(c);
            }
        }
        throw std::runtime_error("Unterminated JSON string");
    }

    long long parse_number() {
        skip_ws();
        size_t start = pos_;
        if (pos_ < data_.size() && (data_[pos_] == '-' || data_[pos_] == '+')) ++pos_;
        while (pos_ < data_.size() && std::isdigit(static_cast<unsigned char>(data_[pos_]))) ++pos_;
        if (pos_ == start) throw std::runtime_error("JSON parse error: expected number");
        return std::stoll(data_.substr(start, pos_ - start));
    }

    void skip_value() {
        char c = peek();
        if (c == '"') {
            parse_string();
        } else if (c == '{') {
            ++pos_;
            if (consume('}')) return;
            while (true) {
                parse_string();
                expect(':');
                skip_value();
                if (consume('}')) return;
                expect(',');
            }
        } else if (c == '[') {
            ++pos_;
            if (consume(']')) return;
            while (true) {
                skip_value();
                if (consume(']')) return;
                expect(',');
            }
        } else if (c == 't') {
            if (data_.compare(pos_, 4, "true") != 0) throw std::runtime_error("Bad JSON literal");
            pos_ += 4;
        } else if (c == 'f') {
            if (data_.compare(pos_, 5, "false") != 0) throw std::runtime_error("Bad JSON literal");
            pos_ += 5;
        } else if (c == 'n') {
            if (data_.compare(pos_, 4, "null") != 0) throw std::runtime_error("Bad JSON literal");
            pos_ += 4;
        } else {
            parse_number();
        }
    }

    // Parses a flat {"string": number, ...} object.
    std::unordered_map<std::string, int> parse_string_int_object() {
        std::unordered_map<std::string, int> result;
        expect('{');
        if (consume('}')) return result;
        while (true) {
            std::string key = parse_string();
            expect(':');
            long long value = parse_number();
            result[key] = static_cast<int>(value);
            if (consume('}')) break;
            expect(',');
        }
        return result;
    }

private:
    const std::string& data_;
    size_t pos_ = 0;
};

// GPT-2 byte-level BPE table (inverse of openai/whisper's bytes_to_unicode).
std::unordered_map<uint32_t, uint8_t> build_byte_decoder() {
    std::vector<int> bs;
    for (int i = '!'; i <= '~'; ++i) bs.push_back(i);
    for (int i = 0xA1; i <= 0xAC; ++i) bs.push_back(i);
    for (int i = 0xAE; i <= 0xFF; ++i) bs.push_back(i);

    std::vector<int> cs = bs;
    int n = 0;
    auto contains = [&](int b) {
        return std::find(bs.begin(), bs.end(), b) != bs.end();
    };
    for (int b = 0; b < 256; ++b) {
        if (!contains(b)) {
            bs.push_back(b);
            cs.push_back(256 + n);
            ++n;
        }
    }
    std::unordered_map<uint32_t, uint8_t> decoder;
    decoder.reserve(256);
    for (size_t i = 0; i < bs.size(); ++i) {
        decoder[static_cast<uint32_t>(cs[i])] = static_cast<uint8_t>(bs[i]);
    }
    return decoder;
}

}  // namespace

WhisperTokenizer::WhisperTokenizer(const std::filesystem::path& processor_dir)
    : byte_decoder_(build_byte_decoder()) {
    // vocab.json: token string -> id
    {
        std::string data = read_file_string((processor_dir / "vocab.json").string());
        JsonReader reader(data);
        auto vocab = reader.parse_string_int_object();
        id_to_token_.reserve(vocab.size());
        for (auto& [token, id] : vocab) {
            id_to_token_[id] = token;
        }
    }

    // tokenizer_config.json -> added_tokens_decoder {id: {content: ...}}
    {
        const std::string path = (processor_dir / "tokenizer_config.json").string();
        std::string data = read_file_string(path);
        size_t pos = data.find("\"added_tokens_decoder\"");
        if (pos != std::string::npos) {
            pos = data.find('{', pos);
            JsonReader reader(data);
            // Position reader by re-reading structurally up to pos: simplest is
            // a custom scan over the sub-object starting at pos.
            // Use a small local scan: parse keys (ids) and extract "content".
            size_t i = pos + 1;
            auto skip_ws = [&](size_t& k) {
                while (k < data.size() && std::isspace(static_cast<unsigned char>(data[k]))) ++k;
            };
            // Helper to parse a JSON string starting at k (data[k] == '"').
            auto parse_json_string = [&](size_t& k) -> std::string {
                JsonReader r(data);
                // Not directly reusable due to position; implement inline.
                if (data[k] != '"') return "";
                ++k;
                std::string out;
                while (k < data.size()) {
                    char c = data[k++];
                    if (c == '"') break;
                    if (c == '\\' && k < data.size()) {
                        char e = data[k++];
                        switch (e) {
                            case 'n': out.push_back('\n'); break;
                            case 't': out.push_back('\t'); break;
                            case 'r': out.push_back('\r'); break;
                            case 'u': {
                                unsigned cp = 0;
                                for (int j = 0; j < 4 && k < data.size(); ++j, ++k) {
                                    char h = data[k];
                                    cp <<= 4;
                                    if (h >= '0' && h <= '9') cp |= static_cast<unsigned>(h - '0');
                                    else if (h >= 'a' && h <= 'f') cp |= static_cast<unsigned>(h - 'a' + 10);
                                    else if (h >= 'A' && h <= 'F') cp |= static_cast<unsigned>(h - 'A' + 10);
                                }
                                if (cp < 0x80) out.push_back(static_cast<char>(cp));
                                else if (cp < 0x800) {
                                    out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
                                    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                                } else {
                                    out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
                                    out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                                    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                                }
                                break;
                            }
                            default: out.push_back(e); break;
                        }
                    } else {
                        out.push_back(c);
                    }
                }
                return out;
            };
            auto skip_json_value = [&](size_t& k) {
                skip_ws(k);
                if (k >= data.size()) return;
                char c = data[k];
                if (c == '"') {
                    parse_json_string(k);
                } else if (c == '{' || c == '[') {
                    char open = c, close = (c == '{') ? '}' : ']';
                    int depth = 0;
                    while (k < data.size()) {
                        if (data[k] == '"') {
                            parse_json_string(k);
                            continue;
                        }
                        if (data[k] == open) ++depth;
                        else if (data[k] == close) {
                            --depth;
                            if (depth == 0) {
                                ++k;
                                break;
                            }
                        }
                        ++k;
                    }
                } else {
                    while (k < data.size() && data[k] != ',' && data[k] != '}' && data[k] != ']' &&
                           !std::isspace(static_cast<unsigned char>(data[k]))) {
                        ++k;
                    }
                }
            };

            // data[i] == '{' of added_tokens_decoder
            ++i;
            while (i < data.size()) {
                skip_ws(i);
                if (i < data.size() && data[i] == '}') break;
                std::string key = parse_json_string(i);
                int id = 0;
                try { id = std::stoi(key); } catch (...) { id = -1; }
                skip_ws(i);
                if (i < data.size() && data[i] == ':') ++i;
                skip_ws(i);
                if (i < data.size() && data[i] == '{') {
                    ++i;
                    std::string content;
                    while (i < data.size()) {
                        skip_ws(i);
                        if (i < data.size() && data[i] == '}') {
                            ++i;
                            break;
                        }
                        std::string field = parse_json_string(i);
                        skip_ws(i);
                        if (i < data.size() && data[i] == ':') ++i;
                        if (field == "content") {
                            skip_ws(i);
                            content = parse_json_string(i);
                        } else {
                            skip_json_value(i);
                        }
                        skip_ws(i);
                        if (i < data.size() && data[i] == ',') ++i;
                    }
                    if (id >= 0 && !content.empty()) {
                        special_tokens_[id] = content;
                    }
                } else {
                    skip_json_value(i);
                }
                skip_ws(i);
                if (i < data.size() && data[i] == ',') ++i;
            }
        }
    }

    // added_tokens.json: {"<|0.00|>": 50364, ...}; content is the key.
    {
        const std::filesystem::path path = processor_dir / "added_tokens.json";
        if (std::filesystem::exists(path)) {
            std::string data = read_file_string(path.string());
            JsonReader reader(data);
            auto added = reader.parse_string_int_object();
            for (auto& [content, id] : added) {
                if (!special_tokens_.count(id)) {
                    special_tokens_[id] = content;
                }
            }
        }
    }
}

void WhisperTokenizer::append_token_bytes(std::string& out, const std::string& token) const {
    // Decode UTF-8 codepoints of the token string, map each through the GPT-2
    // byte decoder and append the resulting raw bytes.
    for (size_t i = 0; i < token.size();) {
        const unsigned char c = static_cast<unsigned char>(token[i]);
        uint32_t cp = 0;
        size_t len = 1;
        if (c < 0x80) {
            cp = c;
        } else if ((c >> 5) == 0x6 && i + 1 < token.size()) {
            cp = ((c & 0x1F) << 6) | (static_cast<unsigned char>(token[i + 1]) & 0x3F);
            len = 2;
        } else if ((c >> 4) == 0xE && i + 2 < token.size()) {
            cp = ((c & 0x0F) << 12) | ((static_cast<unsigned char>(token[i + 1]) & 0x3F) << 6) |
                 (static_cast<unsigned char>(token[i + 2]) & 0x3F);
            len = 3;
        } else if ((c >> 3) == 0x1E && i + 3 < token.size()) {
            cp = ((c & 0x07) << 18) | ((static_cast<unsigned char>(token[i + 1]) & 0x3F) << 12) |
                 ((static_cast<unsigned char>(token[i + 2]) & 0x3F) << 6) |
                 (static_cast<unsigned char>(token[i + 3]) & 0x3F);
            len = 4;
        } else {
            cp = c;
        }
        auto it = byte_decoder_.find(cp);
        if (it != byte_decoder_.end()) {
            out.push_back(static_cast<char>(it->second));
        } else {
            out.append(token, i, len);
        }
        i += len;
    }
}

namespace {

// Decodes raw bytes as UTF-8, replacing invalid sequences with U+FFFD
// (matching Python's bytes.decode("utf-8", errors="replace")).
std::string decode_utf8_replace(const std::string& bytes) {
    std::string out;
    out.reserve(bytes.size());
    size_t i = 0;
    while (i < bytes.size()) {
        const unsigned char c = static_cast<unsigned char>(bytes[i]);
        if (c < 0x80) {
            out.push_back(static_cast<char>(c));
            ++i;
            continue;
        }
        int len = 0;
        unsigned char lo = 0x80, hi = 0xBF;
        if (c >= 0xC2 && c <= 0xDF) {
            len = 2;
        } else if (c == 0xE0) {
            len = 3; lo = 0xA0;
        } else if (c >= 0xE1 && c <= 0xEC) {
            len = 3;
        } else if (c == 0xED) {
            len = 3; hi = 0x9F;
        } else if (c >= 0xEE && c <= 0xEF) {
            len = 3;
        } else if (c == 0xF0) {
            len = 4; lo = 0x90;
        } else if (c >= 0xF1 && c <= 0xF3) {
            len = 4;
        } else if (c == 0xF4) {
            len = 4; hi = 0x8F;
        } else {
            out += "\xEF\xBF\xBD";
            ++i;
            continue;
        }
        size_t j = i + 1;
        int have = 0;
        bool valid = true;
        while (have < len - 1 && j < bytes.size()) {
            const unsigned char cc = static_cast<unsigned char>(bytes[j]);
            const unsigned char l = (have == 0) ? lo : 0x80;
            const unsigned char h = (have == 0) ? hi : 0xBF;
            if (cc < l || cc > h) {
                valid = false;
                break;
            }
            ++j;
            ++have;
        }
        if (valid && have == len - 1) {
            out.append(bytes, i, static_cast<size_t>(len));
            i += static_cast<size_t>(len);
        } else {
            out += "\xEF\xBF\xBD";
            i = j;
        }
    }
    return out;
}

}  // namespace

std::string WhisperTokenizer::decode(const std::vector<int64_t>& token_ids) const {
    std::string raw;
    for (int64_t id : token_ids) {
        const int key = static_cast<int>(id);
        auto special = special_tokens_.find(key);
        if (special != special_tokens_.end()) {
            raw += special->second;
            continue;
        }
        auto it = id_to_token_.find(key);
        if (it != id_to_token_.end()) {
            append_token_bytes(raw, it->second);
        }
    }

    std::string text = decode_utf8_replace(raw);

    // transformers (4.x) clean_up_tokenization_spaces=True behavior; harmless
    // no-op for typical GPT-2 BPE output.
    static const std::pair<const char*, const char*> kCleanup[] = {
        {" .", "."}, {" ?", "?"}, {" !", "!"}, {" ,", ","}, {" ' ", "'"},
        {" n't", "n't"}, {" 'm", "'m"}, {" 's", "'s"}, {" 've", "'ve"}, {" 're", "'re"},
    };
    for (const auto& [from, to] : kCleanup) {
        std::string f = from, t = to;
        size_t pos = 0;
        while ((pos = text.find(f, pos)) != std::string::npos) {
            text.replace(pos, f.size(), t);
            pos += t.size();
        }
    }
    return text;
}
