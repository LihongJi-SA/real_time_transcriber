#include "moses_tokenizer.h"
#include "utils.h"

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <functional>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace {

// ---------------------------------------------------------------------------
// UTF-8 helpers
// ---------------------------------------------------------------------------

std::vector<uint32_t> decode_utf8(const std::string& s) {
    std::vector<uint32_t> out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size();) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        uint32_t cp = 0;
        size_t len = 1;
        if (c < 0x80) {
            cp = c;
        } else if ((c >> 5) == 0x6 && i + 1 < s.size()) {
            cp = ((c & 0x1F) << 6) | (static_cast<unsigned char>(s[i + 1]) & 0x3F);
            len = 2;
        } else if ((c >> 4) == 0xE && i + 2 < s.size()) {
            cp = ((c & 0x0F) << 12) | ((static_cast<unsigned char>(s[i + 1]) & 0x3F) << 6) |
                 (static_cast<unsigned char>(s[i + 2]) & 0x3F);
            len = 3;
        } else if ((c >> 3) == 0x1E && i + 3 < s.size()) {
            cp = ((c & 0x07) << 18) | ((static_cast<unsigned char>(s[i + 1]) & 0x3F) << 12) |
                 ((static_cast<unsigned char>(s[i + 2]) & 0x3F) << 6) |
                 (static_cast<unsigned char>(s[i + 3]) & 0x3F);
            len = 4;
        } else {
            cp = c;  // invalid byte, treat as latin-1
        }
        out.push_back(cp);
        i += len;
    }
    return out;
}

void append_utf8(std::string& out, uint32_t cp) {
    if (cp < 0x80) {
        out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
}

std::string encode_utf8(const std::vector<uint32_t>& cps) {
    std::string out;
    out.reserve(cps.size());
    for (uint32_t cp : cps) {
        append_utf8(out, cp);
    }
    return out;
}

std::string encode_utf8(uint32_t cp) {
    std::string out;
    append_utf8(out, cp);
    return out;
}

size_t utf8_char_len(unsigned char c) {
    if (c < 0x80) return 1;
    if ((c >> 5) == 0x6) return 2;
    if ((c >> 4) == 0xE) return 3;
    if ((c >> 3) == 0x1E) return 4;
    return 1;
}

// ---------------------------------------------------------------------------
// Character classification (covers Latin scripts, enough for Norwegian/English)
// ---------------------------------------------------------------------------

bool is_ascii_alpha(uint32_t c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
}

bool is_digit(uint32_t c) {
    return c >= '0' && c <= '9';
}

bool is_alpha(uint32_t c) {
    if (is_ascii_alpha(c)) return true;
    if (c < 0x80) return false;
    if (c >= 0xC0 && c <= 0xFF && c != 0xD7 && c != 0xF7) return true;  // Latin-1 letters
    if (c == 0xAA || c == 0xB5 || c == 0xBA) return true;
    if (c >= 0x100 && c <= 0x2AF) return true;  // Latin Extended-A/B
    if (c >= 0x370 && c <= 0x3FF) return true;  // Greek
    if (c >= 0x400 && c <= 0x52F) return true;  // Cyrillic
    if (c >= 0x1E00 && c <= 0x1EFF) return true;
    return false;
}

bool is_alnum(uint32_t c) {
    return is_alpha(c) || is_digit(c);
}

bool is_lower(uint32_t c) {
    if (c >= 'a' && c <= 'z') return true;
    if (c >= 0xDF && c <= 0xFF && c != 0xF7) return true;
    if (c >= 0x100 && c <= 0x137) return (c % 2) == 1;
    if (c >= 0x139 && c <= 0x148) return (c % 2) == 0;
    if (c >= 0x14A && c <= 0x177) return (c % 2) == 1;
    if (c >= 0x179 && c <= 0x17E) return (c % 2) == 0;
    return false;
}

bool is_space(uint32_t c) {
    switch (c) {
        case ' ':
        case '\t':
        case '\n':
        case '\r':
        case '\v':
        case '\f':
        case 0x00A0:
        case 0x1680:
        case 0x2028:
        case 0x2029:
        case 0x202F:
        case 0x205F:
        case 0x3000:
            return true;
        default:
            return c >= 0x2000 && c <= 0x200A;
    }
}

bool is_currency(uint32_t c) {
    if (c == '$' || c == 0xA2 || c == 0xA3 || c == 0xA4 || c == 0xA5 || c == 0xA6) return true;
    if (c == 0x58F || c == 0x60B || c == 0x9F2 || c == 0x9F3 || c == 0x9FB || c == 0xAF1) return true;
    if (c == 0xBF9 || c == 0xE3F || c == 0x17DB || c == 0xA838 || c == 0xFDFC) return true;
    if (c >= 0x20A0 && c <= 0x20C0) return true;
    if (c == 0xFE69 || c == 0xFF04 || c == 0xFFE0 || c == 0xFFE1 || c == 0xFFE5 || c == 0xFFE6) return true;
    return false;
}

bool is_cjk(uint32_t cp) {
    if (cp >= 0x1100 && cp <= 0x11FF) return true;
    if (cp >= 0x2E80 && cp <= 0xA4CF) return true;
    if (cp >= 0xA840 && cp <= 0xA87F) return true;
    if (cp >= 0xAC00 && cp <= 0xD7AF) return true;
    if (cp >= 0xF900 && cp <= 0xFAFF) return true;
    if (cp >= 0xFE30 && cp <= 0xFE4F) return true;
    if (cp >= 0xFF65 && cp <= 0xFFDC) return true;
    if (cp >= 0x20000 && cp <= 0x2FFFF) return true;
    return false;
}

uint32_t to_lower_cp(uint32_t c) {
    if (c >= 'A' && c <= 'Z') return c + 32;
    if (c >= 0xC0 && c <= 0xDE && c != 0xD7) return c + 32;
    if ((c >= 0x100 && c <= 0x137) || (c >= 0x14A && c <= 0x177)) {
        return (c % 2 == 0) ? c + 1 : c;
    }
    if (c >= 0x139 && c <= 0x148) return (c % 2 == 1) ? c + 1 : c;
    if (c >= 0x179 && c <= 0x17E) return (c % 2 == 1) ? c + 1 : c;
    return c;
}

uint32_t to_upper_cp(uint32_t c) {
    if (c >= 'a' && c <= 'z') return c - 32;
    if (c >= 0xE0 && c <= 0xFE && c != 0xF7) return c - 32;
    if ((c >= 0x101 && c <= 0x138) || (c >= 0x14B && c <= 0x178)) {
        return (c % 2 == 1) ? c - 1 : c;
    }
    if (c >= 0x13A && c <= 0x149) return (c % 2 == 0) ? c - 1 : c;
    if (c >= 0x17A && c <= 0x17F) return (c % 2 == 0) ? c - 1 : c;
    return c;
}

std::string lowercase_utf8(const std::string& s) {
    auto cps = decode_utf8(s);
    for (auto& c : cps) c = to_lower_cp(c);
    return encode_utf8(cps);
}

std::string uppercase_first_utf8(const std::string& s) {
    if (s.empty()) return s;
    auto cps = decode_utf8(s);
    if (!cps.empty()) cps[0] = to_upper_cp(cps[0]);
    return encode_utf8(cps);
}

// ---------------------------------------------------------------------------
// String helpers
// ---------------------------------------------------------------------------

std::string replace_all(std::string s, const std::string& from, const std::string& to) {
    if (from.empty()) return s;
    size_t pos = 0;
    while ((pos = s.find(from, pos)) != std::string::npos) {
        s.replace(pos, from.size(), to);
        pos += to.size();
    }
    return s;
}

std::string collapse_spaces(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    bool prev_space = false;
    for (char c : s) {
        if (c == ' ') {
            if (!prev_space) out.push_back(' ');
            prev_space = true;
        } else {
            out.push_back(c);
            prev_space = false;
        }
    }
    return out;
}

void trim_spaces(std::string& s) {
    size_t start = 0;
    while (start < s.size() && s[start] == ' ') ++start;
    size_t end = s.size();
    while (end > start && s[end - 1] == ' ') --end;
    s = s.substr(start, end - start);
}

// Perl split(/PATTERN/, $str) semantics: empty leading fields are kept,
// trailing empty fields are dropped.
std::vector<std::string> split_on_whitespace(const std::string& s) {
    std::vector<std::string> fields;
    std::string field;
    auto cps = decode_utf8(s);
    for (uint32_t cp : cps) {
        if (is_space(cp)) {
            fields.push_back(field);
            field.clear();
        } else {
            append_utf8(field, cp);
        }
    }
    if (!field.empty()) {
        fields.push_back(field);
    }
    return fields;
}

std::vector<std::string> split_on_literal_space(const std::string& s) {
    std::vector<std::string> fields;
    size_t start = 0;
    for (size_t i = 0; i <= s.size(); ++i) {
        if (i == s.size()) {
            if (i > start) fields.push_back(s.substr(start, i - start));
            break;
        }
        if (s[i] == ' ') {
            fields.push_back(s.substr(start, i - start));
            start = i + 1;
        }
    }
    return fields;
}

// ---------------------------------------------------------------------------
// normalize-punctuation.perl (operates on raw UTF-8 bytes, like the Perl
// script which does not enable `use utf8`)
// ---------------------------------------------------------------------------

const char* const kNbsp = "\xC2\xA0";
const char* const kLaquo = "\xC2\xAB";
const char* const kRaquo = "\xC2\xBB";
const char* const kAcute = "\xC2\xB4";
const char* const kOrdMasc = "\xC2\xBA";
const char* const kLdquo = "\xE2\x80\x9C";
const char* const kRdquo = "\xE2\x80\x9D";
const char* const kLdquoLow = "\xE2\x80\x9E";
const char* const kLsingle = "\xE2\x80\x98";
const char* const kRsingle = "\xE2\x80\x99";
const char* const kSingleLow = "\xE2\x80\x9A";
const char* const kEndash = "\xE2\x80\x93";
const char* const kEmdash = "\xE2\x80\x94";
const char* const kEllipsis = "\xE2\x80\xA6";

std::string normalize_punctuation(const std::string& input, const std::string& lang) {
    // perl reads line-by-line, so every line carries a trailing newline
    // (which affects regexes such as s/(\.+)"(\s*[^<])/.../g).
    std::string s = input + "\n";

    s = replace_all(s, "\r", "");
    s = replace_all(s, "(", " (");
    s = replace_all(s, ")", ") ");
    s = collapse_spaces(s);

    // s/\) ([\.\!\:\?\;\,])/\)$1/g
    {
        auto cps = decode_utf8(s);
        std::vector<uint32_t> out;
        out.reserve(cps.size());
        for (size_t i = 0; i < cps.size();) {
            if (cps[i] == ')' && i + 2 < cps.size() && cps[i + 1] == ' ' &&
                (cps[i + 2] == '.' || cps[i + 2] == '!' || cps[i + 2] == ':' ||
                 cps[i + 2] == '?' || cps[i + 2] == ';' || cps[i + 2] == ',')) {
                out.push_back(')');
                out.push_back(cps[i + 2]);
                i += 3;
            } else {
                out.push_back(cps[i]);
                ++i;
            }
        }
        s = encode_utf8(out);
    }

    s = replace_all(s, "( ", "(");
    s = replace_all(s, " )", ")");

    // s/(\d) \%/$1\%/g
    {
        auto cps = decode_utf8(s);
        std::vector<uint32_t> out;
        out.reserve(cps.size());
        for (size_t i = 0; i < cps.size();) {
            if (i + 2 < cps.size() && is_digit(cps[i]) && cps[i + 1] == ' ' && cps[i + 2] == '%') {
                out.push_back(cps[i]);
                out.push_back('%');
                i += 3;
            } else {
                out.push_back(cps[i]);
                ++i;
            }
        }
        s = encode_utf8(out);
    }

    s = replace_all(s, " :", ":");
    s = replace_all(s, " ;", ";");
    s = replace_all(s, "`", "'");
    s = replace_all(s, "''", " \"");
    s = replace_all(s, kLdquoLow, "\"");
    s = replace_all(s, kLdquo, "\"");
    s = replace_all(s, kRdquo, "\"");
    s = replace_all(s, kEndash, "-");
    s = replace_all(s, kEmdash, " - ");
    s = collapse_spaces(s);
    s = replace_all(s, kAcute, "'");

    // s/([a-z])‘([a-z])/$1'$2/gi and s/([a-z])’([a-z])/$1'$2/gi
    for (uint32_t quote : {0x2018u, 0x2019u}) {
        auto cps = decode_utf8(s);
        std::vector<uint32_t> out;
        out.reserve(cps.size());
        for (size_t i = 0; i < cps.size();) {
            if (i + 2 < cps.size() && cps[i] != 0 && cps[i + 1] == quote &&
                is_ascii_alpha(cps[i]) && is_ascii_alpha(cps[i + 2])) {
                out.push_back(cps[i]);
                out.push_back('\'');
                out.push_back(cps[i + 2]);
                i += 3;
            } else {
                out.push_back(cps[i]);
                ++i;
            }
        }
        s = encode_utf8(out);
    }

    s = replace_all(s, kLsingle, "'");
    s = replace_all(s, kSingleLow, "'");
    s = replace_all(s, kRsingle, "\"");
    s = replace_all(s, "''", "\"");
    s = replace_all(s, std::string(kAcute) + kAcute, "\"");
    s = replace_all(s, kEllipsis, "...");

    s = replace_all(s, std::string(kNbsp) + kLaquo + kNbsp, " \"");
    s = replace_all(s, std::string(kLaquo) + kNbsp, "\"");
    s = replace_all(s, kLaquo, "\"");
    s = replace_all(s, std::string(kNbsp) + kRaquo + kNbsp, "\" ");
    s = replace_all(s, std::string(kNbsp) + kRaquo, "\"");
    s = replace_all(s, kRaquo, "\"");
    s = replace_all(s, std::string(kNbsp) + "%", "%");
    s = replace_all(s, std::string("n") + kOrdMasc + kNbsp, std::string("n") + kOrdMasc + " ");
    s = replace_all(s, std::string(kNbsp) + ":", ":");
    s = replace_all(s, std::string(kNbsp) + kOrdMasc + "C", std::string(" ") + kOrdMasc + "C");
    s = replace_all(s, std::string(kNbsp) + "cm", " cm");
    s = replace_all(s, std::string(kNbsp) + "?", "?");
    s = replace_all(s, std::string(kNbsp) + "!", "!");
    s = replace_all(s, std::string(kNbsp) + ";", ";");
    s = replace_all(s, std::string(",") + kNbsp, ", ");
    s = collapse_spaces(s);

    if (lang == "en") {
        // s/\"([,\.]+)/$1\"/g
        auto cps = decode_utf8(s);
        std::vector<uint32_t> out;
        out.reserve(cps.size());
        for (size_t i = 0; i < cps.size();) {
            if (cps[i] == '"' && i + 1 < cps.size() && (cps[i + 1] == ',' || cps[i + 1] == '.')) {
                out.push_back(cps[i + 1]);
                out.push_back('"');
                i += 2;
            } else {
                out.push_back(cps[i]);
                ++i;
            }
        }
        s = encode_utf8(out);
    } else if (lang == "cs" || lang == "cz") {
        // no extra quote rules
    } else {
        s = replace_all(s, ",\"", "\",");
        // s/(\.+)\"(\s*[^<])/\"$1$2/g
        auto cps = decode_utf8(s);
        std::vector<uint32_t> out;
        out.reserve(cps.size());
        for (size_t i = 0; i < cps.size();) {
            if (cps[i] == '.') {
                size_t dots_end = i;
                while (dots_end < cps.size() && cps[dots_end] == '.') ++dots_end;
                if (dots_end < cps.size() && cps[dots_end] == '"') {
                    const size_t after_quote = dots_end + 1;
                    size_t max_ws = after_quote;
                    while (max_ws < cps.size() && is_space(cps[max_ws])) ++max_ws;
                    bool matched = false;
                    for (size_t ws_end = max_ws; ws_end >= after_quote; --ws_end) {
                        if (ws_end < cps.size() && cps[ws_end] != '<') {
                            out.push_back('"');
                            for (size_t k = i; k < dots_end; ++k) out.push_back('.');
                            for (size_t k = after_quote; k <= ws_end; ++k) out.push_back(cps[k]);
                            i = ws_end + 1;
                            matched = true;
                            break;
                        }
                        if (ws_end == after_quote) break;
                    }
                    if (matched) continue;
                }
            }
            out.push_back(cps[i]);
            ++i;
        }
        s = encode_utf8(out);
    }

    // s/(\d)\xa0(\d)/$1{$1.$2 or $1,$2}/g
    {
        const bool comma = (lang == "de" || lang == "es" || lang == "cz" || lang == "cs" || lang == "fr");
        const std::string sep = comma ? "," : ".";
        auto cps = decode_utf8(s);
        std::vector<uint32_t> out;
        out.reserve(cps.size());
        for (size_t i = 0; i < cps.size();) {
            if (i + 2 < cps.size() && is_digit(cps[i]) && cps[i + 1] == 0xA0 && is_digit(cps[i + 2])) {
                out.push_back(cps[i]);
                for (char c : sep) out.push_back(static_cast<uint32_t>(c));
                out.push_back(cps[i + 2]);
                i += 3;
            } else {
                out.push_back(cps[i]);
                ++i;
            }
        }
        s = encode_utf8(out);
    }

    if (!s.empty() && s.back() == '\n') {
        s.pop_back();
    }
    return s;
}

// ---------------------------------------------------------------------------
// tokenizer.perl (options used by this project: -l <src>, default flags)
// ---------------------------------------------------------------------------

std::string apply_dot_multi(const std::string& input) {
    // s/\.([\.]+)/ DOTMULTI$1/g
    std::string s;
    s.reserve(input.size() + 32);
    for (size_t i = 0; i < input.size();) {
        if (input[i] == '.' && i + 1 < input.size() && input[i + 1] == '.') {
            size_t j = i + 1;
            while (j < input.size() && input[j] == '.') ++j;
            s += " DOTMULTI";
            s.append(input, i + 1, j - (i + 1));
            i = j;
        } else {
            s.push_back(input[i]);
            ++i;
        }
    }
    return s;
}

std::string dot_multi_replace_non_dot(std::string s) {
    // s/DOTMULTI\.([^\.])/DOTDOTMULTI $1/g
    static const std::string kMarker = "DOTMULTI.";
    std::string out;
    out.reserve(s.size() + 16);
    for (size_t i = 0; i < s.size();) {
        if (s.compare(i, kMarker.size(), kMarker) == 0) {
            const size_t next = i + kMarker.size();
            if (next < s.size() && s[next] != '.') {
                const size_t char_len = utf8_char_len(static_cast<unsigned char>(s[next]));
                if (next + char_len <= s.size()) {
                    out += "DOTDOTMULTI ";
                    out.append(s, next, char_len);
                    i = next + char_len;
                    continue;
                }
            }
        }
        out.push_back(s[i]);
        ++i;
    }
    return out;
}

std::string restore_dot_multi(std::string s) {
    while (s.find("DOTDOTMULTI") != std::string::npos) {
        s = replace_all(s, "DOTDOTMULTI", "DOTMULTI.");
    }
    s = replace_all(s, "DOTMULTI", ".");
    return s;
}

std::string escape_special_chars(std::string s) {
    s = replace_all(std::move(s), "&", "&amp;");
    s = replace_all(std::move(s), "|", "&#124;");
    s = replace_all(std::move(s), "<", "&lt;");
    s = replace_all(std::move(s), ">", "&gt;");
    s = replace_all(std::move(s), "'", "&apos;");
    s = replace_all(std::move(s), "\"", "&quot;");
    s = replace_all(std::move(s), "[", "&#91;");
    s = replace_all(std::move(s), "]", "&#93;");
    return s;
}

std::string tokenize_impl(const std::string& raw_text,
                          const std::string& lang,
                          const std::unordered_map<std::string, int>& nonbreaking_prefix) {
    // chomp + pad with spaces
    std::string text = raw_text;
    if (!text.empty() && text.back() == '\n') text.pop_back();

    auto cps = decode_utf8(text);
    std::string padded;
    padded.reserve(text.size() + 2);
    padded.push_back(' ');
    padded += text;
    padded.push_back(' ');
    cps = decode_utf8(padded);

    // $text =~ s/\s+/ /g; $text =~ s/[\000-\037]//g;
    {
        std::vector<uint32_t> out;
        out.reserve(cps.size());
        bool in_space = false;
        for (uint32_t cp : cps) {
            if (cp <= 0x1F) continue;  // control chars removed entirely
            if (is_space(cp)) {
                if (!in_space) {
                    out.push_back(' ');
                    in_space = true;
                }
            } else {
                out.push_back(cp);
                in_space = false;
            }
        }
        cps = std::move(out);
    }

    // $text =~ s/ +/ /g; $text =~ s/^ //g; $text =~ s/ $//g;
    auto collapse_and_trim = [](std::vector<uint32_t>& v) {
        std::vector<uint32_t> out;
        out.reserve(v.size());
        bool prev_space = false;
        for (uint32_t cp : v) {
            if (cp == ' ') {
                if (!prev_space) out.push_back(' ');
                prev_space = true;
            } else {
                out.push_back(cp);
                prev_space = false;
            }
        }
        size_t start = 0;
        while (start < out.size() && out[start] == ' ') ++start;
        size_t end = out.size();
        while (end > start && out[end - 1] == ' ') --end;
        v.assign(out.begin() + static_cast<long>(start), out.begin() + static_cast<long>(end));
    };
    collapse_and_trim(cps);

    // Separate out "other" special characters.
    {
        std::vector<uint32_t> out;
        out.reserve(cps.size() * 2);
        for (uint32_t cp : cps) {
            const bool keep = is_alnum(cp) || is_space(cp) || cp == '.' || cp == '\'' ||
                              cp == '`' || cp == ',' || cp == '-';
            if (!keep) {
                out.push_back(' ');
                out.push_back(cp);
                out.push_back(' ');
            } else {
                out.push_back(cp);
            }
        }
        cps = std::move(out);
    }
    text = encode_utf8(cps);

    // multi-dots stay together
    text = apply_dot_multi(text);
    while (text.find("DOTMULTI.") != std::string::npos) {
        text = dot_multi_replace_non_dot(text);
        text = replace_all(std::move(text), "DOTMULTI.", "DOTDOTMULTI");
    }

    // Comma separation.
    {
        auto v = decode_utf8(text);
        // s/([^\p{IsN}])[,]/$1 , /g
        std::vector<uint32_t> out;
        out.reserve(v.size() + 8);
        for (size_t i = 0; i < v.size();) {
            if (i + 1 < v.size() && !is_digit(v[i]) && v[i + 1] == ',') {
                out.push_back(v[i]);
                out.push_back(' ');
                out.push_back(',');
                out.push_back(' ');
                i += 2;
            } else {
                out.push_back(v[i]);
                ++i;
            }
        }
        v = std::move(out);
        // s/[,]([^\p{IsN}])/ , $1/g
        out.clear();
        out.reserve(v.size() + 8);
        for (size_t i = 0; i < v.size();) {
            if (i + 1 < v.size() && v[i] == ',' && !is_digit(v[i + 1])) {
                out.push_back(' ');
                out.push_back(',');
                out.push_back(' ');
                out.push_back(v[i + 1]);
                i += 2;
            } else {
                out.push_back(v[i]);
                ++i;
            }
        }
        v = std::move(out);
        // s/([\p{IsN}])[,]$/$1 ,/g
        if (v.size() >= 2 && is_digit(v[v.size() - 2]) && v[v.size() - 1] == ',') {
            v.pop_back();
            v.push_back(' ');
            v.push_back(',');
        }
        cps = std::move(v);
    }

    // Apostrophes / contractions.
    if (lang == "en") {
        auto apply_rule = [](const std::vector<uint32_t>& in,
                             const std::function<bool(uint32_t)>& class1,
                             uint32_t quote,
                             const std::function<bool(uint32_t)>& class2,
                             const std::string& replacement) {
            std::vector<uint32_t> out;
            out.reserve(in.size() + 8);
            for (size_t i = 0; i < in.size();) {
                if (i + 2 < in.size() && class1(in[i]) && in[i + 1] == quote && class2(in[i + 2])) {
                    out.push_back(in[i]);
                    for (char c : replacement) out.push_back(static_cast<unsigned char>(c));
                    out.push_back(in[i + 2]);
                    i += 3;
                } else {
                    out.push_back(in[i]);
                    ++i;
                }
            }
            return out;
        };
        auto is_not_alpha = [](uint32_t c) { return !is_alpha(c); };
        auto is_not_alnum = [](uint32_t c) { return !is_alnum(c); };
        auto is_alpha_fn = [](uint32_t c) { return is_alpha(c); };
        auto is_digit_fn = [](uint32_t c) { return is_digit(c); };
        // s/([^\p{IsAlpha}])[']([^\p{IsAlpha}])/$1 ' $2/g
        cps = apply_rule(cps, is_not_alpha, '\'', is_not_alpha, " ' ");
        // s/([^\p{IsAlpha}\p{IsN}])[']([\p{IsAlpha}])/$1 ' $2/g
        cps = apply_rule(cps, is_not_alnum, '\'', is_alpha_fn, " ' ");
        // s/([\p{IsAlpha}])[']([^\p{IsAlpha}])/$1 ' $2/g
        cps = apply_rule(cps, is_alpha_fn, '\'', is_not_alpha, " ' ");
        // s/([\p{IsAlpha}])[']([\p{IsAlpha}])/$1 '$2/g
        cps = apply_rule(cps, is_alpha_fn, '\'', is_alpha_fn, " '");
        // s/([\p{IsN}])[']([s])/$1 '$2/g
        cps = apply_rule(cps, is_digit_fn, '\'', [](uint32_t c) { return c == 's'; }, " '");
    } else if (lang == "fr" || lang == "it" || lang == "ga" || lang == "ca") {
        // Not used by this project ("no" -> "en").
        std::string tmp = encode_utf8(cps);
        tmp = replace_all(std::move(tmp), "'", " ' ");
        cps = decode_utf8(tmp);
    } else if (lang == "so" || lang == "tdt") {
        std::string tmp = encode_utf8(cps);
        tmp = replace_all(std::move(tmp), "'", " ' ");
        cps = decode_utf8(tmp);
    } else {
        // s/\'/ \' /g
        std::vector<uint32_t> out;
        out.reserve(cps.size() + 8);
        for (uint32_t cp : cps) {
            if (cp == '\'') {
                out.push_back(' ');
                out.push_back('\'');
                out.push_back(' ');
            } else {
                out.push_back(cp);
            }
        }
        cps = std::move(out);
    }
    text = encode_utf8(cps);

    // Word token method (nonbreaking prefixes).
    std::vector<std::string> words = split_on_whitespace(text);
    text.clear();
    for (size_t i = 0; i < words.size(); ++i) {
        std::string word = words[i];
        // if ($word =~ /^(\S+)\.$/)
        if (word.size() >= 2 && word.back() == '.') {
            std::string pre = word.substr(0, word.size() - 1);
            bool no_change = false;
            if (i == words.size() - 1) {
                no_change = false;
            } else {
                auto pre_cps = decode_utf8(pre);
                bool pre_has_dot = pre.find('.') != std::string::npos;
                bool pre_has_alpha = std::any_of(pre_cps.begin(), pre_cps.end(), is_alpha);
                auto pit = nonbreaking_prefix.find(pre);
                const int pval = (pit == nonbreaking_prefix.end()) ? 0 : pit->second;
                const std::string& next = words[i + 1];
                auto next_cps = decode_utf8(next);
                const bool next_starts_lower = !next_cps.empty() && is_lower(next_cps[0]);
                const bool next_starts_digit = !next_cps.empty() && is_digit(next_cps[0]);
                if ((pre_has_dot && pre_has_alpha) || pval == 1 || next_starts_lower) {
                    no_change = true;
                } else if (pval == 2 && next_starts_digit) {
                    no_change = true;
                }
            }
            if (!no_change) {
                word = pre + " .";
            }
        }
        text += word;
        text += ' ';
    }

    // Clean up extraneous spaces.
    text = collapse_spaces(text);
    trim_spaces(text);

    // s/\.\' ?$/ . ' /
    if (endsWith(text, ".'")) {
        text.resize(text.size() - 2);
        text += " . ' ";
    }

    // restore multi-dots
    text = restore_dot_multi(text);

    // escape special chars (default: escaping enabled)
    text = escape_special_chars(text);

    return text;
}

// ---------------------------------------------------------------------------
// truecase.perl / detruecase.perl
// ---------------------------------------------------------------------------

bool is_sentence_end(const std::string& w) {
    return w == "." || w == ":" || w == "?" || w == "!";
}

bool is_delayed_sentence_start(const std::string& w) {
    return w == "(" || w == "[" || w == "\"" || w == "'" || w == "&quot;" ||
           w == "&apos;" || w == "&#91;" || w == "&#93;";
}

std::vector<std::string> split_on_whitespace_runs(const std::string& s) {
    std::vector<std::string> words;
    auto cps = decode_utf8(s);
    std::string word;
    for (uint32_t cp : cps) {
        if (is_space(cp)) {
            if (!word.empty()) {
                words.push_back(word);
                word.clear();
            }
        } else {
            append_utf8(word, cp);
        }
    }
    if (!word.empty()) words.push_back(word);
    return words;
}

std::string truecase_line(const std::string& line,
                          const std::unordered_map<std::string, std::string>& best,
                          const std::unordered_set<std::string>& known,
                          const std::function<std::string(const std::string&)>& lc) {
    auto words = split_on_whitespace_runs(line);
    bool sentence_start = true;
    std::string out;
    for (size_t i = 0; i < words.size(); ++i) {
        std::string word = words[i];
        std::string other_factors;
        const size_t bar = word.find('|');
        if (bar != std::string::npos) {
            other_factors = word.substr(bar);
            word = word.substr(0, bar);
        }
        const std::string lower = lc(word);
        std::string result;
        if (sentence_start) {
            auto it = best.find(lower);
            if (it != best.end()) {
                result = it->second;
            } else if (known.count(word)) {
                result = word;
            } else {
                result = word;
            }
        } else if (known.count(word)) {
            result = word;
        } else {
            auto it = best.find(lower);
            result = (it != best.end()) ? it->second : word;
        }
        // Note: perl's elsif chain for sentence_start checks BEST first, then KNOWN,
        // then BEST (lc) (already covered), then word.
        if (i > 0) out.push_back(' ');
        out += result;
        out += other_factors;
        if (is_sentence_end(word)) {
            sentence_start = true;
        } else if (!is_delayed_sentence_start(word)) {
            sentence_start = false;
        }
    }
    return out;
}

std::string detruecase_line(const std::string& line) {
    auto words = split_on_whitespace_runs(line);
    bool sentence_start = true;
    for (auto& w : words) {
        if (sentence_start) {
            w = uppercase_first_utf8(w);
        }
        if (is_sentence_end(w)) {
            sentence_start = true;
        } else if (!is_delayed_sentence_start(w)) {
            sentence_start = false;
        }
    }
    std::string out;
    for (size_t i = 0; i < words.size(); ++i) {
        if (i) out.push_back(' ');
        out += words[i];
    }
    return out;
}

// ---------------------------------------------------------------------------
// detokenizer.perl (language "en")
// ---------------------------------------------------------------------------

std::string deescape(std::string s) {
    s = replace_all(std::move(s), "&bar;", "|");
    s = replace_all(std::move(s), "&#124;", "|");
    s = replace_all(std::move(s), "&lt;", "<");
    s = replace_all(std::move(s), "&gt;", ">");
    s = replace_all(std::move(s), "&bra;", "[");
    s = replace_all(std::move(s), "&ket;", "]");
    s = replace_all(std::move(s), "&quot;", "\"");
    s = replace_all(std::move(s), "&apos;", "'");
    s = replace_all(std::move(s), "&#91;", "[");
    s = replace_all(std::move(s), "&#93;", "]");
    s = replace_all(std::move(s), "&amp;", "&");
    return s;
}

bool all_chars_in(const std::vector<uint32_t>& cps, const std::function<bool(uint32_t)>& pred) {
    if (cps.empty()) return false;
    return std::all_of(cps.begin(), cps.end(), pred);
}

std::string detokenize_impl(const std::string& raw_text, const std::string& language) {
    std::string text = raw_text;
    if (!text.empty() && text.back() == '\n') text.pop_back();
    text = " " + text + " ";
    text = replace_all(std::move(text), " @-@ ", "-");
    text = deescape(std::move(text));

    std::vector<std::string> words = split_on_literal_space(text);
    text.clear();
    std::unordered_map<std::string, int> quote_count;
    quote_count["'"] = 0;
    quote_count["\""] = 0;
    std::string prepend_space = " ";

    for (size_t i = 0; i < words.size(); ++i) {
        const std::string& w = words[i];
        auto cps = decode_utf8(w);
        const bool starts_cjk = !cps.empty() && is_cjk(cps[0]);
        if (starts_cjk) {
            bool prev_ends_cjk = false;
            if (i > 0) {
                auto prev_cps = decode_utf8(words[i - 1]);
                prev_ends_cjk = !prev_cps.empty() && is_cjk(prev_cps.back());
            }
            if (i > 0 && prev_ends_cjk && language != "ko") {
                text += w;
            } else {
                text += prepend_space + w;
            }
            prepend_space = " ";
        } else if (all_chars_in(cps, [](uint32_t c) {
                       return is_currency(c) || c == '(' || c == '[' || c == '{' || c == 0xBF || c == 0xA1;
                   })) {
            text += prepend_space + w;
            prepend_space.clear();
        } else if (all_chars_in(cps, [](uint32_t c) {
                       return c == ',' || c == '.' || c == '?' || c == '!' || c == ':' || c == ';' ||
                              c == '\\' || c == '%' || c == '}' || c == ']' || c == ')';
                   })) {
            if (language == "fr" && cps.size() == 1 &&
                (cps[0] == '?' || cps[0] == '!' || cps[0] == ':' || cps[0] == ';' || cps[0] == '\\' || cps[0] == '%')) {
                text += " ";
            }
            text += w;
            prepend_space = " ";
        } else if (language == "en" && i > 0 && cps.size() >= 2 && cps[0] == '\'' && is_alpha(cps[1])) {
            bool prev_ends_alnum = false;
            auto prev_cps = decode_utf8(words[i - 1]);
            if (!prev_cps.empty()) prev_ends_alnum = is_alnum(prev_cps.back());
            if (prev_ends_alnum) {
                text += w;
                prepend_space = " ";
            } else {
                text += prepend_space + w;
                prepend_space = " ";
            }
        } else {
            bool is_quote = all_chars_in(cps, [](uint32_t c) {
                return c == '\'' || c == '"' || c == 0x201E || c == 0x201C || c == '`';
            });
            if (is_quote) {
                std::string normalized = w;
                bool all_curly = all_chars_in(cps, [](uint32_t c) {
                                     return c == 0x201E || c == 0x201C || c == 0x201D;
                                 });
                if (all_curly) normalized = "\"";
                auto it = quote_count.find(normalized);
                if (it == quote_count.end()) {
                    quote_count[normalized] = 0;
                }
                const bool even = (quote_count[normalized] % 2) == 0;
                if (even) {
                    bool possessive = (language == "en" && w == "'" && i > 0 && !words[i - 1].empty() &&
                                       words[i - 1].back() == 's');
                    if (possessive) {
                        text += w;
                        prepend_space = " ";
                    } else {
                        text += prepend_space + w;
                        prepend_space.clear();
                        quote_count[normalized] += 1;
                    }
                } else {
                    text += w;
                    prepend_space = " ";
                    quote_count[normalized] += 1;
                }
            } else {
                text += prepend_space + w;
                prepend_space = " ";
            }
        }
    }

    // cleanup
    text = collapse_spaces(text);
    trim_spaces(text);
    return text;
}

// ---------------------------------------------------------------------------
// BPE (subword-nmt apply_bpe.py, version 0.2, separator "@@")
// ---------------------------------------------------------------------------

std::string pair_key(const std::string& a, const std::string& b) {
    return a + '\x01' + b;
}

}  // namespace

MosesTokenizer::MosesTokenizer(const std::filesystem::path& project_root,
                               std::string src_lang,
                               std::string trg_lang)
    : src_lang_(std::move(src_lang)), trg_lang_(std::move(trg_lang)) {
    const std::filesystem::path moses_scripts =
        project_root / "third_party/mosesdecoder/scripts";
    const std::filesystem::path voc_dir = project_root / "models/translator/voc";

    // Non-breaking prefixes (mosesdecoder falls back to English if missing).
    std::filesystem::path prefix_path =
        moses_scripts / "share/nonbreaking_prefixes" / ("nonbreaking_prefix." + src_lang_);
    if (!std::filesystem::exists(prefix_path)) {
        prefix_path = moses_scripts / "share/nonbreaking_prefixes/nonbreaking_prefix.en";
    }
    {
        std::ifstream file(prefix_path);
        if (!file.is_open()) {
            throw std::runtime_error("Cannot open nonbreaking prefix file: " + prefix_path.string());
        }
        std::string line;
        while (std::getline(file, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty() || line[0] == '#') continue;
            static const std::string kFlag = "#NUMERIC_ONLY#";
            const size_t flag_pos = line.find(kFlag);
            if (flag_pos != std::string::npos) {
                std::string prefix = line.substr(0, flag_pos);
                while (!prefix.empty() && (prefix.back() == ' ' || prefix.back() == '\t')) prefix.pop_back();
                nonbreaking_prefixes_[prefix] = 2;
            } else {
                nonbreaking_prefixes_[line] = 1;
            }
        }
    }

    // Truecase model.
    {
        std::filesystem::path model_path = voc_dir / ("truecase-model." + src_lang_);
        std::ifstream file(model_path);
        if (!file.is_open()) {
            throw std::runtime_error("Cannot open truecase model: " + model_path.string());
        }
        std::string line;
        while (std::getline(file, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            auto tokens = split_on_whitespace_runs(line);
            if (tokens.empty()) continue;
            const std::string& word = tokens[0];
            truecase_best_[lowercase_utf8(word)] = word;
            truecase_known_.insert(word);
            // perl: for ($i = 1; $i < $#OPTIONS; $i += 2) { $KNOWN{$OPTIONS[$i]} = 1; }
            const size_t options_count = tokens.size() - 1;
            for (size_t j = 1; j + 1 < options_count; j += 2) {
                truecase_known_.insert(tokens[1 + j]);
            }
        }
    }

    // BPE codes.
    {
        std::filesystem::path codes_path = voc_dir / ("bpecode." + src_lang_);
        std::ifstream file(codes_path);
        if (!file.is_open()) {
            throw std::runtime_error("Cannot open BPE codes: " + codes_path.string());
        }
        std::string line;
        int rank = 0;
        bool first = true;
        while (std::getline(file, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (first) {
                first = false;
                if (line.rfind("#version:", 0) == 0) continue;
            }
            while (!line.empty() && (line.back() == ' ' || line.back() == '\t')) line.pop_back();
            while (!line.empty() && (line.front() == ' ' || line.front() == '\t')) line.erase(line.begin());
            if (line.empty()) continue;
            const size_t space = line.find(' ');
            if (space == std::string::npos) continue;
            const std::string a = line.substr(0, space);
            const std::string b = line.substr(space + 1);
            const std::string key = pair_key(a, b);
            if (bpe_ranks_.find(key) == bpe_ranks_.end()) {
                bpe_ranks_[key] = rank;
            }
            ++rank;
        }
    }
}

std::string MosesTokenizer::normalize_punctuation(const std::string& line) const {
    return ::normalize_punctuation(line, src_lang_);
}

std::string MosesTokenizer::tokenize(const std::string& text) const {
    return tokenize_impl(text, src_lang_, nonbreaking_prefixes_);
}

std::string MosesTokenizer::truecase(const std::string& line) const {
    return truecase_line(line, truecase_best_, truecase_known_, lowercase_utf8);
}

std::vector<std::string> MosesTokenizer::bpe_encode_word(const std::string& word) {
    auto cache_it = bpe_cache_.find(word);
    if (cache_it != bpe_cache_.end()) {
        return cache_it->second;
    }

    auto cps = decode_utf8(word);
    if (cps.size() <= 1) {
        return {word};
    }

    // version 0.2: list(orig[:-1]) + [orig[-1] + '</w>']
    std::vector<std::string> symbols;
    symbols.reserve(cps.size());
    for (size_t i = 0; i + 1 < cps.size(); ++i) {
        symbols.push_back(encode_utf8(cps[i]));
    }
    symbols.push_back(encode_utf8(cps.back()) + "</w>");

    while (symbols.size() > 1) {
        int best_rank = std::numeric_limits<int>::max();
        size_t best_i = 0;
        bool found = false;
        for (size_t i = 0; i + 1 < symbols.size(); ++i) {
            auto it = bpe_ranks_.find(pair_key(symbols[i], symbols[i + 1]));
            if (it != bpe_ranks_.end() && it->second < best_rank) {
                best_rank = it->second;
                best_i = i;
                found = true;
            }
        }
        if (!found) break;

        const std::string left = symbols[best_i];
        const std::string right = symbols[best_i + 1];
        const std::string merged = left + right;

        std::vector<std::string> new_word;
        new_word.reserve(symbols.size());
        size_t i = 0;
        for (size_t j = 0; j + 1 < symbols.size(); ++j) {
            if (j < i) continue;
            if (symbols[j] == left && symbols[j + 1] == right) {
                for (size_t k = i; k < j; ++k) new_word.push_back(symbols[k]);
                new_word.push_back(merged);
                i = j + 2;
            }
        }
        for (size_t k = i; k < symbols.size(); ++k) new_word.push_back(symbols[k]);
        symbols = std::move(new_word);
    }

    if (!symbols.empty()) {
        if (symbols.back() == "</w>") {
            symbols.pop_back();
        } else if (endsWith(symbols.back(), "</w>")) {
            symbols.back().resize(symbols.back().size() - 4);
        }
    }

    bpe_cache_[word] = symbols;
    return symbols;
}

std::string MosesTokenizer::bpe_encode(const std::string& line) {
    // Analog of apply_bpe.process_line: preserve leading/trailing whitespace.
    size_t lead = 0;
    while (lead < line.size() && (line[lead] == ' ' || line[lead] == '\r' || line[lead] == '\n')) ++lead;
    size_t trail = line.size();
    while (trail > lead && (line[trail - 1] == ' ' || line[trail - 1] == '\r' || line[trail - 1] == '\n')) --trail;

    std::string leading = line.substr(0, lead);
    std::string trailing = line.substr(trail);
    std::string core = line.substr(lead, trail - lead);

    std::vector<std::string> segments;
    size_t start = 0;
    for (size_t i = 0; i <= core.size(); ++i) {
        if (i == core.size() || core[i] == ' ') {
            std::string word = core.substr(start, i - start);
            if (!word.empty()) {
                auto pieces = bpe_encode_word(word);
                for (size_t k = 0; k < pieces.size(); ++k) {
                    if (k + 1 < pieces.size()) {
                        segments.push_back(pieces[k] + "@@");
                    } else {
                        segments.push_back(pieces[k]);
                    }
                }
            }
            start = i + 1;
        }
    }

    std::string out = leading;
    for (size_t i = 0; i < segments.size(); ++i) {
        if (i) out.push_back(' ');
        out += segments[i];
    }
    out += trailing;
    return out;
}

std::string MosesTokenizer::preprocess(const std::string& sentence) {
    std::string s = normalize_punctuation(sentence);
    s = tokenize(s);
    s = truecase(s);
    s = bpe_encode(s);
    return s;
}

std::string MosesTokenizer::detruecase(const std::string& line) const {
    return detruecase_line(line);
}

std::string MosesTokenizer::detokenize(const std::string& line) const {
    return detokenize_impl(line, trg_lang_);
}

std::string MosesTokenizer::postprocess(const std::vector<std::string>& target_tokens) const {
    // Glue BPE continuations ("foo@@" "bar" -> "foobar").
    std::string glued;
    std::string pending;
    for (const auto& token : target_tokens) {
        if (endsWith(token)) {
            pending += token.substr(0, token.size() - 2);
        } else {
            std::string word = token;
            if (!pending.empty()) {
                pending += word;
                word = pending;
                pending.clear();
            }
            glued += word;
            glued.push_back(' ');
        }
    }
    // Note: matching the original implementation, a trailing unfinished
    // "@@" fragment (pending) is not emitted.

    std::string result = detruecase(glued);
    result = detokenize(result);
    return result;
}
