// Benchmark for the no -> en ONNX translation model, mirroring
// python/translator/benchmark.py:
//   - same 41-sentence test set, warm-up on the first 2 sentences
//   - per-sentence wall time and phase split (preprocessing / ONNX inference / postprocessing)
//   - ONNX session.run() call count and generated token count
//   - model load time, peak RSS, determinism across repeats
// Quality metrics (BLEU/chrF/chrF++/TER/exact match) are computed from the
// emitted JSON by bench/score_benchmark.py using sacrebleu.
//
// Usage:
//   ./build/translator_benchmark [--repeats 3] [--output build/benchmark_raw.json]
//                                [--test-set pairs.tsv] [--model path.onnx]

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <sys/resource.h>
#include <sys/utsname.h>
#include <thread>
#include <utility>
#include <vector>

#include "models.h"
#include "utils.h"

namespace {

constexpr const char* kDefaultModelRel = "models/translator/No-En-Transformer.onnx";

struct Pair {
    const char* source;
    const char* reference;
};

const Pair kTestSet[] = {
    {"Jeg heter Peter og jeg kommer fra Bergen.", "My name is Peter and I come from Bergen."},
    {"Hva er klokken nå?", "What time is it now?"},
    {"Jeg liker å lese bøker om kvelden.", "I like to read books in the evening."},
    {"Været er fint i dag, så vi skal gå på tur.", "The weather is nice today, so we are going for a walk."},
    {"Toget til Oslo går fra spor tre.", "The train to Oslo departs from platform three."},
    {"Kan du hjelpe meg med å finne veien til museet?", "Can you help me find the way to the museum?"},
    {"Regjeringen foreslår nye tiltak for å redusere utslippene.", "The government proposes new measures to reduce emissions."},
    {"Det er mange studenter som studerer informatikk ved universitetet.", "There are many students who study computer science at the university."},
    {"Jeg må kjøpe melk og brød på butikken.", "I have to buy milk and bread at the store."},
    {"Familien min bor i et lite hus nær sjøen.", "My family lives in a small house near the sea."},
    {"Hun jobber som sykepleier på sykehuset.", "She works as a nurse at the hospital."},
    {"Bilen er rød, men den er veldig gammel.", "The car is red, but it is very old."},
    {"Vi skal reise til London neste uke.", "We are going to travel to London next week."},
    {"Barnet leker i hagen sammen med hunden.", "The child is playing in the garden with the dog."},
    {"Maten smakte veldig godt.", "The food tasted very good."},
    {"Jeg forstår ikke hva du sier.", "I do not understand what you are saying."},
    {"Det regnet hele natten.", "It rained all night."},
    {"Han spiller fotball hver lørdag.", "He plays football every Saturday."},
    {"Norge er kjent for sine vakre fjorder.", "Norway is known for its beautiful fjords."},
    {"Prisene har økt mye det siste året.", "Prices have increased a lot in the last year."},
    {"Jeg har bodd i Trondheim i fem år.", "I have lived in Trondheim for five years."},
    {"Hva koster denne jakken?", "How much does this jacket cost?"},
    {"Vi møtes foran kinoen klokken sju.", "We will meet in front of the cinema at seven o'clock."},
    {"Hun sendte meg en lang e-post i går.", "She sent me a long email yesterday."},
    {"Prosjektet ble fullført før fristen.", "The project was completed before the deadline."},
    {"Det er viktig å ta vare på miljøet.", "It is important to take care of the environment."},
    {"Jeg glemte nøklene mine hjemme.", "I forgot my keys at home."},
    {"Takk for hjelpen!", "Thanks for the help!"},
    {"God morgen, hvordan har du det?", "Good morning, how are you?"},
    {"Boken ligger på bordet ved vinduet.", "The book is lying on the table by the window."},
    {"Mange firmaer tilbyr hjemmekontor for ansatte.", "Many companies offer remote work for employees."},
    {"Pasienten ble sendt til legevakten om natten.", "The patient was sent to the emergency room at night."},
    {"De bygger et nytt bibliotek i sentrum.", "They are building a new library in the city center."},
    {"Jeg vil gjerne bestille en kaffe.", "I would like to order a coffee."},
    {"Snøen smelter om våren.", "The snow melts in the spring."},
    {"Læreren forklarte oppgaven på en enkel måte.", "The teacher explained the task in a simple way."},
    {"Han har ikke vært i Norge før.", "He has not been to Norway before."},
    {"Hvor gammel er du?", "How old are you?"},
    {"Det tar omtrent to timer å kjøre dit.", "It takes about two hours to drive there."},
    {"Mange mennesker ventet på bussen i regnet.", "Many people were waiting for the bus in the rain."},
    {"Peter er Ole, fra Bergen, men bor også i Oslo.", "Peter is Ole, from Bergen, but also lives in Oslo."}
};

struct BenchRow {
    int repeat = 0;
    int index = 0;
    std::string source;
    std::string reference;
    std::string hypothesis;
    double wall_s = 0.0;
    double pre_s = 0.0;
    double infer_s = 0.0;
    double post_s = 0.0;
    int onnx_calls = 0;
    int generated_tokens = 0;
};

using Clock = std::chrono::steady_clock;

double elapsed_s(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration<double>(end - start).count();
}

double peak_rss_mb() {
    struct rusage usage {};
    getrusage(RUSAGE_SELF, &usage);
#ifdef __APPLE__
    // macOS reports bytes.
    return static_cast<double>(usage.ru_maxrss) / (1024.0 * 1024.0);
#else
    // Linux reports kilobytes.
    return static_cast<double>(usage.ru_maxrss) / 1024.0;
#endif
}

std::string platform_string() {
    struct utsname info {};
    if (uname(&info) == 0) {
        return std::string(info.sysname) + "-" + info.release + "-" + info.machine;
    }
    return "unknown";
}

double median(std::vector<double> values) {
    if (values.empty()) return 0.0;
    std::sort(values.begin(), values.end());
    const size_t n = values.size();
    if (n % 2 == 1) return values[n / 2];
    return 0.5 * (values[n / 2 - 1] + values[n / 2]);
}

double percentile(std::vector<double> values, double pct) {
    if (values.empty()) return 0.0;
    std::sort(values.begin(), values.end());
    const size_t n = values.size();
    const long long raw_index = std::llround(pct / 100.0 * static_cast<double>(n - 1));
    const size_t index = static_cast<size_t>(std::min<long long>(static_cast<long long>(n - 1),
                                                                   std::max<long long>(0, raw_index)));
    return values[index];
}

double mean(const std::vector<double>& values) {
    if (values.empty()) return 0.0;
    return std::accumulate(values.begin(), values.end(), 0.0) / static_cast<double>(values.size());
}

std::string trim_whitespace(const std::string& s) {
    size_t start = 0;
    while (start < s.size() && std::isspace(static_cast<unsigned char>(s[start]))) ++start;
    size_t end = s.size();
    while (end > start && std::isspace(static_cast<unsigned char>(s[end - 1]))) --end;
    return s.substr(start, end - start);
}

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 2);
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    return out;
}

std::string json_string(const std::string& s) {
    return "\"" + json_escape(s) + "\"";
}

std::string num(double value, int decimals) {
    std::ostringstream out;
    out << std::fixed << std::setprecision(decimals) << value;
    return out.str();
}

std::string raw_num(double value) {
    std::ostringstream out;
    out << std::setprecision(12) << value;
    return out.str();
}

std::vector<std::pair<std::string, std::string>> load_test_set(const std::string& path) {
    std::vector<std::pair<std::string, std::string>> pairs;
    std::ifstream file(path);
    if (!file.is_open()) {
        throw std::runtime_error("Cannot open test set: " + path);
    }
    std::string line;
    while (std::getline(file, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty() || line[0] == '#') continue;
        const size_t tab = line.find('\t');
        if (tab == std::string::npos) continue;
        pairs.emplace_back(line.substr(0, tab), line.substr(tab + 1));
    }
    return pairs;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        int repeats = 3;
        std::filesystem::path output_path;
        std::filesystem::path test_set_path;
        std::filesystem::path model_path;

        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--repeats" && i + 1 < argc) {
                repeats = std::stoi(argv[++i]);
            } else if (arg == "--output" && i + 1 < argc) {
                output_path = argv[++i];
            } else if (arg == "--test-set" && i + 1 < argc) {
                test_set_path = argv[++i];
            } else if (arg == "--model" && i + 1 < argc) {
                model_path = argv[++i];
            } else {
                std::cerr << "Unknown argument: " << arg << "\n";
                return 2;
            }
        }

        const std::filesystem::path root = find_project_root(argc > 0 ? argv[0] : nullptr);
        if (model_path.empty()) {
            model_path = root / kDefaultModelRel;
        }

        std::vector<std::pair<std::string, std::string>> pairs;
        if (!test_set_path.empty()) {
            pairs = load_test_set(test_set_path.string());
        } else {
            for (const auto& entry : kTestSet) {
                pairs.emplace_back(entry.source, entry.reference);
            }
        }
        if (pairs.empty()) {
            throw std::runtime_error("Test set is empty");
        }

        // --- Model load ---
        const auto t0 = Clock::now();
        Tokenizer tokenizer(root, "no", "en");
        const auto t1 = Clock::now();
        Translator translator(model_path.string());
        const auto t2 = Clock::now();
        const double init_ms = elapsed_s(t0, t1) * 1000.0;
        const double model_load_ms = elapsed_s(t1, t2) * 1000.0;
        const double rss_after_load = peak_rss_mb();

        // Warm-up (model/allocator initialization, graph optimization).
        const size_t warmup_count = std::min<size_t>(2, pairs.size());
        for (size_t i = 0; i < warmup_count; ++i) {
            const std::string pre = tokenizer.preprocessing(pairs[i].first);
            const std::vector<int64_t> encoder_input = tokenizer.convert_token_to_id(pre);
            const std::vector<int> output = translator.infer(encoder_input);
            (void)tokenizer.decode(output);
        }

        // --- Run ---
        std::vector<BenchRow> all_rows;
        all_rows.reserve(pairs.size() * static_cast<size_t>(repeats));
        std::vector<std::vector<std::string>> hypotheses_per_repeat;

        for (int repeat = 0; repeat < repeats; ++repeat) {
            std::vector<std::string> repeat_hypotheses;
            repeat_hypotheses.reserve(pairs.size());
            for (size_t index = 0; index < pairs.size(); ++index) {
                const std::string& source = pairs[index].first;
                const std::string& reference = pairs[index].second;

                const auto wall_start = Clock::now();
                const auto pre_start = Clock::now();
                const std::string preprocessed = tokenizer.preprocessing(source);
                const auto pre_end = Clock::now();
                const std::vector<int64_t> encoder_input = tokenizer.convert_token_to_id(preprocessed);
                InferenceStats stats;
                const auto infer_start = Clock::now();
                const std::vector<int> output = translator.infer(encoder_input, &stats);
                const auto infer_end = Clock::now();
                const std::string hypothesis = trim_whitespace(tokenizer.decode(output));
                const auto wall_end = Clock::now();

                BenchRow row;
                row.repeat = repeat;
                row.index = static_cast<int>(index);
                row.source = source;
                row.reference = reference;
                row.hypothesis = hypothesis;
                row.wall_s = elapsed_s(wall_start, wall_end);
                row.pre_s = elapsed_s(pre_start, pre_end);
                row.infer_s = elapsed_s(infer_start, infer_end);
                row.post_s = elapsed_s(infer_end, wall_end);
                row.onnx_calls = stats.onnx_run_calls;
                row.generated_tokens = stats.generated_tokens;
                all_rows.push_back(row);
                repeat_hypotheses.push_back(hypothesis);
            }
            hypotheses_per_repeat.push_back(std::move(repeat_hypotheses));
        }

        // Determinism check across repeats.
        bool deterministic = true;
        for (int repeat = 1; repeat < repeats && !hypotheses_per_repeat.empty(); ++repeat) {
            if (hypotheses_per_repeat[repeat] != hypotheses_per_repeat[0]) deterministic = false;
        }

        // --- Performance (over all runs) ---
        std::vector<double> walls, pre_times, infer_times, post_times, token_counts, call_counts;
        for (const auto& row : all_rows) {
            walls.push_back(row.wall_s);
            pre_times.push_back(row.pre_s);
            infer_times.push_back(row.infer_s);
            post_times.push_back(row.post_s);
            token_counts.push_back(static_cast<double>(row.generated_tokens));
            call_counts.push_back(static_cast<double>(row.onnx_calls));
        }
        const double total_wall = std::accumulate(walls.begin(), walls.end(), 0.0);
        const double total_pre = std::accumulate(pre_times.begin(), pre_times.end(), 0.0);
        const double total_infer = std::accumulate(infer_times.begin(), infer_times.end(), 0.0);
        const double total_post = std::accumulate(post_times.begin(), post_times.end(), 0.0);
        const double total_tokens = std::accumulate(token_counts.begin(), token_counts.end(), 0.0);
        const double peak_rss = peak_rss_mb();

        // --- Write raw JSON ---
        std::ostringstream json;
        json << "{\n";
        json << "  \"system\": {\n";
        json << "    \"platform\": " << json_string(platform_string()) << ",\n";
        json << "    \"cpu_count\": " << std::thread::hardware_concurrency() << ",\n";
        json << "    \"model_path\": " << json_string(model_path.string()) << ",\n";
        json << "    \"model_size_mb\": " << num(static_cast<double>(std::filesystem::file_size(model_path)) / (1024.0 * 1024.0), 1) << ",\n";
        json << "    \"onnxruntime\": " << json_string(Ort::GetVersionString()) << ",\n";
        json << "    \"providers\": [\"CPUExecutionProvider\"],\n";
        json << "    \"implementation\": \"C++\"\n";
        json << "  },\n";
        json << "  \"test_set\": {\"sentences\": " << pairs.size() << ", \"repeats\": " << repeats << "},\n";
        json << "  \"load\": {\n";
        json << "    \"init_ms\": " << num(init_ms, 1) << ",\n";
        json << "    \"model_load_ms\": " << num(model_load_ms, 1) << ",\n";
        json << "    \"rss_after_load_mb\": " << num(rss_after_load, 1) << "\n";
        json << "  },\n";
        json << "  \"deterministic_across_repeats\": " << (deterministic ? "true" : "false") << ",\n";
        json << "  \"performance\": {\n";
        json << "    \"total_wall_s\": " << num(total_wall, 3) << ",\n";
        json << "    \"sentences_per_second\": " << num(static_cast<double>(all_rows.size()) / total_wall, 2) << ",\n";
        json << "    \"latency_ms\": {\n";
        json << "      \"mean\": " << num(mean(walls) * 1000.0, 1) << ",\n";
        json << "      \"median\": " << num(median(walls) * 1000.0, 1) << ",\n";
        json << "      \"p95\": " << num(percentile(walls, 95) * 1000.0, 1) << ",\n";
        json << "      \"min\": " << num(*std::min_element(walls.begin(), walls.end()) * 1000.0, 1) << ",\n";
        json << "      \"max\": " << num(*std::max_element(walls.begin(), walls.end()) * 1000.0, 1) << "\n";
        json << "    },\n";
        json << "    \"phase_share_pct\": {\n";
        json << "      \"preprocessing\": " << num(100.0 * total_pre / total_wall, 2) << ",\n";
        json << "      \"inference\": " << num(100.0 * total_infer / total_wall, 2) << ",\n";
        json << "      \"postprocessing\": " << num(100.0 * total_post / total_wall, 2) << "\n";
        json << "    },\n";
        json << "    \"phase_ms_mean\": {\n";
        json << "      \"preprocessing\": " << num(mean(pre_times) * 1000.0, 1) << ",\n";
        json << "      \"inference\": " << num(mean(infer_times) * 1000.0, 1) << ",\n";
        json << "      \"postprocessing\": " << num(mean(post_times) * 1000.0, 1) << "\n";
        json << "    },\n";
        json << "    \"tokens\": {\n";
        json << "      \"mean_generated\": " << num(mean(token_counts), 1) << ",\n";
        json << "      \"total_generated\": " << static_cast<long long>(std::llround(total_tokens)) << ",\n";
        json << "      \"tokens_per_second\": " << num(total_infer > 0.0 ? total_tokens / total_infer : 0.0, 1) << "\n";
        json << "    },\n";
        json << "    \"onnx_run_calls\": {\n";
        json << "      \"mean_per_sentence\": " << num(mean(call_counts), 1) << ",\n";
        json << "      \"note\": \"Legacy single-graph export reruns encoder+decoder per token.\"\n";
        json << "    },\n";
        json << "    \"peak_rss_mb\": " << num(peak_rss, 1) << "\n";
        json << "  },\n";
        json << "  \"per_sentence\": [\n";
        const int last_repeat = repeats - 1;
        bool first_row = true;
        for (const auto& row : all_rows) {
            if (row.repeat != last_repeat) continue;
            if (!first_row) json << ",\n";
            first_row = false;
            json << "    {\n";
            json << "      \"repeat\": " << row.repeat << ",\n";
            json << "      \"index\": " << row.index << ",\n";
            json << "      \"source\": " << json_string(row.source) << ",\n";
            json << "      \"reference\": " << json_string(row.reference) << ",\n";
            json << "      \"hypothesis\": " << json_string(row.hypothesis) << ",\n";
            json << "      \"wall_s\": " << raw_num(row.wall_s) << ",\n";
            json << "      \"pre_s\": " << raw_num(row.pre_s) << ",\n";
            json << "      \"infer_s\": " << raw_num(row.infer_s) << ",\n";
            json << "      \"post_s\": " << raw_num(row.post_s) << ",\n";
            json << "      \"onnx_calls\": " << row.onnx_calls << ",\n";
            json << "      \"generated_tokens\": " << row.generated_tokens << "\n";
            json << "    }";
        }
        json << "\n  ]\n}\n";

        if (!output_path.empty()) {
            std::ofstream out(output_path);
            if (!out) throw std::runtime_error("Cannot write output: " + output_path.string());
            out << json.str();
            std::cout << "Saved raw benchmark JSON to " << output_path << "\n";
        } else {
            std::cout << json.str();
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Benchmark failed: " << e.what() << "\n";
        return 1;
    }
}
