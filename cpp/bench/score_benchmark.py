"""Compute translation quality metrics for the C++ benchmark output.

Reads the raw JSON emitted by ./build/translator_benchmark and adds the same
quality metrics as python/translator/benchmark.py (BLEU, lowercase BLEU, chrF,
chrF++, TER, sentence-level scores, exact match), then writes the final
benchmark_results.json and prints the report.

Usage:
    ./build/translator_benchmark --repeats 3 --output build/benchmark_raw.json
    python cpp/bench/score_benchmark.py build/benchmark_raw.json benchmark_results.json
    python cpp/bench/score_benchmark.py build/benchmark_raw.json --compare benchmarks/results/translator_python.json
"""
import argparse
import json
import statistics


def compute_quality_metrics(hyps, refs):
    from sacrebleu.metrics import BLEU, CHRF, TER

    bleu_metric = BLEU()
    bleu_lower_metric = BLEU(lowercase=True)
    chrf_metric = CHRF()
    chrfpp_metric = CHRF(word_order=2)
    ter_metric = TER()
    bleu_metric_sent = BLEU(effective_order=True)

    bleu = bleu_metric.corpus_score(hyps, [refs])
    bleu_lower = bleu_lower_metric.corpus_score(hyps, [refs])
    chrf = chrf_metric.corpus_score(hyps, [refs])
    chrfpp = chrfpp_metric.corpus_score(hyps, [refs])
    ter = ter_metric.corpus_score(hyps, [refs])

    sentence_chrf = [
        chrf_metric.sentence_score(h, [r]).score for h, r in zip(hyps, refs)
    ]
    sentence_bleu = [
        bleu_metric_sent.sentence_score(h, [r]).score for h, r in zip(hyps, refs)
    ]

    def normalize(text):
        return " ".join(text.lower().split()).strip(" .!?")

    exact = sum(h.strip() == r.strip() for h, r in zip(hyps, refs)) / len(hyps)
    exact_norm = sum(normalize(h) == normalize(r) for h, r in zip(hyps, refs)) / len(hyps)

    return {
        "bleu": round(bleu.score, 2),
        "bleu_lowercase": round(bleu_lower.score, 2),
        "bleu_signature": str(bleu_metric.get_signature()),
        "chrf": round(chrf.score, 2),
        "chrfpp": round(chrfpp.score, 2),
        "chrf_signature": str(chrf_metric.get_signature()),
        "ter": round(ter.score, 2),
        "ter_signature": str(ter_metric.get_signature()),
        "mean_sentence_bleu": round(statistics.mean(sentence_bleu), 2),
        "mean_sentence_chrf": round(statistics.mean(sentence_chrf), 2),
        "exact_match_pct": round(100.0 * exact, 2),
        "normalized_exact_match_pct": round(100.0 * exact_norm, 2),
        "sentence_chrf": sentence_chrf,
    }


def build_metrics(raw):
    rows = raw["per_sentence"]
    hyps = [row["hypothesis"] for row in rows]
    refs = [row["reference"] for row in rows]

    quality = compute_quality_metrics(hyps, refs)
    quality["sentence_chrf"] = [round(v, 2) for v in quality["sentence_chrf"]]
    for row, score in zip(rows, quality["sentence_chrf"]):
        row["sentence_chrf"] = score

    metrics = {
        "system": raw["system"],
        "test_set": raw["test_set"],
        "load": raw["load"],
        "deterministic_across_repeats": raw["deterministic_across_repeats"],
        "quality": quality,
        "performance": raw["performance"],
        "per_sentence": rows,
    }
    return metrics


def print_report(metrics):
    quality = metrics["quality"]
    perf = metrics["performance"]
    load = metrics["load"]
    system = metrics["system"]

    print("=" * 72)
    print("TRANSLATION MODEL BENCHMARK (no -> en)")
    print("=" * 72)
    print(f"Platform       : {system['platform']} ({system['cpu_count']} CPUs)")
    print(f"ONNX Runtime   : {system['onnxruntime']} | providers: {', '.join(system['providers'])}")
    print(f"Model          : {system['model_path']} ({system['model_size_mb']} MB)")
    print(f"Test set       : {metrics['test_set']['sentences']} sentences x {metrics['test_set']['repeats']} repeats")
    print(f"Deterministic  : {metrics['deterministic_across_repeats']}")
    print()
    print("-- Quality --")
    print(f"BLEU (13a)     : {quality['bleu']:.2f}")
    print(f"BLEU lowercase : {quality['bleu_lowercase']:.2f}")
    print(f"chrF           : {quality['chrf']:.2f}")
    print(f"chrF++         : {quality['chrfpp']:.2f}")
    print(f"TER            : {quality['ter']:.2f}")
    print(f"Mean sent BLEU : {quality['mean_sentence_bleu']:.2f}")
    print(f"Mean sent chrF : {quality['mean_sentence_chrf']:.2f}")
    print(f"Exact match    : {quality['exact_match_pct']:.2f}% (normalized: {quality['normalized_exact_match_pct']:.2f}%)")
    print(f"Signatures     : {quality['bleu_signature']} | {quality['chrf_signature']} | {quality['ter_signature']}")
    print()
    print("-- Performance --")
    print(f"Init / load    : {load['init_ms']:.1f} ms / {load['model_load_ms']:.1f} ms")
    print(f"Total wall     : {perf['total_wall_s']:.2f} s ({perf['sentences_per_second']:.2f} sentences/s)")
    lat = perf["latency_ms"]
    print(f"Latency (ms)   : mean {lat['mean']:.1f} | median {lat['median']:.1f} | p95 {lat['p95']:.1f} | min {lat['min']:.1f} | max {lat['max']:.1f}")
    phases = perf["phase_ms_mean"]
    shares = perf["phase_share_pct"]
    print(f"Preprocessing  : {phases['preprocessing']:.1f} ms/sentence ({shares['preprocessing']:.1f}%)")
    print(f"ONNX inference : {phases['inference']:.1f} ms/sentence ({shares['inference']:.1f}%)")
    print(f"Postprocessing : {phases['postprocessing']:.1f} ms/sentence ({shares['postprocessing']:.1f}%)")
    tok = perf["tokens"]
    print(f"Tokens         : mean {tok['mean_generated']:.1f}/sentence | {tok['tokens_per_second']:.1f} tokens/s")
    print(f"ONNX run calls : {perf['onnx_run_calls']['mean_per_sentence']:.1f}/sentence")
    print(f"Peak RSS       : {load['rss_after_load_mb']:.1f} MB after load, {perf['peak_rss_mb']:.1f} MB peak")
    print()
    print("-- Per-sentence results --")
    for row in metrics["per_sentence"]:
        print(f"[chrF {row['sentence_chrf']:5.2f} | {row['wall_s']*1000:6.0f} ms | {row['generated_tokens']:3d} tok]")
        print(f"  NO: {row['source']}")
        print(f"  REF: {row['reference']}")
        print(f"  HYP: {row['hypothesis']}")
    print()


def print_comparison(ours, other, other_label):
    print("=" * 72)
    print(f"COMPARISON vs {other_label}")
    print("=" * 72)
    rows = [
        ("BLEU", "quality", "bleu", 2),
        ("BLEU lowercase", "quality", "bleu_lowercase", 2),
        ("chrF", "quality", "chrf", 2),
        ("chrF++", "quality", "chrfpp", 2),
        ("TER", "quality", "ter", 2),
        ("Mean sent chrF", "quality", "mean_sentence_chrf", 2),
        ("Exact match %", "quality", "exact_match_pct", 2),
        ("Init ms", "load", "init_ms", 1),
        ("Model load ms", "load", "model_load_ms", 1),
        ("Wall total s", "performance", "total_wall_s", 3),
        ("Latency mean ms", "performance_latency", "mean", 1),
        ("Latency median ms", "performance_latency", "median", 1),
        ("Latency p95 ms", "performance_latency", "p95", 1),
        ("Sentences/s", "performance", "sentences_per_second", 2),
        ("Preprocessing ms", "performance_phase", "preprocessing", 2),
        ("Inference ms", "performance_phase", "inference", 1),
        ("Postprocessing ms", "performance_phase", "postprocessing", 3),
        ("Tokens/s", "performance_tokens", "tokens_per_second", 1),
        ("Peak RSS MB", "performance", "peak_rss_mb", 1),
    ]

    def value(metrics, section, key):
        if section == "performance":
            return metrics["performance"][key]
        if section == "performance_latency":
            return metrics["performance"]["latency_ms"][key]
        if section == "performance_phase":
            return metrics["performance"]["phase_ms_mean"][key]
        if section == "performance_tokens":
            return metrics["performance"]["tokens"]["tokens_per_second"]
        return metrics[section][key]

    print(f"{'metric':<20} {'C++':>12} {'baseline':>12} {'change':>12}")
    for label, section, key, digits in rows:
        a = value(ours, section, key)
        b = value(other, section, key)
        fmt = f"{{:.{digits}f}}"
        rel = ""
        if b not in (0, 0.0):
            pct = 100.0 * (a - b) / b
            rel = f"{pct:+.1f}%"
        print(f"{label:<20} {fmt.format(a):>12} {fmt.format(b):>12} {rel:>12}")
    print()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("raw", help="Raw JSON written by translator_benchmark")
    parser.add_argument("--output", "-o", default="benchmark_results.json", help="Final JSON report path")
    parser.add_argument("--compare", default=None, help="Existing benchmark_results.json to compare against")
    args = parser.parse_args()

    with open(args.raw, "r", encoding="utf-8") as handle:
        raw = json.load(handle)

    metrics = build_metrics(raw)
    print_report(metrics)

    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, ensure_ascii=False, indent=2)
    print(f"Saved JSON report to {args.output}")

    if args.compare:
        with open(args.compare, "r", encoding="utf-8") as handle:
            other = json.load(handle)
        print_comparison(metrics, other, args.compare)


if __name__ == "__main__":
    main()
