"""Benchmark the Norwegian -> English ONNX translation model.

Reports translation quality (BLEU, chrF, chrF++, TER, exact match) and
runtime performance (load time, per-phase latency, tokens/sec, peak RSS).

Usage:
    python translator/benchmark.py
    python translator/benchmark.py --repeats 5 --output results.json
    python translator/benchmark.py --test-set pairs.tsv   # tab-separated: source<TAB>reference
"""
import argparse
import json
import platform
import resource
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import translator.model as translator_model  # noqa: E402
from paths import TRANSLATOR_MODEL  # noqa: E402
from translator.model import ONNXModelExecutor  # noqa: E402

MODEL_PATH = TRANSLATOR_MODEL

# Small hand-written evaluation set (general-domain Norwegian -> English).
TEST_SET = [
    ("Jeg heter Peter og jeg kommer fra Bergen.", "My name is Peter and I come from Bergen."),
    ("Hva er klokken nå?", "What time is it now?"),
    ("Jeg liker å lese bøker om kvelden.", "I like to read books in the evening."),
    ("Været er fint i dag, så vi skal gå på tur.", "The weather is nice today, so we are going for a walk."),
    ("Toget til Oslo går fra spor tre.", "The train to Oslo departs from platform three."),
    ("Kan du hjelpe meg med å finne veien til museet?", "Can you help me find the way to the museum?"),
    ("Regjeringen foreslår nye tiltak for å redusere utslippene.", "The government proposes new measures to reduce emissions."),
    ("Det er mange studenter som studerer informatikk ved universitetet.", "There are many students who study computer science at the university."),
    ("Jeg må kjøpe melk og brød på butikken.", "I have to buy milk and bread at the store."),
    ("Familien min bor i et lite hus nær sjøen.", "My family lives in a small house near the sea."),
    ("Hun jobber som sykepleier på sykehuset.", "She works as a nurse at the hospital."),
    ("Bilen er rød, men den er veldig gammel.", "The car is red, but it is very old."),
    ("Vi skal reise til London neste uke.", "We are going to travel to London next week."),
    ("Barnet leker i hagen sammen med hunden.", "The child is playing in the garden with the dog."),
    ("Maten smakte veldig godt.", "The food tasted very good."),
    ("Jeg forstår ikke hva du sier.", "I do not understand what you are saying."),
    ("Det regnet hele natten.", "It rained all night."),
    ("Han spiller fotball hver lørdag.", "He plays football every Saturday."),
    ("Norge er kjent for sine vakre fjorder.", "Norway is known for its beautiful fjords."),
    ("Prisene har økt mye det siste året.", "Prices have increased a lot in the last year."),
    ("Jeg har bodd i Trondheim i fem år.", "I have lived in Trondheim for five years."),
    ("Hva koster denne jakken?", "How much does this jacket cost?"),
    ("Vi møtes foran kinoen klokken sju.", "We will meet in front of the cinema at seven o'clock."),
    ("Hun sendte meg en lang e-post i går.", "She sent me a long email yesterday."),
    ("Prosjektet ble fullført før fristen.", "The project was completed before the deadline."),
    ("Det er viktig å ta vare på miljøet.", "It is important to take care of the environment."),
    ("Jeg glemte nøklene mine hjemme.", "I forgot my keys at home."),
    ("Takk for hjelpen!", "Thanks for the help!"),
    ("God morgen, hvordan har du det?", "Good morning, how are you?"),
    ("Boken ligger på bordet ved vinduet.", "The book is lying on the table by the window."),
    ("Mange firmaer tilbyr hjemmekontor for ansatte.", "Many companies offer remote work for employees."),
    ("Pasienten ble sendt til legevakten om natten.", "The patient was sent to the emergency room at night."),
    ("De bygger et nytt bibliotek i sentrum.", "They are building a new library in the city center."),
    ("Jeg vil gjerne bestille en kaffe.", "I would like to order a coffee."),
    ("Snøen smelter om våren.", "The snow melts in the spring."),
    ("Læreren forklarte oppgaven på en enkel måte.", "The teacher explained the task in a simple way."),
    ("Han har ikke vært i Norge før.", "He has not been to Norway before."),
    ("Hvor gammel er du?", "How old are you?"),
    ("Det tar omtrent to timer å kjøre dit.", "It takes about two hours to drive there."),
    ("Mange mennesker ventet på bussen i regnet.", "Many people were waiting for the bus in the rain."),
    ("Peter er Ole, fra Bergen, men bor også i Oslo.", "Peter is Ole, from Bergen, but also lives in Oslo."),
]


def peak_rss_mb():
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes, Linux reports kilobytes.
    return usage / (1024 * 1024) if sys.platform == "darwin" else usage / 1024


def load_test_set(path):
    pairs = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.rstrip("\n")
            if not line or line.startswith("#"):
                continue
            source, reference = line.split("\t", 1)
            pairs.append((source, reference))
    return pairs


def percentile(values, pct):
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round(pct / 100 * (len(ordered) - 1))))
    return ordered[index]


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
        "bleu_signature": bleu_metric.get_signature(),
        "chrf": round(chrf.score, 2),
        "chrfpp": round(chrfpp.score, 2),
        "chrf_signature": chrf_metric.get_signature(),
        "ter": round(ter.score, 2),
        "ter_signature": ter_metric.get_signature(),
        "mean_sentence_bleu": round(statistics.mean(sentence_bleu), 2),
        "mean_sentence_chrf": round(statistics.mean(sentence_chrf), 2),
        "exact_match_pct": round(100.0 * exact, 2),
        "normalized_exact_match_pct": round(100.0 * exact_norm, 2),
        "sentence_chrf": sentence_chrf,
    }


def run_benchmark(pairs, repeats, model_path, provider=None):
    metrics = {
        "system": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "cpu_count": None,
            "model_path": str(model_path),
            "model_size_mb": round(model_path.stat().st_size / (1024 * 1024), 1),
        },
        "test_set": {"sentences": len(pairs), "repeats": repeats},
    }
    try:
        metrics["system"]["cpu_count"] = __import__("os").cpu_count()
    except Exception:
        pass

    import onnxruntime as ort
    metrics["system"]["onnxruntime"] = ort.__version__

    # --- Model load ---
    t0 = time.perf_counter()
    executor = ONNXModelExecutor(src="no", trg="en")
    t_init = time.perf_counter() - t0
    t0 = time.perf_counter()
    executor.load_onnx_model(model_path, providers=[provider] if provider else None)
    t_load = time.perf_counter() - t0

    providers = executor.session.get_providers()
    metrics["system"]["providers"] = providers
    metrics["load"] = {
        "init_ms": round(t_init * 1000, 1),
        "model_load_ms": round(t_load * 1000, 1),
        "rss_after_load_mb": round(peak_rss_mb(), 1),
    }

    # Instrument the three phases of infer() without changing results.
    phase = {}

    def reset_phase():
        phase.update(pre=0.0, infer=0.0, post=0.0, onnx_calls=0, generated_tokens=0)

    class CountingSession:
        """Proxy around the ONNX session that counts session.run() calls."""

        def __init__(self, inner):
            self._inner = inner

        def __getattr__(self, name):
            return getattr(self._inner, name)

        def run(self, output_names, input_feed, *args, **kwargs):
            phase["onnx_calls"] += 1
            return self._inner.run(output_names, input_feed, *args, **kwargs)

    real_session = executor.session
    executor.session = CountingSession(real_session)

    orig_pre = executor.preprocessing
    orig_post = executor.postprocessing
    orig_beam = translator_model.beam_search

    def timed_pre(text):
        t = time.perf_counter()
        result = orig_pre(text)
        phase["pre"] += time.perf_counter() - t
        return result

    def timed_post(text):
        t = time.perf_counter()
        result = orig_post(text)
        phase["post"] += time.perf_counter() - t
        return result

    def timed_beam(session, encoder_input, decoder_input, *args, **kwargs):
        t = time.perf_counter()
        result = orig_beam(session, encoder_input, decoder_input, *args, **kwargs)
        phase["infer"] += time.perf_counter() - t
        phase["generated_tokens"] += max(0, len(result) - 1)
        return result

    executor.preprocessing = timed_pre
    executor.postprocessing = timed_post
    translator_model.beam_search = timed_beam

    # Warm-up (model/allocator initialization, CoreML graph compilation).
    reset_phase()
    warmup_pairs = pairs[: min(2, len(pairs))]
    for source, _ in warmup_pairs:
        executor.infer(source)

    # --- Run ---
    all_runs = []
    predictions = []
    for repeat in range(repeats):
        predictions = []
        for index, (source, reference) in enumerate(pairs):
            reset_phase()
            t0 = time.perf_counter()
            hypothesis = executor.infer(source)
            wall = time.perf_counter() - t0
            all_runs.append({
                "repeat": repeat,
                "index": index,
                "source": source,
                "reference": reference,
                "hypothesis": hypothesis.strip(),
                "wall_s": wall,
                "pre_s": phase["pre"],
                "infer_s": phase["infer"],
                "post_s": phase["post"],
                "onnx_calls": phase["onnx_calls"],
                "generated_tokens": phase["generated_tokens"],
            })
            predictions.append(hypothesis.strip())

    translator_model.beam_search = orig_beam
    executor.preprocessing = orig_pre
    executor.postprocessing = orig_post
    executor.session = real_session

    # Use the last repeat's predictions for the displayed per-sentence table.
    last_repeat_runs = [r for r in all_runs if r["repeat"] == repeats - 1]
    hyps = [r["hypothesis"] for r in last_repeat_runs]
    refs = [r["reference"] for r in last_repeat_runs]

    # Determinism check across repeats.
    first_hyps = [r["hypothesis"] for r in all_runs if r["repeat"] == 0]
    metrics["deterministic_across_repeats"] = (
        all(
            [r["hypothesis"] for r in all_runs if r["repeat"] == rep] == first_hyps
            for rep in range(repeats)
        )
    )

    # --- Quality ---
    quality = compute_quality_metrics(hyps, refs)
    quality["sentence_chrf"] = [
        round(v, 2) for v in quality["sentence_chrf"]
    ]
    metrics["quality"] = quality

    # --- Performance ---
    walls = [r["wall_s"] for r in all_runs]
    pre_times = [r["pre_s"] for r in all_runs]
    infer_times = [r["infer_s"] for r in all_runs]
    post_times = [r["post_s"] for r in all_runs]
    tokens = [r["generated_tokens"] for r in all_runs]
    calls = [r["onnx_calls"] for r in all_runs]
    total_infer = sum(infer_times)
    total_wall = sum(walls)
    total_tokens = sum(tokens)

    metrics["performance"] = {
        "total_wall_s": round(total_wall, 3),
        "sentences_per_second": round(len(all_runs) / total_wall, 2),
        "latency_ms": {
            "mean": round(statistics.mean(walls) * 1000, 1),
            "median": round(statistics.median(walls) * 1000, 1),
            "p95": round(percentile(walls, 95) * 1000, 1),
            "min": round(min(walls) * 1000, 1),
            "max": round(max(walls) * 1000, 1),
        },
        "phase_share_pct": {
            "preprocessing": round(100 * sum(pre_times) / total_wall, 2),
            "inference": round(100 * sum(infer_times) / total_wall, 2),
            "postprocessing": round(100 * sum(post_times) / total_wall, 2),
        },
        "phase_ms_mean": {
            "preprocessing": round(statistics.mean(pre_times) * 1000, 1),
            "inference": round(statistics.mean(infer_times) * 1000, 1),
            "postprocessing": round(statistics.mean(post_times) * 1000, 1),
        },
        "tokens": {
            "mean_generated": round(statistics.mean(tokens), 1),
            "total_generated": total_tokens,
            "tokens_per_second": round(total_tokens / total_infer, 1) if total_infer else 0.0,
        },
        "onnx_run_calls": {
            "mean_per_sentence": round(statistics.mean(calls), 1),
            "note": "Legacy single-graph export reruns encoder+decoder per token.",
        },
        "peak_rss_mb": round(peak_rss_mb(), 1),
    }

    for row, score in zip(last_repeat_runs, quality["sentence_chrf"]):
        row["sentence_chrf"] = score
    metrics["per_sentence"] = last_repeat_runs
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


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repeats", type=int, default=3, help="Number of passes over the test set")
    parser.add_argument("--test-set", default=None, help="TSV file with source<TAB>reference lines")
    parser.add_argument("--model", default=str(MODEL_PATH))
    parser.add_argument("--provider", default=None,
                        help="ONNX Runtime provider (default: auto, prefers CoreML/CUDA then CPU)")
    parser.add_argument("--output", default=None, help="Write full JSON results to this path")
    args = parser.parse_args()

    pairs = load_test_set(args.test_set) if args.test_set else TEST_SET
    metrics = run_benchmark(pairs, args.repeats, Path(args.model), provider=args.provider)
    print_report(metrics)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as handle:
            json.dump(
                metrics,
                handle,
                ensure_ascii=False,
                indent=2,
                default=lambda value: value.item() if hasattr(value, "item") else str(value),
            )
        print(f"Saved JSON report to {args.output}")


if __name__ == "__main__":
    main()
