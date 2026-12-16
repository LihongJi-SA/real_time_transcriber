import argparse

from paths import TRANSLATOR_MODEL
from translator.model import ONNXModelExecutor
from whisper_utils import transcriber


def main():
    parser = argparse.ArgumentParser(description="Record Norwegian speech, transcribe and translate to English.")
    parser.add_argument("--model", default="small", help="Model size",
                        choices=["tiny", "base", "small", "medium", "large"])
    args = parser.parse_args()

    sentence = transcriber(args.model)
    if not sentence:
        return

    inferer = ONNXModelExecutor(src="no", trg="en")
    inferer.load_onnx_model(TRANSLATOR_MODEL)
    output = inferer.infer(sentence)
    print("")
    print("Translated sentence: ")
    print(output)


if __name__ == "__main__":
    main()
