from typing import List

import numpy as np


def log_softmax(x, dim=-1):
    x_max = np.max(x, axis=dim, keepdims=True)
    shifted = x - x_max
    return shifted - np.log(np.sum(np.exp(shifted), axis=dim, keepdims=True))


def softmax(x, dim=-1):
    return np.exp(log_softmax(x, dim=dim))


def get_session_io(session):
    """Resolve ONNX input/output names once per session and cache them."""
    names = getattr(session, "_transcriber_io_names", None)
    if names is None:
        names = (
            session.get_inputs()[0].name,
            session.get_inputs()[1].name,
            session.get_outputs()[0].name,
        )
        try:
            session._transcriber_io_names = names
        except AttributeError:
            pass
    return names


def beam_search(session, encoder_input, decoder_input, beam_width=5, end_token=2, max_length=128):
    encoder_input_name, decoder_input_name, output_name = get_session_io(session)
    start = np.asarray(decoder_input, dtype=np.int64).reshape(-1)

    if beam_width <= 1:
        # Greedy decoding: argmax on logits is equivalent and much cheaper than softmax + sort.
        sequence = start
        for _ in range(max_length):
            logits = session.run(
                [output_name],
                {encoder_input_name: encoder_input, decoder_input_name: sequence.reshape(1, -1)},
            )[0]
            next_token = int(np.argmax(logits[0, -1, :]))
            sequence = np.append(sequence, next_token)
            if next_token == end_token:
                break
        return sequence

    beam = [(start, 0.0)]
    for _ in range(max_length):
        new_beam = []
        active = 0
        for sequence, score in beam:
            if sequence[-1] == end_token:
                new_beam.append((sequence, score))
                continue
            active += 1
            logits = session.run(
                [output_name],
                {encoder_input_name: encoder_input, decoder_input_name: sequence.reshape(1, -1)},
            )[0]
            log_probs = log_softmax(logits[0, -1, :])
            k = min(beam_width, log_probs.shape[-1])
            top_tokens = np.argpartition(log_probs, -k)[-k:]
            for token in top_tokens:
                new_sequence = np.append(sequence, token)
                new_beam.append((new_sequence, score + float(log_probs[token])))
        if active == 0:
            break
        new_beam.sort(key=lambda x: x[1], reverse=True)
        beam = new_beam[:beam_width]

    return beam[0][0]


def glue_tokens_sentence(output: List[str]) -> str:
    if not output:
        return ""
    parts = []
    for token in output:
        if token.endswith("@@"):
            parts.append(token[:-2])
        else:
            parts.append(token + " ")
    return "".join(parts).rstrip()
