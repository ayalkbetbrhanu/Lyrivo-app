import os
import subprocess
from pathlib import Path

import numpy as np
import onnxruntime as ort
from uroman import Uroman

from ctc_viterbi import best_path


BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "mms_fa_dynamic_int8.onnx"

SAMPLE_RATE = 16000

LABELS = {
    "-": 0, "a": 1, "i": 2, "e": 3, "n": 4,
    "o": 5, "u": 6, "t": 7, "s": 8, "r": 9,
    "m": 10, "k": 11, "l": 12, "d": 13, "g": 14,
    "h": 15, "y": 16, "b": 17, "p": 18, "w": 19,
    "c": 20, "v": 21, "j": 22, "z": 23, "f": 24,
    "'": 25, "q": 26, "x": 27
}

_SESSION = None


def get_session():
    global _SESSION

    if _SESSION is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"ONNX model not found: {MODEL_PATH}"
            )

        options = ort.SessionOptions()
        options.intra_op_num_threads = int(
            os.environ.get("LYRIVO_THREADS", "4")
        )
        options.graph_optimization_level = (
            ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        )

        available = ort.get_available_providers()

        if "XnnpackExecutionProvider" in available:
            providers = [
                "XnnpackExecutionProvider",
                "CPUExecutionProvider"
            ]
        else:
            providers = ["CPUExecutionProvider"]

        _SESSION = ort.InferenceSession(
            str(MODEL_PATH),
            sess_options=options,
            providers=providers
        )

    return _SESSION


def load_audio(audio_path):
    command = [
        "ffmpeg",
        "-nostdin",
        "-v", "error",
        "-i", str(audio_path),
        "-f", "f32le",
        "-acodec", "pcm_f32le",
        "-ac", "1",
        "-ar", str(SAMPLE_RATE),
        "pipe:1"
    ]

    result = subprocess.run(
        command,
        capture_output=True,
        timeout=600
    )

    if result.returncode != 0:
        raise RuntimeError(
            "Audio conversion failed: "
            + result.stderr.decode("utf-8", errors="replace")[:500]
        )

    audio = np.frombuffer(
        result.stdout,
        dtype=np.float32
    ).copy()

    if audio.size == 0:
        raise ValueError("Audio file contains no usable audio")

    return audio.reshape(1, -1)


def build_words(lyrics_text):
    romanizer = Uroman()

    words = []
    for line_number, line in enumerate(
        lyrics_text.splitlines(), start=1
    ):
        original_words = line.split()

        if not original_words:
            continue

        romanized_words = romanizer.romanize_string(line).split()

        if len(original_words) != len(romanized_words):
            raise ValueError(
                f"Romanization word count mismatch on line {line_number}"
            )

        for word_index, (original, romanized) in enumerate(
            zip(original_words, romanized_words), start=1
        ):
            if not romanized:
                raise ValueError(
                    f"Empty romanized word on line {line_number}"
                )

            unknown = [
                char for char in romanized.lower()
                if char not in LABELS
            ]

            if unknown:
                raise ValueError(
                    f"Unsupported romanized characters in "
                    f"'{original}': {unknown}"
                )

            tokens = [
                LABELS[char] for char in romanized.lower()
            ]

            words.append({
                "line": line_number,
                "word_index": word_index,
                "text": original,
                "romanized": romanized,
                "tokens": tokens
            })

    if not words:
        raise ValueError("Lyrics contain no words")

    return words


def align_emissions(emissions, words, audio_samples):
    # Remove the constant dummy label '*'; keep the 28 real labels.
    x = emissions[:, :28]
    frames, _ = x.shape

    # Normalize the real-label emissions.
    maximum = np.max(x, axis=1, keepdims=True)
    log_probs = x - maximum - np.log(
        np.exp(x - maximum).sum(axis=1, keepdims=True)
    )

    # Build CTC target and remember each word's token positions.
    target = [0]
    word_ranges = []

    for word in words:
        start = len(target)
        target.extend(word["tokens"])
        word_ranges.append((start, len(target)))
        target.append(0)

    # Insert CTC blank states.
    states = np.zeros(2 * len(target) + 1, dtype=np.int32)
    states[1::2] = target
    state_count = len(states)

    # Viterbi (vectorised; identical result to the old nested loops).
    path = best_path(log_probs, states)

    # Convert frame positions to word timings.
    duration = audio_samples / SAMPLE_RATE
    frame_duration = duration / frames

    results = []

    # state -> word index (odd states only), then one lookup per frame
    word_of_state = np.full(state_count, -1, dtype=np.int32)
    for index, (start, end) in enumerate(word_ranges):
        word_of_state[2 * start + 1:2 * end:2] = index
    word_of_frame = word_of_state[path]

    for index, word in enumerate(words):
        word_frames = np.flatnonzero(word_of_frame == index)

        if len(word_frames) == 0:
            raise RuntimeError(
                f"Could not align word: {word['text']}"
            )

        start_sec = word_frames[0] * frame_duration
        end_sec = (word_frames[-1] + 1) * frame_duration

        results.append({
            "line": word["line"],
            "word_index": word["word_index"],
            "text": word["text"],
            "romanized": word["romanized"],
            "start": round(float(start_sec), 3),
            "end": round(float(end_sec), 3)
        })

    return results


def align_lyrics(audio_path, lyrics_text):
    words = build_words(lyrics_text)
    audio = load_audio(audio_path)

    session = get_session()
    input_name = session.get_inputs()[0].name

    emissions = session.run(
        None,
        {input_name: audio}
    )[0][0]

    if not np.isfinite(emissions).all():
        raise RuntimeError("Model returned invalid emissions")

    return align_emissions(
        emissions,
        words,
        audio.shape[1]
    )
