"""What differs between the Dialog-DCN-1 checkpoints: the 7B (Qwen2.5-Omni), 30B-A3B (Qwen3-Omni), E4B (Gemma 4)
and 1.7B (Qwen3-ASR).

Each audio encoder can take a recording in pieces and give the same tokens as for the whole recording, as long as
each piece starts on a window boundary and is sent with enough of the audio around it:

- The 7B encodes independent 2 s windows; a piece needs 320 samples on each side for the STFT.
- The 30B and 1.7B encoders, which have the same architecture, encode independent 8 s windows; a piece needs the
  same 320 samples.
- The E4B encoder looks 193 tokens (7.7 s) back and one 40 ms token ahead. A piece is sent with up to 8 s of audio
  before it and one token after, and only its own tokens are kept.

The 1.7B expects every clip shorter than 0.5 s zero-padded to 0.5 s, as Qwen3-ASR's feature extractor does.
"""

from dataclasses import dataclass

from transformers import AutoConfig


@dataclass(frozen=True)
class Family:
    hf_class: str  # transformers class with the audio encoder and language model
    window_samples: int  # pieces start on multiples of this
    tokens_per_window: int
    tokens_per_second: int  # rounded up, for sizing the context
    commit_seconds: float  # default stream piece size
    whisper: bool  # Whisper log-mel features (features.py); otherwise Gemma 4's (gemma.py)
    vllm_architecture: str | None = None  # overrides the checkpoint's, to load only the parts that read audio
    min_clip_samples: int = 0  # a whole clip shorter than this is zero-padded to it


FAMILIES = {
    "qwen2_5_omni": Family(
        "Qwen2_5OmniThinkerForConditionalGeneration",
        window_samples=32_000,
        tokens_per_window=50,
        tokens_per_second=25,
        commit_seconds=2.0,
        whisper=True,
        vllm_architecture="Qwen2_5OmniModel",
    ),
    "qwen3_omni_moe": Family(
        "Qwen3OmniMoeThinkerForConditionalGeneration",
        window_samples=128_000,
        tokens_per_window=104,
        tokens_per_second=13,
        commit_seconds=8.0,
        whisper=True,
    ),
    "qwen3_asr": Family(
        "Qwen3ASRForConditionalGeneration",
        window_samples=128_000,
        tokens_per_window=104,
        tokens_per_second=13,
        commit_seconds=8.0,
        whisper=True,
        min_clip_samples=8_000,
    ),
    "gemma4": Family(
        "Gemma4ForConditionalGeneration",
        window_samples=640,
        tokens_per_window=1,
        tokens_per_second=25,
        commit_seconds=8.0,
        whisper=False,
    ),
}


def family(model: str) -> Family:
    model_type = AutoConfig.from_pretrained(model).model_type
    if model_type not in FAMILIES:
        raise ValueError(f"{model} is a {model_type} model; expected one of {', '.join(FAMILIES)}")
    return FAMILIES[model_type]
