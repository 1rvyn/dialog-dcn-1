"""Whisper log-mel features for the 7B, 30B and 1.7B that come out the same whether audio is sent whole or in pieces.

Their audio encoders work in fixed windows (2 s on the 7B, 8 s on the 30B and 1.7B) that never look across each
other, so pieces that start on window boundaries encode exactly like the whole clip, as long as each piece's features
match the whole clip's. The stock feature extractors (Whisper's, and Qwen3-ASR's copy of it) break that in two ways,
and the server fixes both:

- Their floor is each item's loudest value minus 8, so the same audio gets different features in a different item.
  The server uses one absolute floor, MEL_FLOOR, which is also what the models expect.
- Their STFT pads each item's edges by reflection, so frames near an edge differ from the same frames inside a longer
  clip. Every audio item the server sends to vLLM carries MARGIN samples of real audio on each side, and the frames
  those samples add are dropped. At the true start and end of a recording the margin is reflected audio, which
  reproduces the stock centred STFT.
"""

import numpy as np
import torch
from transformers import BatchFeature, Qwen3ASRFeatureExtractor, WhisperFeatureExtractor

N_FFT, HOP = 400, 160
MARGIN = 2 * HOP  # covers the STFT's reach past an item edge (N_FFT // 2) in whole frames
MEL_FLOOR = -7.0  # absolute log10 mel floor


def cut(audio: np.ndarray, lo: int, hi: int, min_samples: int = 0) -> np.ndarray:
    """The item for audio[lo:hi]: MARGIN samples on each side, reflected past either end of `audio`.

    When audio[lo:hi] is all of `audio` and shorter than `min_samples`, it is zero-padded to `min_samples` first.
    """
    if lo == 0 and hi == len(audio) < min_samples:
        audio = np.pad(audio, (0, min_samples - hi))
        hi = min_samples
    x = audio[max(lo - MARGIN, 0) : hi + MARGIN]
    before = MARGIN - min(lo, MARGIN)
    after = hi + MARGIN - min(hi + MARGIN, len(audio))
    return np.pad(x, (before, after), mode="reflect") if before or after else x


def log_mel(fe: WhisperFeatureExtractor, item: np.ndarray, margin: int = MARGIN) -> torch.Tensor:
    """Whisper log-mel of an item that carries `margin` extra samples on each side, with those frames dropped."""
    x = torch.from_numpy(np.asarray(item, dtype=np.float32))
    stft = torch.stft(x, N_FFT, HOP, window=torch.hann_window(N_FFT), return_complex=True)
    mel = torch.from_numpy(fe.mel_filters).float().T @ (stft[..., :-1].abs() ** 2)
    drop = margin // HOP
    log_spec = torch.clamp(mel, min=1e-10).log10()[:, drop : mel.shape[1] - drop]
    return (torch.clamp(log_spec, min=MEL_FLOOR) + 4.0) / 4.0


def install(margin: int = MARGIN) -> None:
    """Make the Whisper and Qwen3-ASR feature extractors use MEL_FLOOR, and expect `margin` samples on each side."""
    installed = getattr(WhisperFeatureExtractor, "_dialog_dcn_margin", None)
    if installed not in (None, margin):
        raise RuntimeError("the vLLM engine and HFModel need different Whisper features; use one per process")

    def call(self, raw_speech, return_tensors=None, **_kwargs) -> BatchFeature:
        items = raw_speech if isinstance(raw_speech, (list, tuple)) else [raw_speech]
        feats = [log_mel(self, np.asarray(a).reshape(-1), margin) for a in items]
        # Qwen3-ASR's encoder takes whole 1 s blocks (2 * n_window frames); the mask marks the real frames.
        multiple = 2 * getattr(self, "n_window", 0) or 1
        n = -(-max(f.shape[1] for f in feats) // multiple) * multiple
        input_features = torch.zeros(len(feats), feats[0].shape[0], n)
        attention_mask = torch.zeros(len(feats), n, dtype=torch.int32)
        for i, f in enumerate(feats):
            input_features[i, :, : f.shape[1]] = f
            attention_mask[i, : f.shape[1]] = 1
        out = {"input_features": input_features, "attention_mask": attention_mask}
        return BatchFeature(out if return_tensors == "pt" else {k: v.numpy() for k, v in out.items()})

    for cls in (WhisperFeatureExtractor, Qwen3ASRFeatureExtractor):
        cls._dialog_dcn_margin = margin
        cls.__call__ = call
