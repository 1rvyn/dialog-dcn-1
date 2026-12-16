"""CPU checks of the 1.7B's (Qwen3-ASR's) audio features and token counts. No weights and no vLLM."""

import sys
import types
import unittest
from unittest.mock import patch

import numpy as np
import torch
from transformers import Qwen3ASRFeatureExtractor, WhisperFeatureExtractor
from transformers.models.qwen3_asr.modeling_qwen3_asr import _get_feat_extract_output_lengths

from dialog_dcn import features, qwen3
from dialog_dcn.audio import SAMPLE_RATE
from dialog_dcn.hf import qwen3_asr_audio_tokens
from dialog_dcn.models import FAMILIES

FAMILY = FAMILIES["qwen3_asr"]


class Qwen3ASRTest(unittest.TestCase):
    def setUp(self):
        # features.install patches the extractor classes for the whole process; undo it after each test.
        for cls in (WhisperFeatureExtractor, Qwen3ASRFeatureExtractor):
            saved = {k: cls.__dict__[k] for k in ("__call__", "_dialog_dcn_margin") if k in cls.__dict__}
            self.addCleanup(self._restore, cls, saved)
        features.install()
        self.fe = Qwen3ASRFeatureExtractor()

    @staticmethod
    def _restore(extractor, saved):
        for k in ("__call__", "_dialog_dcn_margin"):
            if k in saved:
                setattr(extractor, k, saved[k])
            elif k in extractor.__dict__:
                delattr(extractor, k)

    def frames(self, items):
        out = self.fe(items, sampling_rate=SAMPLE_RATE, return_tensors="pt")
        # Whole 1 s blocks, as the encoder needs.
        self.assertEqual(out["input_features"].shape[-1] % (2 * self.fe.n_window), 0)
        return [f[:, m.bool()] for f, m in zip(out["input_features"], out["attention_mask"])]

    def test_token_counts_match_transformers(self):
        for n in range(2001):
            self.assertEqual(qwen3_asr_audio_tokens(n), int(_get_feat_extract_output_lengths(torch.tensor(n))))
        self.assertEqual(qwen3_asr_audio_tokens(FAMILY.window_samples // features.HOP), FAMILY.tokens_per_window)

    def test_pieces_on_window_boundaries_match_the_whole_clip(self):
        audio = np.random.default_rng(0).standard_normal(20 * SAMPLE_RATE + 77).astype(np.float32) * 0.1
        w = FAMILY.window_samples
        (whole,) = self.frames([features.cut(audio, 0, len(audio))])
        self.assertEqual(whole.shape[1], len(audio) // features.HOP)
        pieces = self.frames(
            [features.cut(audio, 0, w), features.cut(audio, w, 2 * w), features.cut(audio, 2 * w, len(audio))]
        )
        np.testing.assert_array_equal(np.concatenate(pieces, axis=1), whole.numpy())

    def test_short_clip_is_zero_padded_to_half_a_second(self):
        audio = np.full(SAMPLE_RATE // 5, 0.1, dtype=np.float32)
        item = features.cut(audio, 0, len(audio), min_samples=FAMILY.min_clip_samples)
        self.assertEqual(len(item), FAMILY.min_clip_samples + 2 * features.MARGIN)
        np.testing.assert_array_equal(item[features.MARGIN + len(audio) : -features.MARGIN], 0.0)
        (frames,) = self.frames([item])
        self.assertEqual(frames.shape[1], FAMILY.min_clip_samples // features.HOP)
        # Only a whole clip is padded: the open end of a longer stream is not.
        long = np.full(SAMPLE_RATE, 0.1, dtype=np.float32)
        tail = features.cut(long, SAMPLE_RATE - 1600, SAMPLE_RATE, min_samples=FAMILY.min_clip_samples)
        self.assertEqual(len(tail), 1600 + 2 * features.MARGIN)

    def test_pad_conv_blocks_caps_conv_chunksize(self):
        seen: list[int] = []

        class FakeEncoder:
            n_window = 50

            def __init__(self, conv_chunksize: int):
                self.conv_chunksize = conv_chunksize

            def _get_cnn_output_lengths(self, n: torch.Tensor) -> torch.Tensor:
                return torch.full_like(n, 2)

            def forward(self, input_features, feature_lens, aftercnn_lens):
                seen.append(self.conv_chunksize)
                return torch.zeros(int(aftercnn_lens.sum()), 4)

        vllm = types.ModuleType("vllm")
        me = types.ModuleType("vllm.model_executor")
        models = types.ModuleType("vllm.model_executor.models")
        thinker = types.ModuleType("vllm.model_executor.models.qwen3_omni_moe_thinker")
        thinker.Qwen3OmniMoeAudioEncoder = FakeEncoder
        modules = {
            "vllm": vllm,
            "vllm.model_executor": me,
            "vllm.model_executor.models": models,
            "vllm.model_executor.models.qwen3_omni_moe_thinker": thinker,
        }
        with patch.dict(sys.modules, modules):
            qwen3.pad_conv_blocks()
            large = FakeEncoder(500)
            small = FakeEncoder(16)
            feat = torch.zeros(8, 20)
            flen = torch.tensor([20])
            alen = torch.tensor([1])
            out_large = large.forward(feat, flen, alen)
            out_small = small.forward(feat, flen, alen)

        self.assertEqual(seen, [32, 16])
        self.assertEqual(large.conv_chunksize, 32)
        self.assertEqual(small.conv_chunksize, 16)
        self.assertEqual(out_large.shape, (1, 4))
        self.assertEqual(out_small.shape, (1, 4))


if __name__ == "__main__":
    unittest.main()
