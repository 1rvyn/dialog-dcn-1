"""CPU checks for load-time option-only lm_head pruning. No model weights and no vLLM."""

import sys
import types
import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from dialog_dcn.lm_head import option_id_map, prune_model, prune_on_load
from dialog_dcn.prompt import LETTERS, Question, probs_from_logprobs


class FakeUnquantizedEmbeddingMethod:
    def __init__(self):
        self.processed = []

    def process_weights_after_loading(self, layer):
        self.processed.append(layer)


class FakeUnquantizedLinearMethod:
    def process_weights_after_loading(self, layer):
        pass


class FakeQuantizedMethod:
    pass


class FakeParallelLMHead(torch.nn.Module):
    def __init__(
        self,
        num_embeddings,
        embedding_dim,
        bias=False,
        params_dtype=None,
        org_num_embeddings=None,
        padding_size=64,
        disable_tp=False,
    ):
        super().__init__()
        padded = ((num_embeddings + padding_size - 1) // padding_size) * padding_size
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.tp_size = 1
        self.disable_tp = disable_tp
        self.quant_method = FakeUnquantizedEmbeddingMethod()
        self.weight = torch.nn.Parameter(torch.empty(padded, embedding_dim, dtype=params_dtype), requires_grad=False)
        if bias:
            self.bias = torch.nn.Parameter(torch.empty(padded, dtype=params_dtype), requires_grad=False)
        else:
            self.register_parameter("bias", None)


class FakeLogitsProcessor:
    def __init__(self, vocab_size, scale=1.0, soft_cap=None, logits_as_input=False):
        self.vocab_size = vocab_size
        self.org_vocab_size = vocab_size
        self.scale = scale
        self.soft_cap = soft_cap
        self.logits_as_input = logits_as_input

    def __call__(self, lm_head, hidden_states):
        logits = hidden_states @ lm_head.weight.T
        if lm_head.bias is not None:
            logits = logits + lm_head.bias
        logits = logits[..., : self.org_vocab_size]
        if self.soft_cap is not None:
            logits = torch.tanh(logits / self.soft_cap) * self.soft_cap
        if self.scale != 1.0:
            logits = logits * self.scale
        return logits


class FakeBaseModelLoader:
    def load_model(self, vllm_config, model_config, prefix=""):
        return self._model


def _fake_vllm_modules():
    vllm = types.ModuleType("vllm")
    me = types.ModuleType("vllm.model_executor")
    layers = types.ModuleType("vllm.model_executor.layers")
    linear = types.ModuleType("vllm.model_executor.layers.linear")
    linear.UnquantizedLinearMethod = FakeUnquantizedLinearMethod
    vpe = types.ModuleType("vllm.model_executor.layers.vocab_parallel_embedding")
    vpe.ParallelLMHead = FakeParallelLMHead
    vpe.UnquantizedEmbeddingMethod = FakeUnquantizedEmbeddingMethod
    loader_pkg = types.ModuleType("vllm.model_executor.model_loader")
    base_loader = types.ModuleType("vllm.model_executor.model_loader.base_loader")
    base_loader.BaseModelLoader = FakeBaseModelLoader
    return {
        "vllm": vllm,
        "vllm.model_executor": me,
        "vllm.model_executor.layers": layers,
        "vllm.model_executor.layers.linear": linear,
        "vllm.model_executor.layers.vocab_parallel_embedding": vpe,
        "vllm.model_executor.model_loader": loader_pkg,
        "vllm.model_executor.model_loader.base_loader": base_loader,
    }


class FakeTokenizer:
    def __init__(self, mapping: dict[str, list[int]]):
        self.mapping = mapping

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return self.mapping[text]


def _make_full_tokenizer():
    # ASCII letters get low ids (<128); Greek letters get high ids (>200) like Qwen3's vocab.
    mapping = {}
    for i, ch in enumerate(LETTERS):
        mapping[ch] = [i + 5 if ch.isascii() else 200 + i]
    return FakeTokenizer(mapping)


class LMHeadPruningTest(unittest.TestCase):
    def test_option_id_map_handles_high_non_ascii_ids_and_skips_multi_token(self):
        tok = _make_full_tokenizer()
        ids, remap = option_id_map(tok)
        self.assertEqual(len(ids), len(LETTERS))
        self.assertEqual(len(remap), len(LETTERS))
        # Greek alpha is at index 52 in LETTERS and maps to high token id 252 -> pruned index 52.
        alpha_idx = LETTERS.index("α")
        self.assertEqual(ids[alpha_idx], 200 + alpha_idx)
        self.assertEqual(remap[200 + alpha_idx], alpha_idx)

        # Multi-token letter is skipped cleanly without failing.
        tok.mapping["ω"] = [301, 302]
        ids2, remap2 = option_id_map(tok)
        self.assertEqual(len(ids2), len(LETTERS) - 1)
        self.assertNotIn(301, remap2)

    def test_prune_model_matches_full_vocab_probabilities(self):
        tok = _make_full_tokenizer()
        ids, remap = option_id_map(tok)
        torch.manual_seed(0)
        vocab, hidden = 512, 16
        h = torch.randn(4, hidden)

        for tied, soft_cap, use_bias, qm_cls in (
            (False, None, False, FakeUnquantizedEmbeddingMethod),
            (False, None, True, FakeUnquantizedLinearMethod),
            (True, 30.0, False, FakeUnquantizedEmbeddingMethod),
        ):
            with self.subTest(tied=tied, soft_cap=soft_cap, use_bias=use_bias):
                full_weight = torch.randn(vocab, hidden)
                embed = SimpleNamespace(weight=torch.nn.Parameter(full_weight.clone(), requires_grad=False))
                head = FakeParallelLMHead(vocab, hidden, bias=use_bias, params_dtype=torch.float32)
                head.quant_method = qm_cls()
                with torch.no_grad():
                    if tied:
                        head.weight = embed.weight
                    else:
                        head.weight.copy_(full_weight)
                    if use_bias:
                        head.bias.copy_(torch.randn(vocab))
                lp = FakeLogitsProcessor(vocab, soft_cap=soft_cap)
                lm = SimpleNamespace(model=SimpleNamespace(embed_tokens=embed), lm_head=head, logits_processor=lp)
                model = SimpleNamespace(
                    language_model=lm,
                    _suppress_token_ids=[999, ids[0]],
                    _suppress_token_ids_cache={"cpu": "stale"},
                )

                full_logits = lp(head, h)
                full_logprobs = torch.log_softmax(full_logits, dim=-1)

                with patch.dict(sys.modules, _fake_vllm_modules()):
                    self.assertTrue(prune_model(model, ids, remap))

                # Padded to multiple of 64 (86 -> 128), sliced to 86 by logits_processor.
                self.assertEqual(lm.lm_head.weight.shape, (128, hidden))
                self.assertEqual(lm.logits_processor.org_vocab_size, len(LETTERS))
                self.assertEqual(lm.lm_head.quant_method.processed, [lm.lm_head])
                # Tied embed_tokens remains untouched and distinct from pruned head.
                if tied:
                    self.assertEqual(embed.weight.shape, (vocab, hidden))
                    self.assertIsNot(lm.lm_head.weight, embed.weight)
                # Gemma 4 suppress_token_ids are remapped and stale device cache cleared.
                self.assertEqual(model._suppress_token_ids, [0])
                self.assertEqual(model._suppress_token_ids_cache, {})

                pruned_logits = lm.logits_processor(lm.lm_head, h)
                self.assertEqual(pruned_logits.shape, (4, len(LETTERS)))
                pruned_logprobs = torch.log_softmax(pruned_logits, dim=-1)

                for n_opts in (2, 10, 55, len(LETTERS)):
                    q = Question("Pick one", [f"opt-{i}" for i in range(n_opts)])
                    orig_ids = ids[:n_opts]
                    remapped_ids = [remap[i] for i in orig_ids]
                    for row in range(4):
                        expected = probs_from_logprobs(q, full_logprobs[row, orig_ids].numpy())
                        actual = probs_from_logprobs(q, pruned_logprobs[row, remapped_ids].numpy())
                        np.testing.assert_allclose(list(actual.values()), list(expected.values()), atol=1e-6)

    def test_prune_model_skips_unsafe_configurations(self):
        tok = _make_full_tokenizer()
        ids, remap = option_id_map(tok)

        def make_model(**overrides):
            head = FakeParallelLMHead(512, 8, params_dtype=torch.float32)
            lp = FakeLogitsProcessor(512)
            for k, v in overrides.items():
                if hasattr(head, k):
                    setattr(head, k, v)
                else:
                    setattr(lp, k, v)
            return SimpleNamespace(language_model=SimpleNamespace(lm_head=head, logits_processor=lp))

        with patch.dict(sys.modules, _fake_vllm_modules()):
            # TP > 1
            m = make_model(tp_size=2)
            self.assertFalse(prune_model(m, ids, remap))
            self.assertEqual(m.language_model.lm_head.weight.shape[0], 512)

            # Quantized lm_head
            m = make_model(quant_method=FakeQuantizedMethod())
            self.assertFalse(prune_model(m, ids, remap))

            # logits_as_input=True
            m = make_model(logits_as_input=True)
            self.assertFalse(prune_model(m, ids, remap))

            # Missing lm_head (e.g. non-last pipeline stage)
            m = SimpleNamespace(
                language_model=SimpleNamespace(lm_head=object(), logits_processor=FakeLogitsProcessor(512))
            )
            self.assertFalse(prune_model(m, ids, remap))

            # Too few option ids (<50)
            m = make_model()
            self.assertFalse(prune_model(m, ids[:10], {k: remap[k] for k in ids[:10]}))

    def test_prune_on_load_hooks_and_restores_loader(self):
        tok = _make_full_tokenizer()
        ids, remap = option_id_map(tok)
        head = FakeParallelLMHead(512, 8, params_dtype=torch.float32)
        lp = FakeLogitsProcessor(512)
        model = SimpleNamespace(language_model=SimpleNamespace(lm_head=head, logits_processor=lp))
        loader = FakeBaseModelLoader()
        loader._model = model

        with patch.dict(sys.modules, _fake_vllm_modules()), patch.object(torch, "accelerator", create=True) as device:
            device.is_available.return_value = False
            original = FakeBaseModelLoader.load_model
            with prune_on_load(ids, remap) as state:
                # A second engine may opt out of pruning while the hook is installed.
                with ThreadPoolExecutor(max_workers=1) as pool:
                    other = pool.submit(loader.load_model, None, None).result()
                    self.assertIs(other.language_model.lm_head, head)
                    self.assertFalse(state.pruned)
                # A forked worker has the same thread identity but a different pid.
                with patch("dialog_dcn.lm_head.os.getpid", return_value=-1):
                    self.assertIs(loader.load_model(None, None).language_model.lm_head, head)
                    self.assertFalse(state.pruned)
                loaded = loader.load_model(None, None)
                self.assertIs(loaded, model)
                self.assertTrue(state.pruned)
                self.assertEqual(model.language_model.lm_head.weight.shape, (128, 8))
                device.empty_cache.assert_not_called()
            self.assertIs(FakeBaseModelLoader.load_model, original)

            # A genuine loader error must still reach the caller.
            with self.assertRaises(AttributeError), prune_on_load(ids, remap):
                FakeBaseModelLoader().load_model(None, None)
            self.assertIs(FakeBaseModelLoader.load_model, original)

    def test_failed_head_replacement_restores_full_vocab_and_suppressed_ids(self):
        ids, remap = option_id_map(_make_full_tokenizer())
        head = FakeParallelLMHead(512, 8, params_dtype=torch.float32)

        class ReadOnlyHead:
            logits_processor = FakeLogitsProcessor(512)

            @property
            def lm_head(self):
                return head

        lm = ReadOnlyHead()
        loader = FakeBaseModelLoader()
        model = loader._model = SimpleNamespace(
            language_model=lm, _suppress_token_ids=[ids[0], 499], _suppress_token_ids_cache={"cpu": "original"}
        )
        original = FakeBaseModelLoader.load_model
        with (
            patch.dict(sys.modules, _fake_vllm_modules()),
            self.assertLogs("dialog_dcn.lm_head", level="WARNING") as logs,
            prune_on_load(ids, remap) as state,
        ):
            self.assertIs(loader.load_model(None, None), model)
        self.assertIsInstance(logs.records[0].exc_info[1], AttributeError)
        self.assertFalse(state.pruned)
        self.assertIs(FakeBaseModelLoader.load_model, original)
        self.assertIs(lm.lm_head, head)
        self.assertEqual((lm.logits_processor.vocab_size, lm.logits_processor.org_vocab_size), (512, 512))
        self.assertEqual(model._suppress_token_ids, [ids[0], 499])
        self.assertEqual(model._suppress_token_ids_cache, {"cpu": "original"})


if __name__ == "__main__":
    unittest.main()
