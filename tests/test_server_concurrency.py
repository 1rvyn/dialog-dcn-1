"""CPU checks for async /v1/ask submission and Engine vLLM defaults."""

import asyncio
import base64
import io
import sys
import threading
import types
import unittest
from concurrent.futures import Future, ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import numpy as np
import soundfile as sf

from dialog_dcn.audio import SAMPLE_RATE
from dialog_dcn.engine import Engine, _Job
from dialog_dcn.models import FAMILIES
from dialog_dcn.prompt import Message, Question
from dialog_dcn.server import create_app


def _wav_b64(seconds: float = 0.2) -> str:
    buf = io.BytesIO()
    sf.write(buf, np.zeros(int(SAMPLE_RATE * seconds), dtype=np.float32), SAMPLE_RATE, format="WAV", subtype="PCM_16")
    return base64.b64encode(buf.getvalue()).decode()


class ServerConcurrencyTest(unittest.TestCase):
    def test_ask_submits_without_thread_pool_cap(self):
        n_concurrent = 20
        futures: list[Future] = []
        submit_threads = set()

        class ConcurrentEngine:
            def submit(self, messages, questions):
                submit_threads.add(threading.get_ident())
                fut: Future = Future()
                futures.append(fut)
                if len(futures) == n_concurrent:
                    for f in futures:
                        f.set_result([{"Yes.": 0.9, "No.": 0.1}])
                return fut

        app = create_app(ConcurrentEngine())
        body = {
            "messages": [{"role": "user", "audio": _wav_b64()}],
            "questions": [{"id": "q", "text": "Finished?", "options": ["Yes.", "No."]}],
        }

        async def run():
            # All requests must reach submit before any can finish, even with just one worker.
            asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(max_workers=1))
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                return await asyncio.wait_for(
                    asyncio.gather(*(client.post("/v1/ask", json=body) for _ in range(n_concurrent))),
                    timeout=5.0,
                )

        responses = asyncio.run(run())
        self.assertNotIn(threading.get_ident(), submit_threads)
        self.assertEqual(len(responses), n_concurrent)
        for resp in responses:
            self.assertEqual(resp.status_code, 200)
            self.assertEqual(resp.json()["answers"][0]["answer"], "Yes.")

    def test_ask_maps_sync_and_async_value_errors_to_400(self):
        for mode in ("sync", "async"):
            with self.subTest(mode=mode):
                self._assert_value_error_400(mode)

    def _assert_value_error_400(self, mode: str) -> None:
        class FailingEngine:
            def submit(self, messages, questions):
                if mode == "sync":
                    raise ValueError("too short")
                fut: Future = Future()
                fut.set_exception(ValueError("too long"))
                return fut

        app = create_app(FailingEngine())
        body = {
            "messages": [{"role": "user", "audio": _wav_b64()}],
            "questions": [{"text": "Finished?", "options": ["Yes.", "No."]}],
        }

        async def run():
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                return await client.post("/v1/ask", json=body)

        resp = asyncio.run(run())
        self.assertEqual(resp.status_code, 400)


class EngineDefaultsTest(unittest.TestCase):
    def _captured_llm_kwargs(self, *, expect_prune=True, **engine_kwargs) -> dict:
        captured: dict = {}

        class StopAfterKwargs(Exception):
            pass

        def fake_llm(**kwargs):
            captured.update(kwargs)
            raise StopAfterKwargs

        fake_vllm = types.ModuleType("vllm")
        fake_vllm.LLM = fake_llm
        fake_tok = SimpleNamespace(encode=lambda letter, add_special_tokens=False: [ord(letter)])
        fake_proc = SimpleNamespace(tokenizer=fake_tok if expect_prune else None)

        with (
            patch.dict(sys.modules, {"vllm": fake_vllm}),
            patch("dialog_dcn.engine.family", return_value=FAMILIES["qwen3_asr"]),
            patch("dialog_dcn.engine.features.install"),
            patch("dialog_dcn.engine.qwen3.pad_conv_blocks"),
            patch("dialog_dcn.engine.AutoProcessor.from_pretrained", return_value=fake_proc),
            patch("dialog_dcn.engine.lm_head.prune_on_load") as prune_ctx,
        ):
            prune_ctx.return_value.__enter__.return_value = SimpleNamespace(pruned=False)
            with self.assertRaises(StopAfterKwargs):
                Engine("unused", **engine_kwargs)
            self.assertEqual(prune_ctx.called, expect_prune)
        return captured

    def test_defaults_to_piecewise_cudagraphs_and_respects_overrides(self):
        default_kw = self._captured_llm_kwargs()
        self.assertEqual(default_kw["compilation_config"], {"cudagraph_mode": "PIECEWISE"})

        custom_kw = self._captured_llm_kwargs(compilation_config={"cudagraph_mode": "FULL_AND_PIECEWISE"})
        self.assertEqual(custom_kw["compilation_config"], {"cudagraph_mode": "FULL_AND_PIECEWISE"})

        for config in ({}, {"mode": 0}, {"max_cudagraph_capture_size": 128}):
            kw = self._captured_llm_kwargs(compilation_config=config.copy())
            self.assertEqual(kw["compilation_config"], config)

        eager_kw = self._captured_llm_kwargs(enforce_eager=True)
        self.assertNotIn("compilation_config", eager_kw)

    def test_warmup_never_requests_prompt_logprobs_with_pruned_head(self):
        for kwargs in ({}, {"max_logprobs": 0}, {"max_logprobs": None}):
            self.assertEqual(self._captured_llm_kwargs(**kwargs)["max_logprobs"], 0)

        full = self._captured_llm_kwargs(prune_lm_head=False, expect_prune=False)
        self.assertNotIn("max_logprobs", full)
        self.assertNotIn("prune_lm_head", full)
        for limit in (5, -1):
            with self.assertLogs("dialog_dcn.engine", level="WARNING"):
                kw = self._captured_llm_kwargs(max_logprobs=limit, expect_prune=False)
            self.assertEqual(kw["max_logprobs"], limit)

    def test_prepare_requests_and_reads_the_same_option_ids(self):
        engine = Engine.__new__(Engine)
        engine.max_context_audios, engine.span = 0, ("", "")
        engine.processor = SimpleNamespace(
            tokenizer=SimpleNamespace(encode=lambda letter, **kw: [ord(letter)]),
            audio_token="<audio>",
            apply_chat_template=lambda *args, **kw: "<audio>",
        )
        engine.llm = SimpleNamespace(_preprocess_cmpl=lambda prompts: prompts)
        modules = {
            "vllm": SimpleNamespace(SamplingParams=SimpleNamespace),
            "vllm.exceptions": SimpleNamespace(VLLMValidationError=ValueError),
            "vllm.sampling_params": SimpleNamespace(RequestOutputKind=SimpleNamespace(FINAL_ONLY=0)),
        }
        audio = np.zeros(1600, dtype=np.float32)
        question = Question("Finished?", ["Yes.", "No."])
        for remap, ids in ((None, [65, 66]), ({65: 0, 66: 1}, [0, 1])):
            with self.subTest(remap=remap), patch.dict(sys.modules, modules):
                engine._option_remap = remap
                job = _Job([Message("user", audio=audio)], [[(audio, "clip")]], [question])
                self.assertTrue(engine._prepare(job))
                self.assertEqual(job.params[0].logprob_token_ids, ids)
                self.assertEqual(job.option_ids, [ids])
                job.logprobs = [{i: SimpleNamespace(logprob=np.log(p)) for i, p in zip(ids, (0.3, 0.1))}]
                self.assertAlmostEqual(job.answers()[0]["Yes."], 0.75)


if __name__ == "__main__":
    unittest.main()
