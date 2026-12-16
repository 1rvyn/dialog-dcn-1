"""Dialog-DCN-1 on an in-process vLLM engine, for recordings and for live audio streams.

A stream's audio is committed in pieces (2 s by default on the 7B, 8 s on the others) once enough audio follows
each piece for it to encode as it would in the whole stream (models.py). A committed piece never changes, so its
content hash lets vLLM reuse its features, its audio encoding and its place in the prefix cache on every later update.
Each update only processes the audio since the last commit.

The newest four pieces of the same length merge into one, up to 32 s, so a long stream stays a few audio items
rather than hundreds. A merge only re-processes the merged audio, since nothing after it is cached yet.

The engine runs vLLM in this process and makes every vLLM call on one thread. That thread steps vLLM's scheduler
itself, so updates from several streams run in one batch, and each gets its answers as soon as its own questions
finish. An update's questions share one rendering of the conversation and its audio: each question's prompt is the
first's with the question turn swapped.
"""

import atexit
import functools
import hashlib
import itertools
import logging
import os
import queue
import threading
from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import dataclass, field

import numpy as np
from transformers import AutoProcessor

from dialog_dcn import MODEL_W4A16, features, gemma, lm_head, qwen3
from dialog_dcn.audio import SAMPLE_RATE
from dialog_dcn.models import FAMILIES, family
from dialog_dcn.prompt import Message, Question, option_token_ids, probs_from_logprobs, question_text, render

logger = logging.getLogger(__name__)

MIN_AUDIO = SAMPLE_RATE // 10  # 0.1 s; shorter streams get no answer yet
MIN_ITEM = 3 * features.HOP  # 3 mel frames, the fewest that give one audio token
MERGE = 4  # pieces per merge

Cut = Callable[[np.ndarray, int, int], np.ndarray]  # the item for audio[lo:hi], with the audio around it it needs
Item = tuple[np.ndarray, str]


def _item(audio: np.ndarray) -> Item:
    audio = audio.copy()  # a view would keep the stream's whole buffer from that moment alive
    return audio, hashlib.sha1(audio.tobytes()).hexdigest()


def split(audio: np.ndarray, max_piece: int, cut: Cut, window: int) -> list[Item]:
    """A whole recording as one item, or the fewest near-equal pieces of at most `max_piece` samples.

    `max_piece` is a whole number of encoder windows, and so is every piece but the last, so the pieces encode exactly
    like the whole recording would.
    """
    n = -(-len(audio) // max_piece)
    piece = -(-len(audio) // n // window) * window if n > 1 else len(audio)
    return [_item(cut(audio, lo, min(lo + piece, len(audio)))) for lo in range(0, len(audio), piece)]


@dataclass
class Stream:
    """One live audio stream: the messages before it, committed items, plus the open audio after them."""

    commit_samples: int
    max_samples: int  # committed audio kept; the open audio after it is at most commit_samples + after
    max_merge_samples: int
    cut: Cut
    before: int  # audio kept before the first committed piece, for the items after it
    after: int  # audio a piece needs after it before it's committed
    audio: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))
    start: int = 0  # index in `audio` of the first committed item (the audio before it is context)
    committed: list[Item] = field(default_factory=list)
    sizes: list[int] = field(default_factory=list)  # each committed item's samples, without context
    total_samples: int = 0
    context: list[Message] = field(default_factory=list)
    context_items: list[list[Item]] = field(default_factory=list)  # each context audio's items

    _buffer: np.ndarray | None = field(default=None, init=False, repr=False)
    _buffer_offset: int = field(default=0, init=False, repr=False)

    def append(self, pcm: np.ndarray) -> None:
        used, incoming = len(self.audio), len(pcm)
        required = used + incoming
        if self._buffer is None or self._buffer_offset + required > len(self._buffer):
            if self._buffer is not None and required <= len(self._buffer):
                # Eviction leaves space at the front. Move retained audio only
                # when the next frame no longer fits at the end.
                if np.shares_memory(pcm, self._buffer):
                    pcm = pcm.copy()
                self._buffer[:used] = self.audio
            else:
                previous = len(self._buffer) if self._buffer is not None else 0
                limit = max(required, self.max_samples + self.commit_samples + self.before + self.after)
                capacity = min(max(required, self.commit_samples, previous * 2), limit)
                buffer = np.empty(capacity, dtype=np.float32)
                buffer[:used] = self.audio
                self._buffer = buffer
            self._buffer_offset = 0
        end = self._buffer_offset + required
        self._buffer[self._buffer_offset + used : end] = pcm
        self.audio = self._buffer[self._buffer_offset : end]
        self.total_samples += len(pcm)
        self._commit()

    def _commit(self) -> None:
        while True:
            lo = self.start + sum(self.sizes)
            hi = lo + self.commit_samples
            if hi + self.after > len(self.audio):
                break
            self.committed.append(_item(self.cut(self.audio, lo, hi)))
            self.sizes.append(self.commit_samples)
            while (
                len(self.sizes) >= MERGE
                and len(set(self.sizes[-MERGE:])) == 1
                # Merges stay under a quarter of the cap, so eviction never has to drop most of the stream.
                and MERGE * self.sizes[-1] <= min(self.max_merge_samples, self.max_samples // 4)
            ):
                size = MERGE * self.sizes[-1]
                self.committed[-MERGE:] = [_item(self.cut(self.audio, hi - size, hi))]
                self.sizes[-MERGE:] = [size]
        # Past the cap, drop at least a quarter of it from the oldest end at once, so the prefix cache breaks rarely.
        if sum(self.sizes) > self.max_samples:
            dropped = 0
            while self.sizes and (dropped < self.max_samples // 4 or sum(self.sizes) > self.max_samples):
                dropped += self.sizes.pop(0)
                self.committed.pop(0)
            keep = max(self.start + dropped - self.before, 0)
            self.audio, self.start = self.audio[keep:], self.start + dropped - keep
            self._buffer_offset += keep

    def items(self) -> list[Item]:
        """Committed items plus the open tail. Together they encode like the whole window."""
        lo = self.start + sum(self.sizes)
        if len(self.audio) - lo < MIN_ITEM:  # too short for an audio token yet
            return list(self.committed)
        return [*self.committed, _item(self.cut(self.audio, lo, len(self.audio)))]

    @property
    def ready(self) -> bool:
        return len(self.audio) - self.start >= MIN_AUDIO


class Engine:
    def __init__(
        self,
        model: str = MODEL_W4A16,
        *,
        commit_seconds: float | None = None,
        max_merge_seconds: float = 32.0,
        max_audio_seconds: float = 600.0,
        max_context_audios: int = 8,
        gpu_memory_utilization: float = 0.85,
        max_text_tokens: int = 8192,
        prune_lm_head: bool = True,
        **engine_kwargs,
    ):
        """`commit_seconds` defaults to 2 s on the 7B and 8 s on the others.

        Pruning keeps only the answer letters. Set `prune_lm_head=False` to retain the full output vocabulary.
        """
        self.family = fam = family(model)
        if fam is FAMILIES["qwen2_5_omni"]:
            from dialog_dcn.audio_attention import install

            install()
        commit_seconds = commit_seconds or fam.commit_seconds
        if commit_seconds * SAMPLE_RATE % fam.window_samples:
            raise ValueError(f"commit_seconds must be a multiple of {fam.window_samples / SAMPLE_RATE:g} s")
        if fam.whisper:
            features.install()
            self.cut = functools.partial(features.cut, min_samples=fam.min_clip_samples)
            self.before, self.after, self.span = features.MARGIN, features.MARGIN, ("", "")
            extra_tokens = 0
        else:
            self.cut, self.before, self.after, self.span = gemma.cut, gemma.CONTEXT, gemma.TOKEN, gemma.SPAN
            extra_tokens = (gemma.CONTEXT + gemma.TOKEN) // gemma.TOKEN
        # The engine runs in this process: no engine process left behind when the server stops, no IPC per update.
        os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
        # Only logprobs are read, so skip FlashInfer's sampler: its JIT build fails when nvcc is older than torch's CUDA.
        os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
        if fam is FAMILIES["qwen3_omni_moe"]:
            qwen3.install()
        if fam in (FAMILIES["qwen3_omni_moe"], FAMILIES["qwen3_asr"]):
            qwen3.pad_conv_blocks()
        if not fam.whisper:
            gemma.install()
        from vllm import LLM  # after install(), so vLLM's processor picks up the patched feature extractor

        self.commit_samples = int(commit_seconds * SAMPLE_RATE)
        self.max_samples = int(max_audio_seconds * SAMPLE_RATE)
        self.max_merge_samples = int(max_merge_seconds * SAMPLE_RATE)
        self.max_context_audios = max_context_audios
        max_items = int(max_audio_seconds // commit_seconds) + 2 + max_context_audios
        # max_audio_seconds covers all of a request's audio; max_text_tokens covers every message's text and the question.
        max_audio_tokens = int(max_audio_seconds * fam.tokens_per_second)
        max_model_len = max_audio_tokens + max_text_tokens
        if not fam.whisper:  # vLLM keeps at most the processor's audio_seq_length tokens (30 s) of a Gemma 4 item
            engine_kwargs.setdefault("mm_processor_kwargs", {}).setdefault("audio_seq_length", max_audio_tokens + 1)
        if not engine_kwargs.get("enforce_eager") and engine_kwargs.get("compilation_config") is None:
            # Every request generates one token (prefill only), so full decode CUDA graphs are never used.
            engine_kwargs["compilation_config"] = {"cudagraph_mode": "PIECEWISE"}
        if prune_lm_head and engine_kwargs.get("max_logprobs") not in (None, 0):
            logger.warning("Keeping the full lm_head because max_logprobs is nonzero")
            prune_lm_head = False
        if prune_lm_head:
            # KV cache warmup would index the pruned logits with full-vocabulary prompt ids.
            # Turning off prompt logprobs leaves our explicit logprob_token_ids available.
            engine_kwargs["max_logprobs"] = 0
        # Every GPU call runs on one thread: quantized (Marlin) kernels keep workspaces that only exist on the thread
        # that warmed them up.
        self.processor = AutoProcessor.from_pretrained(model)
        self._option_remap: dict[int, int] | None = None
        self._jobs: queue.Queue[_Job | None] = queue.Queue()
        self._ids = itertools.count()
        self._lock = threading.Lock()
        self._stopped: BaseException | None = None
        started: Future = Future()
        llm_kwargs = dict(
            model=model,
            hf_overrides={"architectures": [fam.vllm_architecture]} if fam.vllm_architecture else None,
            max_model_len=max_model_len,
            gpu_memory_utilization=gpu_memory_utilization,
            enable_prefix_caching=True,
            limit_mm_per_prompt={"audio": max_items, "image": 0, "video": 0},
            **engine_kwargs,
        )
        self._thread = threading.Thread(
            target=self._run, args=(LLM, llm_kwargs, started, prune_lm_head), name="vllm", daemon=True
        )
        self._thread.start()
        self.llm = started.result()
        atexit.register(self.close)
        # vLLM rejects an audio item with more encoder tokens than this, so longer recordings go in whole-window pieces.
        max_item_tokens = self.llm.llm_engine.input_processor.mm_encoder_cache_size - extra_tokens
        self.max_item_samples = max_item_tokens // fam.tokens_per_window * fam.window_samples
        self.max_merge_samples = min(self.max_merge_samples, self.max_item_samples)

    def new_stream(self, context: list[Message] = ()) -> Stream:
        """A stream after `context`. It hears its most recent audio, up to what the context's audio leaves room for."""
        stream = Stream(self.commit_samples, 0, self.max_merge_samples, self.cut, self.before, self.after)
        self.set_context(stream, context)
        return stream

    def set_context(self, stream: Stream, context: list[Message]) -> None:
        """Change the messages before a stream's audio. Drops the stream's oldest audio if the room shrinks."""
        if sum(m.audio is not None for m in context) > self.max_context_audios:
            raise ValueError(f"at most {self.max_context_audios} audios before the last")
        items = self._clips(context)
        room = self.max_samples - sum(len(m.audio) for m in context if m.audio is not None)
        window = room - self.commit_samples - self.after  # leaves room for the open audio after the commits
        if window < self.commit_samples:
            raise ValueError(f"the messages' audio leaves no room for the stream: {self._limit()}")
        stream.context, stream.context_items, stream.max_samples = list(context), items, window
        stream._commit()

    def ask(self, messages: list[Message], questions: list[Question]) -> list[dict[str, float]]:
        """Questions about a conversation of recorded audio. The last audio is the one the questions are about."""
        return self.submit(messages, questions).result()

    def submit(self, messages: list[Message], questions: list[Question]) -> Future[list[dict[str, float]]]:
        """`ask` without waiting: the answers arrive on the future, alongside other callers' requests."""
        return self.submit_items(messages, self._clips(messages), questions)

    def ask_stream(self, stream: Stream, questions: list[Question]) -> list[dict[str, float]] | None:
        """Questions about a stream's audio so far, after its context; None if it has less than 0.1 s."""
        if not stream.ready:
            return None
        return self.ask_items(*self.stream_request(stream), questions)

    def stream_request(self, stream: Stream) -> tuple[list[Message], list[list[Item]]]:
        """The messages and each audio's items for a stream: its audio is a user message after its context."""
        messages = [*stream.context, Message("user", audio=_STREAM_PLACEHOLDER)]
        return messages, [*stream.context_items, stream.items()]

    def _clips(self, messages: list[Message]) -> list[list[Item]]:
        """Each audio's items: one item, or the fewest pieces vLLM accepts for a longer recording."""
        audios = [m.audio for m in messages if m.audio is not None]
        if any(len(a) < MIN_AUDIO for a in audios):
            raise ValueError("each audio must be at least 0.1 s long")
        if sum(map(len, audios)) > self.max_samples:
            raise ValueError(self._limit())
        return [split(a, self.max_item_samples, self.cut, self.family.window_samples) for a in audios]

    def _limit(self) -> str:
        return f"at most {self.max_samples / SAMPLE_RATE:.0f} s of audio in all (max_audio_seconds)"

    def ask_items(
        self, messages: list[Message], items: list[list[Item]], questions: list[Question]
    ) -> list[dict[str, float]]:
        """`items` are each audio's items in order, each made by the engine's `cut` (as `split` and `Stream` do)."""
        return self.submit_items(messages, items, questions).result()

    def submit_items(
        self, messages: list[Message], items: list[list[Item]], questions: list[Question]
    ) -> Future[list[dict[str, float]]]:
        """`ask_items` without waiting: the answers arrive on the future, alongside other callers' requests."""
        job = _Job(messages, items, list(questions))
        with self._lock:  # so a job can't slip in after the engine thread has drained the queue for the last time
            if self._stopped is not None:
                raise RuntimeError("the engine has stopped") from self._stopped
            self._jobs.put(job)
        return job.future

    def close(self) -> None:
        """Stop the engine thread once the requests it has started finish."""
        self._jobs.put(None)
        self._thread.join()

    def _run(self, llm_cls: type, llm_kwargs: dict, started: Future, prune_lm_head: bool) -> None:
        try:
            if prune_lm_head:
                option_ids, remap = lm_head.option_id_map(self.processor.tokenizer)
                with lm_head.prune_on_load(option_ids, remap) as state:
                    llm = llm_cls(**llm_kwargs)
                if state.pruned:
                    self._option_remap = remap
            else:
                llm = llm_cls(**llm_kwargs)
            started.set_result(llm)
        except BaseException as e:  # noqa: BLE001  the constructor's caller re-raises it
            started.set_exception(e)
            return
        running: dict[str, tuple[_Job, int]] = {}  # vLLM request id -> its job and question
        cause: BaseException = RuntimeError("the engine was closed")
        try:
            self._loop(started.result().llm_engine, running)
        except BaseException as e:
            logger.exception("the vLLM engine thread failed")
            cause = e
            raise
        finally:
            # Answer everything still waiting, so no caller blocks forever on a stopped engine.
            with self._lock:
                self._stopped = cause
            stopped = RuntimeError("the engine has stopped")
            stopped.__cause__ = cause
            for job, _ in running.values():
                if not job.future.done():
                    job.future.set_exception(stopped)
            while True:
                try:
                    job = self._jobs.get_nowait()
                except queue.Empty:
                    break
                if job is not None and job.future.set_running_or_notify_cancel():
                    job.future.set_exception(stopped)

    def _loop(self, engine, running: dict) -> None:
        stopping = False
        while running or not stopping:
            # Wait only when idle; otherwise take whatever has arrived and step, so new requests join the batch.
            while not stopping:
                try:
                    job = self._jobs.get(block=not running)
                except queue.Empty:
                    break
                if job is None:
                    stopping = True
                elif job.future.set_running_or_notify_cancel() and self._prepare(job):
                    self._add(engine, job, running)
            if not running:
                continue
            # A failed step leaves vLLM's state unknown for every request in the batch, so it stops the engine.
            for out in engine.step():
                if out.finished and (entry := running.pop(out.request_id, None)):
                    job, i = entry
                    if job.future.done():  # an earlier question of this job already failed
                        continue
                    try:
                        job.logprobs[i] = out.outputs[0].logprobs[0]
                        if all(lp is not None for lp in job.logprobs):
                            job.future.set_result(job.answers())
                    except Exception as e:  # noqa: BLE001  the error goes to the caller's future
                        job.future.set_exception(e)

    def _add(self, engine, job: "_Job", running: dict) -> None:
        from vllm.exceptions import VLLMValidationError

        ids, added = [str(next(self._ids)) for _ in job.inputs], []
        try:
            for rid, inp, params in zip(ids, job.inputs, job.params):
                added.append(engine.add_request(rid, inp, params))  # vLLM's internal id, which abort_request takes
        except Exception as e:  # noqa: BLE001  the error goes to the caller's future
            engine.abort_request(added, internal=True)
            job.future.set_exception(_too_long(e) if isinstance(e, VLLMValidationError) else e)
            return
        running.update((rid, (job, i)) for i, rid in enumerate(ids))

    def _prepare(self, job: "_Job") -> bool:
        """Renders a job's prompts and runs vLLM's input processing; False if the job is already answered."""
        from vllm import SamplingParams
        from vllm.exceptions import VLLMValidationError
        from vllm.sampling_params import RequestOutputKind

        try:
            messages, items = job.messages, job.items
            if len(items) - 1 > self.max_context_audios:
                raise ValueError(f"at most {self.max_context_audios} audios before the last")
            if not job.questions:
                job.future.set_result([])
                return False
            # render() catches this in the first question; the others are tokenized on their own.
            if any(self.processor.audio_token in question_text(q) for q in job.questions):
                raise ValueError(f"a question can't contain the audio token {self.processor.audio_token}")
            flat = [it for audio_items in items for it in audio_items]
            prompt = {
                "prompt": render(
                    self.processor, messages, job.questions[0], audio_items=[len(i) for i in items], span=self.span
                ),
                "multi_modal_data": {"audio": [(a, SAMPLE_RATE) for a, _ in flat]},
                "multi_modal_uuids": {"audio": [u for _, u in flat]},
            }
            (first,) = self.llm._preprocess_cmpl([prompt])
            job.inputs = self._swap_questions(first, job.questions) or [
                first,
                *self.llm._preprocess_cmpl(
                    [
                        {**prompt, "prompt": render(self.processor, messages, q, [len(i) for i in items], self.span)}
                        for q in job.questions[1:]
                    ]
                ),
            ]
            remap = getattr(self, "_option_remap", None)
            for q in job.questions:
                q_ids = option_token_ids(self.processor.tokenizer, len(q.options))
                if remap is not None:
                    q_ids = [remap[i] for i in q_ids]
                # Only logprobs are read, so skip detokenizing.
                job.params.append(
                    SamplingParams(
                        max_tokens=1,
                        temperature=0.0,
                        logprob_token_ids=q_ids,
                        detokenize=False,
                        output_kind=RequestOutputKind.FINAL_ONLY,
                    )
                )
                job.option_ids.append(q_ids)
        except VLLMValidationError as e:
            job.future.set_exception(_too_long(e))
            return False
        except Exception as e:  # noqa: BLE001  the error goes to the caller's future
            job.future.set_exception(e)
            return False
        job.logprobs = [None] * len(job.inputs)
        return True

    def _swap_questions(self, first: dict, questions: list[Question]) -> list[dict] | None:
        """Every question's prompt from the first's processed one, by swapping the question turn's tokens.

        The conversation and its audio are rendered and processed once rather than once per question. None if the
        first prompt doesn't end with its question's turn as rendered alone.
        """
        if len(questions) == 1:
            return [first]
        tails = [self._question_tokens(q) for q in questions]
        ids = first["prompt_token_ids"]
        if ids[-len(tails[0]) :] != tails[0]:
            return None
        head = ids[: -len(tails[0])]
        shared = {k: v for k, v in first.items() if k not in ("prompt", "prompt_token_offsets")}
        return [first, *({**shared, "prompt_token_ids": head + tail} for tail in tails[1:])]

    def _question_tokens(self, q: Question) -> list[int]:
        """The question's turn and the answer prompt after it, as they end every prompt."""
        text = self.processor.apply_chat_template(
            [{"role": "system", "content": question_text(q)}], tokenize=False, add_generation_prompt=True
        )
        bos = self.processor.tokenizer.bos_token
        if bos and text.startswith(bos):  # Gemma's template opens every conversation with it, not every turn
            text = text[len(bos) :]
        return self.processor.tokenizer.encode(text, add_special_tokens=False)


def _too_long(e: Exception) -> ValueError:  # VLLMValidationError isn't a ValueError, so the server would answer 500
    return ValueError(f"the conversation is too long; shorten the audio or the text: {e}")


@dataclass
class _Job:
    """One call's questions: each becomes a vLLM request, and the future gets the answers once all finish."""

    messages: list[Message]
    items: list[list[Item]]
    questions: list[Question]
    future: Future = field(default_factory=Future)
    inputs: list = field(default_factory=list)  # each question's prompt, processed by vLLM
    params: list = field(default_factory=list)
    option_ids: list[list[int]] = field(default_factory=list)
    logprobs: list = field(default_factory=list)  # each question's logprobs, None until it finishes

    def answers(self) -> list[dict[str, float]]:
        return [
            probs_from_logprobs(q, np.array([lp[i].logprob for i in ids]))
            for q, ids, lp in zip(self.questions, self.option_ids, self.logprobs)
        ]


_STREAM_PLACEHOLDER = np.zeros(0, np.float32)
