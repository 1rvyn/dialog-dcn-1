"""HTTP and WebSocket server for Dialog-DCN-1 on vLLM.

python -m dialog_dcn.server --port 8000

A conversation is a list of messages {"role": "system" | "user" | "assistant", "text", "audio"}, where "audio" is a
base64 audio file (user messages only). The questions are about the last audio.

POST /v1/ask        {"messages": [...], "questions": [{"id", "text", "options"}]}
                    -> {"answers": [{"id", "probs": {option: p}, "answer": option}]}
WS   /v1/stream     send {"type": "start", "messages": [...], "questions": [...], "interval_ms": 100}, then binary
                    frames of 16 kHz mono 16-bit little-endian PCM. The streamed audio is a user message after the
                    messages. The server answers every interval_ms while new audio arrives:
                    {"type": "answers", "audio_seconds", "latency_ms", "answers": [...]}.
                    Send {"type": "questions", "questions": [...]} or {"type": "messages", "messages": [...]} to change
                    the questions or the conversation before the streamed audio.
"""

import argparse
import asyncio
import base64
import io
import json
import logging
import time
from pathlib import Path

import soundfile as sf
import uvicorn
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect

from dialog_dcn import MODEL_W4A16
from dialog_dcn.audio import pcm16_to_float, to_model_audio
from dialog_dcn.engine import Engine
from dialog_dcn.prompt import Message, Question


def _messages(data: list[dict]) -> list[Message]:
    out = []
    for d in data:
        audio = None
        if d.get("audio"):
            wav, sample_rate = sf.read(io.BytesIO(base64.b64decode(d["audio"])), dtype="float32")
            audio = to_model_audio(wav, sample_rate)
        out.append(Message(d["role"], d.get("text", ""), audio))
    return out


def _answers(questions: list[Question], probs: list[dict[str, float]]) -> list[dict]:
    return [{"id": q.id, "probs": p, "answer": max(p, key=p.get)} for q, p in zip(questions, probs)]


def create_app(engine: Engine) -> FastAPI:
    app = FastAPI(title="Dialog-DCN-1")

    @app.post("/v1/ask")
    async def ask(body: dict) -> dict:
        try:
            messages = _messages(body["messages"])
            questions = [Question.from_dict(q) for q in body["questions"]]
            # Split and hash the audio off the event loop, then release the worker while the GPU runs.
            future = await asyncio.to_thread(engine.submit, messages, questions)
            probs = await asyncio.wrap_future(future)
        except (KeyError, ValueError, TypeError, AttributeError, sf.LibsndfileError) as e:
            raise HTTPException(400, str(e)) from e
        return {"answers": _answers(questions, probs)}

    @app.websocket("/v1/stream")
    async def stream(ws: WebSocket) -> None:
        await ws.accept()
        try:
            start = await ws.receive_json()
            questions = [Question.from_dict(q) for q in start["questions"]]
            interval = start.get("interval_ms", 100) / 1000
            st = engine.new_stream(_messages(start.get("messages", [])))
        except (KeyError, ValueError, TypeError, AttributeError, sf.LibsndfileError) as e:
            await ws.send_json({"type": "error", "message": f"bad start message: {e!r}"})
            await ws.close(code=1003)
            return
        new_audio = asyncio.Event()

        async def receive() -> None:
            nonlocal questions
            while True:
                msg = await ws.receive()
                if msg["type"] == "websocket.disconnect":
                    raise WebSocketDisconnect
                if msg.get("bytes"):
                    st.append(pcm16_to_float(msg["bytes"]))
                    new_audio.set()
                elif msg.get("text"):
                    data = json.loads(msg["text"])
                    if data.get("type") == "questions":
                        questions = [Question.from_dict(q) for q in data["questions"]]
                    elif data.get("type") == "messages":
                        try:
                            engine.set_context(st, _messages(data["messages"]))
                        except (KeyError, ValueError, TypeError, AttributeError, sf.LibsndfileError) as e:
                            # The stream carries on with its previous messages.
                            await ws.send_json({"type": "error", "message": f"bad messages: {e!r}"})

        async def answer() -> None:
            while True:
                await new_audio.wait()
                new_audio.clear()
                if not st.ready:
                    # Before MIN_AUDIO, wait for the next audio frame rather than
                    # starting the normal post-answer interval early.
                    continue
                t0 = time.perf_counter()
                qs = questions
                # Snapshot on the event loop, so appends during the engine call can't change the items.
                messages, items = engine.stream_request(st)
                probs = await asyncio.wrap_future(engine.submit_items(messages, items, qs))
                await ws.send_json(
                    {
                        "type": "answers",
                        "audio_seconds": st.total_samples / 16_000,
                        "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
                        "answers": _answers(qs, probs),
                    }
                )
                await asyncio.sleep(max(0.0, interval - (time.perf_counter() - t0)))

        tasks = [asyncio.create_task(receive()), asyncio.create_task(answer())]
        try:
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_EXCEPTION)
            for t in done:
                if not isinstance(t.exception(), WebSocketDisconnect):
                    await ws.send_json({"type": "error", "message": repr(t.exception())})
                    await ws.close(code=1011)
        finally:
            for t in tasks:
                t.cancel()

    return app


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "--model", default=MODEL_W4A16, help="checkpoint folder or Hugging Face repo id (default: %(default)s)"
    )
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--commit_seconds", type=float, help="stream piece size (default: 2 s on the 7B, 8 s on the others)")
    p.add_argument("--max_merge_seconds", type=float, default=32.0, help="largest merged stream item; 0 never merges")
    p.add_argument(
        "--max_audio_seconds", type=float, default=600.0, help="all the audio in one request: every clip and the stream"
    )
    p.add_argument("--max_text_tokens", type=int, default=8192, help="room for every message's text and the question")
    p.add_argument("--gpu_memory_utilization", type=float, default=0.85)
    p.add_argument("--max_num_batched_tokens", type=int, help="vLLM token budget per step; lower uses less VRAM")
    p.add_argument("--warmup_request", help="JSON request with messages/questions to execute before serving")
    args = p.parse_args()
    engine_kwargs = {}
    if args.max_num_batched_tokens is not None:
        engine_kwargs["max_num_batched_tokens"] = args.max_num_batched_tokens
    engine = Engine(
        args.model,
        commit_seconds=args.commit_seconds,
        max_merge_seconds=args.max_merge_seconds,
        max_audio_seconds=args.max_audio_seconds,
        max_text_tokens=args.max_text_tokens,
        gpu_memory_utilization=args.gpu_memory_utilization,
        **engine_kwargs,
    )
    if args.warmup_request:
        request = json.loads(Path(args.warmup_request).read_text())
        # Same wire format as /v1/ask. Use representative audio and question/option counts.
        questions = [Question.from_dict(q) for q in request["questions"]]
        start = time.perf_counter()
        engine.ask(_messages(request["messages"]), questions)
        logging.getLogger(__name__).warning(
            "Application warmup completed in %.1f ms", (time.perf_counter() - start) * 1000
        )
    app = create_app(engine)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
