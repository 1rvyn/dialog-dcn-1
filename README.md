<a href="https://poly.ai/dialog-dcn-1"><img src="assets/header.png" alt="Dialog-DCN-1: open-source audio decision model, built for streaming" width="100%"></a>

[![Tests](https://github.com/PolyAI-LDN/dialog-dcn-1/actions/workflows/tests.yml/badge.svg)](https://github.com/PolyAI-LDN/dialog-dcn-1/actions/workflows/tests.yml)
[![Licence: Apache 2.0](https://img.shields.io/badge/licence-Apache--2.0-blue)](LICENSE)
[![Weights on Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20weights-Dialog--DCN--1-yellow)](https://huggingface.co/collections/PolyAI/dialog-dcn-1-6b17202d7673b011a1c72912)
[![EARS-bench on Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20benchmark-EARS--bench-yellow)](https://huggingface.co/datasets/PolyAI/EARS-bench)
[![Model page](https://img.shields.io/badge/model%20page-poly.ai%2Fdialog--dcn--1-d9ee50)](https://poly.ai/dialog-dcn-1)

Dialog-DCN-1 is PolyAI's family of open-source audio decision models, built for streaming. They answer multiple-choice questions about the audio as it arrives, updating their decisions about 10 times a second. You can use them to make decisions as a live call streams in, or ask questions about the finished recording.

See the [model page](https://poly.ai/dialog-dcn-1) for live demos, results and hardware figures.

## Model sizes

Dialog-DCN-1 comes in four sizes, built on Qwen3-ASR-1.7B, Gemma 4 E4B, Qwen2.5-Omni-7B and Qwen3-Omni-30B-A3B. They
range from the 1.7B, which answers a live stream in under 50 ms, to the 30B-A3B, our most accurate. Pick the one that
fits your latency and GPU budget, for live calls or offline analysis. Each has bf16 weights, and all but the 1.7B also
have 4-bit weights (W4A16).

| Model | bf16 | 4-bit | bf16 download | 4-bit download |
| --- | --- | --- | --- | --- |
| 7B | `PolyAI/Dialog-DCN-1-7B` | `PolyAI/Dialog-DCN-1-7B-W4A16` | 16.6 GiB | 7.9 GiB |
| 30B-A3B, a mixture of experts with 3B active | `PolyAI/Dialog-DCN-1-30B-A3B` | `PolyAI/Dialog-DCN-1-30B-A3B-W4A16` | 59.1 GiB | 19.1 GiB |
| E4B | `PolyAI/Dialog-DCN-1-E4B` | `PolyAI/Dialog-DCN-1-E4B-W4A16` | 16.1 GiB | 9.5 GiB |
| 1.7B | `PolyAI/Dialog-DCN-1-1.7B` | — | 3.8 GiB | — |


It's best to run the 4-bit weights on vLLM: they take far less GPU memory and maintain the original accuracy. Note: the 4-bit weights save memory only on vLLM. The Hugging Face transformers path unpacks them to bf16, so through `HFModel` each size needs as much GPU memory as its bf16 weights.

## Performance

Accuracy on each benchmark. Overall is the mean of the five.

| Model | Overall | EARS-bench | AudioDecisionBench | MMAU | MMSU | MMAR |
| --- | --- | --- | --- | --- | --- | --- |
| Dialog-DCN-1-30B-A3B | 0.786 | 0.911 | 0.817 | 0.727 | 0.814 | 0.662 |
| Dialog-DCN-1-7B | 0.754 | 0.890 | 0.813 | 0.695 | 0.760 | 0.614 |
| Dialog-DCN-1-E4B | 0.669 | 0.877 | 0.769 | 0.569 | 0.671 | 0.457 |
| Dialog-DCN-1-1.7B | 0.711 | 0.881 | 0.784 | 0.642 | 0.693 | 0.556 |

[EARS-bench](https://huggingface.co/datasets/PolyAI/EARS-bench) (Every Answer Requires Sound) is PolyAI's audio
decision benchmark: 15,218 multiple-choice questions about phone calls, meetings, music and other sounds, in 38 sets.
The sets fall into five tracks: conversation dynamics, speakers, delivery, sound and signal, and spoken content. See the [EARS-bench leaderboard](https://polyai-ldn.github.io/EARS-bench/) for the full comparison with
other models.

AudioDecisionBench is scored on its 1,989 public questions, and MMAU on its 1,000-question test-mini set. See the
[model page](https://poly.ai/dialog-dcn-1#headline) for comparisons with other models on all five benchmarks.

## Quick start

Install the code with [uv](https://docs.astral.sh/uv/):

```
git clone https://github.com/PolyAI-LDN/dialog-dcn-1
cd dialog-dcn-1
uv sync
```

The model reads a conversation and answers a question about its last audio. The conversation is a list of messages:
system prompts, the agent's turns as text, and user turns with audio. In Python, with Hugging Face transformers:

```python
from dialog_dcn import Message, Question, load_audio
from dialog_dcn.hf import HFModel

model = HFModel()  # downloads PolyAI/Dialog-DCN-1-7B from Hugging Face
messages = [
    Message("system", "You answer the phone for a hotel. Booking references are 6 characters, letters and digits."),
    Message("assistant", "Could I have your booking reference, please?"),
    Message("user", audio=load_audio("examples/testdata/booking-reference.wav")),
]
question = Question("Has the caller finished reading out their booking reference?", ["Yes.", "No."])
print(model.ask(messages, question))  # a probability for each option
```

Save it as `quickstart.py` in the repo folder and run `uv run python quickstart.py`. It prints something like
`{'Yes.': 0.89, 'No.': 0.11}`. This runs the 7B in bf16, which takes about 18 GB of GPU memory, and the first run
downloads about 18 GB of weights.

`model.prompt(messages, question)` shows the prompt made by the checkpoint's chat template.

For more examples see [`examples/`](examples) folder, including asking several questions about one recording, streaming a call to the server, and putting voice samples earlier in the conversation.

## Streaming live audio

To stream live audio, start the server, which runs the model on vLLM:

```
uv run --extra server python -m dialog_dcn.server --port 8000
```

By default the server runs the 7B with 4-bit weights, `PolyAI/Dialog-DCN-1-7B-W4A16`. It downloads about 8 GB and
runs in about 8 GB of GPU memory, so one small GPU is enough. vLLM takes 85% of the GPU's memory unless you set
`--gpu_memory_utilization`, for example to 0.3 on a 40 GB GPU.

`POST /v1/ask` answers questions about recorded audio. `/v1/stream` is a WebSocket: send the conversation so far and
the questions, then 16 kHz 16-bit PCM audio, and it sends back answers about 10 times a second as the audio arrives.
[`dialog_dcn/client.py`](dialog_dcn/client.py) is a small Python client for both, and the server docstring in
[`dialog_dcn/server.py`](dialog_dcn/server.py) describes the messages.
[`examples/streaming_questions.py`](examples/streaming_questions.py) streams a recording to the server.

The server processes each stretch of a stream's audio once, so an update takes about the same time however long the
stream has run. On an A100, asking four questions after each 100 ms of a call streaming in real time, the median
update takes 85 ms on the 7B and 30B-A3B and 180 ms on the E4B with their 4-bit weights, and 46 ms on the 1.7B in
bf16. The [model page](https://poly.ai/dialog-dcn-1#run) has figures for other GPUs.

Streams share the GPU: updates that arrive together run in one batch. On an A100, the 7B keeps the median update
at 110 ms with two streams and 180 ms with four. To serve many users at once, we recommend running a separate vLLM
server and tuning it for that load.

A request can carry 10 minutes of audio, split across clips however you like. A stream hears its most recent audio,
up to whatever the earlier clips leave of those 10 minutes. To allow more, set `--max_audio_seconds`.

The model answers a stream's questions about all the audio the stream has heard. If the caller turns their music off,
"Is there music in the background?" can still get "Yes." a minute later, because there was music earlier in the call.
To ask about the present moment, say so in the question: "Is music playing now?" or "Was there music in the last 2
seconds?"

On Qwen2.5-Omni with Transformers >=5.22.2, audio-window metadata is reused across encoder layers while FlashAttention
keeps its existing path; streams start their first decision once 0.1 s of audio arrives, then follow the requested interval.
Optionally pass `--warmup_request request.json`, using a representative `POST /v1/ask` body, to initialize the decision
path before the server starts listening.

## What you can ask it

You write each question in your own words. These are some of the kinds of question it was trained on.

- Turn-taking: whether a speaker has finished, is pausing or is mid-sentence, and how long the gap before a reply is
- Backchannels, barge-ins, background speech and echo
- Who a speaker is addressing
- Speaker counting, diarization and speaker identification from voice samples
- Who said what, and the order of turns and events
- Whether a word or phrase was said, and whether a transcript is correct
- Spelled letters and digits, such as codes, numbers and names
- Emotion, stress and intonation, speaking rate, pitch and loudness
- Comparing two clips
- Language identification and multilingual speech
- Errors and glitches in synthetic speech
- Telephony tones: keypad tones, ringback, busy tones and beeps
- Sounds, changes in sound, and music
- Questions that need reasoning about what was said

The [model page](https://poly.ai/dialog-dcn-1) has live demos of some of them.


## Licence

The code in this repository and the model weights on Hugging Face are licensed under Apache 2.0. The code's licence is
in [`LICENSE`](LICENSE). Each model repository has the same `LICENSE`, and a `NOTICE` naming the base model it was
built from. EARS-bench's data is under CC BY-NC 4.0, and its scorer under Apache 2.0.

## Community

Tell us what you build on our [Discord](https://discord.gg/wvyMKEpjkX).
