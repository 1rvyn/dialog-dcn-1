"""Ask Dialog-DCN-1 questions about recorded audio with plain Hugging Face transformers.

python -m dialog_dcn.hf --audio examples/testdata/booking-reference.wav \
    --question "Has the caller finished their turn?" \
    --option "The caller has finished; the agent should respond." \
    --option "The caller is still speaking or will continue." \
    --option "Nothing for the agent to respond to."
"""

import argparse
import json

import numpy as np
import torch
import transformers
from transformers import AutoProcessor, BatchFeature

from dialog_dcn import MODEL, features
from dialog_dcn.audio import SAMPLE_RATE, load_audio
from dialog_dcn.models import FAMILIES, family
from dialog_dcn.prompt import Message, Question, option_token_ids, probs_from_logprobs, render


class HFModel:
    def __init__(self, path: str = MODEL, device: str = "cuda", dtype: torch.dtype = torch.bfloat16):
        self.family = fam = family(path)
        if fam.whisper:
            features.install(margin=0)
        self.processor = AutoProcessor.from_pretrained(path)
        model_class = getattr(transformers, fam.hf_class)
        self.model = model_class.from_pretrained(path, dtype=dtype).to(device).eval()
        self.device = device

    def prompt(self, messages: list[Message], question: Question) -> str:
        """The prompt text the chat template makes for this conversation and question."""
        return render(self.processor, messages, question)

    @torch.inference_mode()
    def ask(self, messages: list[Message], question: Question) -> dict[str, float]:
        """Probability of each option, from one forward pass over the prompt."""
        text = self.prompt(messages, question)
        audios = [m.audio for m in messages if m.audio is not None]
        if self.family is FAMILIES["qwen3_asr"]:
            inputs = self._qwen3_asr_inputs(text, audios)
        else:
            inputs = self.processor(
                text=text,
                audio=audios,
                sampling_rate=SAMPLE_RATE,
                return_tensors="pt",
                text_kwargs={"add_special_tokens": False},  # the chat template writes them
                audio_kwargs={"truncation": False},
            )
        logits = self.model(**inputs.to(self.device)).logits[0, -1].float()
        ids = option_token_ids(self.processor.tokenizer, len(question.options))
        return probs_from_logprobs(question, torch.log_softmax(logits, -1)[ids].cpu().numpy())

    def _qwen3_asr_inputs(self, text: str, audios: list[np.ndarray]) -> BatchFeature:
        """The 1.7B's inputs. Its processor takes one audio per text, so the audio tokens are expanded here."""
        audios = [np.pad(a, (0, max(self.family.min_clip_samples - len(a), 0))) for a in audios]
        audio = self.processor.feature_extractor(audios, sampling_rate=SAMPLE_RATE, return_tensors="pt")
        token = self.processor.audio_token
        parts = text.split(token)
        frames = audio["attention_mask"].sum(-1).tolist()
        text = parts[0] + "".join(token * qwen3_asr_audio_tokens(f) + p for f, p in zip(frames, parts[1:], strict=True))
        return BatchFeature(
            {
                **self.processor.tokenizer(text, add_special_tokens=False, return_tensors="pt"),
                # The model doesn't cast its audio features to the weights' dtype itself.
                "input_features": audio["input_features"].to(self.model.dtype),
                "input_features_mask": audio["attention_mask"],
            }
        )


def qwen3_asr_audio_tokens(frames: int) -> int:
    """Qwen3-ASR's audio tokens for one clip: 13 per 100-frame block, then three stride-2 convolutions on the rest."""
    blocks, rest = divmod(frames, 100)
    for _ in range(3):
        rest = (rest - 1) // 2 + 1 if rest else 0
    return 13 * blocks + rest


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=MODEL, help="checkpoint folder or Hugging Face repo id (default: %(default)s)")
    p.add_argument("--audio", required=True)
    p.add_argument("--question", required=True)
    p.add_argument("--option", action="append", required=True, help="repeat once per option")
    p.add_argument("--system", default="", help="optional system prompt, e.g. what the agent is doing")
    args = p.parse_args()
    model = HFModel(args.model)
    messages = [Message("system", args.system)] if args.system else []
    messages.append(Message("user", audio=load_audio(args.audio)))
    print(json.dumps(model.ask(messages, Question(args.question, args.option)), indent=2))


if __name__ == "__main__":
    main()
