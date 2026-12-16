"""vLLM patches for the 30B (Qwen3-Omni) and the 1.7B (Qwen3-ASR), whose audio encoders have the same architecture.

install() lets the 30B take a recording as several audio items, like the 7B:

- vLLM's Qwen3-Omni processor recounts each item's frames from its sample count, which counts the margins the
  server adds (features.py). The Qwen2.5-Omni processor's count, from the feature extractor's attention mask, is
  the right one.
- Its M-RoPE positions assume an end-of-audio token after every item, so consecutive items in one span fail. Audio
  and text positions are both plain sequential, so a prompt with only audio gets 0, 1, 2, ... on every axis.

The 1.7B needs neither: its vLLM processor counts each item's frames from the feature extractor's mask, and it places
each item's positions from where the item starts. Both models need pad_conv_blocks().
"""

import numpy as np
import torch


def install() -> None:
    from vllm.model_executor.models import qwen2_5_omni_thinker, qwen3_omni_moe_thinker

    processor = qwen3_omni_moe_thinker.Qwen3OmniMoeThinkerMultiModalProcessor
    processor._postprocess_hf_mm_data = (
        qwen2_5_omni_thinker.Qwen2_5OmniThinkerMultiModalProcessor._postprocess_hf_mm_data
    )

    model = qwen3_omni_moe_thinker.Qwen3OmniMoeThinkerForConditionalGeneration
    upstream = model.get_mrope_input_positions

    def get_mrope_input_positions(self, input_tokens: list[int], mm_features: list) -> tuple[torch.Tensor, int]:
        if any(f.modality != "audio" for f in mm_features):
            return upstream(self, input_tokens, mm_features)
        n = len(input_tokens)
        return torch.from_numpy(np.broadcast_to(np.arange(n), (3, n)).copy()), 0

    model.get_mrope_input_positions = get_mrope_input_positions


_MAX_CONV_CHUNKSIZE = 32  # keeps conv2d1+gelu peak under ~285 MiB on full 2048-token encoder batches


def pad_conv_blocks() -> None:
    """Pad every 1 s conv block of the audio encoder to the full second, so an item's tokens don't depend on its batch.

    vLLM pads a batch's blocks to its longest one, so a batch of items all under 1 s (a short clip, or a stream's open
    audio encoded on its own after a commit) gets narrower padding. The edge frames' convolutions read the padding, so
    their tokens change. One all-zero 1 s item added to every batch sets the width, and its tokens are dropped.

    Also caps ``conv_chunksize`` (default 500) to 32 one-second blocks: vLLM's warmup profiles two 30 s dummy clips
    (~0.31 GiB transient peak), whereas a full 2048-token (~155 s) batch hits ~0.90 GiB unchunked in conv2d1+gelu and
    OOMs under an extensible KV cache when memory is tight.
    """
    from vllm.model_executor.models import qwen3_omni_moe_thinker

    encoder = qwen3_omni_moe_thinker.Qwen3OmniMoeAudioEncoder
    upstream = encoder.forward

    def forward(self, input_features: torch.Tensor, feature_lens: torch.Tensor, aftercnn_lens: torch.Tensor):
        if getattr(self, "conv_chunksize", 0) > _MAX_CONV_CHUNKSIZE:
            self.conv_chunksize = _MAX_CONV_CHUNKSIZE
        block = 2 * self.n_window
        tokens = int(self._get_cnn_output_lengths(torch.tensor(block)))
        out = upstream(
            self,
            torch.cat([input_features, input_features.new_zeros(input_features.shape[0], block)], dim=1),
            torch.cat([feature_lens, feature_lens.new_full((1,), block)]),
            torch.cat([aftercnn_lens, aftercnn_lens.new_full((1,), tokens)]),
        )
        return out[:-tokens]

    encoder.forward = forward
