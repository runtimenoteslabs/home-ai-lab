#!/usr/bin/env python3
"""make_q4_dflash (5 Dec 2026): overlay of the qwen4 image's models/qwen4_exp/nvidia/model.py so Qwen 4 can feed a DFlash2
drafter (RadixArk/Qwen4-35B-A3B-Dflash2) in vLLM. The image has the DFlash2 speculator and drafter class, but the Qwen 4
model never captures auxiliary hidden states, so `--speculative-config '{"method":"dflash",...}'` has nothing to read.

Capture semantics follow SGLang's Qwen 4 port (sgl-project/sglang PR 55182 @ b69214f35e, which RadixArk's drafter card
names as its serving engine): for dflash_config.target_layer_ids [19, 23, 27, 31, 35] it captures layers 20, 24, 28, 32,
36 (layer_id + 1) at their attention input, i.e. the hyper-connection read of the 4 residual streams (one 2048-wide
tensor; the drafter's fc.weight is [2048, 5 x 2048]). vLLM's get_eagle3_aux_layers_from_config already adds the + 1 for
DFlash, and in vLLM's Qwen 4 the same tensor is `block_input`, the output of attn_hc.mix / combine_and_mix.

Changes (all inert unless aux layers are set, i.e. unless a DFlash/EAGLE3 drafter is configured):
  1. Qwen4ExpDecoderLayer.forward: keyword `aux_capture` (list or None); appends a copy of block_input.
  2. Qwen4ExpModel: `aux_hidden_state_layers = ()`; the layer loop passes the list for those layers and forward returns
     (hidden_states, aux_hidden_states) when any were captured.
  3. Qwen4ExpForConditionalGeneration: set_aux_hidden_state_layers / get_eagle3_*_aux_hidden_state_layers that write to
     language_model.model (its forward already passes the language model's return value through).
Refuses any input but the stock file.
  python3 -I make_q4_dflash.py model.stock.py model.py
"""
import hashlib
import sys

STOCK_SHA = "7231086ca7f183da3806f30ffc9eb4f9e697c81e6471c206a715fcd2dd8a18cb"

EDITS = [
    (  # 1a: layer signature
        "        query_start_loc: torch.Tensor | None,\n"
        "        ngram_context: torch.Tensor | None,\n"
        "    ) -> tuple[torch.Tensor, BlockOutput, torch.Tensor]:\n",
        "        query_start_loc: torch.Tensor | None,\n"
        "        ngram_context: torch.Tensor | None,\n"
        "        aux_capture: list | None = None,\n"
        "    ) -> tuple[torch.Tensor, BlockOutput, torch.Tensor]:\n",
    ),
    (  # 1b: capture the attention input (after the HC-SP gather, so it covers all tokens)
        "            block_input = sp_all_gather(block_input)[: positions.shape[-1]]\n"
        "        if self.layer_type == \"linear_attention\":\n",
        "            block_input = sp_all_gather(block_input)[: positions.shape[-1]]\n"
        "        if aux_capture is not None:\n"
        "            # ailab: DFlash aux hidden state = this layer's attention input (SGLang's capture point).\n"
        "            aux_capture.append(block_input.clone())\n"
        "        if self.layer_type == \"linear_attention\":\n",
    ),
    (  # 2a: model attribute
        "class Qwen4ExpModel(nn.Module):\n"
        "    hf_to_vllm_mapper = Qwen3_5Model.hf_to_vllm_mapper | _EXTRA_WEIGHTS_MAPPER\n",
        "class Qwen4ExpModel(nn.Module):\n"
        "    hf_to_vllm_mapper = Qwen3_5Model.hf_to_vllm_mapper | _EXTRA_WEIGHTS_MAPPER\n"
        "    # ailab: layers whose attention input is captured for a DFlash/EAGLE3 drafter (vLLM ids: entry to layer L).\n"
        "    aux_hidden_state_layers: tuple[int, ...] = ()\n",
    ),
    (  # 2b: list for the loop
        "        full_num_tokens = positions.shape[-1]\n"
        "        block_output = None\n",
        "        full_num_tokens = positions.shape[-1]\n"
        "        aux_hidden_states: list[torch.Tensor] = []\n"
        "        block_output = None\n",
    ),
    (  # 2c: pass it to the capture layers
        "                query_start_loc=query_start_loc,\n"
        "                ngram_context=ngram_context,\n"
        "            )\n"
        "            if deepstack_input_embeds is not None and layer_idx < len(\n",
        "                query_start_loc=query_start_loc,\n"
        "                ngram_context=ngram_context,\n"
        "                aux_capture=(\n"
        "                    aux_hidden_states\n"
        "                    if layer_idx in self.aux_hidden_state_layers\n"
        "                    else None\n"
        "                ),\n"
        "            )\n"
        "            if deepstack_input_embeds is not None and layer_idx < len(\n",
    ),
    (  # 2d: return them
        "            self._mtp_hidden_buffer[:num_tokens].copy_(multi_hidden)\n"
        "        return sample_hidden_states\n",
        "            self._mtp_hidden_buffer[:num_tokens].copy_(multi_hidden)\n"
        "        if aux_hidden_states:\n"
        "            return sample_hidden_states, aux_hidden_states\n"
        "        return sample_hidden_states\n",
    ),
    (  # 3: the served class (architecture Qwen4MoeForConditionalGeneration)
        "    @staticmethod\n"
        "    def get_model_state_cls():\n"
        "        from .model_state import Qwen4ExpModelState\n"
        "\n"
        "        return Qwen4ExpModelState\n"
        "\n"
        "    def __init__(self, *, vllm_config: VllmConfig, prefix: str = \"model\") -> None:\n",
        "    @staticmethod\n"
        "    def get_model_state_cls():\n"
        "        from .model_state import Qwen4ExpModelState\n"
        "\n"
        "        return Qwen4ExpModelState\n"
        "\n"
        "    # ailab: DFlash/EAGLE3 aux hidden states come from the Qwen4Exp language model.\n"
        "    def set_aux_hidden_state_layers(self, layers: tuple[int, ...]) -> None:\n"
        "        self.language_model.model.aux_hidden_state_layers = tuple(layers)\n"
        "\n"
        "    def get_eagle3_default_aux_hidden_state_layers(self) -> tuple[int, ...]:\n"
        "        num_layers = len(self.language_model.model.layers)\n"
        "        return (2, num_layers // 2, num_layers - 3)\n"
        "\n"
        "    def get_eagle3_aux_hidden_state_layers(self) -> tuple[int, ...]:\n"
        "        return self.get_eagle3_default_aux_hidden_state_layers()\n"
        "\n"
        "    def __init__(self, *, vllm_config: VllmConfig, prefix: str = \"model\") -> None:\n",
    ),
]


def main():
    src, dst = sys.argv[1], sys.argv[2]
    data = open(src, "rb").read()
    got = hashlib.sha256(data).hexdigest()
    if got != STOCK_SHA:
        sys.exit(f"make_q4_dflash: {src} sha256 {got} is not the image's stock file ({STOCK_SHA})")
    text = data.decode()
    for old, new in EDITS:
        if text.count(old) != 1:
            sys.exit(f"make_q4_dflash: anchor not found exactly once: {old[:70]!r}")
        text = text.replace(old, new)
    open(dst, "w").write(text)
    print("out", dst, hashlib.sha256(text.encode()).hexdigest())


if __name__ == "__main__":
    main()
