"""Model registry and loading."""

from __future__ import annotations

from dataclasses import dataclass

import torch

# short name -> Hugging Face id. Gated models need the licence accepted and an HF token.
REGISTRY: dict[str, dict] = {
    # Stage A: the three small models (E1, E2)
    "qwen3-0.6b": {"hf_id": "Qwen/Qwen3-0.6B-Base", "family": "qwen", "stage": "A"},
    "gemma3-1b": {"hf_id": "google/gemma-3-1b-pt", "family": "gemma", "stage": "A", "gated": True},
    "llama3.2-3b": {"hf_id": "meta-llama/Llama-3.2-3B", "family": "llama", "stage": "A", "gated": True},
    # Stage B: the five that join in E4
    "qwen2.5-7b": {"hf_id": "Qwen/Qwen2.5-7B", "family": "qwen", "stage": "B"},
    "mistral-7b": {"hf_id": "mistralai/Mistral-7B-v0.3", "family": "mistral", "stage": "B", "gated": True},
    "gemma2-9b": {"hf_id": "google/gemma-2-9b", "family": "gemma", "stage": "B", "gated": True},
    "llama3.1-8b": {"hf_id": "meta-llama/Llama-3.1-8B", "family": "llama", "stage": "B", "gated": True},
    "olmo2-7b": {"hf_id": "allenai/OLMo-2-1124-7B", "family": "olmo", "stage": "B"},
    # Spare, not used in the reported runs
    "gemma2-2b": {"hf_id": "google/gemma-2-2b", "family": "gemma", "stage": "A", "gated": True},
    # Ungated small models, smoke tests only
    "smollm2-360m": {"hf_id": "HuggingFaceTB/SmolLM2-360M", "family": "smollm", "stage": "smoke"},
    "qwen2.5-0.5b": {"hf_id": "Qwen/Qwen2.5-0.5B", "family": "qwen", "stage": "smoke"},
    "gpt2": {"hf_id": "openai-community/gpt2", "family": "gpt2", "stage": "smoke"},
}  # fmt: skip

_LAYER_PATHS = ("model.layers", "transformer.h", "gpt_neox.layers")


@dataclass
class LM:
    name: str
    model: torch.nn.Module
    tok: object
    device: str

    @property
    def layers(self) -> torch.nn.ModuleList:
        """The residual blocks. 'Layer l' (1-based) everywhere means the output of layers[l-1],
        which is hidden_states[l] in the Hugging Face convention."""
        for path in _LAYER_PATHS:
            obj = self.model
            try:
                for part in path.split("."):
                    obj = getattr(obj, part)
                return obj
            except AttributeError:
                continue
        raise ValueError(f"don't know where the blocks live in {type(self.model).__name__}")

    @property
    def n_layers(self) -> int:
        return len(self.layers)

    @property
    def bos(self) -> str:
        """Text to put before every prompt so no real token sits at position 0. Models whose
        tokenizer adds no BOS (Qwen, GPT-2) otherwise give the first token an anomalous,
        very high-norm residual, which would corrupt keys for subject-first prompts."""
        ids = self.tok("a")["input_ids"]
        if self.tok.bos_token_id is not None and ids[0] == self.tok.bos_token_id:
            return ""
        return self.tok.bos_token or self.tok.eos_token


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_lm(name: str, device: str | None = None) -> LM:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    hf_id = REGISTRY[name]["hf_id"] if name in REGISTRY else name
    device = device or pick_device()
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(hf_id)
    tok.padding_side = "left"  # so the last position is always the prediction position
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(hf_id, dtype=dtype).to(device).eval()
    return LM(name, model, tok, device)
