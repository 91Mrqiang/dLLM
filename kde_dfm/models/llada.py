"""Adapter for LLaDA-8B-Instruct masked diffusion post-training (4-bit NF4 QLoRA).

Supports:
  - 4-bit NF4 quantization + PEFT LoRA (r=128, alpha=64, dropout=0.05 by default)
  - Semi-autoregressive block-wise masked diffusion sampling (matching d1/PACT/LLaDA)
  - Forward logit scoring at arbitrary masked positions
  - Zero-extra-VRAM reference scoring via ``model.disable_adapter()``
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Protocol, Sequence


DEFAULT_LLADA_MASK_TOKEN_ID = 126336
DEFAULT_LORA_TARGET_MODULES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


@dataclass(frozen=True)
class LLaDAConfig:
    name_or_path: str = "GSAI-ML/LLaDA-8B-Instruct"
    quantization: str = "nf4"
    lora_enabled: bool = True
    lora_r: int = 128
    lora_alpha: int = 64
    lora_dropout: float = 0.05
    lora_target_modules: tuple[str, ...] = DEFAULT_LORA_TARGET_MODULES
    mask_token_id: int = DEFAULT_LLADA_MASK_TOKEN_ID
    torch_dtype: str = "bfloat16"
    device: str = "cuda"


@dataclass
class GenerationRecord:
    prompt_id: str
    sample_id: int
    token_ids: list[int]
    shared_visible_mask: list[bool]
    reward: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


class DiffusionModelAdapter(Protocol):
    mask_token_id: int

    def load(self) -> None:
        ...

    def generate_with_record(
        self, prompts: Sequence[str], group_size: int, **kwargs
    ) -> list[GenerationRecord]:
        ...

    def score_tokens(self, token_ids, masked_positions=None):
        ...

    def decode(self, token_ids: Sequence[int]) -> str:
        ...

    def trainable_parameters(self):
        ...

    def save_pretrained(self, output_dir: str | Path) -> None:
        ...


def _add_gumbel_noise(logits, temperature: float):
    import torch

    if temperature <= 0.0:
        return logits
    # In-place float32 Gumbel-Max: argmax(logits / T - log(Exp(1)))
    # Allocates only ONE [B, L, V] float32 buffer instead of 5-6 out-of-place copies.
    noise = torch.empty(logits.shape, dtype=torch.float32, device=logits.device)
    noise.exponential_().clamp_min_(1e-12).log_().neg_()
    noise.add_(logits, alpha=1.0 / float(temperature))
    return noise


def _gather_selected_probs(logits, x0, mask_index, chunk_size: int = 512):
    """Compute softmax probability p(x0) ONLY on masked positions in chunks.

    Avoids materializing a full ``[B, L, V]`` float32 softmax tensor (which would
    cost 6+ GiB for LLaDA-8B or batch_size=32 S-FLM).
    """

    import torch
    import torch.nn.functional as F

    x0_p = torch.zeros(x0.shape, device=logits.device, dtype=torch.float32)
    flat_mask = mask_index.reshape(-1)
    active_idx = torch.nonzero(flat_mask, as_tuple=False).squeeze(-1)
    if active_idx.numel() == 0:
        return x0_p

    flat_logits = logits.reshape(-1, logits.shape[-1])
    flat_x0 = x0.reshape(-1)
    flat_out = x0_p.reshape(-1)

    for start in range(0, active_idx.numel(), chunk_size):
        idx = active_idx[start : start + chunk_size]
        chunk_logits = flat_logits.index_select(0, idx).float()
        chunk_targets = flat_x0.index_select(0, idx)
        # p(target) = exp(-cross_entropy(logits, target)) without materializing full probs
        chunk_nll = F.cross_entropy(chunk_logits, chunk_targets, reduction="none")
        flat_out.index_copy_(0, idx, torch.exp(-chunk_nll))
    return x0_p


def _get_num_transfer_tokens(mask_index, steps: int):
    import torch

    mask_num = mask_index.sum(dim=1, keepdim=True)
    base = mask_num // steps
    remainder = mask_num % steps
    num_transfer = torch.zeros(
        mask_num.size(0), steps, device=mask_index.device, dtype=torch.int64
    ) + base
    for i in range(mask_num.size(0)):
        num_transfer[i, : int(remainder[i].item())] += 1
    return num_transfer


class LLaDAAdapter:
    """Runnable LLaDA-8B-Instruct adapter with 4-bit NF4 QLoRA and block decoding."""

    def __init__(self, config: LLaDAConfig):
        self.config = config
        self.mask_token_id = int(config.mask_token_id)
        self._model = None
        self._tokenizer = None

    @property
    def model(self):
        if self._model is None:
            raise RuntimeError("Call adapter.load() before accessing model")
        return self._model

    @property
    def tokenizer(self):
        if self._tokenizer is None:
            raise RuntimeError("Call adapter.load() before accessing tokenizer")
        return self._tokenizer

    @property
    def device(self):
        return next(self.model.parameters()).device

    def load(self) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer

        dtype_map = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }
        compute_dtype = dtype_map.get(self.config.torch_dtype, torch.bfloat16)

        self._tokenizer = AutoTokenizer.from_pretrained(
            self.config.name_or_path, trust_remote_code=True
        )
        if self._tokenizer.pad_token_id is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token

        load_kwargs: dict[str, Any] = {
            "trust_remote_code": True,
            "torch_dtype": compute_dtype,
        }
        if self.config.quantization == "nf4":
            from transformers import BitsAndBytesConfig

            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=compute_dtype,
            )
            load_kwargs["device_map"] = {"": self.config.device}

        model = AutoModel.from_pretrained(self.config.name_or_path, **load_kwargs)

        if self.config.lora_enabled:
            from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

            if self.config.quantization == "nf4":
                model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
            lora_cfg = LoraConfig(
                r=self.config.lora_r,
                lora_alpha=self.config.lora_alpha,
                lora_dropout=self.config.lora_dropout,
                target_modules=list(self.config.lora_target_modules),
                bias="none",
            )
            model = get_peft_model(model, lora_cfg)
        elif self.config.quantization != "nf4":
            model = model.to(self.config.device)

        self._model = model

    @contextmanager
    def reference_mode(self) -> Iterator[None]:
        """Temporarily disable LoRA adapters to query the frozen base reference policy."""

        raw_model = self.model.module if hasattr(self.model, "module") else self.model
        if hasattr(raw_model, "disable_adapter"):
            with raw_model.disable_adapter():
                yield
        else:
            yield

    def encode_prompt(self, prompt: str) -> list[int]:
        if hasattr(self.tokenizer, "apply_chat_template") and self.tokenizer.chat_template:
            messages = [{"role": "user", "content": prompt}]
            return list(
                self.tokenizer.apply_chat_template(
                    messages, add_generation_prompt=True, tokenize=True
                )
            )
        return list(self.tokenizer.encode(prompt, add_special_tokens=True))

    def decode(self, token_ids: Sequence[int]) -> str:
        filtered = [int(t) for t in token_ids if int(t) != self.mask_token_id]
        return self.tokenizer.decode(filtered, skip_special_tokens=True)

    def generate_with_record(
        self,
        prompts: Sequence[str],
        group_size: int,
        *,
        max_new_tokens: int = 256,
        denoising_steps: int = 128,
        block_length: int = 32,
        temperature: float = 1.0,
        remasking: str = "low_confidence",
        prompt_id: str = "prompt",
    ) -> list[GenerationRecord]:
        """Semi-autoregressive block masked diffusion sampling (LLaDA/d1 protocol)."""

        import torch
        import torch.nn.functional as F

        if len(prompts) != 1:
            raise ValueError("generate_with_record expects a single prompt per call")
        if max_new_tokens % block_length != 0:
            raise ValueError("max_new_tokens must be divisible by block_length")

        num_blocks = max_new_tokens // block_length
        steps_per_block = max(1, denoising_steps // num_blocks)

        prompt_ids = self.encode_prompt(prompts[0])
        prompt_len = len(prompt_ids)
        total_len = prompt_len + max_new_tokens

        was_training = self.model.training
        self.model.eval()
        with torch.no_grad():
            x = torch.full(
                (group_size, total_len),
                self.mask_token_id,
                dtype=torch.long,
                device=self.device,
            )
            x[:, :prompt_len] = torch.tensor(prompt_ids, dtype=torch.long, device=self.device)

            for block_idx in range(num_blocks):
                block_start = prompt_len + block_idx * block_length
                block_end = block_start + block_length
                block_mask = x[:, block_start:block_end] == self.mask_token_id
                num_transfer = _get_num_transfer_tokens(block_mask, steps_per_block)

                for step in range(steps_per_block):
                    mask_index = x == self.mask_token_id
                    outputs = self.model(input_ids=x)
                    logits = outputs.logits if hasattr(outputs, "logits") else outputs

                    logits_with_noise = _add_gumbel_noise(logits, temperature=temperature)
                    x0 = torch.argmax(logits_with_noise, dim=-1)
                    del logits_with_noise

                    if remasking == "low_confidence":
                        x0_p = _gather_selected_probs(logits, x0, mask_index)
                    elif remasking == "random":
                        x0_p = torch.rand(x0.shape, device=x.device, dtype=torch.float32)
                    else:
                        raise ValueError(f"Unsupported remasking strategy: {remasking}")
                    del logits, outputs

                    x0_p[:, block_end:] = -float("inf")
                    x0 = torch.where(mask_index, x0, x)
                    confidence = torch.where(mask_index, x0_p, -float("inf"))

                    transfer_index = torch.zeros_like(x, dtype=torch.bool)
                    for b in range(group_size):
                        k = int(num_transfer[b, step].item())
                        if k > 0:
                            _, select_idx = torch.topk(confidence[b], k=k)
                            transfer_index[b, select_idx] = True
                    x[transfer_index] = x0[transfer_index]

        if was_training:
            self.model.train()

        visible_mask = [True] * prompt_len + [False] * max_new_tokens
        records: list[GenerationRecord] = []
        for sample_id in range(group_size):
            full_ids = x[sample_id].tolist()
            records.append(
                GenerationRecord(
                    prompt_id=prompt_id,
                    sample_id=sample_id,
                    token_ids=full_ids,
                    shared_visible_mask=visible_mask,
                    metadata={
                        "prompt_length": prompt_len,
                        "response_token_ids": full_ids[prompt_len:],
                    },
                )
            )
        return records

    def score_tokens(self, token_ids, masked_positions=None):
        """Run a forward pass and return logits ``[L, V]`` (or ``[B, L, V]``)."""

        import torch

        ids = torch.as_tensor(token_ids, dtype=torch.long, device=self.device)
        squeeze = ids.ndim == 1
        if squeeze:
            ids = ids.unsqueeze(0)
        outputs = self.model(input_ids=ids)
        logits = outputs.logits if hasattr(outputs, "logits") else outputs
        if squeeze:
            logits = logits.squeeze(0)
        if masked_positions is not None:
            pos = torch.as_tensor(masked_positions, dtype=torch.long, device=logits.device)
            return logits.index_select(-2, pos)
        return logits

    def trainable_parameters(self):
        return [p for p in self.model.parameters() if p.requires_grad]

    def save_pretrained(self, output_dir: str | Path) -> None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        raw_model = self.model.module if hasattr(self.model, "module") else self.model
        raw_model.save_pretrained(out)
        if self._tokenizer is not None:
            self._tokenizer.save_pretrained(out)
