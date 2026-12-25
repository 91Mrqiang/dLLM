"""Utilities and runnable MDLM/DDiT adapter for the S-FLM TinyGSM checkpoint.

Checkpoint architecture verified against ``checkpoints/base/sflm/tinygsm/mdlm.ckpt``:
  - 12-layer DDiT backbone (hidden_size=768, n_heads=12, cond_dim=128, vocab_size=49154)
  - SmolLM-135M tokenizer (49152 tokens + pad/mask slots -> mask_token_id=49153)
  - Supports full-parameter or PEFT LoRA fine-tuning and Flow-GRPO / KDE-CE training.
"""

from __future__ import annotations

import hashlib
import math
import pickle
import types
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Sequence

from .llada import (
    GenerationRecord,
    _add_gumbel_noise,
    _gather_selected_probs,
    _get_num_transfer_tokens,
)

DEFAULT_CHECKPOINT = Path("checkpoints/base/sflm/tinygsm/mdlm.ckpt")
DEFAULT_LOCAL_TOKENIZER = Path("checkpoints/base/sflm/tokenizer")
EXPECTED_SHA256 = "251b4c935424622c13d75712cfefef0cae6829ad7bab6b712e009fc372bf1583"
EXPECTED_BYTES = 2_688_828_376
EXPECTED_TOKENIZER = "HuggingFaceTB/SmolLM-135M"
DEFAULT_SFLM_VOCAB_SIZE = 49154
DEFAULT_SFLM_PAD_TOKEN_ID = 49152
DEFAULT_SFLM_MASK_TOKEN_ID = 49153
DEFAULT_SFLM_MAX_LENGTH = 512


@dataclass(frozen=True)
class CheckpointMetadata:
    path: Path
    bytes: int
    sha256: str


@dataclass(frozen=True)
class SFLMConfig:
    checkpoint: str | Path = DEFAULT_CHECKPOINT
    adapter_path: str | Path | None = None
    tokenizer_name: str = EXPECTED_TOKENIZER
    vocab_size: int = DEFAULT_SFLM_VOCAB_SIZE
    mask_token_id: int = DEFAULT_SFLM_MASK_TOKEN_ID
    hidden_size: int = 768
    cond_dim: int = 128
    n_heads: int = 12
    n_blocks: int = 12
    lora_enabled: bool = True
    lora_r: int = 32
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    lora_target_modules: tuple[str, ...] | str = ("attn_qkv", "attn_out")
    torch_dtype: str = "bfloat16"
    device: str = "cuda"
    use_ema: bool = False
    prepend_bos: bool = False
    max_total_length: int = DEFAULT_SFLM_MAX_LENGTH


def sha256_file(path: str | Path, chunk_size: int = 16 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def checkpoint_metadata(path: str | Path = DEFAULT_CHECKPOINT) -> CheckpointMetadata:
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {source}")
    return CheckpointMetadata(
        path=source,
        bytes=source.stat().st_size,
        sha256=sha256_file(source),
    )


def verify_checkpoint(path: str | Path = DEFAULT_CHECKPOINT) -> CheckpointMetadata:
    metadata = checkpoint_metadata(path)
    if metadata.bytes != EXPECTED_BYTES:
        raise ValueError(f"Unexpected checkpoint size: {metadata.bytes}")
    if metadata.sha256 != EXPECTED_SHA256:
        raise ValueError(f"Unexpected checkpoint SHA256: {metadata.sha256}")
    return metadata


def load_torch_checkpoint(path: str | Path = DEFAULT_CHECKPOINT, map_location="cpu") -> Any:
    """Load the S-FLM Lightning checkpoint safely without requiring omegaconf."""

    try:
        import torch
    except ImportError as exc:
        raise ImportError("Install torch to load the S-FLM checkpoint") from exc

    class _Stub:
        def __init__(self, *args, **kwargs):
            pass

        def __setstate__(self, state):
            pass

    allowed_prefixes = (
        "torch",
        "collections",
        "builtins",
        "__builtin__",
        "_codecs",
        "numpy",
        "typing",
        "pathlib",
    )

    class _SafeUnpickler(pickle.Unpickler):
        def find_class(self, module: str, name: str):
            if any(module == p or module.startswith(p + ".") for p in allowed_prefixes):
                return super().find_class(module, name)
            return _Stub

    safe_pickle = types.SimpleNamespace(
        __name__="safe_pickle",
        Unpickler=_SafeUnpickler,
        load=pickle.load,
        UnpicklingError=pickle.UnpicklingError,
    )
    return torch.load(
        path,
        map_location=map_location,
        weights_only=False,
        pickle_module=safe_pickle,
    )


def _build_ddit_backbone(config: SFLMConfig):
    """Instantiate the exact DDiT backbone matching S-FLM's MDLM state_dict."""

    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    def modulate(x, shift, scale):
        return x * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)

    class VocabEmbedding(nn.Module):
        def __init__(self, vocab_size: int, dim: int):
            super().__init__()
            self.embedding = nn.Parameter(torch.empty((vocab_size, dim)))
            nn.init.kaiming_uniform_(self.embedding, a=math.sqrt(5))

        def forward(self, x):
            return self.embedding[x]

    class TimestepEmbedder(nn.Module):
        def __init__(self, hidden_size: int, frequency_embedding_size: int = 256):
            super().__init__()
            self.mlp = nn.Sequential(
                nn.Linear(frequency_embedding_size, hidden_size, bias=True),
                nn.SiLU(),
                nn.Linear(hidden_size, hidden_size, bias=True),
            )
            self.frequency_embedding_size = frequency_embedding_size

        @staticmethod
        def timestep_embedding(t, dim: int, max_period: int = 10000):
            half = dim // 2
            freqs = torch.exp(
                -math.log(max_period)
                * torch.arange(start=0, end=half, dtype=torch.float32, device=t.device)
                / half
            )
            args = t[:, None].float() * freqs[None]
            embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
            if dim % 2:
                embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
            return embedding

        def forward(self, t):
            t_freq = self.timestep_embedding(t, self.frequency_embedding_size).to(
                self.mlp[0].weight.dtype
            )
            return self.mlp(t_freq)

    class Rotary(nn.Module):
        def __init__(self, dim: int, base: float = 10000.0):
            super().__init__()
            inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
            self.register_buffer("inv_freq", inv_freq)

        def forward(self, seq_len: int, device, dtype):
            t = torch.arange(seq_len, device=device, dtype=self.inv_freq.dtype)
            freqs = torch.einsum("i,j->ij", t, self.inv_freq)
            emb = torch.cat((freqs, freqs), dim=-1)
            return emb.cos().to(dtype), emb.sin().to(dtype)

    def apply_rotary(q, k, cos, sin):
        def _rotate_half(x):
            x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
            return torch.cat((-x2, x1), dim=-1)

        cos = cos[None, None, :, :]
        sin = sin[None, None, :, :]
        return (q * cos) + (_rotate_half(q) * sin), (k * cos) + (_rotate_half(k) * sin)

    class LayerNormNoBias(nn.Module):
        def __init__(self, dim: int):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(dim))

        def forward(self, x):
            return F.layer_norm(x, (x.shape[-1],), weight=self.weight, bias=None, eps=1e-5)

    class DDiTBlock(nn.Module):
        def __init__(self, dim: int, n_heads: int, cond_dim: int):
            super().__init__()
            self.n_heads = n_heads
            self.head_dim = dim // n_heads
            self.norm1 = LayerNormNoBias(dim)
            self.attn_qkv = nn.Linear(dim, 3 * dim, bias=False)
            self.attn_out = nn.Linear(dim, dim, bias=False)
            self.norm2 = LayerNormNoBias(dim)
            self.mlp = nn.Sequential(
                nn.Linear(dim, 4 * dim, bias=True),
                nn.GELU(approximate="tanh"),
                nn.Linear(4 * dim, dim, bias=True),
            )
            self.adaLN_modulation = nn.Linear(cond_dim, 6 * dim, bias=True)

        def forward(self, x, c, cos, sin):
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
                self.adaLN_modulation(c).chunk(6, dim=-1)
            )
            h = modulate(self.norm1(x), shift_msa, scale_msa)
            bsz, seq_len, dim = h.shape
            qkv = self.attn_qkv(h).view(bsz, seq_len, 3, self.n_heads, self.head_dim)
            q, k, v = qkv.unbind(dim=2)
            q = q.transpose(1, 2)
            k = k.transpose(1, 2)
            v = v.transpose(1, 2)
            q, k = apply_rotary(q, k, cos, sin)
            attn = F.scaled_dot_product_attention(q, k, v, is_causal=False)
            attn = attn.transpose(1, 2).contiguous().view(bsz, seq_len, dim)
            x = x + gate_msa.unsqueeze(1) * self.attn_out(attn)

            h2 = modulate(self.norm2(x), shift_mlp, scale_mlp)
            x = x + gate_mlp.unsqueeze(1) * self.mlp(h2)
            return x

    class DDiTFinalLayer(nn.Module):
        def __init__(self, hidden_size: int, out_channels: int, cond_dim: int):
            super().__init__()
            self.norm_final = LayerNormNoBias(hidden_size)
            self.linear = nn.Linear(hidden_size, out_channels, bias=True)
            self.adaLN_modulation = nn.Linear(cond_dim, 2 * hidden_size, bias=True)

        def forward(self, x, c):
            shift, scale = self.adaLN_modulation(c).chunk(2, dim=-1)
            x = modulate(self.norm_final(x), shift, scale)
            return self.linear(x)

    class DDiTBackbone(nn.Module):
        def __init__(self, cfg: SFLMConfig):
            super().__init__()
            self.vocab_embed = VocabEmbedding(cfg.vocab_size, cfg.hidden_size)
            self.sigma_map = TimestepEmbedder(cfg.cond_dim)
            self.rotary_emb = Rotary(cfg.hidden_size // cfg.n_heads)
            self.blocks = nn.ModuleList(
                [DDiTBlock(cfg.hidden_size, cfg.n_heads, cfg.cond_dim) for _ in range(cfg.n_blocks)]
            )
            self.output_layer = DDiTFinalLayer(cfg.hidden_size, cfg.vocab_size, cfg.cond_dim)
            self.mask_index = int(cfg.mask_token_id)

        def forward(self, input_ids, sigma=None):
            x = self.vocab_embed(input_ids)
            if sigma is None:
                sigma = torch.zeros(input_ids.shape[0], device=input_ids.device, dtype=x.dtype)
            c = F.silu(self.sigma_map(sigma))
            cos, sin = self.rotary_emb(input_ids.shape[1], x.device, x.dtype)
            for block in self.blocks:
                x = block(x, c, cos, sin)
            logits = self.output_layer(x, c)
            # MDLM SUBS parameterization: zero out mask token probability
            logits[:, :, self.mask_index] = -1e9
            return logits

    return DDiTBackbone(config)


class SFLMMDLMAdapter:
    """Runnable adapter for the downloaded S-FLM TinyGSM MDLM checkpoint."""

    def __init__(self, config: SFLMConfig | str | Path = DEFAULT_CHECKPOINT):
        if isinstance(config, (str, Path)):
            self.config = SFLMConfig(checkpoint=Path(config))
        else:
            self.config = config
        self.checkpoint = Path(self.config.checkpoint)
        self.mask_token_id = int(self.config.mask_token_id)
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
        from transformers import AutoTokenizer

        dtype_map = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }
        compute_dtype = dtype_map.get(self.config.torch_dtype, torch.bfloat16)

        tokenizer_source = self.config.tokenizer_name
        if tokenizer_source == EXPECTED_TOKENIZER and DEFAULT_LOCAL_TOKENIZER.is_dir():
            tokenizer_source = str(DEFAULT_LOCAL_TOKENIZER)
        self._tokenizer = AutoTokenizer.from_pretrained(tokenizer_source, use_fast=False)
        if self._tokenizer.pad_token_id is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token

        backbone = _build_ddit_backbone(self.config)
        ckpt_path = self.checkpoint
        if ckpt_path.is_dir() and (ckpt_path / "model.pt").is_file():
            ckpt_path = ckpt_path / "model.pt"
        ckpt = load_torch_checkpoint(ckpt_path, map_location="cpu")
        raw_state = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
        has_backbone_prefix = any(k.startswith("backbone.") for k in raw_state.keys())
        if has_backbone_prefix:
            stripped = {
                k[len("backbone.") :]: v
                for k, v in raw_state.items()
                if k.startswith("backbone.")
            }
        else:
            stripped = {
                (k[len("module.") :] if k.startswith("module.") else k): v
                for k, v in raw_state.items()
            }
        if (
            self.config.use_ema
            and isinstance(ckpt, dict)
            and ckpt.get("ema")
            and ckpt["ema"].get("shadow_params")
        ):
            shadow_params = ckpt["ema"]["shadow_params"]
            param_names = [n for n, p in backbone.named_parameters() if p.requires_grad]
            if len(shadow_params) != len(param_names):
                raise ValueError(
                    f"EMA shadow param count ({len(shadow_params)}) != backbone ({len(param_names)})"
                )
            for name, tensor in zip(param_names, shadow_params):
                stripped[name] = tensor
        backbone.load_state_dict(stripped, strict=True)
        backbone = backbone.to(device=self.config.device, dtype=compute_dtype)

        if self.config.adapter_path is not None:
            from peft import PeftModel

            backbone = PeftModel.from_pretrained(
                backbone,
                str(self.config.adapter_path),
                is_trainable=bool(self.config.lora_enabled),
            )
        elif self.config.lora_enabled:
            from peft import LoraConfig, get_peft_model

            targets = (
                self.config.lora_target_modules
                if isinstance(self.config.lora_target_modules, str)
                else list(self.config.lora_target_modules)
            )
            lora_cfg = LoraConfig(
                r=self.config.lora_r,
                lora_alpha=self.config.lora_alpha,
                lora_dropout=self.config.lora_dropout,
                target_modules=targets,
                bias="none",
            )
            backbone = get_peft_model(backbone, lora_cfg)

        self._model = backbone

    @contextmanager
    def reference_mode(self) -> Iterator[None]:
        raw_model = self.model.module if hasattr(self.model, "module") else self.model
        if hasattr(raw_model, "disable_adapter"):
            with raw_model.disable_adapter():
                yield
        else:
            yield

    def encode_prompt(self, prompt: str) -> list[int]:
        """Encode prompt string, optionally prepending BOS to match native TinyGSM mdlm.ckpt."""

        if self.config.prepend_bos:
            bos_id = int(self.tokenizer.bos_token_id if self.tokenizer.bos_token_id is not None else 0)
            ids = list(self.tokenizer.encode(prompt, add_special_tokens=False))
            return ids if (ids and ids[0] == bos_id) else [bos_id] + ids
        return list(self.tokenizer.encode(prompt, add_special_tokens=True))

    def decode(self, token_ids: Sequence[int]) -> str:
        """Decode generated response tokens while stripping MASK/PAD and stopping at first EOS."""

        filtered: list[int] = []
        eos_id = self.tokenizer.eos_token_id
        for t in token_ids:
            tid = int(t)
            if tid == self.mask_token_id or tid == DEFAULT_SFLM_PAD_TOKEN_ID:
                continue
            if eos_id is not None and tid == int(eos_id):
                if filtered:
                    break
                continue
            if 0 <= tid < self.tokenizer.vocab_size:
                filtered.append(tid)
        return self.tokenizer.decode(filtered, skip_special_tokens=True)

    def generate_batch(
        self,
        prompts: Sequence[str],
        *,
        max_new_tokens: int = 256,
        denoising_steps: int = 128,
        block_length: int | None = None,
        temperature: float = 0.0,
        remasking: str = "low_confidence",
        max_total_length: int | None = None,
    ) -> list[dict[str, Any]]:
        """Batched masked diffusion sampling over a bounded ``max_total_length`` canvas."""

        import torch
        import torch.nn.functional as F

        if not prompts:
            return []

        eff_max_total = int(
            max_total_length if max_total_length is not None else self.config.max_total_length
        )
        encoded = [self.encode_prompt(p) for p in prompts]
        eos_id = int(self.tokenizer.eos_token_id or 0)
        prompt_lens: list[int] = []
        sample_new: list[int] = []
        sample_ends: list[int] = []
        for ids in encoded:
            plen = min(len(ids), eff_max_total - 1)
            eff_new_b = min(int(max_new_tokens), max(1, eff_max_total - plen))
            prompt_lens.append(plen)
            sample_new.append(eff_new_b)
            sample_ends.append(plen + eff_new_b)

        max_eff_new = max(sample_new)
        total_len = max(sample_ends)
        eff_block = int(block_length) if block_length is not None else max_eff_new
        eff_block = max(1, min(eff_block, max_eff_new))

        batch_size = len(prompts)
        was_training = self.model.training
        self.model.eval()

        with torch.no_grad():
            x = torch.full(
                (batch_size, total_len),
                eos_id,
                dtype=torch.long,
                device=self.device,
            )
            for b, (ids, plen, send) in enumerate(zip(encoded, prompt_lens, sample_ends)):
                x[b, :plen] = torch.tensor(ids[:plen], dtype=torch.long, device=self.device)
                x[b, plen:send] = self.mask_token_id

            num_blocks = math.ceil(max_eff_new / eff_block)
            steps_per_block = max(1, denoising_steps // num_blocks)

            for block_idx in range(num_blocks):
                active_mask = torch.zeros_like(x, dtype=torch.bool)
                block_ends: list[int] = []
                for b, (plen, send) in enumerate(zip(prompt_lens, sample_ends)):
                    b_start = min(send, plen + block_idx * eff_block)
                    b_end = min(send, plen + (block_idx + 1) * eff_block)
                    block_ends.append(b_end)
                    if b_end > b_start:
                        active_mask[b, b_start:b_end] = x[b, b_start:b_end] == self.mask_token_id
                num_transfer = _get_num_transfer_tokens(active_mask, steps_per_block)

                for step in range(steps_per_block):
                    mask_index = x == self.mask_token_id
                    logits = self.model(x)
                    logits_with_noise = _add_gumbel_noise(logits, temperature=temperature)
                    x0 = torch.argmax(logits_with_noise, dim=-1)
                    del logits_with_noise

                    if remasking == "low_confidence":
                        x0_p = _gather_selected_probs(logits, x0, mask_index)
                    else:
                        x0_p = torch.rand(x0.shape, device=x.device, dtype=torch.float32)
                    del logits

                    for b, b_end in enumerate(block_ends):
                        x0_p[b, b_end:] = -float("inf")
                    x0 = torch.where(mask_index, x0, x)
                    confidence = torch.where(mask_index, x0_p, -float("inf"))

                    transfer_index = torch.zeros_like(x, dtype=torch.bool)
                    for b in range(batch_size):
                        k = int(num_transfer[b, step].item())
                        if k > 0:
                            _, select_idx = torch.topk(confidence[b], k=k)
                            transfer_index[b, select_idx] = True
                    x[transfer_index] = x0[transfer_index]

        if was_training:
            self.model.train()

        results: list[dict[str, Any]] = []
        for b, (plen, send) in enumerate(zip(prompt_lens, sample_ends)):
            resp_ids = x[b, plen:send].tolist()
            results.append(
                {
                    "prompt_length": plen,
                    "prompt_token_ids": x[b, :plen].tolist(),
                    "token_ids": x[b, :send].tolist(),
                    "response_token_ids": resp_ids,
                    "response_text": self.decode(resp_ids),
                }
            )
        return results

    def generate_with_record(
        self,
        prompts: Sequence[str],
        group_size: int,
        *,
        max_new_tokens: int = 256,
        denoising_steps: int = 128,
        block_length: int | None = None,
        temperature: float = 1.0,
        remasking: str = "random",
        prompt_id: str = "prompt",
        max_total_length: int | None = None,
    ) -> list[GenerationRecord]:
        """Masked diffusion sampling matching the shared experiment protocol."""

        import torch
        import torch.nn.functional as F

        if len(prompts) != 1:
            raise ValueError("generate_with_record expects a single prompt per call")

        eff_max_total = int(
            max_total_length if max_total_length is not None else self.config.max_total_length
        )
        prompt_ids = self.encode_prompt(prompts[0])
        prompt_len = min(len(prompt_ids), eff_max_total - 1)
        prompt_ids = prompt_ids[:prompt_len]
        eff_new = min(int(max_new_tokens), max(1, eff_max_total - prompt_len))
        total_len = prompt_len + eff_new
        eff_block = int(block_length) if block_length is not None else eff_new
        eff_block = max(1, min(eff_block, eff_new))
        num_blocks = math.ceil(eff_new / eff_block)
        steps_per_block = max(1, denoising_steps // num_blocks)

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
                block_start = prompt_len + block_idx * eff_block
                block_end = min(total_len, block_start + eff_block)
                block_mask = x[:, block_start:block_end] == self.mask_token_id
                num_transfer = _get_num_transfer_tokens(block_mask, steps_per_block)

                for step in range(steps_per_block):
                    mask_index = x == self.mask_token_id
                    logits = self.model(x)
                    logits_with_noise = _add_gumbel_noise(logits, temperature=temperature)
                    x0 = torch.argmax(logits_with_noise, dim=-1)
                    del logits_with_noise

                    if remasking == "low_confidence":
                        x0_p = _gather_selected_probs(logits, x0, mask_index)
                    else:
                        x0_p = torch.rand(x0.shape, device=x.device, dtype=torch.float32)
                    del logits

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

        visible_mask = [True] * prompt_len + [False] * eff_new
        return [
            GenerationRecord(
                prompt_id=prompt_id,
                sample_id=sample_id,
                token_ids=x[sample_id].tolist(),
                shared_visible_mask=visible_mask,
                metadata={
                    "prompt_length": prompt_len,
                    "response_token_ids": x[sample_id, prompt_len:].tolist(),
                },
            )
            for sample_id in range(group_size)
        ]

    def score_tokens(self, token_ids, masked_positions=None):
        import torch

        ids = torch.as_tensor(token_ids, dtype=torch.long, device=self.device)
        squeeze = ids.ndim == 1
        if squeeze:
            ids = ids.unsqueeze(0)
        logits = self.model(ids)
        if squeeze:
            logits = logits.squeeze(0)
        if masked_positions is not None:
            pos = torch.as_tensor(masked_positions, dtype=torch.long, device=logits.device)
            return logits.index_select(-2, pos)
        return logits

    def trainable_parameters(self):
        return [p for p in self.model.parameters() if p.requires_grad]

    def save_pretrained(self, output_dir: str | Path) -> None:
        import torch

        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        raw_model = self.model.module if hasattr(self.model, "module") else self.model
        if hasattr(raw_model, "save_pretrained"):
            raw_model.save_pretrained(out)
        else:
            torch.save(raw_model.state_dict(), out / "model.pt")
