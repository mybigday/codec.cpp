"""LM-adaptor dump helpers.

A codec converter (e.g. XYTokenizerConverter) writes the codec.* tensors;
when the user also passes a `--lm-source`, the codec converter calls
`dump_lm_into(writer, lm_source)` here.  Dispatch on the LM source's
`config.json` `architectures[0]` and hand off to a per-arch handler that
writes `lm.*` tensors and `codec.lm.*` metadata into the same GGUF.

Goal: codec + lm adaptor in one GGUF, with the codec converter as the
entry point.  The LM is auxiliary; new LM source families plug in here
without touching the codec converter.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np


def dump_lm_into(writer, lm_source, *, verbose: bool = False) -> str:
    """Load an LM-source checkpoint, dispatch to the right handler, and
    write `lm.*` + `codec.lm.*` into the supplied GGUFWriter.  Returns the
    source's `architectures[0]` (as resolved here, so a caller never has to
    resolve the source a second time)."""
    sd, cfg = _load_lm_source(lm_source, verbose=verbose)

    archs = cfg.get("architectures") or []
    arch = archs[0] if archs else ""
    _dump_arch(writer, sd, cfg, arch, verbose=verbose)
    return arch


def _dump_arch(writer, sd, cfg, arch: str, *, verbose: bool) -> None:

    if arch in {"MossTTSDForCausalLM", "MossTTSDelayModel", "AsteroidTTSModel"}:
        from . import moss_ttsd
        moss_ttsd.dump(writer, sd, cfg, arch_name=arch, verbose=verbose)
        return
    if arch == "Qwen3TTSForConditionalGeneration":
        from . import qwen3_tts
        qwen3_tts.dump(writer, sd, cfg, verbose=verbose)
        return
    if arch == "MoshiForConditionalGeneration":
        from . import moshi
        moshi.dump(writer, sd, cfg, verbose=verbose)
        return
    if arch == "Lfm2AudioForConditionalGeneration":
        from . import lfm2_audio
        lfm2_audio.dump(writer, sd, cfg, verbose=verbose)
        return
    if arch == "MossTTSRealtime":
        from . import moss_tts_local
        moss_tts_local.dump(writer, sd, cfg, verbose=verbose)
        return
    if arch == "MossTTSNanoForCausalLM":
        from . import moss_tts_local
        moss_tts_local.dump(writer, sd, cfg, verbose=verbose)
        return
    if arch == "ChatterboxT3":
        from . import chatterbox
        chatterbox.dump(writer, sd, cfg, verbose=verbose)
        return

    raise NotImplementedError(
        f"unsupported LM-source architecture: {arch!r}; "
        f"add a handler in scripts/converters/lm_adaptor/"
    )


# ---------------------------------------------------------------------
# loader
# ---------------------------------------------------------------------

# What an LM source needs from the Hub: weights, configs, remote code and a
# SentencePiece model (MOSS-TTS-Nano writes its prompt template and text
# normalizer from `tokenizer.model`).
_LM_SOURCE_PATTERNS = ["*.safetensors", "*.json", "*.py", "*.model"]


def resolve_lm_source(lm_source) -> Path:
    """A local path as is; a HF repo id → its snapshot directory.  Repos that
    ship no safetensors (MOSS-TTS-Nano-100M: `pytorch_model.bin`) get their
    PyTorch weights too; repos with both download only the safetensors."""
    if isinstance(lm_source, Path) or _looks_like_path(lm_source):
        return Path(lm_source)
    from huggingface_hub import snapshot_download
    local = Path(snapshot_download(repo_id=str(lm_source), allow_patterns=_LM_SOURCE_PATTERNS))
    if not any(local.glob("*.safetensors")):
        local = Path(snapshot_download(repo_id=str(lm_source),
                                       allow_patterns=_LM_SOURCE_PATTERNS + ["pytorch_model*.bin"]))
    return local


def _load_lm_source(lm_source, *, verbose: bool = False) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """Resolve `lm_source` (a local dir/file path or a HF repo id) into
    (state_dict, config) tuples.  Mirrors the codec converters' approach
    so users can pass either."""

    local = resolve_lm_source(lm_source)

    # Chatterbox doesn't ship a config.json (the T3 weights live in
    # `t3_cfg.safetensors` / `t3_mtl23ls_*.safetensors`) — auto-detect
    # that layout and synthesise both the config dict and the state
    # dict directly from the T3 checkpoint.
    if local.is_dir():
        ch_sd, ch_cfg = _load_chatterbox_lm_source_if_present(local, verbose=verbose)
        if ch_sd is not None:
            return ch_sd, ch_cfg

    cfg_path = local / "config.json" if local.is_dir() else local.parent / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"missing config.json next to {local}")
    with open(cfg_path, "r") as f:
        cfg = json.load(f)

    # generation_config.json overrides the model-config defaults at
    # inference time (HF `model.generation_config`).  Some families ship a
    # *different* end-of-audio EOS there than in config.json — e.g.
    # MOSS-TTSD v0.5/v0.7 stop on generation_config.eos_token_id=152694,
    # not config.eos_token_id=151643.  Surface it so handlers can prefer it.
    gen_path = (local / "generation_config.json") if local.is_dir() \
        else local.parent / "generation_config.json"
    if gen_path.is_file():
        try:
            with open(gen_path, "r") as f:
                cfg["generation_config"] = json.load(f)
        except Exception:
            pass

    sd = _load_state_dict(local)
    cfg["_source_dir"] = str(local if local.is_dir() else local.parent)
    if verbose:
        print(f"[lm_adaptor] loaded {len(sd)} tensors from {local}")
    return sd, cfg


def _load_chatterbox_lm_source_if_present(
    local: Path, *, verbose: bool = False
) -> Tuple[Dict[str, np.ndarray] | None, Dict[str, Any] | None]:
    """If `local` is a Chatterbox-format dir (no config.json + a T3
    checkpoint file), return its (state_dict, synth_config) tuple;
    otherwise return (None, None)."""
    for fn in ("t3_cfg.safetensors", "t3_mtl23ls_v3.safetensors",
               "t3_mtl23ls_v2.safetensors", "t3_23lang.safetensors",
               "t3_turbo_v1.safetensors"):
        t3_path = local / fn
        if t3_path.is_file():
            try:
                import torch
            except ImportError as e:
                raise ImportError(
                    "torch is required for Chatterbox T3 LM-source loading"
                ) from e
            from safetensors.torch import load_file as load_st_torch
            sd_torch = load_st_torch(str(t3_path))
            sd: Dict[str, np.ndarray] = {}
            for k, v in sd_torch.items():
                if v.dtype == torch.bfloat16:
                    v = v.to(torch.float32)
                sd[k] = v.detach().cpu().numpy()
            # Tell the dispatcher this is a Chatterbox T3 + propagate
            # the actual text-vocab so the adaptor can write metadata
            # without re-inspecting the state dict.
            text_vocab = int(sd["text_emb.weight"].shape[0]) \
                if "text_emb.weight" in sd else 0
            cfg: Dict[str, Any] = {
                "architectures": ["ChatterboxT3"],
                "chatterbox_t3_checkpoint": fn,
                "chatterbox_text_vocab_size": text_vocab,
                # Directory hosting the checkpoint — the chatterbox handler
                # reads `tokenizer.json` (EnTokenizer BPE) and `conds.pt`
                # (builtin T3 speaker conditioning) from here so the runtime
                # can tokenize + synthesise with no external files.
                "chatterbox_source_dir": str(local),
            }
            if verbose:
                print(f"[lm_adaptor] loaded {len(sd)} tensors from {t3_path} "
                      f"(text_vocab={text_vocab})")
            return sd, cfg
    return None, None


def _looks_like_path(s) -> bool:
    return ("/" in str(s) and Path(str(s)).exists()) or Path(str(s)).is_dir()


def _load_state_dict(path: Path) -> Dict[str, np.ndarray]:
    """Load a state-dict from a directory that contains either a single
    `model.safetensors` or a sharded `model.safetensors.index.json` set.

    Goes through safetensors.torch to handle bfloat16 (numpy has no
    native bf16 type) — every tensor is decoded to torch and cast to
    float32 before being handed back as a numpy array.  Per-arch
    handlers can downcast back to F16 / quantize as needed via the
    GGUFWriter pipeline.
    """
    try:
        import torch
    except ImportError as e:
        raise ImportError(
            "torch is required for LM-source loading "
            "(needed to decode bfloat16 safetensors that `safetensors.numpy` "
            "can't handle natively)"
        ) from e
    from safetensors.torch import load_file as load_st_torch

    def _shard_to_numpy(shard_path: Path) -> Dict[str, np.ndarray]:
        sd_torch = load_st_torch(str(shard_path))
        out: Dict[str, np.ndarray] = {}
        for k, v in sd_torch.items():
            # bfloat16 -> float32 is the only safe round-trip via numpy.
            # Per-arch handlers downcast as needed during writing.
            if v.dtype == torch.bfloat16:
                v = v.to(torch.float32)
            out[k] = v.detach().cpu().numpy()
        return out

    if path.is_file() and path.suffix == ".safetensors":
        return _shard_to_numpy(path)

    if path.is_dir():
        idx = path / "model.safetensors.index.json"
        single = path / "model.safetensors"
        if idx.is_file():
            with open(idx) as f:
                index = json.load(f)
            shards = sorted({path / fn for fn in index.get("weight_map", {}).values()})
            sd: Dict[str, np.ndarray] = {}
            for shard in shards:
                sd.update(_shard_to_numpy(shard))
            return sd
        if single.is_file():
            return _shard_to_numpy(single)
        bin_path = path / "pytorch_model.bin"   # MOSS-TTS-Nano
        if bin_path.is_file():
            out: Dict[str, np.ndarray] = {}
            for k, v in torch.load(str(bin_path), map_location="cpu", weights_only=True).items():
                out[k] = (v.to(torch.float32) if v.dtype == torch.bfloat16 else v).detach().cpu().numpy()
            return out

    raise FileNotFoundError(
        f"could not find safetensors at {path}; expected model.safetensors "
        f"or model.safetensors.index.json"
    )
