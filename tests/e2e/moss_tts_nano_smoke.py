#!/usr/bin/env python3
"""E2E smoke for MOSS-TTS-Nano-100M: voice-clone synthesis through codec_cpp.

Assets (missing → the checks that need them SKIP, never PASS):
  models/moss_tts_nano/moss_tts_nano_codec.gguf   codec + LM adaptor
      scripts/convert-to-gguf.py --model-id OpenMOSS-Team/MOSS-TTS-Nano-100M
          --outtype F16 --lm-outtype BF16
  models/moss_tts_nano/backbone-bf16.gguf         the global transformer (starcoder2)
      scripts/convert-backbone-to-gguf.py --model-id OpenMOSS-Team/MOSS-TTS-Nano-100M --outtype bf16
  models/moss_tts_nano/moss_tts_nano_codec-f32.gguf   optional, --outtype F32: the voice parity
  (MOSS_TTS_NANO_MODELS=<dir> points at another directory.)

Checks without the PyTorch checkpoint:
  prompt      the prompt the family builds (normalizer + backbone vocab + template
              ids), with and without a voice, equals the reference's
              build_inference_input_ids (fixtures/moss_tts_nano_prompt.json)
  metadata    a codec GGUF with a Nano key missing or invalid fails to load
  voice       codec_speaker_from_audio gives ref_codes I32 [16, floor(n48 / 3840)]
  synth       English and Chinese in the cloned JFK voice, 3 fixed seeds each:
              stops on the audio end, plausible duration, not silent; the median
              Whisper CER must stay under the case's threshold (SKIP without ASR)
  stop        the text slot offers exactly continue / audio end, and the host's
              chain (the model's sampling) draws the end at the reference's
              probability (softmax of the raw pair at text_temperature)
With MOSS_TTS_NANO_SRC=<HF checkpoint dir> and torch:
  backbone    llama.cpp's hidden states (prompt rows + last) vs the PyTorch
              global transformer on the same voice-clone prompt
  depth       two consecutive frames teacher-forced through one codec_lm state
              (the per-frame cache reset): 17 argmaxes per frame equal, logits
              close; the frame's backbone row equals the reference's
  stop_ref    the raw pair's end probability equals PyTorch's text head's
  parity_voice  (MOSS_AUDIO_TOKENIZER_SRC=<codec dir>) voice codes vs batch_encode
With MOSS_TTS_NANO_CLEAN_CONVERT=1 (network): both converters from the HF repo
  id into an empty HF_HOME; the outputs load, carry the voice encoder hash and the
  BF16 adaptor.

MOSS_TTS_NANO_STRICT=1 turns every SKIP into a failure.
Run from the repo root: .venv/bin/python tests/e2e/moss_tts_nano_smoke.py
"""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "python"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import codec_cpp  # noqa: E402
from codec_cpp.tts import _Sampler, SAMPLING_DEFAULTS  # noqa: E402
from _common import MODEL_SAMPLING, asr_cer, read_wav_mono_f32  # noqa: E402

M = Path(os.environ.get("MOSS_TTS_NANO_MODELS", REPO / "models" / "moss_tts_nano"))
CODEC = M / "moss_tts_nano_codec.gguf"
BACKBONE = M / "backbone-bf16.gguf"
CODEC_F32 = M / "moss_tts_nano_codec-f32.gguf"
REF_WAV = REPO / "assets" / "refs" / "jfk_en.wav"
FIXTURE = Path(__file__).resolve().parent / "fixtures" / "moss_tts_nano_prompt.json"
SAMPLING = MODEL_SAMPLING["moss_tts_nano"]
N_CB = 17

# name, text, lang, seeds, median-CER threshold (Whisper large-v3-turbo,
# characters, punctuation dropped).  Measured with the F16 codec + BF16
# backbone on CPU over seeds 1-12: en .09-.41 per clip (median .24; this
# voice is a noisy 1961 recording), zh .00-.33 plus one .89 babble (median
# .06); the median of 5 seeds stayed within en .18-.26, zh .06-.11.  The
# PyTorch reference spreads as much per seed (docs/models/moss_tts_nano.md),
# so the gate is on the median and a broken model (CER ~1) fails it.
CASES = [
    ("en", "The birch canoe slid on the smooth planks.", "en", (1, 2, 3, 4, 5), 0.35),
    ("zh", "你也可以咨询除贵国以外其他政府的建议。", "zh", (1, 2, 3, 4, 5), 0.30),
]
ASR_PROMPT = {"zh": "以下是普通话的句子。"}   # simplified-character output

PASS, FAIL, SKIP = "PASS", "FAIL", "SKIP"
results: list[tuple[str, str]] = []


def report(name: str, status: str, msg: str = "") -> None:
    results.append((name, status))
    print(f"[{status}] {name}{': ' + msg if msg else ''}", flush=True)


def rel(a, b) -> float:
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-12))


# ── prompt / tokenizer ────────────────────────────────────────────────

def prompt_tokens(tts, text, voice):
    """The completion's chunks: token chunks as lists, embd chunks as row counts."""
    alm, vocab = tts.audio_lm, tts._bb.vocab
    c = alm.tts_build(text, alm.tts_format(text, vocab=vocab, voice=voice).prompt, vocab=vocab, voice=voice)
    out = []
    for ch in c.chunks[0]:
        if ch.type == codec_cpp.AudioLM.CHUNK_EMBD:
            out.append(int(len(ch.embd)))
        elif ch.type == codec_cpp.AudioLM.CHUNK_TOKENS:
            out.append([int(t) for t in ch.tokens])
        else:
            out.append(tts._bb.tokenize(ch.text, ch.add_special, ch.parse_special))
    return out, c


def check_prompt(tts, voice, n_voice_frames) -> None:
    cases = json.loads(FIXTURE.read_text())["cases"]
    bad = []
    for case in cases:
        got, _ = prompt_tokens(tts, case["text"], None)
        if got != [case["no_voice"]]:
            bad.append(f"no voice {case['text']!r}")
        got, _ = prompt_tokens(tts, case["text"], voice)
        want = [case["voice_clone"]["before_rows"], n_voice_frames, case["voice_clone"]["after_rows"]]
        if got != want:
            bad.append(f"voice {case['text']!r}")
    report("prompt", FAIL if bad else PASS,
           f"{len(cases) - len(bad) // 2}/{len(cases)} texts equal the reference's ids" +
           (f"; differ: {bad}" if bad else ""))


# ── metadata validation ───────────────────────────────────────────────

def check_metadata(tmp: Path) -> None:
    try:
        import gguf
        from gguf.scripts.gguf_new_metadata import MetadataDetails, copy_with_new_metadata
    except Exception as e:  # noqa: BLE001
        report("metadata", SKIP, f"gguf-py unavailable ({e})")
        return
    pre = "codec.lm.moss_tts_nano."
    variants = {
        "missing audio_temperature": ({}, [pre + "audio_temperature"], "audio_temperature"),
        "missing charsmap": ({}, [pre + "text_norm_charsmap"], "text_norm_charsmap"),
        "missing assistant_prefix": ({}, [pre + "assistant_prefix"], "assistant_prefix"),
        "audio_end out of vocab": ({pre + "audio_end": MetadataDetails(gguf.GGUFValueType.UINT32, 1 << 30)}, [],
                                   "audio_end"),
        "audio_end = assistant slot": (None, [], "distinct"),
    }
    reader = gguf.GGUFReader(str(CODEC))
    slot = int(reader.fields[pre + "audio_assistant_slot"].contents())
    variants["audio_end = assistant slot"] = (
        {pre + "audio_end": MetadataDetails(gguf.GGUFValueType.UINT32, slot)}, [], "distinct")
    bad = []
    for name, (new, remove, needle) in variants.items():
        out = tmp / "bad.gguf"
        writer = gguf.GGUFWriter(str(out), arch=reader.fields["general.architecture"].contents(), endianess=reader.endianess)
        copy_with_new_metadata(reader, writer, new, remove)
        try:
            codec_cpp.AudioLM(out).close()
            bad.append(f"{name}: loaded")
        except codec_cpp.CodecError as e:
            if needle not in str(e):
                bad.append(f"{name}: unclear error {e}")
        finally:
            out.unlink(missing_ok=True)
    report("metadata", FAIL if bad else PASS,
           f"{len(variants) - len(bad)}/{len(variants)} broken GGUFs refused with a message" + (f"; {bad}" if bad else ""))


# ── voice / synthesis ─────────────────────────────────────────────────

def check_voice(model):
    x, sr = read_wav_mono_f32(REF_WAV)
    spk = codec_cpp.Context(model).speaker_from_audio(x, sr)
    rc = spk.slot("ref_codes")
    n48 = (len(x) * 48000 + sr - 1) // sr
    want_t = n48 // 3840
    ok = rc is not None and rc.dtype == np.int32 and rc.size == 16 * want_t and \
        int(rc.min()) >= 0 and int(rc.max()) < 1024
    report("voice", PASS if ok else FAIL, f"ref_codes {None if rc is None else rc.shape} (want 16 x {want_t})")
    return rc


def check_synth(tts, tmp: Path) -> None:
    import wave
    for name, text, lang, seeds, cer_max in CASES:
        ok, cers, notes = True, [], []
        for seed in seeds:
            audio, sr = tts.synthesize(text, ref_audio=REF_WAV, seed=seed, **SAMPLING)
            stop = tts.last_result["stop_reason"]
            a = audio if audio.ndim == 1 else audio.mean(axis=1)
            dur, rms = len(a) / sr, float(np.sqrt((a ** 2).mean()))
            ok &= stop == "audio_end" and sr == 48000 and 0.8 <= dur <= 15.0 and rms > 0.005
            notes.append(f"seed {seed}: stop={stop} {dur:.2f}s rms={rms:.3f}")
            out = tmp / f"moss_tts_nano_{name}_{seed}.wav"
            with wave.open(str(out), "wb") as w:
                w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
                w.writeframes((np.clip(a, -1, 1) * 32767).astype("<i2").tobytes())
            res = asr_cer(out, text, lang, ASR_PROMPT.get(lang))
            if res is not None:
                cers.append(res[1])
                notes[-1] += f" CER={res[1]:.3f} '{res[0]}'"
        report(f"synth_{name}", PASS if ok else FAIL, "; ".join(notes))
        if len(cers) < len(seeds):
            report(f"cer_{name}", SKIP, "Whisper (transformers, openai/whisper-large-v3-turbo) unavailable")
        else:
            med = float(np.median(cers))
            report(f"cer_{name}", PASS if med <= cer_max else FAIL, f"median CER {med:.3f} (max {cer_max})")


# ── the stop draw ─────────────────────────────────────────────────────

def capture_stop_pairs(tts):
    """Run one synthesis and record, per frame, the hidden the family got and
    the text slot's presented logits."""
    alm = tts.audio_lm
    seen, last_h = [], [None]
    observe, head_logits = alm.observe, alm.head_logits

    def obs(tokens=None, hiddens=None):
        last_h[0] = None if hiddens is None else np.array(hiddens, np.float32).reshape(-1)
        return observe(tokens, hiddens)

    def hl(n):
        lg = head_logits(n)
        fin = np.isfinite(lg)
        if fin.sum() <= 2 and last_h[0] is not None:   # codebook 0 (the 16 codebooks offer 1024 each)
            seen.append((last_h[0].copy(), np.array(lg)))
        return lg

    alm.observe, alm.head_logits = obs, hl
    try:
        tts.synthesize(CASES[0][1], ref_audio=REF_WAV, seed=7, **SAMPLING)
    finally:
        del alm.observe, alm.head_logits
    return seen


def check_stop(tts, model, ctx) -> None:
    pre = "codec.lm.moss_tts_nano."
    t_text = float(tts.audio_lm.meta(pre + "text_temperature"))
    end = int(tts.audio_lm.meta(pre + "audio_end"))
    slot = int(tts.audio_lm.meta(pre + "audio_assistant_slot"))
    seen = capture_stop_pairs(tts)
    if not seen:
        report("stop", FAIL, "no text-slot draw observed")
        return
    two = all(set(np.nonzero(np.isfinite(lg))[0].tolist()) <= {end, slot} for _, lg in seen)
    # The frame whose end probability is closest to 1/2 (the last frames carry the end).
    st = codec_cpp.LM(model).state()
    best = None
    for h, lg in seen:
        st.reset()
        st.step_begin(h)
        _, raw = st.step_logits()
        p_ref = 1.0 / (1.0 + np.exp(-(float(raw[end]) - float(raw[slot])) / t_text))
        if best is None or abs(p_ref - 0.5) < abs(best[2] - 0.5):
            best = (h, lg, p_ref)
    h, lg, p_ref = best
    # Draw through the host's chain (the model's sampling) many times.
    sp = dict(SAMPLING_DEFAULTS)
    sp.update(tts._bb.sampling())
    sp.update(SAMPLING)
    head = {"penalties": False, "history": [], "penalty_exempt": []}
    n = 20000
    smp = _Sampler(tts._bb, sp, head=head, seed=1234)
    try:
        draws = np.array([smp.sample_logits(lg) for _ in range(n)])
    finally:
        smp.free()
    p_got = float((draws == end).mean())
    sigma = max(np.sqrt(p_ref * (1 - p_ref) / n), 1e-4)
    ok = two and set(np.unique(draws).tolist()) <= {end, slot} and abs(p_got - p_ref) <= 4.5 * sigma
    report("stop", PASS if ok else FAIL,
           f"{len(seen)} frames, two candidates only: {two}; frame with P(end)={p_ref:.3f}: host chain drew the end "
           f"{p_got:.3f} of {n} (|d| {abs(p_got - p_ref):.4f}, 4.5 sigma {4.5 * sigma:.4f})")
    ctx["stop_frame"] = (h, p_ref)


# ── PyTorch parity ────────────────────────────────────────────────────

def check_parity(tts, model, voice_codes, ctx) -> None:
    src = os.environ.get("MOSS_TTS_NANO_SRC")
    names = ["backbone", "depth", "stop_ref", "parity_voice"]
    if not src:
        for n in names:
            report(n, SKIP, "set MOSS_TTS_NANO_SRC to the HF checkpoint dir")
        return
    try:
        import torch
        from transformers import AutoConfig, AutoModelForCausalLM
    except Exception as e:  # noqa: BLE001
        for n in names:
            report(n, SKIP, str(e))
        return
    cfg = AutoConfig.from_pretrained(src, trust_remote_code=True)
    cfg.attn_implementation = "sdpa"
    cfg.local_transformer_attn_implementation = "sdpa"
    ref = AutoModelForCausalLM.from_pretrained(src, config=cfg, trust_remote_code=True, dtype=torch.float32).eval()
    tok = ref._load_text_tokenizer(text_tokenizer_path=src)

    # Backbone: the same voice-clone prompt (the codec's voice codes on both sides).
    text = CASES[0][1]
    codes = voice_codes.reshape(-1, 16)
    ids, mask = ref.build_inference_input_ids(text=text, text_tokenizer=tok, mode="voice_clone",
                                              prompt_audio_codes=torch.from_numpy(codes).long(), device="cpu")
    with torch.no_grad():
        emb = ref._build_inputs_embeds(ids)
        hs = ref.transformer(inputs_embeds=emb, attention_mask=mask).last_hidden_state[0].numpy()
    x, sr = read_wav_mono_f32(REF_WAV)
    voice = tts.audio_lm.create_voice(x, sr)
    _, c = prompt_tokens(tts, text, voice)
    bb = tts._bb
    bb.clear()
    pos, rows_err, tok_hidden = 0, 0.0, []
    for ch in c.chunks[0]:
        if ch.type == codec_cpp.AudioLM.CHUNK_EMBD:
            rows_err = rel(ch.embd, emb[0, pos:pos + len(ch.embd)].numpy())
            bb.decode_embd(np.asarray(ch.embd)[None], pos)
            pos += len(ch.embd)
        else:
            toks = [int(t) for t in ch.tokens]
            bb.decode_tokens(toks, pos, all_out=True)
            tok_hidden += [(pos + k, bb.hidden(k)) for k in range(len(toks))]
            pos += len(toks)
    errs = [rel(hv, hs[p]) for p, hv in tok_hidden]
    last = rel(tok_hidden[-1][1], hs[-1])
    ok = pos == hs.shape[0] and rows_err < 1e-2 and max(errs) < 3e-2 and last < 1e-2
    report("backbone", PASS if ok else FAIL,
           f"{pos} vs {hs.shape[0]} rows; voice rows rel {rows_err:.1e}; token-position hidden rel max "
           f"{max(errs):.1e} / median {float(np.median(errs)):.1e}; last {last:.1e} (BF16 backbone)")

    # Depth: two consecutive frames through ONE codec_lm state, teacher-forced
    # on PyTorch's argmax picks; frame 1 sees the backbone after frame 0's row.
    st = codec_cpp.LM(model).state()
    lm = codec_cpp.LM(model)
    lt = ref.local_transformer
    worst, agree, row_err = 0.0, 0, 0.0
    h = torch.from_numpy(hs[-1:].copy())
    seq_emb = emb
    for frame in range(2):
        with torch.no_grad():
            st.step_begin(h[0].numpy())
            seq = h.unsqueeze(1)
            picks = []
            for k in range(N_CB):
                out = lt(inputs_embeds=seq, attention_mask=torch.ones(seq.shape[:2], dtype=torch.bool)).last_hidden_state[:, -1]
                _, g = st.step_logits()
                if k == 0:
                    pair = [cfg.audio_assistant_slot_token_id, cfg.audio_end_token_id]
                    r, g = ref.text_lm_head(out)[0, pair].numpy(), g[pair]
                    code = cfg.audio_assistant_slot_token_id
                    nxt = ref.transformer.wte(torch.tensor([code]))
                else:
                    r = ref.audio_lm_heads[k - 1](out)[0].numpy()
                    code = int(r.argmax())
                    nxt = ref.audio_embeddings[k - 1](torch.tensor([code]))
                agree += int(np.argmax(g) == np.argmax(r))
                worst = max(worst, float(np.abs(g - r).max()))
                st.step_push_code(code)
                picks.append(code)
                seq = torch.cat([seq, nxt.unsqueeze(1)], dim=1)
            st.step_finish()
            # The frame's backbone row: wte[assistant_slot] + sum of the codes' audio embeddings.
            row_ids = torch.tensor([[picks]], dtype=torch.long)
            ref_row = ref._build_inputs_embeds(row_ids)[0, 0]
            got_row = lm.compose_audio_embd(np.asarray(picks, np.int32))
            row_err = max(row_err, rel(got_row.reshape(-1), ref_row.numpy()))
            seq_emb = torch.cat([seq_emb, ref_row.view(1, 1, -1)], dim=1)
            h = ref.transformer(inputs_embeds=seq_emb,
                                attention_mask=torch.ones(seq_emb.shape[:2], dtype=torch.bool)).last_hidden_state[:, -1]
    good = agree == 2 * N_CB and worst < 0.25 and row_err < 1e-2
    report("depth", PASS if good else FAIL,
           f"2 frames: {agree}/{2 * N_CB} argmax equal, logits max|d| {worst:.3f}; backbone row rel {row_err:.1e}")

    # The stop pair at the frame the stop check drew from.
    if "stop_frame" in ctx:
        hf, p_got = ctx["stop_frame"]
        with torch.no_grad():
            o = lt(inputs_embeds=torch.from_numpy(hf).view(1, 1, -1),
                   attention_mask=torch.ones((1, 1), dtype=torch.bool)).last_hidden_state[:, -1]
            lg = ref.text_lm_head(o)[0]
            d = float(lg[cfg.audio_end_token_id] - lg[cfg.audio_assistant_slot_token_id])
        p_ref = 1.0 / (1.0 + np.exp(-d / 1.5))
        report("stop_ref", PASS if abs(p_ref - p_got) < 0.05 else FAIL,
               f"P(end) codec.cpp {p_got:.3f} vs PyTorch {p_ref:.3f} (text_temperature 1.5)")
    else:
        report("stop_ref", SKIP, "the stop check found no frame")

    codec_src = os.environ.get("MOSS_AUDIO_TOKENIZER_SRC")
    if not codec_src:
        report("parity_voice", SKIP, "set MOSS_AUDIO_TOKENIZER_SRC to the codec dir")
        return
    import soundfile as sf
    import torchaudio
    torchaudio.load = lambda p, *a, **k: (lambda y: (torch.from_numpy(y[0].T.copy()), y[1]))(
        sf.read(str(p), dtype="float32", always_2d=True))
    at = ref._load_audio_tokenizer(audio_tokenizer_pretrained_name_or_path=codec_src, device="cpu")
    wav, s = ref._load_reference_audio(REF_WAV, ref._resolve_audio_tokenizer_sample_rate(at),
                                       ref._resolve_audio_tokenizer_channels(at))
    with torch.no_grad():
        rcodes = ref._normalize_audio_codes(ref._call_audio_encode(at, wav, s)).numpy()
    vm = codec_cpp.Model(CODEC_F32, n_threads=8) if CODEC_F32.exists() else model
    got = codec_cpp.Context(vm).speaker_from_audio(x, sr).slot("ref_codes").reshape(-1, 16)
    n = min(len(got), len(rcodes))
    frac = float((got[:n] == rcodes[:n]).mean())
    if not CODEC_F32.exists():
        report("parity_voice", SKIP, f"{frac:.1%} codes equal with the {CODEC.name} codec; "
                                     f"the >= 90% gate needs {CODEC_F32.name}")
        return
    good = len(got) == len(rcodes) and frac >= 0.90
    report("parity_voice", PASS if good else FAIL, f"{len(got)} vs {len(rcodes)} frames, {frac:.1%} codes equal")


# ── conversion from a clean HF cache ──────────────────────────────────

def check_clean_convert() -> None:
    if os.environ.get("MOSS_TTS_NANO_CLEAN_CONVERT") != "1":
        report("clean_convert", SKIP, "set MOSS_TTS_NANO_CLEAN_CONVERT=1 (downloads ~300 MB)")
        return
    import gguf
    with tempfile.TemporaryDirectory(prefix="moss_nano_clean_") as d:
        d = Path(d)
        env = dict(os.environ, HF_HOME=str(d / "hf"), HF_HUB_DISABLE_TELEMETRY="1")
        repo = "OpenMOSS-Team/MOSS-TTS-Nano-100M"
        codec, bb = d / "codec.gguf", d / "backbone.gguf"
        for cmd in ([sys.executable, str(REPO / "scripts/convert-to-gguf.py"), "--model-id", repo,
                     "--outtype", "F16", "--lm-outtype", "BF16", "-o", str(codec)],
                    [sys.executable, str(REPO / "scripts/convert-backbone-to-gguf.py"), "--model-id", repo,
                     "--output", str(bb), "--outtype", "bf16"]):
            r = subprocess.run(cmd, env=env, capture_output=True, text=True)
            if r.returncode != 0:
                report("clean_convert", FAIL, f"{Path(cmd[1]).name} failed:\n{r.stdout[-1500:]}{r.stderr[-1500:]}")
                return
        rc = gguf.GGUFReader(str(codec))
        kinds = {t.tensor_type.name for t in rc.tensors if t.name.startswith("lm.") and len(t.shape) >= 2}
        has_hash = "moss_audio_tokenizer.spk.encoder_hash" in rc.fields
        rb = gguf.GGUFReader(str(bb))
        arch = rb.fields["general.architecture"].contents()
        has_tok = "tokenizer.ggml.tokens" in rb.fields
        with codec_cpp.TTS(bb, codec) as tts:
            loaded = tts.audio_lm.caps.takes_ref_audio
        ok = has_hash and kinds == {"BF16"} and arch == "starcoder2" and has_tok and loaded
        report("clean_convert", PASS if ok else FAIL,
               f"voice encoder hash {has_hash}, adaptor matrices {sorted(kinds)}, backbone {arch} "
               f"with vocab {has_tok}, loads + clones: {loaded}")


def main() -> int:
    strict = os.environ.get("MOSS_TTS_NANO_STRICT") == "1"
    check_clean_convert()
    if not CODEC.exists() or not BACKBONE.exists():
        report("moss_tts_nano", SKIP, f"missing {CODEC.name} / {BACKBONE.name} in {M}")
    else:
        model = codec_cpp.Model(CODEC, n_threads=8)
        ctx: dict = {}
        with tempfile.TemporaryDirectory(prefix="moss_nano_smoke_") as tmp, \
                codec_cpp.TTS(BACKBONE, CODEC, n_threads=8) as tts:
            tmp = Path(tmp)
            check_metadata(tmp)
            rc = check_voice(model)
            x, sr = read_wav_mono_f32(REF_WAV)
            voice = tts.audio_lm.create_voice(x, sr)
            check_prompt(tts, voice, 0 if rc is None else rc.size // 16)
            check_stop(tts, model, ctx)
            check_synth(tts, tmp)
            check_parity(tts, model, rc, ctx)
    failed = [n for n, s in results if s == FAIL]
    skipped = [n for n, s in results if s == SKIP]
    if failed or (strict and skipped):
        print(f"FAILED: {failed + (skipped if strict else [])}")
        return 1
    print(f"OK ({len(results) - len(skipped)} passed" + (f", SKIPPED: {', '.join(skipped)})" if skipped else ")"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
