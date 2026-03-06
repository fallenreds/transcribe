import argparse
import json
from pathlib import Path

import soundfile as sf
from nemo.collections.asr.models import ASRModel

try:
    from faster_whisper import WhisperModel
except Exception:
    WhisperModel = None


def parse_rttm(rttm_path: str):
    segments = []
    with open(rttm_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 8 or parts[0] != "SPEAKER":
                continue
            start = float(parts[3])
            dur = float(parts[4])
            speaker = parts[7]
            end = start + dur
            segments.append(
                {
                    "start": start,
                    "end": end,
                    "duration": dur,
                    "speaker": speaker,
                }
            )
    return segments


def merge_short_adjacent_segments(segments, gap_sec=0.25, min_duration=0.70):
    if not segments:
        return []
    merged = [segments[0].copy()]
    for seg in segments[1:]:
        prev = merged[-1]
        same_speaker = seg["speaker"] == prev["speaker"]
        close_gap = (seg["start"] - prev["end"]) <= gap_sec
        if same_speaker and close_gap:
            prev["end"] = max(prev["end"], seg["end"])
            prev["duration"] = prev["end"] - prev["start"]
        else:
            merged.append(seg.copy())

    return [s for s in merged if s["duration"] >= min_duration]


def format_ts(sec: float) -> str:
    ms = int(round((sec % 1) * 1000))
    total = int(sec)
    s = total % 60
    m = (total // 60) % 60
    h = total // 3600
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"
    return f"{m:02d}:{s:02d}.{ms:03d}"


def main():
    parser = argparse.ArgumentParser(
        description="Generate speaker-attributed multilingual transcript from RTTM + audio"
    )
    parser.add_argument("--audio", required=True, help="Path to source wav")
    parser.add_argument("--rttm", required=True, help="Path to RTTM")
    parser.add_argument("--out-dir", default="output/pred_rttms", help="Output folder")
    parser.add_argument("--backend", choices=["nemo", "whisper"], default="whisper")
    parser.add_argument("--quality", choices=["fast", "hq"], default="hq")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument(
        "--asr-model-ru",
        default="stt_ru_conformer_ctc_large",
        help="NeMo RU model",
    )
    parser.add_argument(
        "--asr-model-en",
        default="stt_en_conformer_ctc_large",
        help="NeMo EN model",
    )
    parser.add_argument(
        "--asr-model-uk",
        default="stt_ua_fastconformer_hybrid_large_pc",
        help="NeMo UK/UA model",
    )
    parser.add_argument("--asr-model-whisper", default="large-v3", help="faster-whisper model name")
    parser.add_argument("--whisper-compute-type", default=None, help="float16/int8/int8_float16")
    parser.add_argument("--beam-size", type=int, default=10)
    parser.add_argument("--best-of", type=int, default=10)
    parser.add_argument("--merge-gap-sec", type=float, default=0.50)
    parser.add_argument("--min-segment-sec", type=float, default=1.20)
    args = parser.parse_args()

    if args.quality == "fast":
        if args.beam_size == 10:
            args.beam_size = 5
        if args.best_of == 10:
            args.best_of = 5
        if args.merge_gap_sec == 0.50:
            args.merge_gap_sec = 0.35
        if args.min_segment_sec == 1.20:
            args.min_segment_sec = 0.90

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seg_dir = out_dir / "asr_segments"
    seg_dir.mkdir(parents=True, exist_ok=True)

    segments = parse_rttm(args.rttm)
    segments = merge_short_adjacent_segments(
        segments,
        gap_sec=args.merge_gap_sec,
        min_duration=args.min_segment_sec,
    )
    if not segments:
        raise RuntimeError("No valid RTTM segments found")

    audio, sr = sf.read(args.audio)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)

    # Export segment wavs for ASR
    segment_paths = []
    kept = []
    for i, seg in enumerate(segments):
        st = max(0, int(round(seg["start"] * sr)))
        en = min(len(audio), int(round(seg["end"] * sr)))
        if en <= st:
            continue
        chunk = audio[st:en]
        if len(chunk) < int(0.20 * sr):
            continue
        p = seg_dir / f"seg_{i:05d}_{seg['speaker']}.wav"
        sf.write(str(p), chunk, sr)
        segment_paths.append(str(p))
        kept.append(seg)

    if not segment_paths:
        raise RuntimeError("No segment audio files prepared for ASR")

    models = {}
    whisper_model = None

    if args.backend == "nemo":
        requested_models = {
            "ru": args.asr_model_ru,
            "en": args.asr_model_en,
            "uk": args.asr_model_uk,
        }
        for lang, model_name in requested_models.items():
            try:
                model = ASRModel.from_pretrained(model_name)
                model = model.to(args.device)
                models[lang] = model
                print(f"Loaded {lang} model: {model_name}")
            except Exception as e:
                print(f"[WARN] Failed to load {lang} model '{model_name}': {e}")

        if not models:
            raise RuntimeError("No NeMo ASR model loaded successfully")
    else:
        if WhisperModel is None:
            raise RuntimeError("faster-whisper is not installed in this environment")

        if args.whisper_compute_type:
            compute_type = args.whisper_compute_type
        else:
            compute_type = "float16" if args.device == "cuda" else "int8"

        whisper_model = WhisperModel(
            args.asr_model_whisper,
            device=args.device,
            compute_type=compute_type,
        )
        print(
            f"Loaded whisper model: {args.asr_model_whisper} | device={args.device} | compute_type={compute_type}"
        )

    def _repetition_penalty(text: str) -> float:
        toks = [t for t in text.lower().split() if t]
        if len(toks) < 6:
            return 0.0
        rep = 0
        for i in range(1, len(toks)):
            if toks[i] == toks[i - 1]:
                rep += 1
        return rep / max(1, len(toks) - 1)

    def _collapse_repetitions(text: str, max_repeat: int = 2) -> str:
        toks = text.split()
        if not toks:
            return text
        out = [toks[0]]
        run = 1
        for tok in toks[1:]:
            if tok.lower() == out[-1].lower():
                run += 1
                if run <= max_repeat:
                    out.append(tok)
            else:
                run = 1
                out.append(tok)
        return " ".join(out)

    def transcribe_one(model, path: str):
        hyps = model.transcribe(
            audio=[path],
            batch_size=args.batch_size,
            return_hypotheses=True,
            num_workers=0,
            verbose=False,
        )
        hyp = hyps[0]
        text = (hyp.text if hasattr(hyp, "text") else str(hyp)).strip()
        text = _collapse_repetitions(text)
        raw_score = float(getattr(hyp, "score", -10.0) if getattr(hyp, "score", None) is not None else -10.0)
        rep_pen = _repetition_penalty(text)
        score = raw_score - 4.0 * rep_pen
        return text, score

    def transcribe_one_whisper(path: str, lang: str):
        seg_iter, info = whisper_model.transcribe(
            path,
            language=lang,
            task="transcribe",
            beam_size=args.beam_size,
            best_of=args.best_of,
            vad_filter=True,
            condition_on_previous_text=False,
            temperature=0.0,
            word_timestamps=False,
        )
        segs = list(seg_iter)
        text = " ".join(s.text.strip() for s in segs).strip()
        text = _collapse_repetitions(text)
        if segs:
            avg_logprob = sum(getattr(s, "avg_logprob", -10.0) for s in segs) / len(segs)
            avg_no_speech = sum(getattr(s, "no_speech_prob", 0.0) for s in segs) / len(segs)
            score = float(avg_logprob) - float(avg_no_speech)
        else:
            score = -12.0
        detected_language = getattr(info, "language", lang)
        return text, score, detected_language

    def detect_language_whisper(path: str):
        seg_iter, info = whisper_model.transcribe(
            path,
            task="transcribe",
            language=None,
            beam_size=max(2, min(4, args.beam_size)),
            best_of=max(2, min(4, args.best_of)),
            vad_filter=True,
            condition_on_previous_text=False,
            temperature=0.0,
            word_timestamps=False,
        )
        _ = list(seg_iter)
        lang = getattr(info, "language", None)
        prob = float(getattr(info, "language_probability", 0.0) or 0.0)
        return lang, prob

    results = []
    lines = []
    full_text = []
    for seg, seg_path in zip(kept, segment_paths):
        candidates = []
        if args.backend == "nemo":
            for lang in ["ru", "en", "uk"]:
                if lang not in models:
                    continue
                text, score = transcribe_one(models[lang], seg_path)
                detected_lang = lang
                candidates.append((lang, text, score, detected_lang))
        else:
            auto_lang, auto_prob = detect_language_whisper(seg_path)
            lang_map = {
                "ru": "ru",
                "en": "en",
                "uk": "uk",
                "pl": "uk",
                "be": "uk",
            }
            mapped = lang_map.get((auto_lang or "").lower(), None)

            if mapped is not None and auto_prob >= 0.35:
                text, score, detected_lang = transcribe_one_whisper(seg_path, mapped)
                score += 0.35
                candidates.append((mapped, text, score, detected_lang))
            else:
                for lang in ["ru", "en", "uk"]:
                    text, score, detected_lang = transcribe_one_whisper(seg_path, lang)
                    candidates.append((lang, text, score, detected_lang))

        if not candidates:
            text = ""
            detected_language = "unknown"
        else:
            selected_lang, text, _, detected_language = max(candidates, key=lambda x: x[2])
            if not detected_language:
                detected_language = selected_lang
        line = f"[{format_ts(seg['start'])}-{format_ts(seg['end'])}] {seg['speaker']}: {text}"
        lines.append(line)
        if text:
            full_text.append(text)
        results.append(
            {
                "start": seg["start"],
                "end": seg["end"],
                "speaker": seg["speaker"],
                "text": text,
                "language": detected_language,
            }
        )

    base_name = Path(args.audio).stem
    txt_path = out_dir / f"{base_name}_transcript.txt"
    json_path = out_dir / f"{base_name}_transcript.json"
    plain_path = out_dir / f"{base_name}_transcript_plain.txt"

    txt_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    plain_path.write_text(" ".join(full_text).strip() + "\n", encoding="utf-8")
    json_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Saved speaker transcript: {txt_path}")
    print(f"Saved json transcript:    {json_path}")
    print(f"Saved plain transcript:   {plain_path}")


if __name__ == "__main__":
    main()
