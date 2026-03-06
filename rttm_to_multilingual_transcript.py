"""Speaker-attributed multilingual transcription pipeline.

This module converts diarization RTTM + source audio into speaker-attributed text files.
The implementation follows OOP composition to keep each processing step isolated and readable.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import soundfile as sf
from nemo.collections.asr.models import ASRModel

try:
    from faster_whisper import WhisperModel
except Exception:
    WhisperModel = None


@dataclass
class Segment:
    """Represents one diarization segment."""

    start: float
    end: float
    speaker: str

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


@dataclass
class TranscriptEntry:
    """Represents one final transcript line bound to a diarization segment."""

    start: float
    end: float
    speaker: str
    text: str
    language: str


@dataclass
class PipelineSettings:
    """Runtime settings passed through all pipeline components."""

    audio_path: str
    rttm_path: str
    out_dir: str
    backend: str
    quality: str
    batch_size: int
    device: str
    asr_model_ru: str
    asr_model_en: str
    asr_model_uk: str
    asr_model_whisper: str
    whisper_compute_type: Optional[str]
    beam_size: int
    best_of: int
    merge_gap_sec: float
    min_segment_sec: float


class RTTMParser:
    """Parses RTTM and merges diarization segments for stable ASR."""

    @staticmethod
    def parse(path: str) -> List[Segment]:
        segments: List[Segment] = []
        with open(path, "r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split()
                if len(parts) < 8 or parts[0] != "SPEAKER":
                    continue
                start = float(parts[3])
                duration = float(parts[4])
                speaker = parts[7]
                segments.append(Segment(start=start, end=start + duration, speaker=speaker))
        return segments

    @staticmethod
    def merge_adjacent(segments: List[Segment], gap_sec: float, min_duration: float) -> List[Segment]:
        if not segments:
            return []

        merged: List[Segment] = [segments[0]]
        for seg in segments[1:]:
            prev = merged[-1]
            same_speaker = seg.speaker == prev.speaker
            close_gap = (seg.start - prev.end) <= gap_sec

            if same_speaker and close_gap:
                prev.end = max(prev.end, seg.end)
            else:
                merged.append(Segment(seg.start, seg.end, seg.speaker))

        return [segment for segment in merged if segment.duration >= min_duration]


class AudioSegmentExporter:
    """Loads source audio and exports per-segment WAV chunks for ASR inference."""

    def __init__(self, audio_path: str):
        self.audio_path = audio_path
        self.audio, self.sample_rate = sf.read(audio_path)
        if getattr(self.audio, "ndim", 1) > 1:
            # Convert stereo to mono for stable ASR behavior across backends.
            self.audio = self.audio.mean(axis=1)

    def export(self, segments: List[Segment], target_dir: Path, min_samples: int) -> Tuple[List[Segment], List[str]]:
        target_dir.mkdir(parents=True, exist_ok=True)
        kept_segments: List[Segment] = []
        paths: List[str] = []

        for idx, seg in enumerate(segments):
            start_index = max(0, int(round(seg.start * self.sample_rate)))
            end_index = min(len(self.audio), int(round(seg.end * self.sample_rate)))
            if end_index <= start_index:
                continue

            chunk = self.audio[start_index:end_index]
            if len(chunk) < min_samples:
                continue

            path = target_dir / f"seg_{idx:05d}_{seg.speaker}.wav"
            sf.write(str(path), chunk, self.sample_rate)
            kept_segments.append(seg)
            paths.append(str(path))

        return kept_segments, paths


class TextPostProcessor:
    """Contains text normalization helpers used by all backends."""

    @staticmethod
    def collapse_repetitions(text: str, max_repeat: int = 2) -> str:
        tokens = text.split()
        if not tokens:
            return text

        out = [tokens[0]]
        run = 1
        for token in tokens[1:]:
            if token.lower() == out[-1].lower():
                run += 1
                if run <= max_repeat:
                    out.append(token)
            else:
                run = 1
                out.append(token)
        return " ".join(out)

    @staticmethod
    def repetition_penalty(text: str) -> float:
        tokens = [token for token in text.lower().split() if token]
        if len(tokens) < 6:
            return 0.0

        repeats = sum(1 for i in range(1, len(tokens)) if tokens[i] == tokens[i - 1])
        return repeats / max(1, len(tokens) - 1)


class ASRBackend:
    """Backend interface for multilingual ASR."""

    def transcribe_for_language(self, segment_path: str, language: str) -> Tuple[str, float, str]:
        raise NotImplementedError

    def detect_language(self, segment_path: str) -> Tuple[Optional[str], float]:
        return None, 0.0


class NemoBackend(ASRBackend):
    """NeMo multi-model backend (one model per language)."""

    def __init__(self, settings: PipelineSettings, post: TextPostProcessor):
        self.settings = settings
        self.post = post
        self.models: Dict[str, ASRModel] = {}
        self._load_models()

    def _load_models(self) -> None:
        candidates = {
            "ru": self.settings.asr_model_ru,
            "en": self.settings.asr_model_en,
            "uk": self.settings.asr_model_uk,
        }
        for lang, model_name in candidates.items():
            try:
                model = ASRModel.from_pretrained(model_name)
                self.models[lang] = model.to(self.settings.device)
                print(f"Loaded {lang} model: {model_name}")
            except Exception as exc:
                print(f"[WARN] Failed to load {lang} model '{model_name}': {exc}")

        if not self.models:
            raise RuntimeError("No NeMo ASR model loaded successfully")

    def transcribe_for_language(self, segment_path: str, language: str) -> Tuple[str, float, str]:
        if language not in self.models:
            return "", -999.0, language

        model = self.models[language]
        hypotheses = model.transcribe(
            audio=[segment_path],
            batch_size=self.settings.batch_size,
            return_hypotheses=True,
            num_workers=0,
            verbose=False,
        )
        hypothesis = hypotheses[0]
        text = (hypothesis.text if hasattr(hypothesis, "text") else str(hypothesis)).strip()
        text = self.post.collapse_repetitions(text)

        raw_score = float(getattr(hypothesis, "score", -10.0) if getattr(hypothesis, "score", None) is not None else -10.0)
        score = raw_score - 4.0 * self.post.repetition_penalty(text)
        return text, score, language


class WhisperBackend(ASRBackend):
    """faster-whisper backend with language detection and forced-language decoding."""

    def __init__(self, settings: PipelineSettings, post: TextPostProcessor):
        if WhisperModel is None:
            raise RuntimeError("faster-whisper is not installed in this environment")

        self.settings = settings
        self.post = post
        compute_type = settings.whisper_compute_type or ("float16" if settings.device == "cuda" else "int8")
        self.model = WhisperModel(settings.asr_model_whisper, device=settings.device, compute_type=compute_type)
        print(
            f"Loaded whisper model: {settings.asr_model_whisper} | "
            f"device={settings.device} | compute_type={compute_type}"
        )

    def detect_language(self, segment_path: str) -> Tuple[Optional[str], float]:
        segment_iterator, info = self.model.transcribe(
            segment_path,
            task="transcribe",
            language=None,
            beam_size=max(2, min(4, self.settings.beam_size)),
            best_of=max(2, min(4, self.settings.best_of)),
            vad_filter=True,
            condition_on_previous_text=False,
            temperature=0.0,
            word_timestamps=False,
        )
        _ = list(segment_iterator)
        language = getattr(info, "language", None)
        probability = float(getattr(info, "language_probability", 0.0) or 0.0)
        return language, probability

    def transcribe_for_language(self, segment_path: str, language: str) -> Tuple[str, float, str]:
        segment_iterator, info = self.model.transcribe(
            segment_path,
            language=language,
            task="transcribe",
            beam_size=self.settings.beam_size,
            best_of=self.settings.best_of,
            vad_filter=True,
            condition_on_previous_text=False,
            temperature=0.0,
            word_timestamps=False,
        )
        decoded_segments = list(segment_iterator)
        text = " ".join(seg.text.strip() for seg in decoded_segments).strip()
        text = self.post.collapse_repetitions(text)

        if decoded_segments:
            avg_logprob = sum(getattr(seg, "avg_logprob", -10.0) for seg in decoded_segments) / len(decoded_segments)
            avg_no_speech = sum(getattr(seg, "no_speech_prob", 0.0) for seg in decoded_segments) / len(decoded_segments)
            score = float(avg_logprob) - float(avg_no_speech)
        else:
            score = -12.0

        detected_language = getattr(info, "language", language)
        return text, score, detected_language


class LanguageRouter:
    """Produces language candidates for each segment and selects the best transcript."""

    def __init__(self, backend_name: str):
        self.backend_name = backend_name

    @staticmethod
    def _map_auto_language(language: Optional[str]) -> Optional[str]:
        mapping = {
            "ru": "ru",
            "en": "en",
            "uk": "uk",
            "pl": "uk",
            "be": "uk",
        }
        return mapping.get((language or "").lower(), None)

    def candidate_languages(self, backend: ASRBackend, segment_path: str) -> List[Tuple[str, float]]:
        if self.backend_name == "nemo":
            return [(lang, 0.0) for lang in ("ru", "en", "uk")]

        detected_language, probability = backend.detect_language(segment_path)
        mapped = self._map_auto_language(detected_language)
        if mapped is not None and probability >= 0.35:
            # Prefer the detected language but still keep fallback paths if needed.
            return [(mapped, 0.35)]

        return [(lang, 0.0) for lang in ("ru", "en", "uk")]


class TranscriptWriter:
    """Persists transcript artifacts (.txt/.json/.plain)."""

    @staticmethod
    def _format_timestamp(seconds: float) -> str:
        milliseconds = int(round((seconds % 1) * 1000))
        total = int(seconds)
        sec = total % 60
        minute = (total // 60) % 60
        hour = total // 3600
        if hour > 0:
            return f"{hour:02d}:{minute:02d}:{sec:02d}.{milliseconds:03d}"
        return f"{minute:02d}:{sec:02d}.{milliseconds:03d}"

    def write(self, entries: List[TranscriptEntry], out_dir: str, base_name: str) -> None:
        output_dir = Path(out_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        txt_path = output_dir / f"{base_name}_transcript.txt"
        json_path = output_dir / f"{base_name}_transcript.json"
        plain_path = output_dir / f"{base_name}_transcript_plain.txt"

        formatted_lines = [
            f"[{self._format_timestamp(item.start)}-{self._format_timestamp(item.end)}] "
            f"{item.speaker}: {item.text}"
            for item in entries
        ]
        plain_text = " ".join(item.text for item in entries if item.text).strip()

        txt_path.write_text("\n".join(formatted_lines) + "\n", encoding="utf-8")
        plain_path.write_text(plain_text + "\n", encoding="utf-8")
        json_path.write_text(json.dumps([asdict(item) for item in entries], ensure_ascii=False, indent=2), encoding="utf-8")

        print(f"Saved speaker transcript: {txt_path}")
        print(f"Saved json transcript:    {json_path}")
        print(f"Saved plain transcript:   {plain_path}")


class TranscriptionPipeline:
    """Orchestrates RTTM parsing, audio slicing, ASR decoding and artifact writing."""

    def __init__(self, settings: PipelineSettings):
        self.settings = settings
        self.post = TextPostProcessor()
        self.rttm = RTTMParser()
        self.writer = TranscriptWriter()
        self.router = LanguageRouter(settings.backend)

        self.backend: ASRBackend
        if settings.backend == "nemo":
            self.backend = NemoBackend(settings, self.post)
        else:
            self.backend = WhisperBackend(settings, self.post)

    def run(self) -> None:
        raw_segments = self.rttm.parse(self.settings.rttm_path)
        merged_segments = self.rttm.merge_adjacent(
            raw_segments,
            gap_sec=self.settings.merge_gap_sec,
            min_duration=self.settings.min_segment_sec,
        )
        if not merged_segments:
            raise RuntimeError("No valid RTTM segments found")

        out_dir = Path(self.settings.out_dir)
        segment_dir = out_dir / "asr_segments"

        exporter = AudioSegmentExporter(self.settings.audio_path)
        kept_segments, segment_paths = exporter.export(
            merged_segments,
            segment_dir,
            min_samples=int(0.20 * exporter.sample_rate),
        )
        if not segment_paths:
            raise RuntimeError("No segment audio files prepared for ASR")

        entries: List[TranscriptEntry] = []
        for segment, segment_path in zip(kept_segments, segment_paths):
            candidates = self._collect_candidates(segment_path)
            if not candidates:
                entries.append(TranscriptEntry(segment.start, segment.end, segment.speaker, "", "unknown"))
                continue

            best_language, best_text, _, detected_language = max(candidates, key=lambda item: item[2])
            entries.append(
                TranscriptEntry(
                    start=segment.start,
                    end=segment.end,
                    speaker=segment.speaker,
                    text=best_text,
                    language=detected_language or best_language,
                )
            )

        base_name = Path(self.settings.audio_path).stem
        self.writer.write(entries=entries, out_dir=self.settings.out_dir, base_name=base_name)

    def _collect_candidates(self, segment_path: str) -> List[Tuple[str, str, float, str]]:
        candidates: List[Tuple[str, str, float, str]] = []
        for language, language_bias in self.router.candidate_languages(self.backend, segment_path):
            text, score, detected_language = self.backend.transcribe_for_language(segment_path, language)
            if not text and score <= -999.0:
                # Missing NeMo model language branch.
                continue
            candidates.append((language, text, score + language_bias, detected_language))
        return candidates


def parse_cli_args() -> PipelineSettings:
    """Parses CLI arguments and returns normalized pipeline settings."""
    parser = argparse.ArgumentParser(description="Generate speaker-attributed multilingual transcript from RTTM + audio")
    parser.add_argument("--audio", required=True, help="Path to source wav")
    parser.add_argument("--rttm", required=True, help="Path to RTTM")
    parser.add_argument("--out-dir", default="output/pred_rttms", help="Output folder")
    parser.add_argument("--backend", choices=["nemo", "whisper"], default="whisper")
    parser.add_argument("--quality", choices=["fast", "hq"], default="hq")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])

    parser.add_argument("--asr-model-ru", default="stt_ru_conformer_ctc_large", help="NeMo RU model")
    parser.add_argument("--asr-model-en", default="stt_en_conformer_ctc_large", help="NeMo EN model")
    parser.add_argument("--asr-model-uk", default="stt_ua_fastconformer_hybrid_large_pc", help="NeMo UK/UA model")

    parser.add_argument("--asr-model-whisper", default="large-v3", help="faster-whisper model name")
    parser.add_argument("--whisper-compute-type", default=None, help="float16/int8/int8_float16")
    parser.add_argument("--beam-size", type=int, default=10)
    parser.add_argument("--best-of", type=int, default=10)
    parser.add_argument("--merge-gap-sec", type=float, default=0.50)
    parser.add_argument("--min-segment-sec", type=float, default=1.20)

    args = parser.parse_args()

    # Fast profile lightly lowers quality to reduce runtime.
    if args.quality == "fast":
        if args.beam_size == 10:
            args.beam_size = 5
        if args.best_of == 10:
            args.best_of = 5
        if args.merge_gap_sec == 0.50:
            args.merge_gap_sec = 0.35
        if args.min_segment_sec == 1.20:
            args.min_segment_sec = 0.90

    return PipelineSettings(
        audio_path=args.audio,
        rttm_path=args.rttm,
        out_dir=args.out_dir,
        backend=args.backend,
        quality=args.quality,
        batch_size=args.batch_size,
        device=args.device,
        asr_model_ru=args.asr_model_ru,
        asr_model_en=args.asr_model_en,
        asr_model_uk=args.asr_model_uk,
        asr_model_whisper=args.asr_model_whisper,
        whisper_compute_type=args.whisper_compute_type,
        beam_size=args.beam_size,
        best_of=args.best_of,
        merge_gap_sec=args.merge_gap_sec,
        min_segment_sec=args.min_segment_sec,
    )


def main() -> None:
    """CLI entrypoint."""
    settings = parse_cli_args()
    pipeline = TranscriptionPipeline(settings)
    pipeline.run()


if __name__ == "__main__":
    main()
