# Transcribe: Speaker Diarization + Multilingual Transcription

This project builds a full pipeline from raw meeting audio to speaker-attributed transcript.

Core scripts:
- [`multiscale_diar_decoder_infer.py`](multiscale_diar_decoder_infer.py) — diarization (who spoke and when)
- [`rttm_to_multilingual_transcript.py`](rttm_to_multilingual_transcript.py) — transcription over diarized segments (what was said)

---

## Business logic: from audio to transcript

### 1) Input
- Source audio: [`audio.wav`](audio.wav)
- Manifest: [`input_manifest.json`](input_manifest.json)

Goal: produce structured output **who / when / what** for calls, meetings, QA, analytics.

### 2) Diarization step
Run [`multiscale_diar_decoder_infer.py`](multiscale_diar_decoder_infer.py):
- loads NeMo diarization config from [`diar_infer_meeting.yaml`](diar_infer_meeting.yaml)
- validates MSDD keys
- runs `NeuralDiarizer`
- writes RTTM timeline to [`output/pred_rttms/audio.rttm`](output/pred_rttms/audio.rttm)

Why needed: ASR alone gives plain text, but not speaker boundaries. RTTM provides speaker turns and timestamps.

### 3) Transcription step
Run [`rttm_to_multilingual_transcript.py`](rttm_to_multilingual_transcript.py):
- parses RTTM segments
- merges short adjacent segments (same speaker)
- cuts source audio into segment WAV files under [`output/pred_rttms/asr_segments`](output/pred_rttms/asr_segments)
- routes each segment through multilingual ASR candidates (`ru/en/uk`)
- selects best hypothesis by score + penalties (repeat suppression)
- writes final artifacts:
  - speaker transcript: [`output/pred_rttms/audio_transcript.txt`](output/pred_rttms/audio_transcript.txt)
  - structured JSON: [`output/pred_rttms/audio_transcript.json`](output/pred_rttms/audio_transcript.json)
  - plain text: [`output/pred_rttms/audio_transcript_plain.txt`](output/pred_rttms/audio_transcript_plain.txt)

Why needed: this converts diarization timeline into readable and machine-consumable text.

---

## OOP architecture

Implemented in [`rttm_to_multilingual_transcript.py`](rttm_to_multilingual_transcript.py):
- `Segment`, `TranscriptEntry`, `PipelineSettings` (dataclasses)
- `RTTMParser`
- `AudioSegmentExporter`
- `TextPostProcessor`
- `ASRBackend` interface
- `NemoBackend`, `WhisperBackend`
- `LanguageRouter`
- `TranscriptWriter`
- `TranscriptionPipeline`

Implemented in [`multiscale_diar_decoder_infer.py`](multiscale_diar_decoder_infer.py):
- `MSDDConfigCheck` (dataclass)
- `DiarizationRunner`

---

## Run instructions

## 0) Environment
From project root [`/home/fallenreds/Projects/transcribe`](/home/fallenreds/Projects/transcribe):

```bash
./venv/bin/python --version
```

## 1) Run diarization (generate RTTM)

```bash
./venv/bin/python multiscale_diar_decoder_infer.py \
  --config-path=. \
  --config-name=diar_infer_meeting.yaml \
  diarizer.manifest_filepath=input_manifest.json \
  diarizer.out_dir=output
```

Expected output:
- [`output/pred_rttms/audio.rttm`](output/pred_rttms/audio.rttm)

## 2) Run transcription over RTTM

### Recommended HQ mode (slow, best quality)

```bash
./venv/bin/python rttm_to_multilingual_transcript.py \
  --audio audio.wav \
  --rttm output/pred_rttms/audio.rttm \
  --out-dir output/pred_rttms \
  --backend whisper \
  --quality hq \
  --asr-model-whisper large-v3 \
  --device cuda \
  --beam-size 10 \
  --best-of 10 \
  --merge-gap-sec 0.6 \
  --min-segment-sec 1.4
```

### Fast mode (quicker, lower quality)

```bash
./venv/bin/python rttm_to_multilingual_transcript.py \
  --audio audio.wav \
  --rttm output/pred_rttms/audio.rttm \
  --out-dir output/pred_rttms \
  --backend whisper \
  --quality fast \
  --device cuda
```

### Pure NeMo backend (optional)

```bash
./venv/bin/python rttm_to_multilingual_transcript.py \
  --audio audio.wav \
  --rttm output/pred_rttms/audio.rttm \
  --out-dir output/pred_rttms \
  --backend nemo \
  --quality hq \
  --device cuda
```

Note: in some environments, UA hybrid NeMo model may be incompatible; then prefer `whisper` backend for stronger Ukrainian detection.

---

## Outputs

- [`output/pred_rttms/audio.rttm`](output/pred_rttms/audio.rttm) — diarization timeline
- [`output/pred_rttms/audio_transcript.txt`](output/pred_rttms/audio_transcript.txt) — speaker-attributed transcript
- [`output/pred_rttms/audio_transcript.json`](output/pred_rttms/audio_transcript.json) — structured transcript
- [`output/pred_rttms/audio_transcript_plain.txt`](output/pred_rttms/audio_transcript_plain.txt) — plain text
