# heutemorgen

A small Python script that fetches the latest SRF "HeuteMorgen" podcast episode, downloads the audio, and transcribes it with `faster-whisper`.

## Requirements

- Python 3.12+
- `uv`
- CUDA-capable setup for Whisper transcription

## Usage

Install dependencies:

```bash
uv sync
```

Run the script:
```bash
./run.sh
```

Generated files are stored under `heutemorgen/`:

- `audio/` — downloaded MP3 files
- `transcripts/` — text transcriptions
- `dates/` — date-based symlinks to audio and transcript files
- `state.json` — tracks already processed episodes

To play a downloaded audio file:

```bash
./play.sh heutemorgen/audio/<file>.mp3
```
