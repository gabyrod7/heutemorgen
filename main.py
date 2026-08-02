from pathlib import Path
from email.utils import parsedate_to_datetime
import json
import os
import re
import requests
import feedparser
import ctranslate2
from dotenv import load_dotenv
from faster_whisper import WhisperModel
from openai import OpenAI
from tqdm import tqdm

load_dotenv()

FEED_URL = "https://www.srf.ch/feed/podcast/sd/179ababb-4b36-40b2-951d-92d5c207fe9f.xml"

BASE_DIR = Path(__file__).resolve().parent / "heutemorgen"
AUDIO_DIR = BASE_DIR / "audio"
TRANSCRIPT_DIR = BASE_DIR / "transcripts"
B1_TRANSCRIPT_DIR = BASE_DIR / "b1_transcripts"
DATES_DIR = BASE_DIR / "dates"
STATE_FILE = BASE_DIR / "state.json"

for d in [AUDIO_DIR, TRANSCRIPT_DIR, B1_TRANSCRIPT_DIR, DATES_DIR]:
    d.mkdir(parents=True, exist_ok=True)


def slugify(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9äöüß]+", "-", text)
    return text.strip("-")[:80]


def load_state():
    if STATE_FILE.exists():
        return json.loads(STATE_FILE.read_text())
    return {"seen_ids": []}


def save_state(state):
    STATE_FILE.write_text(json.dumps(state, indent=2))


def get_latest_episode():
    feed = feedparser.parse(FEED_URL)
    if not feed.entries:
        raise RuntimeError("No episodes found.")

    episode = feed.entries[0]
    episode_id = episode.get("id") or episode.get("link") or episode.title

    audio_url = None
    for link in episode.get("links", []):
        if link.get("type", "").startswith("audio"):
            audio_url = link.get("href")
            break

    if not audio_url:
        raise RuntimeError("No audio URL found.")

    return {
        "id": episode_id,
        "title": episode.title,
        "published": episode.get("published", ""),
        "audio_url": audio_url,
    }


def download_audio(episode):
    filename = slugify(episode["title"]) + ".mp3"
    path = AUDIO_DIR / filename

    if path.exists():
        return path

    response = requests.get(episode["audio_url"], timeout=60)
    response.raise_for_status()
    path.write_bytes(response.content)
    return path


def episode_date(episode):
    if not episode["published"]:
        raise RuntimeError("Episode has no published date.")
    return parsedate_to_datetime(episode["published"]).date().isoformat()


def update_symlink(link_path: Path, target_path: Path):
    if link_path.is_symlink():
        link_path.unlink()
    elif link_path.exists():
        raise FileExistsError(f"Cannot create symlink; path already exists: {link_path}")

    link_path.symlink_to(target_path.resolve())


def create_date_links(episode, audio_path: Path, transcript_path: Path, b1_transcript_path: Path):
    date = episode_date(episode)
    update_symlink(DATES_DIR / f"{date}-audio", audio_path)
    update_symlink(DATES_DIR / f"{date}-transcription", transcript_path)
    update_symlink(DATES_DIR / f"{date}-b1-transcription", b1_transcript_path)


def rewrite_transcript_for_b1_german(transcript_path: Path, episode):
    """Rewrite a transcript so it is understandable for B1-level German learners."""
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    transcript = transcript_path.read_text(encoding="utf-8")

    response = client.responses.create(
        model="gpt-4.1-mini",
        instructions=(
            "Du bist ein Deutschlehrer. Schreibe Podcast-Transkripte so um, "
            "dass Menschen mit Deutsch-Niveau B1 sie gut verstehen. "
            "Benutze einfache Sätze, klare Struktur und erkläre schwierige Wörter kurz. "
            "Bleibe inhaltlich nah am Original und schreibe auf Deutsch."
        ),
        input=(
            f"Titel: {episode['title']}\n"
            f"Veröffentlicht: {episode['published']}\n\n"
            "Bitte schreibe dieses Transkript für Deutschlernende auf Niveau B1 um:\n\n"
            f"{transcript}"
        ),
    )

    output_path = B1_TRANSCRIPT_DIR / (transcript_path.stem + "-b1.txt")
    output_path.write_text(response.output_text, encoding="utf-8")
    return output_path


def transcribe(audio_path: Path, episode):
    device = "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"
    print(f"Using {device.upper()} for transcription")
    model = WhisperModel("small", device=device, compute_type="int8")

    segments, info = model.transcribe(
        str(audio_path),
        language="de",
        beam_size=5,
    )

    transcript_path = TRANSCRIPT_DIR / (audio_path.stem + ".txt")

    lines = [
        f"Title: {episode['title']}",
        f"Published: {episode['published']}",
        f"Audio: {episode['audio_url']}",
        "",
    ]

    last_end = 0.0
    with tqdm(total=info.duration, unit="s", desc="Transcribing") as progress:
        for segment in segments:
            lines.append(segment.text.strip())
            progress.update(max(0.0, segment.end - last_end))
            last_end = segment.end

        progress.update(max(0.0, info.duration - last_end))

    transcript_path.write_text("\n".join(lines), encoding="utf-8")
    return transcript_path


def main():
    state = load_state()
    episode = get_latest_episode()

    if episode["id"] in state["seen_ids"]:
        print("No new episode.")
        return

    print("Getting episode with:")
    for key, val in episode.items():
        print(f"{key}: {val}")

    print("Downloading audio")
    audio_path = download_audio(episode)

    print("Transcribing audio file")
    transcript_path = transcribe(audio_path, episode)

    print("Rewriting transcript for B1 German")
    b1_transcript_path = rewrite_transcript_for_b1_german(transcript_path, episode)

    create_date_links(episode, audio_path, transcript_path, b1_transcript_path)

    state["seen_ids"].append(episode["id"])
    save_state(state)

    print(f"Saved transcript: {transcript_path}")
    print(f"Saved B1 transcript: {b1_transcript_path}")
    print(f"Created date links in: {DATES_DIR}")


if __name__ == "__main__":
    main()
