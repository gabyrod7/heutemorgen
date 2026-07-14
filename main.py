from pathlib import Path
from email.utils import parsedate_to_datetime
import json
import re
import requests
import feedparser
from faster_whisper import WhisperModel
from tqdm import tqdm

FEED_URL = "https://www.srf.ch/feed/podcast/sd/179ababb-4b36-40b2-951d-92d5c207fe9f.xml"

BASE_DIR = Path(__file__).resolve().parent / "heutemorgen"
AUDIO_DIR = BASE_DIR / "audio"
TRANSCRIPT_DIR = BASE_DIR / "transcripts"
DATES_DIR = BASE_DIR / "dates"
STATE_FILE = BASE_DIR / "state.json"

for d in [AUDIO_DIR, TRANSCRIPT_DIR, DATES_DIR]:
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


def create_date_links(episode, audio_path: Path, transcript_path: Path):
    date = episode_date(episode)
    update_symlink(DATES_DIR / f"{date}-audio", audio_path)
    update_symlink(DATES_DIR / f"{date}-transcription", transcript_path)


def transcribe(audio_path: Path, episode):
    model = WhisperModel("small", device="cuda", compute_type="int8")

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

    create_date_links(episode, audio_path, transcript_path)

    state["seen_ids"].append(episode["id"])
    save_state(state)

    print(f"Saved transcript: {transcript_path}")
    print(f"Created date links in: {DATES_DIR}")


if __name__ == "__main__":
    main()
