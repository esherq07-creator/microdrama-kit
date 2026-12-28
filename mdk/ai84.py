"""AI84.pro voices: one continuous take or a conversation, made as an asynchronous job.

AI84 resells ElevenLabs voices behind its own API and credits. The flow is: create a
job (credits are taken at that moment), poll it for free, then download an MP3 and an
SRT. There are no character timestamps, so shot timing comes from the SRT cues.

Because the job is paid for when it is created, its id is written to disk straight
away. If polling or the download is interrupted, the next run picks the same job up
instead of paying for a second one.
"""
from __future__ import annotations

import hashlib
import json
import time
import uuid
import urllib.error
import urllib.parse
from pathlib import Path

from . import env, http, spend

BASE = "https://api.ai84.pro"
MAX_CHARS = 1_000_000
MAX_TURNS, MAX_TURN_CHARS = 100, 10_000   # per conversation
TURN_PAUSE_MS = 300
POLL_SECONDS = 3
WAIT_SECONDS = 900
# AI84's names for the settings the show bible keeps under their ElevenLabs names.
SETTINGS = {"stability": "stability", "similarity_boost": "similarity", "style": "style",
            "speed": "speed", "use_speaker_boost": "speaker_boost"}


class Ai84Error(RuntimeError):
    status: int | None = None   # the HTTP status, when there was one


def _unwrap(resp) -> dict:
    """AI84's docs show flat responses, but the live estimate endpoint nests them in `data`.
    Accept both, so a paid job's id is never missed over the envelope."""
    if not isinstance(resp, dict):
        return {}
    return resp["data"] if isinstance(resp.get("data"), dict) else resp


def _headers() -> dict:
    key = env.require("AI84_API_KEY", "Copy it from https://ai84.pro/app/api-document (needs purchased credits).")
    return {"xi-api-key": key, "Accept": "application/json"}


def request_body(text: str, voice: dict) -> dict:
    voice_id = voice.get("voice_id")
    if not voice_id or str(voice_id).startswith("REPLACE_"):
        raise SystemExit("voice.voice_id is not set. Find one with: python3 -m mdk voices --search \"deep narrator\"")
    if not text.strip():
        raise Ai84Error("there is no text to speak")
    if len(text) > MAX_CHARS:
        raise Ai84Error(f"the text is {len(text)} characters; AI84 takes at most {MAX_CHARS} per request")
    return {
        "text": text,
        "voice_id": voice_id,
        "model_id": voice.get("model_id", "eleven_v3"),
        "output_format": "mp3_44100_128",
        "with_transcript": True,
        "voice_settings": {theirs: voice[ours] for ours, theirs in SETTINGS.items() if ours in voice},
    }


def estimate_credits(characters: int, model_id: str) -> int | None:
    """Live credit price from AI84's free, keyless estimate endpoint. None if unreachable."""
    try:
        resp = http.request("POST", f"{BASE}/v1/estimate-credit-cost", paid=False, timeout=10, retries=0, body={
            "serviceType": "tts", "provider": "elevenlabs", "baseAmount": characters,
            "options": {"model_id": model_id, "with_transcript": True}})
        return int(_unwrap(resp)["cost"])
    except (http.HttpError, urllib.error.URLError, OSError, KeyError, TypeError, ValueError):
        return None


def cost_usd(characters: int, model_id: str, usd_per_1m_credits: float) -> tuple[float, str]:
    credits = estimate_credits(characters, model_id)
    if credits is None:
        credits, source = -(-characters * 115 // 100), "guess: 1.15 credits per character, live price unavailable"
    else:
        source = "live AI84 price"
    return round(credits / 1e6 * usd_per_1m_credits, 4), \
        f"{credits:,} credits for {characters} characters ({source})"


def _get(path: str, *, raw: bool = False, again: str = ""):
    """Free GET from AI84, with failures turned into a message the user can act on."""
    try:
        return http.request("GET", f"{BASE}{path}", headers=_headers(), paid=False, timeout=300 if raw else 60, raw=raw)
    except (http.HttpError, urllib.error.URLError, OSError) as e:
        if getattr(e, "status", None) == 401:
            again = "The AI84_API_KEY was not accepted."
        err = Ai84Error(f"AI84 request failed. {again}\n{e}")
        err.status = getattr(e, "status", None)
        raise err from None


def account() -> dict:
    return _unwrap(_get("/v1/credits"))


def voices(search: str = "", language: str = "", gender: str = "", limit: int = 20) -> list[dict]:
    query = {k: v for k, v in {"search": search, "language": language, "gender": gender}.items() if v}
    query.update(page=0, page_size=max(1, min(100, limit)))
    return _unwrap(_get(f"/v1/shared-voices?{urllib.parse.urlencode(query)}")).get("voices") or []


def _start(path: str, body: dict) -> dict:
    # No retries: a server error here may come after the credits were taken.
    try:
        resp = http.request("POST", f"{BASE}{path}", headers=_headers(), body=body,
                            paid=True, timeout=120, retries=0)
    except http.HttpError as e:
        hint = {401: "The AI84_API_KEY in .env was not accepted.",
                402: "Not enough AI84 credits.",
                403: "AI84 only allows API use on accounts with purchased, unexpired credits.",
                429: "AI84 is rate limiting. Nothing was charged; wait a minute and run it again."}.get(e.status)
        if hint is None and e.status >= 500:
            hint = "Check https://ai84.pro/app for the job before running it again, so you do not pay twice."
        raise Ai84Error(f"AI84 did not start the voiceover. {hint or ''}\n{e}") from None
    except OSError as e:   # includes URLError and timeouts
        raise Ai84Error("The connection dropped while starting the voiceover, so it may have been charged. "
                        f"Check https://ai84.pro/app before running it again.\n{e}") from None
    return _unwrap(resp)


def _create(body: dict, usd: float) -> dict:
    resp = _start("/v2/text-to-speech/async", body)
    job_id = resp.get("job_id")
    if not job_id:
        raise Ai84Error("AI84 returned no job_id. Check https://ai84.pro/app before running it again.")
    credits = resp.get("credit_cost")
    spend.record("ai84", "voice", body["model_id"], usd, estimated=True,
                 detail=f"{len(body['text'])} characters, {credits if credits is not None else '?'} credits")
    return {"job_id": job_id, "task_id": resp.get("task_id")}   # different ids; downloads need the task


RESUME = "Run the same command again to pick this job up; it will not be charged twice."


def _wait(job_id: str) -> dict:
    return _poll(f"/v2/text-to-speech/async/{urllib.parse.quote(job_id, safe='')}", lambda r: r.get("job") or {})


def _poll(path: str, pick) -> dict:
    deadline = time.monotonic() + WAIT_SECONDS
    while True:
        job = pick(_unwrap(_get(path, again=RESUME)))
        if job.get("status") in ("done", "failed", "error", "cancelled", "expired"):
            return job
        if time.monotonic() >= deadline:
            raise Ai84Error(f"AI84 is still working after {WAIT_SECONDS // 60} minutes. {RESUME}")
        time.sleep(POLL_SECONDS)


def _download(job: dict, kind: str) -> bytes:
    """`kind` is audio or transcript. Goes through AI84's own host, not the signed CDN links,
    so api.ai84.pro is normally the only address the kit needs to reach."""
    if job.get("task_id"):
        task = urllib.parse.quote(str(job["task_id"]), safe="")
        return _get(f"/v1/task/{task}/{kind}", raw=True, again=RESUME)
    # A job can exist without a task. Its signed link is then the only way, and gets no key.
    url = str(job.get(f"{kind}Url") or "")
    if not url.startswith("https://"):
        raise Ai84Error(f"AI84 says the job is done but gave no {kind} link")
    try:
        return http.request("GET", url, paid=False, timeout=300, raw=True)
    except (http.HttpError, OSError) as e:
        raise Ai84Error(f"The {kind} could not be downloaded. {RESUME}\n{e}") from None


def synthesize(text: str, voice: dict, out_mp3: Path, usd: float) -> str | None:
    """One voice. Writes the take to out_mp3 and its subtitles next to it. Returns the SRT text (or None)."""
    return _produce(request_body(text, voice), out_mp3, usd, _create, _wait)


# ---- several voices in one recording ---------------------------------------------------
def dialogue_body(turns: list[tuple[str, str]], voice_ids: dict[str, str], voice: dict) -> dict:
    """`voice_ids` maps each speaker to a voice; `voice` holds the shared model and settings."""
    if not 1 <= len(turns) <= MAX_TURNS:
        raise Ai84Error(f"the conversation has {len(turns)} turns; AI84 takes 1 to {MAX_TURNS} per recording")
    long = next((who for who, text in turns if len(text) > MAX_TURN_CHARS), None)
    if long:
        raise Ai84Error(f"{long} has a turn over {MAX_TURN_CHARS} characters; split it up")
    numbers: dict[str, int] = {}
    for who, _ in turns:
        numbers.setdefault(who, len(numbers) + 1)
    speakers = []
    for who, n in numbers.items():
        single = request_body("x", {**voice, "voice_id": voice_ids.get(who)})   # same checks and names as one voice
        speakers.append({"id": n, **{k: single[k] for k in ("voice_id", "model_id", "voice_settings")}})
    return {"provider": "elevenlabs", "speakers": speakers,
            "inputs": [{"speaker_id": numbers[who], "text": text} for who, text in turns],
            "pause_between_turns_ms": TURN_PAUSE_MS, "output_format": "mp3_44100_128"}


def dialogue_cost_usd(body: dict, usd_per_1m_credits: float) -> tuple[float, str]:
    characters = sum(len(x["text"]) for x in body["inputs"])
    try:
        resp = http.request("POST", f"{BASE}/v2/text-to-dialogue/estimate", body=body, paid=False,
                            timeout=10, retries=0)
        credits, source = int(_unwrap(resp)["estimated_cost"]), "live AI84 price"
    except (http.HttpError, OSError, KeyError, TypeError, ValueError):
        credits, source = -(-characters * 115 // 100), "guess: 1.15 credits per character, live price unavailable"
    return round(credits / 1e6 * usd_per_1m_credits, 4), \
        f"{credits:,} credits for {characters} characters, {len(body['speakers'])} voices ({source})"


def _create_dialogue(body: dict, usd: float) -> dict:
    # The body carries client_task_uuid: sending it again returns the same job, not a second charge.
    resp = _start("/v2/text-to-dialogue/async", body)
    if not resp.get("task_id"):
        raise Ai84Error("AI84 returned no task_id. Check https://ai84.pro/app before running it again.")
    credits = resp.get("credit_cost")
    spend.record("ai84", "voice", body["speakers"][0]["model_id"], usd, estimated=True,
                 detail=f"{len(body['speakers'])} voices, {credits if credits is not None else '?'} credits")
    return {"job_id": resp["task_id"], "task_id": resp["task_id"]}


def _wait_dialogue(task_id: str) -> dict:
    job = _poll(f"/v2/text-to-dialogue/async/{urllib.parse.quote(task_id, safe='')}", lambda r: r)
    return {**job, "task_id": task_id, "errorMessage": job.get("error_message")}


def synthesize_dialogue(body: dict, out_mp3: Path, usd: float) -> None:
    """Several voices in one recording, resumed like synthesize(). AI84 makes no subtitles for
    these, whatever its docs say; timing comes from the gaps between turns instead."""
    _produce(body, out_mp3, usd, _create_dialogue, _wait_dialogue, idempotent=True)


def _produce(body: dict, out_mp3: Path, usd: float, create, wait, idempotent: bool = False) -> str | None:
    fingerprint = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()[:16]
    pending = out_mp3.with_suffix(".ai84-job.json")
    out_mp3.parent.mkdir(parents=True, exist_ok=True)
    saved = json.loads(pending.read_text()) if pending.is_file() else {}
    if saved.get("request") != fingerprint:
        saved = {"request": fingerprint}
    if saved.get("job_id"):
        print(f"[ai84] picking up job {saved['job_id']}, already paid for", flush=True)
    else:
        if idempotent:   # keep the id before sending, so a retry after a dropped connection reuses it
            saved.setdefault("uuid", str(uuid.uuid4()))
            pending.write_text(json.dumps(saved))
            body = {**body, "client_task_uuid": saved["uuid"]}
        saved.update(create(body, usd))
        pending.write_text(json.dumps(saved))
    try:
        job = wait(saved["job_id"])
    except Ai84Error as e:
        if e.status == 404:   # deleted, or made with another account's key: it can never be resumed
            pending.unlink(missing_ok=True)
            raise Ai84Error("AI84 no longer has this job. Running the command again starts, and pays for, "
                            "a new one.") from None
        raise
    job["task_id"] = job.get("task_id") or saved.get("task_id")
    if job["status"] != "done":
        pending.unlink(missing_ok=True)
        raise Ai84Error(f"AI84 could not make this voiceover: {job.get('errorMessage') or 'no reason given'}")
    audio = _download(job, "audio")
    if not audio:
        raise Ai84Error(f"AI84's audio file was empty. {RESUME}")
    srt = None
    if job.get("transcriptUrl"):
        try:
            srt = _download(job, "transcript").decode("utf-8-sig", errors="replace")
        except Ai84Error:
            print("[ai84] the subtitle file could not be downloaded; continuing with the audio", flush=True)
    out_mp3.write_bytes(audio)
    srt_path = out_mp3.with_suffix(".srt")
    if srt:
        srt_path.write_text(srt, encoding="utf-8")
    else:
        srt_path.unlink(missing_ok=True)   # never leave an older take's subtitles beside new audio
    pending.unlink(missing_ok=True)
    return srt
