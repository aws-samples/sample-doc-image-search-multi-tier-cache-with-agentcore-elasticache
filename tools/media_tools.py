"""
Media tools — transcribe MP4/MOV, extract GPS metadata, summarize.

Uses Amazon Transcribe (async job API) to convert audio to text with
speaker labels and language detection. Metadata (duration, GPS coordinates
when present, device, resolution) is extracted deterministically with
pymediainfo. A companion summarize tool orchestrates transcribe → LLM summary
→ PDF and returns presigned S3 URLs.

All outputs land under webapp/media/{conversation_id}/ in the docs bucket.
"""

import json
import logging
import os
import re
import time
from urllib.parse import urlparse

import boto3
from botocore.config import Config
from strands import tool

import image_cache

logger = logging.getLogger(__name__)

REGION = os.environ.get("AWS_REGION", "us-east-1")
BUCKET = os.environ.get("AGENT_SESSION_BUCKET", "")

_transcribe = boto3.client("transcribe", region_name=REGION,
                           config=Config(read_timeout=300, retries={"max_attempts": 3}))
_s3 = boto3.client("s3", region_name=REGION)

_MEDIA_EXTS = {".mp4", ".m4v", ".mov", ".mp3", ".wav", ".m4a", ".flac"}


def _parse_s3_uri(s3_uri: str) -> tuple[str, str]:
    p = urlparse(s3_uri)
    return p.netloc, p.path.lstrip("/")


def _presign(bucket: str, key: str, ttl: int = 3600) -> str:
    return _s3.generate_presigned_url(
        "get_object", Params={"Bucket": bucket, "Key": key}, ExpiresIn=ttl)


def _sanitize_job_name(name: str) -> str:
    # Transcribe job names: [0-9a-zA-Z._-]{1,200}
    return re.sub(r"[^0-9a-zA-Z._-]", "-", name)[:180]


def _media_prefix(conversation_id: str) -> str:
    return f"webapp/media/{conversation_id or 'default'}"


# ---------------------------------------------------------------------------
# extract_media_metadata — pymediainfo, deterministic, no LLM
# ---------------------------------------------------------------------------
@tool
def extract_media_metadata(s3_uri: str) -> str:
    """Extract technical + GPS metadata from a media file (MP4/MOV/MP3/WAV/...).

    Downloads the file from S3, runs pymediainfo, and returns duration, codec,
    resolution, recording device/model, recorded_at timestamp, and GPS coordinates
    when present in the container metadata (common on phone-recorded videos).

    Returns JSON:
      {"duration_seconds": float, "container": "...", "video_codec": "...",
       "audio_codec": "...", "resolution": "1920x1080",
       "recorded_at": "2024-05-01T13:22:05Z" | null,
       "device_make": "...", "device_model": "...",
       "gps": {"lat": float, "lon": float, "altitude": float} | null}

    GPS is null when the file has no coordinate metadata (many re-exported /
    edited MP4s strip it). This is a limitation of the source file, not the tool.
    """
    try:
        from pymediainfo import MediaInfo
    except Exception as exc:
        return json.dumps({"error": f"pymediainfo not available: {exc}"})

    try:
        bucket, key = _parse_s3_uri(s3_uri)
        # Stream to a local temp path — pymediainfo needs a file path
        tmp = f"/tmp/{os.path.basename(key)}"
        _s3.download_file(bucket, key, tmp)
        mi = MediaInfo.parse(tmp)

        general = next((t.to_data() for t in mi.tracks if t.track_type == "General"), {})
        video = next((t.to_data() for t in mi.tracks if t.track_type == "Video"), {})
        audio = next((t.to_data() for t in mi.tracks if t.track_type == "Audio"), {})

        duration_ms = general.get("duration") or video.get("duration")
        duration_s = float(duration_ms) / 1000.0 if duration_ms else None

        # GPS often lives as ISO 6709 strings like "+37.7749-122.4194+15.000/"
        gps = None
        for field in ("comapplequicktimelocationiso6709",
                      "xyz", "location", "gps_coordinates"):
            raw = general.get(field)
            if raw:
                m = re.match(r"^([+-]\d+\.\d+)([+-]\d+\.\d+)(?:([+-]\d+\.\d+))?", str(raw))
                if m:
                    gps = {
                        "lat": float(m.group(1)),
                        "lon": float(m.group(2)),
                        "altitude": float(m.group(3)) if m.group(3) else None,
                    }
                    break

        out = {
            "duration_seconds": duration_s,
            "container": general.get("format"),
            "video_codec": video.get("format"),
            "audio_codec": audio.get("format"),
            "resolution": (f"{video.get('width')}x{video.get('height')}"
                           if video.get("width") and video.get("height") else None),
            "recorded_at": general.get("recorded_date") or general.get("tagged_date"),
            "device_make": general.get("com_apple_quicktime_make") or general.get("performer"),
            "device_model": general.get("com_apple_quicktime_model") or general.get("encoded_application"),
            "gps": gps,
        }
        try:
            os.remove(tmp)
        except Exception:
            pass
        return json.dumps({k: v for k, v in out.items() if v is not None})
    except Exception as exc:
        logger.exception("extract_media_metadata failed")
        return json.dumps({"error": str(exc)})


# ---------------------------------------------------------------------------
# transcribe_media — Amazon Transcribe async job, polled to completion
# ---------------------------------------------------------------------------
def _transcribe_output_key(conv: str, base_name: str) -> str:
    return f"{_media_prefix(conv)}/{base_name}.transcript.json"


def _plain_transcript_key(conv: str, base_name: str) -> str:
    return f"{_media_prefix(conv)}/{base_name}.transcript.txt"


@tool
def transcribe_media(s3_uri: str, language: str = "auto",
                     speaker_labels: bool = True,
                     max_speakers: int = 4) -> str:
    """Transcribe an audio/video file in S3 with Amazon Transcribe.

    Handles language auto-detection, speaker diarization, and stores both the
    full Transcribe JSON and a clean plain-text transcript in S3.

    Args:
        s3_uri:         S3 URI of the media (mp4, mov, m4v, mp3, wav, m4a, flac).
        language:       "auto" (default) to let Transcribe detect, or a specific
                        language code like "en-US", "es-ES".
        speaker_labels: Turn on speaker diarization. Default True.
        max_speakers:   Cap on distinct speakers (2-10). Ignored when False.

    Returns JSON:
      {"language": "en-US", "duration_seconds": 630.2,
       "transcript_uri": "s3://.../file.transcript.json",
       "transcript_url": "<presigned>",
       "plain_text_uri":  "s3://.../file.transcript.txt",
       "plain_text_url":  "<presigned>",
       "transcript_text": "<up to 12k chars for the model to read directly>",
       "segments": [{"start": 0.0, "end": 4.2, "speaker": "spk_0", "text": "..."}]}
    """
    try:
        bucket, key = _parse_s3_uri(s3_uri)
        ext = os.path.splitext(key)[1].lower()
        if ext not in _MEDIA_EXTS:
            return json.dumps({"error": f"Unsupported media extension: {ext}"})

        base = os.path.splitext(os.path.basename(key))[0]
        conv = image_cache.current_conversation()
        job = _sanitize_job_name(f"{conv}-{base}-{int(time.time())}")

        params = {
            "TranscriptionJobName": job,
            "Media": {"MediaFileUri": s3_uri},
            "OutputBucketName": bucket,
            "OutputKey": _transcribe_output_key(conv, base),
        }
        if language == "auto":
            params["IdentifyLanguage"] = True
        else:
            params["LanguageCode"] = language
        if speaker_labels:
            params["Settings"] = {
                "ShowSpeakerLabels": True,
                "MaxSpeakerLabels": max(2, min(10, max_speakers)),
            }
        # Media format is required when key has no recognisable extension; safe to include.
        fmt = ext.lstrip(".")
        params["MediaFormat"] = {"m4a": "mp4", "m4v": "mp4", "mov": "mp4"}.get(fmt, fmt)

        logger.info("[transcribe] starting job=%s uri=%s language=%s speakers=%s",
                    job, s3_uri, language, speaker_labels)
        _transcribe.start_transcription_job(**params)

        # Poll — Transcribe short-video jobs finish in 30-90s; large videos take
        # a few minutes. Cap at 12 minutes to stay under the runtime timeout.
        deadline = time.time() + 720
        while time.time() < deadline:
            resp = _transcribe.get_transcription_job(TranscriptionJobName=job)
            status = resp["TranscriptionJob"]["TranscriptionJobStatus"]
            if status == "COMPLETED":
                break
            if status == "FAILED":
                reason = resp["TranscriptionJob"].get("FailureReason", "unknown")
                return json.dumps({"error": f"Transcribe job failed: {reason}"})
            time.sleep(5)
        else:
            return json.dumps({"error": f"Transcribe job timed out after 12 minutes: {job}"})

        # Result is at OutputBucket/OutputKey (in the same bucket, so download it)
        out_key = _transcribe_output_key(conv, base)
        body = _s3.get_object(Bucket=bucket, Key=out_key)["Body"].read()
        result = json.loads(body)

        language_code = result.get("results", {}).get("language_code") or \
            resp["TranscriptionJob"].get("LanguageCode")
        duration = resp["TranscriptionJob"].get("Media", {}).get("MediaFileUri") and \
            resp["TranscriptionJob"].get("Transcript") and \
            resp["TranscriptionJob"].get("CompletionTime")
        # Duration isn't directly reported; use audio_segments if present.
        segments_raw = result.get("results", {}).get("audio_segments", []) or []
        duration_s = segments_raw[-1]["end_time"] if segments_raw else None

        # Build clean plain-text transcript, optionally speaker-labelled.
        parts = []
        segs_out = []
        for seg in segments_raw:
            speaker = seg.get("speaker_label", "")
            text = seg.get("transcript", "").strip()
            start = float(seg.get("start_time", 0))
            end = float(seg.get("end_time", 0))
            prefix = f"[{speaker}] " if speaker else ""
            parts.append(f"{prefix}{text}")
            segs_out.append({"start": start, "end": end,
                             "speaker": speaker or None, "text": text})
        if not parts:
            # Fallback: single transcript blob
            single = (result.get("results", {}).get("transcripts") or [{}])[0].get("transcript", "")
            parts = [single]
        plain_text = "\n".join(parts).strip()

        plain_key = _plain_transcript_key(conv, base)
        _s3.put_object(Bucket=bucket, Key=plain_key,
                       Body=plain_text.encode("utf-8"), ContentType="text/plain")

        return json.dumps({
            "language": language_code,
            "duration_seconds": float(duration_s) if duration_s else None,
            "transcript_uri": f"s3://{bucket}/{out_key}",
            "transcript_url": _presign(bucket, out_key),
            "plain_text_uri": f"s3://{bucket}/{plain_key}",
            "plain_text_url": _presign(bucket, plain_key),
            "transcript_text": plain_text[:12000],
            "segments": segs_out[:400],  # bound response size
        })
    except Exception as exc:
        logger.exception("transcribe_media failed")
        return json.dumps({"error": str(exc)})


# ---------------------------------------------------------------------------
# summarize_media — orchestrator: transcribe + metadata + PDF summary to S3
# ---------------------------------------------------------------------------
@tool
def summarize_media(s3_uri: str, style: str = "brief") -> str:
    """One-shot: transcribe + extract metadata + prepare a summary payload.

    This is a convenience tool. It runs `transcribe_media` and
    `extract_media_metadata`, then returns the raw materials the model needs to
    write a summary. The MODEL should read the returned transcript + metadata
    and produce the summary text, then call `generate_pdf` (Artifact MCP) or
    `generate_pdf_report` to save the summary PDF to S3.

    Args:
        s3_uri: S3 URI of the video/audio file.
        style:  hint for the model — "brief" | "detailed" | "action-items".

    Returns JSON:
      {"transcript_text": "...", "language": "...", "duration_seconds": N,
       "metadata": {...}, "recommended_pdf_key": "webapp/media/{conv}/{base}.summary.pdf",
       "style": "brief"}
    """
    try:
        # Run transcription first
        t = json.loads(transcribe_media(s3_uri))
        if "error" in t:
            return json.dumps(t)

        # Extract metadata in parallel-of-mind (but sequentially — pymediainfo is fast)
        m = json.loads(extract_media_metadata(s3_uri))

        conv = image_cache.current_conversation()
        base = os.path.splitext(os.path.basename(s3_uri))[0]
        recommended_pdf_key = f"{_media_prefix(conv)}/{base}.summary.pdf"

        return json.dumps({
            "transcript_text": t.get("transcript_text", ""),
            "language": t.get("language"),
            "duration_seconds": t.get("duration_seconds"),
            "metadata": m,
            "recommended_pdf_key": recommended_pdf_key,
            "recommended_bucket": BUCKET,
            "style": style,
            "hint": ("Read the transcript_text and metadata; produce a summary "
                     "in the requested style; then call generate_pdf (MCP) or "
                     "generate_pdf_report saving to "
                     f"s3://{BUCKET}/{recommended_pdf_key}"),
        })
    except Exception as exc:
        logger.exception("summarize_media failed")
        return json.dumps({"error": str(exc)})
