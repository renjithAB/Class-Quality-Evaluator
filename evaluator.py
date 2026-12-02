import base64
import io
import json
import os
import re
import tempfile
import time
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import httpx
import requests
from google import genai
from google.genai import types
from openai import OpenAI
from PIL import Image

from rubric import ClassEvaluation, RUBRIC_SYSTEM_PROMPT

SUPPORTED_EXTENSIONS = {".mp4", ".mov", ".webm", ".mkv", ".avi", ".mp3", ".wav", ".m4a"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".webm", ".mkv", ".avi"}

GEMINI_MODELS = ["gemini-3.6-flash", "gemini-3.5-flash-lite"]
OPENROUTER_FREE_MODELS = ["openrouter/free"]
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

_JARGON_REPLACEMENTS = [
    (re.compile(r"\b(sampled|extracted)\s+frames?\b", re.IGNORECASE), "visual moments from the recording"),
    (re.compile(r"\bframes?\s+\d+(\s*[-–to]+\s*\d+)?\b", re.IGNORECASE), "parts of the recording"),
    (re.compile(r"\bframe\s+\d+\b", re.IGNORECASE), "a moment in the recording"),
    (re.compile(r"\bimage\s+\d+\b", re.IGNORECASE), "a view from the recording"),
    (re.compile(r"\bmissing\s+transcript\b", re.IGNORECASE), "missing spoken audio or speech details"),
    (re.compile(r"\bwithout\s+transcript\b", re.IGNORECASE), "without spoken audio or speech details"),
    (re.compile(r"\bno\s+transcript\b", re.IGNORECASE), "no spoken audio or speech details"),
    (re.compile(r"\btranscript\b", re.IGNORECASE), "spoken audio details"),
]


def _humanize_message(text: str) -> str:
    cleaned = text.strip()
    for pattern, replacement in _JARGON_REPLACEMENTS:
        cleaned = pattern.sub(replacement, cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
    return cleaned


def _friendly_api_error(exc: Exception) -> str:
    if isinstance(exc, (json.JSONDecodeError, ValueError)):
        return "The evaluation service returned an incomplete or unexpected response. Please try again."
    raw = str(exc)
    lower = raw.lower()
    if (
        "api_key_invalid" in lower
        or "api key not valid" in lower
        or "invalid_api_key" in lower
        or "401" in lower
        or "missing gemini_api_key" in lower
        or "missing openrouter_api_key" in lower
    ):
        return "The API key is missing, invalid, or expired. Please check your key and try again."
    if "quota" in lower or "rate limit" in lower or "429" in lower or "resource_exhausted" in lower:
        return "The evaluation service is temporarily busy or has reached its usage limit. Please wait a moment and try again."
    if "permission_denied" in lower or "403" in lower:
        return "Access was denied for the configured API key. Please verify your key permissions."
    if "timeout" in lower or "timed out" in lower:
        return "The evaluation took too long to finish. Please try a shorter recording or try again."
    if (
        "connection" in lower
        or "network" in lower
        or "unreachable" in lower
        or "unsupportedprotocol" in lower
        or "name or service not known" in lower
        or "getaddrinfo" in lower
    ):
        return "Unable to connect to the evaluation service right now. Please check your network connection and try again."
    if "unsupported" in lower or "mime" in lower or "invalid_argument" in lower:
        return "This recording format or file could not be processed. Please try a standard MP4, MOV, WebM, or audio file."
    return "Unable to complete the evaluation right now. Please check your recording and try again."


def _clear_malformed_proxy_env() -> None:
    """Removes HTTP(S)_PROXY env vars if they lack a scheme, which breaks httpx."""
    for var in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
        val = os.environ.get(var)
        if val is not None:
            cleaned = val.strip()
            if not cleaned or not (cleaned.startswith("http://") or cleaned.startswith("https://")):
                os.environ.pop(var, None)


def _normalize_media_url(url: str) -> str:
    """Converts common Google Drive share/view URLs into direct download URLs."""
    cleaned = url.strip()
    parsed = urlparse(cleaned)
    host = parsed.netloc.lower()

    if "drive.google.com" in host:
        match = re.search(r"/file/d/([a-zA-Z0-9_-]+)", parsed.path)
        file_id = match.group(1) if match else ""
        if not file_id:
            qs = parse_qs(parsed.query)
            file_id = (qs.get("id") or [""])[0].strip()
        if file_id:
            return f"https://drive.google.com/uc?export=download&id={file_id}"

    if "docs.google.com" in host:
        match = re.search(r"/d/([a-zA-Z0-9_-]+)", parsed.path)
        if match:
            return f"https://drive.google.com/uc?export=download&id={match.group(1)}"

    return cleaned


def _looks_like_html(path: Path) -> bool:
    try:
        head = path.read_bytes()[:2048].lstrip().lower()
    except OSError:
        return False
    return head.startswith(b"<!doctype html") or head.startswith(b"<html") or b"<head" in head[:300]


def download_video_from_url(url: str, max_bytes: int = 500 * 1024 * 1024) -> Path:
    resolved_url = _normalize_media_url(url)
    parsed = urlparse(resolved_url)
    if parsed.scheme not in {"http", "https"}:
        raise ValueError("Please enter a valid link starting with http:// or https://.")

    suffix = Path(parsed.path).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        suffix = ".mp4"

    tmp_file = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    tmp_path = Path(tmp_file.name)

    try:
        session = requests.Session()
        headers = {"User-Agent": "Mozilla/5.0"}
        resp = session.get(resolved_url, stream=True, timeout=60, headers=headers)
        resp.raise_for_status()

        content_type = (resp.headers.get("Content-Type") or "").lower()
        if "text/html" in content_type and "drive.google.com" in resolved_url:
            html_preview = resp.text[:8192]
            confirm_match = re.search(r'name="confirm"\s+value="([^"]+)"', html_preview) or re.search(
                r"confirm=([0-9A-Za-z_-]+)", html_preview
            )
            uuid_match = re.search(r'name="uuid"\s+value="([^"]+)"', html_preview)
            params = dict(parse_qs(parsed.query))
            params["export"] = ["download"]
            if confirm_match:
                params["confirm"] = [confirm_match.group(1)]
            if uuid_match:
                params["uuid"] = [uuid_match.group(1)]
            resp.close()
            resp = session.get(
                "https://drive.google.com/uc",
                params={k: v[0] for k, v in params.items()},
                stream=True,
                timeout=60,
                headers=headers,
            )
            resp.raise_for_status()

        downloaded = 0
        for chunk in resp.iter_content(chunk_size=1024 * 1024):
            if not chunk:
                continue
            downloaded += len(chunk)
            if downloaded > max_bytes:
                tmp_file.close()
                tmp_path.unlink(missing_ok=True)
                raise ValueError("The linked recording is larger than the 500 MB limit.")
            tmp_file.write(chunk)
        resp.close()
        session.close()
    except ValueError:
        tmp_file.close()
        tmp_path.unlink(missing_ok=True)
        raise
    except Exception as exc:
        tmp_file.close()
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(
            "Could not download the recording from that link. Please check that the link is direct and publicly accessible."
        ) from exc

    tmp_file.close()

    if _looks_like_html(tmp_path):
        tmp_path.unlink(missing_ok=True)
        raise ValueError(
            "The link returned a web page instead of a media file. If using Google Drive, set sharing to 'Anyone with the link can view' and use a direct file link."
        )

    return tmp_path


def _wait_until_active(client: genai.Client, file_obj, timeout_sec: int = 180):
    start = time.time()
    current = file_obj
    while getattr(current, "state", None) and str(current.state).endswith("PROCESSING"):
        if time.time() - start > timeout_sec:
            raise TimeoutError("The recording took too long to prepare for analysis. Please try again.")
        time.sleep(3)
        current = client.files.get(name=current.name)
    return current


def _to_str_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [_humanize_message(str(item)) for item in value if _humanize_message(str(item))]
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return []
        lines = [
            _humanize_message(line.lstrip("-*• ").strip())
            for line in text.splitlines()
            if _humanize_message(line.lstrip("-*• ").strip())
        ]
        return lines if len(lines) > 1 else [_humanize_message(text)]
    cleaned = _humanize_message(str(value))
    return [cleaned] if cleaned else []


def _extract_json_object_text(raw_text: str) -> str:
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned, re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        cleaned = cleaned[start : end + 1]
    return cleaned


def _normalize_evaluation_payload(raw_text: str) -> dict[str, Any]:
    cleaned = _extract_json_object_text(raw_text)
    if not cleaned:
        raise ValueError("No evaluation response was returned for this recording.")

    data = json.loads(cleaned)
    if not isinstance(data, dict):
        raise ValueError("Received an unexpected response format while evaluating the recording.")

    if isinstance(data.get("summary"), str):
        data["summary"] = _humanize_message(data["summary"])

    for list_field in ("strengths", "areas_for_improvement", "potential_caveats"):
        data[list_field] = _to_str_list(data.get(list_field))

    dimensions = data.get("dimensions")
    if isinstance(dimensions, list):
        for dim in dimensions:
            if isinstance(dim, dict):
                if isinstance(dim.get("dimension"), str):
                    dim["dimension"] = _humanize_message(dim["dimension"])
                dim["observations"] = _to_str_list(dim.get("observations"))
                try:
                    dim["score"] = max(1, min(5, int(dim.get("score", 3))))
                except (TypeError, ValueError):
                    dim["score"] = 3

    return data


def enforce_rubric_rating(evaluation: ClassEvaluation) -> ClassEvaluation:
    """Enforces consistent Poor / Average / Good / Excellent mapping from dimension scores."""
    if not evaluation.dimensions:
        return evaluation

    avg_score = sum(d.score for d in evaluation.dimensions) / len(evaluation.dimensions)
    min_score = min(d.score for d in evaluation.dimensions)

    if avg_score < 2.2 or min_score == 1:
        evaluation.quality_rating = "Poor"
    elif avg_score < 3.4:
        evaluation.quality_rating = "Average"
    elif avg_score < 4.3:
        evaluation.quality_rating = "Good"
    else:
        evaluation.quality_rating = "Excellent"

    return evaluation


def evaluate_with_gemini(
    media_path: Path,
    api_key: str | None = None,
    model_name: str = "gemini-3.6-flash",
) -> ClassEvaluation:
    _clear_malformed_proxy_env()
    resolved_key = (api_key or os.getenv("GEMINI_API_KEY") or "").strip()
    if not resolved_key:
        raise ValueError("No API key is configured for evaluation.")

    client = genai.Client(api_key=resolved_key)
    uploaded_file = None

    try:
        uploaded_file = client.files.upload(file=str(media_path))
        uploaded_file = _wait_until_active(client, uploaded_file)

        response = client.models.generate_content(
            model=model_name,
            contents=[
                uploaded_file,
                "Evaluate this online class recording according to the rubric and return structured JSON.",
            ],
            config=types.GenerateContentConfig(
                system_instruction=RUBRIC_SYSTEM_PROMPT,
                response_mime_type="application/json",
                response_schema=ClassEvaluation,
                temperature=0.2,
            ),
        )

        if not response.text:
            raise RuntimeError("No evaluation response was returned for this recording.")

        normalized = _normalize_evaluation_payload(response.text)
        parsed = ClassEvaluation.model_validate(normalized)
        return enforce_rubric_rating(parsed)
    except Exception as exc:
        raise RuntimeError(_friendly_api_error(exc)) from exc
    finally:
        if uploaded_file is not None:
            try:
                client.files.delete(name=uploaded_file.name)
            except Exception:
                pass


def _extract_video_frames(media_path: Path, max_frames: int = 4) -> list[Image.Image]:
    """Extracts up to max_frames evenly spaced frames from a video."""
    if media_path.suffix.lower() not in VIDEO_EXTENSIONS:
        return []
    try:
        import cv2
    except ImportError:
        return []

    cap = cv2.VideoCapture(str(media_path))
    if not cap.isOpened():
        return []

    frames: list[Image.Image] = []
    try:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if total_frames <= 0:
            return []
        step = max(1, total_frames // max_frames)
        for idx in range(0, total_frames, step):
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, bgr = cap.read()
            if ok and bgr is not None:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                frames.append(Image.fromarray(rgb))
            if len(frames) >= max_frames:
                break
    finally:
        cap.release()

    return frames


def _encode_image_b64(img: Image.Image) -> str:
    img = img.copy()
    img.thumbnail((480, 270))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=65)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def evaluate_with_openrouter(
    media_path: Path,
    transcript_or_notes: str = "",
    api_key: str | None = None,
    model_name: str = "openrouter/free",
) -> ClassEvaluation:
    """Evaluates a recording using sampled visuals and optional spoken notes."""
    _clear_malformed_proxy_env()
    resolved_key = (api_key or os.getenv("OPENROUTER_API_KEY") or "").strip()
    if not resolved_key:
        raise ValueError("No API key is configured for evaluation.")

    frames = _extract_video_frames(media_path, max_frames=4)
    cleaned_notes = transcript_or_notes.strip()

    if not frames and not cleaned_notes:
        raise RuntimeError(
            "Could not read visual content from this recording and no spoken notes were provided. "
            "Try a supported video file or add spoken notes about the session."
        )

    http_client = httpx.Client(
        timeout=httpx.Timeout(connect=20.0, read=90.0, write=30.0, pool=20.0)
    )
    client = OpenAI(
        base_url=OPENROUTER_BASE_URL,
        api_key=resolved_key,
        http_client=http_client,
        max_retries=2,
    )

    prompt_text = (
        f"Recording name: {media_path.name}\n"
        f"Visual moments available: {len(frames)}\n"
        f"Spoken notes or class observations: {cleaned_notes or 'None provided'}\n"
        "Assess the class using the rubric and output ONLY valid JSON matching this schema:\n"
        f"{ClassEvaluation.model_json_schema()}"
    )

    content: list[dict] = [{"type": "text", "text": prompt_text}]
    for frame in frames:
        b64 = _encode_image_b64(frame)
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
            }
        )

    resp = None
    try:
        for attempt in range(3):
            try:
                resp = client.chat.completions.create(
                    model=model_name,
                    temperature=0.2,
                    messages=[
                        {"role": "system", "content": RUBRIC_SYSTEM_PROMPT},
                        {"role": "user", "content": content},
                    ],
                )
                break
            except Exception as exc:
                if attempt < 2:
                    time.sleep(2 * (attempt + 1))
                else:
                    raise RuntimeError(_friendly_api_error(exc)) from exc
    finally:
        http_client.close()

    if resp is None:
        raise RuntimeError("No response was received from the evaluation service.")

    raw = (resp.choices[0].message.content or "").strip()
    try:
        normalized = _normalize_evaluation_payload(raw)
        parsed = ClassEvaluation.model_validate(normalized)
        return enforce_rubric_rating(parsed)
    except Exception as exc:
        raise RuntimeError(_friendly_api_error(exc)) from exc


def evaluate_class_recording(
    media_path: Path,
    provider: str = "Gemini",
    model_name: str = "gemini-3.6-flash",
    api_key: str | None = None,
    transcript_or_notes: str = "",
) -> ClassEvaluation:
    if provider == "Gemini":
        return evaluate_with_gemini(
            media_path=media_path,
            api_key=api_key,
            model_name=model_name,
        )
    if provider == "OpenRouter (Testing)":
        return evaluate_with_openrouter(
            media_path=media_path,
            transcript_or_notes=transcript_or_notes,
            api_key=api_key,
            model_name=model_name,
        )
    raise ValueError("Selected evaluation mode is not supported.")