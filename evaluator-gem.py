import os
import tempfile
import time
from pathlib import Path
from urllib.parse import urlparse

import requests
from google import genai
from google.genai import types

from rubric import ClassEvaluation, RUBRIC_SYSTEM_PROMPT

SUPPORTED_EXTENSIONS = {".mp4", ".mov", ".webm", ".mkv", ".avi", ".mp3", ".wav", ".m4a"}


def download_video_from_url(url: str, max_bytes: int = 500 * 1024 * 1024) -> Path:
    parsed = urlparse(url.strip())
    if parsed.scheme not in {"http", "https"}:
        raise ValueError("Only http:// and https:// URLs are supported.")

    suffix = Path(parsed.path).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        suffix = ".mp4"

    tmp_file = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    tmp_path = Path(tmp_file.name)

    try:
        with requests.get(url.strip(), stream=True, timeout=60) as resp:
            resp.raise_for_status()
            downloaded = 0
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if not chunk:
                    continue
                downloaded += len(chunk)
                if downloaded > max_bytes:
                    raise ValueError("Remote recording exceeds the 500 MB limit.")
                tmp_file.write(chunk)
    except Exception:
        tmp_file.close()
        tmp_path.unlink(missing_ok=True)
        raise

    tmp_file.close()
    return tmp_path


def _wait_until_active(client: genai.Client, file_obj, timeout_sec: int = 180):
    start = time.time()
    current = file_obj
    while getattr(current, "state", None) and str(current.state).endswith("PROCESSING"):
        if time.time() - start > timeout_sec:
            raise TimeoutError("Timed out while waiting for media processing on Gemini Files API.")
        time.sleep(3)
        current = client.files.get(name=current.name)
    return current


def evaluate_class_recording(
    media_path: Path,
    api_key: str,
    model_name: str = "gemini-3.8-flash",
) -> ClassEvaluation:
    if not api_key or not api_key.strip():
        raise ValueError("A Gemini API key is required.")

    client = genai.Client(api_key=api_key.strip())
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
            raise RuntimeError("Model returned an empty response.")

        return ClassEvaluation.model_validate_json(response.text)
    finally:
        if uploaded_file is not None:
            try:
                client.files.delete(name=uploaded_file.name)
            except Exception:
                pass