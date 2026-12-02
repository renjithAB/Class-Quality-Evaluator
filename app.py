import logging
import os
import tempfile
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from evaluator import (
    GEMINI_MODELS,
    OPENROUTER_FREE_MODELS,
    SUPPORTED_EXTENSIONS,
    download_video_from_url,
    evaluate_class_recording,
)

load_dotenv()

logging.basicConfig(
    filename="app_errors.log",
    level=logging.ERROR,
    format="%(asctime)s [%(levelname)s] %(message)s",
)

st.set_page_config(page_title="8x8 Class Quality Evaluator", layout="wide")


def get_secret_or_env(key_name: str) -> str:
    env_val = os.getenv(key_name)
    if env_val and env_val.strip():
        return env_val.strip()
    try:
        secret_val = st.secrets.get(key_name, "")
        return str(secret_val).strip() if secret_val else ""
    except Exception:
        return ""


def render_app() -> None:
    st.session_state.setdefault("is_running", False)
    st.session_state.setdefault("pending_job", None)
    st.session_state.setdefault("last_result", None)
    st.session_state.setdefault("last_error", None)

    is_running = bool(st.session_state["is_running"])

    st.title("8x8 Class Quality Evaluator")
    st.caption(
        "Evaluates online class recordings across rapport, individual student engagement, tone/energy, lesson flow/homework, and camera/AV presence."
    )

    st.warning("Choose openRouter if Gemini dont works.")

    allow_openrouter_testing = os.getenv("ALLOW_OPENROUTER_TESTING", "true").lower() in {
        "1",
        "true",
        "yes",
    }

    with st.sidebar:
        st.header("Provider & Model")
        provider_options = ["Gemini"] + (
            ["OpenRouter (Testing)"] if allow_openrouter_testing else []
        )
        provider = st.selectbox(
            "Provider", options=provider_options, index=0, disabled=is_running
        )

        if provider == "Gemini":
            model_name = st.selectbox(
                "Gemini Model", options=GEMINI_MODELS, index=0, disabled=is_running
            )
            default_key = get_secret_or_env("GEMINI_API_KEY")
            user_api_key = st.text_input(
                "Gemini API Key (optional if set on server)",
                type="password",
                value="",
                disabled=is_running,
            )
            transcript_or_notes = ""
        else:
            model_name = st.selectbox(
                "OpenRouter Model",
                options=OPENROUTER_FREE_MODELS,
                index=0,
                disabled=is_running,
            )
            default_key = get_secret_or_env("OPENROUTER_API_KEY")
            user_api_key = st.text_input(
                "OpenRouter API Key (optional if set in .env)",
                type="password",
                value="",
                disabled=is_running,
            )
            transcript_or_notes = st.text_area(
                "Transcript / Spoken Notes (optional for testing)",
                placeholder="Paste transcript or speech notes if testing frame-only models...",
                height=110,
                disabled=is_running,
            )

        active_api_key = (user_api_key or default_key).strip()

        st.divider()
        st.markdown(
            "**Privacy Note:** Recordings are processed ephemerally and deleted from temporary storage and remote file APIs immediately after evaluation."
        )

    tab_upload, tab_url = st.tabs(["Upload Recording", "Recording Link"])

    with tab_upload:
        uploaded_file = st.file_uploader(
            "Choose a class recording file",
            type=[ext.lstrip(".") for ext in sorted(SUPPORTED_EXTENSIONS)],
            disabled=is_running,
        )
        if st.button(
            "Evaluating..." if is_running else "Evaluate Uploaded Recording",
            type="primary",
            key="btn_upload",
            disabled=is_running,
        ):
            if not uploaded_file:
                st.error("Please choose a recording file before starting evaluation.")
            elif not active_api_key:
                st.error("No API key is available. Enter an API key or configure it in secrets.")
            else:
                suffix = Path(uploaded_file.name).suffix.lower() or ".mp4"
                tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
                tmp.write(uploaded_file.getbuffer())
                tmp.close()
                st.session_state["last_error"] = None
                st.session_state["pending_job"] = {
                    "media_path": tmp.name,
                    "provider": provider,
                    "model_name": model_name,
                    "api_key": active_api_key,
                    "transcript_or_notes": transcript_or_notes,
                }
                st.session_state["is_running"] = True
                st.rerun()

    with tab_url:
        recording_url = st.text_input(
            "Direct recording URL (http/https)", disabled=is_running
        )
        if st.button(
            "Evaluating..." if is_running else "Evaluate From Link",
            type="primary",
            key="btn_url",
            disabled=is_running,
        ):
            if not recording_url.strip():
                st.error("Please enter a recording link before starting evaluation.")
            elif not active_api_key:
                st.error("No API key is available. Enter an API key or configure it in secrets.")
            else:
                st.session_state["last_error"] = None
                st.session_state["pending_job"] = {
                    "url": recording_url.strip(),
                    "provider": provider,
                    "model_name": model_name,
                    "api_key": active_api_key,
                    "transcript_or_notes": transcript_or_notes,
                }
                st.session_state["is_running"] = True
                st.rerun()

    if st.session_state["is_running"] and st.session_state["pending_job"]:
        job = st.session_state["pending_job"]
        temp_media_path: Path | None = None
        try:
            if "media_path" in job:
                temp_media_path = Path(job["media_path"])
            elif "url" in job:
                with st.spinner("Fetching recording..."):
                    temp_media_path = download_video_from_url(job["url"])

            with st.spinner(
                f"Evaluating class recording via {job['provider']} ({job['model_name']})..."
            ):
                result = evaluate_class_recording(
                    media_path=temp_media_path,
                    provider=job["provider"],
                    model_name=job["model_name"],
                    api_key=job["api_key"],
                    transcript_or_notes=job["transcript_or_notes"],
                )
            st.session_state["last_result"] = result
            st.session_state["last_error"] = None
        except Exception as exc:
            logging.exception("Evaluation failed")
            st.session_state["last_error"] = str(exc)
        finally:
            if temp_media_path is not None:
                temp_media_path.unlink(missing_ok=True)
            st.session_state["pending_job"] = None
            st.session_state["is_running"] = False
            st.rerun()

    if st.session_state["last_error"]:
        st.error(st.session_state["last_error"])

    result = st.session_state["last_result"]
    if result is not None:
        st.divider()
        col1, col2 = st.columns([1, 2])
        with col1:
            st.metric("Quality Rating", result.quality_rating)
            st.metric("Confidence", result.confidence)
        with col2:
            st.subheader("Summary")
            st.write(result.summary)

        st.subheader("Dimension Breakdown")
        for dim in result.dimensions:
            with st.expander(f"{dim.dimension} — {dim.score}/5", expanded=True):
                for obs in dim.observations:
                    st.markdown(f"- {obs}")

        c_pos, c_imp = st.columns(2)
        with c_pos:
            st.subheader("Strengths")
            for item in result.strengths:
                st.markdown(f"- {item}")
        with c_imp:
            st.subheader("Areas for Improvement")
            for item in result.areas_for_improvement:
                st.markdown(f"- {item}")

        if result.potential_caveats:
            st.subheader("Caveats & Notes")
            for note in result.potential_caveats:
                st.markdown(f"- {note}")


try:
    render_app()
except Exception as exc:
    logging.exception("Unhandled top-level error in Streamlit app")
    st.error("Something went wrong while loading the application. Please refresh and try again.")