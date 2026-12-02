# Class Quality Evaluator

An AI-powered Streamlit application that evaluates online class recordings and classifies session quality into **Poor**, **Average**, **Good**, or **Excellent**, paired with structured, actionable coaching feedback.

---

## Overview & Evaluation Rubric

Rather than relying on superficial visual cues (such as a virtual background), the evaluator scores each recording across five instructional and audiovisual dimensions (1–5 scale):

1. **Opening & Rapport Building:** Warm welcome, settling-in check-in, and welcoming new joiners before jumping into instruction.
2. **Individual Student Engagement:** Calling on learners individually and creating two-way participation rather than one-way lecturing.
3. **Tone, Energy & Warmth:** Encouraging, upbeat, and age-appropriate vocal delivery and pacing.
4. **Lesson Flow & Homework:** Clear concept progression, understanding checks, and explicit homework or next steps.
5. **Camera Presence & AV Clarity:** Consistent tutor camera visibility, adequate lighting, clear audio, and legible visual aids.

### Rating Calibration
* **Poor:** Major gaps in rapport, student engagement, or vocal energy, or severe camera/AV issues (e.g., camera off while teaching or non-interactive delivery).
* **Average:** Partial strengths (such as structured slides or occasional questions) offset by clear gaps in interaction, energy, homework clarity, or AV setup.
* **Good:** Warm, structured teaching with broad student participation and minor areas for polish.
* **Excellent:** Strong rapport, consistent individual student inclusion, energetic tone, clear flow/homework, and clean AV presence.

---

## Project Structure

```text
├── app.py             # Streamlit UI, upload/link handling, session locking, and error logging
├── evaluator.py       # Multimodal Gemini & OpenRouter evaluation pipeline, score normalization, and friendly error mapping
├── rubric.py          # Pydantic output schemas and rubric system instructions
├── requirements.txt   # Python dependencies
└── README.md          # Setup, architecture, and privacy documentation