# 8x8 Class Quality Evaluator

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
* **Excellent:** Strong rapport, consistent individual student inclusion, energetic tone, clear flow/homework, and clean camera/AV presence.

---

## How to Run It

### 1. Prerequisites & Environment Setup
1. Open a terminal in the project root folder (`app.py`, `evaluator.py`, `rubric.py`, `requirements.txt`).
2. Create and activate a virtual environment:
   * **Windows (PowerShell):**
     ```powershell
     python -m venv .venv
     .\.venv\Scripts\Activate.ps1
     ```
   * **macOS / Linux:**
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt