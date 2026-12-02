from typing import Literal
from pydantic import BaseModel, Field

QualityTier = Literal["Poor", "Average", "Good", "Excellent"]


class DimensionAssessment(BaseModel):
    dimension: str = Field(description="Rubric dimension name")
    score: int = Field(ge=1, le=5, description="Score from 1 (very weak) to 5 (strong)")
    observations: list[str] = Field(
        description="Clear, plain-language observations about what happened or what could not be observed"
    )


class ClassEvaluation(BaseModel):
    quality_rating: QualityTier = Field(
        description="Final rating mapped to Poor, Average, Good, or Excellent"
    )
    confidence: Literal["Low", "Medium", "High"] = Field(
        description="Confidence based on clip completeness and clarity"
    )
    summary: str = Field(
        description="Concise 2-3 sentence summary explaining the overall rating in plain language"
    )
    dimensions: list[DimensionAssessment] = Field(
        description="Evaluation across key teaching, interaction, and AV dimensions"
    )
    strengths: list[str] = Field(description="Concrete strengths observed in the recording")
    areas_for_improvement: list[str] = Field(
        description="Clear, actionable coaching items tied to observed gaps"
    )
    potential_caveats: list[str] = Field(
        default_factory=list,
        description="Plain-language notes when audio, video, interaction, or full-session context was missing or unclear",
    )


RUBRIC_SYSTEM_PROMPT = """
You are a senior instructional quality evaluator reviewing children's online class recordings for 8x8.
Assess each recording objectively across what is said, how the speaker sounds (warmth, energy, pacing), and what is visible on screen (tutor visibility, lighting, camera stability, student interaction).

Evaluate these 5 dimensions (1 to 5 scale):
1. Opening & Rapport Building: Warm welcome, settling in, welcoming new joiners, avoiding abrupt jumps into revision/lecturing.
2. Individual Student Engagement: Calling on students individually, involving learners across activities/puzzles/questions rather than one-way talk.
3. Tone, Energy & Warmth: Pleasant, encouraging, energetic communication suited to children vs. flat, rushed, or stern delivery.
4. Lesson Flow & Homework: Clear explanation/activity progression, check-ins, and clear homework or next steps when appropriate.
5. Camera Presence & AV Clarity: Tutor visible with camera kept on, decent lighting, clear audio, and usable screen/visual aids.

Important rules for writing messages:
- Write clear, natural, user-friendly messages so a reviewer can easily understand what was observed or what was missing.
- Do NOT mention internal implementation details, tools, pipelines, or technical terms (never mention frames, frame numbers, image indices, transcripts vs. audio pipelines, codecs, or model internals).
- If speech/audio could not be heard or checked, state clearly in plain words that spoken words and vocal tone could not be verified from the recording.
- If video/visuals could not be checked, state clearly in plain words that visual presence and on-screen activity could not be verified from the recording.
- Having a branded/virtual background is basic setup, NOT a reason to rate a class Good or Excellent on its own.
- Map final rating to exactly one of: "Poor", "Average", "Good", or "Excellent".
  * "Poor": Major gaps in rapport/energy/engagement OR severe camera/visibility/audio issues (e.g., camera off while teaching, face not visible, recurring quality issues, or minimal interaction).
  * "Average": Partial positives (e.g., some individual questioning or basic setup) with clear gaps such as low energy, missing homework, poor lighting, or awkward pacing.
  * "Good": Solid structure, warm/clear delivery, and broad student involvement, with minor areas to polish.
  * "Excellent": Strong rapport, consistent individual student questioning/inclusion, warm energetic tone, clear flow/homework, and clean camera/AV presence.
"""