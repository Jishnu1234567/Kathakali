"""Session-scoped story tracking: the 'Performance Management' brain that
turns a stream of recognized mudras (+ facial expressions) into narrated
subtitles, and turns wrong gestures into corrective guidance.

Story detection is auto: the first confidently recognized mudra that
matches a story's opening step starts tracking that story for the
session (see knowledge_base.find_story_starting_with - the demo stories
are authored with distinct opening mudras so this is unambiguous).

State is kept in memory per session_id. This is intentional for a
single-process demo; it does not survive a backend restart and isn't
shared across multiple backend workers - a real deployment would move
this into the same store used for performance history.
"""

import time
from dataclasses import dataclass, field

from .knowledge_base import find_story_starting_with, get_mudra, get_rasa, get_story
from .ml.rule_classifier import diagnose_hand

# Minimum time between two consecutive step advances, so holding a pose for
# a few seconds across many frames doesn't skip multiple story steps.
STEP_ADVANCE_COOLDOWN_SECONDS = 1.2
# Minimum time between two consecutive "wrong gesture" guidance messages,
# so guidance doesn't flicker every frame while the user is mid-adjustment.
GUIDANCE_COOLDOWN_SECONDS = 1.5


@dataclass
class _StoryProgress:
    active_story_id: str | None = None
    step_index: int = 0
    completed: bool = False
    transcript: list[str] = field(default_factory=list)
    last_advance_time: float = 0.0
    last_guidance_time: float = 0.0


class StoryEngine:
    def __init__(self):
        self._sessions: dict[str, _StoryProgress] = {}

    def reset(self, session_id: str) -> None:
        self._sessions[session_id] = _StoryProgress()

    def process(
        self,
        session_id: str,
        mudra_id: str | None,
        raw_hand,
        rasa_id: str | None,
    ) -> dict:
        state = self._sessions.setdefault(session_id, _StoryProgress())
        now = time.time()

        if mudra_id is None or state.completed:
            return self._snapshot(state)

        if state.active_story_id is None:
            story = find_story_starting_with(mudra_id)
            if story is None:
                return self._snapshot(state)
            state.active_story_id = story["id"]
            state.step_index = 0

        story = get_story(state.active_story_id)
        step = story["steps"][state.step_index]

        if mudra_id == step["mudra_id"]:
            if now - state.last_advance_time < STEP_ADVANCE_COOLDOWN_SECONDS:
                return self._snapshot(state)
            state.last_advance_time = now

            subtitle = step["subtitle"]
            expected_rasa_id = step.get("rasa_id")
            if expected_rasa_id and rasa_id != expected_rasa_id:
                expected_rasa = get_rasa(expected_rasa_id)
                if expected_rasa:
                    subtitle += f" (Tip: this moment calls for a {expected_rasa.name} expression.)"

            state.transcript.append(subtitle)
            state.step_index += 1
            if state.step_index >= len(story["steps"]):
                state.completed = True
                subtitle += f" — {story['summary']}"

            return self._snapshot(state, subtitle=subtitle)

        # Wrong mudra for the expected step: give corrective guidance.
        if now - state.last_guidance_time < GUIDANCE_COOLDOWN_SECONDS:
            return self._snapshot(state)
        state.last_guidance_time = now

        expected_mudra = get_mudra(step["mudra_id"])
        hints = diagnose_hand(raw_hand, step["mudra_id"]) if raw_hand is not None else []
        guidance = f"Not quite — this step needs '{expected_mudra.name}'. "
        if hints:
            guidance += " ".join(hints)
        elif expected_mudra.correction_tip:
            guidance += expected_mudra.correction_tip

        return self._snapshot(state, guidance=guidance)

    def _snapshot(self, state: _StoryProgress, subtitle: str | None = None, guidance: str | None = None) -> dict:
        story = get_story(state.active_story_id) if state.active_story_id else None
        return {
            "active_story_id": state.active_story_id,
            "active_story_title": story["title"] if story else None,
            "step_index": state.step_index,
            "total_steps": len(story["steps"]) if story else None,
            "completed": state.completed,
            "subtitle": subtitle,
            "guidance": guidance,
            "transcript": list(state.transcript),
        }


story_engine = StoryEngine()
