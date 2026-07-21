import json
import random
from functools import lru_cache

from .config import DATA_DIR
from .schemas import MudraInfo, RasaInfo

KB_PATH = DATA_DIR / "knowledge_base.json"
RASA_KB_PATH = DATA_DIR / "rasas.json"
STORIES_PATH = DATA_DIR / "stories.json"


@lru_cache(maxsize=1)
def _load_raw() -> dict:
    with open(KB_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


@lru_cache(maxsize=1)
def get_all_mudras() -> list[MudraInfo]:
    raw = _load_raw()
    return [MudraInfo(**m) for m in raw["mudras"]]


@lru_cache(maxsize=1)
def _by_id() -> dict[str, MudraInfo]:
    return {m.id: m for m in get_all_mudras()}


def get_mudra(mudra_id: str) -> MudraInfo | None:
    return _by_id().get(mudra_id)


def supported_mudra_ids() -> list[str]:
    return [m.id for m in get_all_mudras() if m.supported_by_rule_engine]


def build_interpretation(mudra_id: str) -> str:
    """Turn a recognized mudra into a short audience-friendly sentence."""
    mudra = get_mudra(mudra_id)
    if mudra is None:
        return "Gesture not recognized yet."
    meaning = random.choice(mudra.meanings) if mudra.meanings else "an expressive gesture"
    sentence = f"'{mudra.name}' — typically depicts {meaning}."
    if mudra.story_usage:
        sentence += f" {mudra.story_usage}"
    return sentence


@lru_cache(maxsize=1)
def _load_rasas_raw() -> dict:
    with open(RASA_KB_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


@lru_cache(maxsize=1)
def get_all_rasas() -> list[RasaInfo]:
    raw = _load_rasas_raw()
    return [RasaInfo(**r) for r in raw["rasas"]]


@lru_cache(maxsize=1)
def _rasa_by_id() -> dict[str, RasaInfo]:
    return {r.id: r for r in get_all_rasas()}


def get_rasa(rasa_id: str | None) -> RasaInfo | None:
    if rasa_id is None:
        return None
    return _rasa_by_id().get(rasa_id)


@lru_cache(maxsize=1)
def get_all_stories() -> list[dict]:
    with open(STORIES_PATH, "r", encoding="utf-8") as f:
        return json.load(f)["stories"]


@lru_cache(maxsize=1)
def _stories_by_id() -> dict[str, dict]:
    return {s["id"]: s for s in get_all_stories()}


def get_story(story_id: str | None) -> dict | None:
    if story_id is None:
        return None
    return _stories_by_id().get(story_id)


def find_story_starting_with(mudra_id: str) -> dict | None:
    for story in get_all_stories():
        if story["steps"][0]["mudra_id"] == mudra_id:
            return story
    return None
