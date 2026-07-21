from fastapi import APIRouter, HTTPException

from ..knowledge_base import get_all_stories, get_story

router = APIRouter(prefix="/api/stories", tags=["stories"])


@router.get("")
def list_stories():
    return [
        {
            "id": s["id"],
            "title": s["title"],
            "disclaimer": s["disclaimer"],
            "step_count": len(s["steps"]),
            "mudra_sequence": [step["mudra_id"] for step in s["steps"]],
        }
        for s in get_all_stories()
    ]


@router.get("/{story_id}")
def story_detail(story_id: str):
    story = get_story(story_id)
    if story is None:
        raise HTTPException(status_code=404, detail="Story not found")
    return story
