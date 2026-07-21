from fastapi import APIRouter

from ..storage import store

router = APIRouter(prefix="/api/history", tags=["history"])


@router.get("")
def get_history(session_id: str | None = None, limit: int = 200):
    return store.get_history(session_id=session_id, limit=limit)


@router.get("/stats")
def get_stats():
    return store.get_stats()
