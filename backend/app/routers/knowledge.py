from fastapi import APIRouter, HTTPException

from ..knowledge_base import get_all_mudras, get_all_rasas, get_mudra, get_rasa
from ..ml.classifier_service import classifier_service
from ..schemas import MudraInfo, RasaInfo

router = APIRouter(prefix="/api/knowledge", tags=["knowledge"])


@router.get("/mudras", response_model=list[MudraInfo])
def list_mudras():
    return get_all_mudras()


@router.get("/mudras/{mudra_id}", response_model=MudraInfo)
def get_mudra_detail(mudra_id: str):
    mudra = get_mudra(mudra_id)
    if mudra is None:
        raise HTTPException(status_code=404, detail="Mudra not found")
    return mudra


@router.get("/rasas", response_model=list[RasaInfo])
def list_rasas():
    return get_all_rasas()


@router.get("/rasas/{rasa_id}", response_model=RasaInfo)
def get_rasa_detail(rasa_id: str):
    rasa = get_rasa(rasa_id)
    if rasa is None:
        raise HTTPException(status_code=404, detail="Rasa not found")
    return rasa


@router.get("/status")
def recognition_status():
    return {
        "trained_model_available": classifier_service.trained_model_available,
        "rule_engine_mudra_count": len(
            [m for m in get_all_mudras() if m.supported_by_rule_engine]
        ),
        "total_knowledge_base_mudras": len(get_all_mudras()),
        "rule_engine_rasa_count": len([r for r in get_all_rasas() if r.supported_by_rule_engine]),
        "total_knowledge_base_rasas": len(get_all_rasas()),
    }
