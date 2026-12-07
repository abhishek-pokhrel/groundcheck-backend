from fastapi import APIRouter

from app.pipeline import models

router = APIRouter()


@router.get("/health")
def health() -> dict[str, object]:
    """Loads the models on first call, so it doubles as a Lambda warm-up."""
    models.load_all()
    return {"status": "ok", "models_loaded": models.models_loaded()}
