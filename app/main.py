from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from mangum import Mangum

from app.config import get_settings
from app.errors import register_error_handlers
from app.routers import checks, documents, health

app = FastAPI(title="GroundCheck API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=get_settings().origins,
    allow_methods=["*"],
    allow_headers=["*"],
)
register_error_handlers(app)
app.include_router(health.router, prefix="/v1")
app.include_router(documents.router, prefix="/v1")
app.include_router(checks.router, prefix="/v1")

handler = Mangum(app, lifespan="off")
