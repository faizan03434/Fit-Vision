"""FitVision AI FastAPI entry point."""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router
from app.persistence.store import workout_store


app = FastAPI(title="FitVision AI", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:5173", "http://localhost:5173"],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)
app.include_router(router)


@app.on_event("startup")
def initialize_database() -> None:
    workout_store.initialize()


@app.get("/")
def root() -> dict:
    return {"name": "FitVision AI", "api_version": "v1", "docs": "/docs"}

