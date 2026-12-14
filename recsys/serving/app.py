"""The HTTP app that serves movie recommendations, so a client can fill a "Recommended for you" list."""

import contextlib
import os
import pathlib
from collections.abc import AsyncIterator
from typing import Annotated

import absl.logging
import fastapi
import pydantic

from recsys.models import recommender, storage

# Worker processes build the app themselves, so the model path reaches them in the environment.
MODEL_PATH_ENV = "RECSYS_MODEL_PATH"


class HealthResponse(pydantic.BaseModel):
    """Liveness status of the service."""

    status: str


class RecommendResponse(pydantic.BaseModel):
    """Ranked movie recommendations for one user."""

    user_id: int
    movie_ids: list[int]  # Best first.


router = fastapi.APIRouter()


@router.get("/health")
def health() -> HealthResponse:
    """Reports that the service is up; it only accepts requests once the model is loaded."""
    return HealthResponse(status="ok")


@router.get("/recommend")
def recommend(
    request: fastapi.Request, user_id: int, k: Annotated[int, fastapi.Query(ge=1, le=100)] = 10
) -> RecommendResponse:
    """Returns the top `k` movies for `user_id`; users the model hasn't seen get the most popular movies."""
    model: recommender.RecommenderInterface = request.app.state.model
    return RecommendResponse(user_id=user_id, movie_ids=model.recommend(user_id, k))


def create_app(path: pathlib.Path) -> fastapi.FastAPI:
    """Builds the app; the model at `path` is loaded once at startup, and a missing file stops the startup."""

    @contextlib.asynccontextmanager
    async def lifespan(app: fastapi.FastAPI) -> AsyncIterator[None]:
        app.state.model = storage.load(path)
        absl.logging.info("Loaded model from %s", path)
        yield

    app = fastapi.FastAPI(title="recsys", lifespan=lifespan)
    app.include_router(router)
    return app


def create_app_from_env() -> fastapi.FastAPI:
    """The factory uvicorn calls in each worker process."""
    return create_app(pathlib.Path(os.environ[MODEL_PATH_ENV]))
