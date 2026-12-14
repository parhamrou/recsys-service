"""Serves movie recommendations over HTTP so a client app can fill a "Recommended for you" list."""

import contextlib
import pathlib
from collections.abc import AsyncIterator
from typing import Annotated

import absl.app
import absl.flags
import absl.logging
import fastapi
import pydantic
import uvicorn

from recsys.models import recommender, storage

host = absl.flags.DEFINE_string(name="host", default="0.0.0.0", help="Address the HTTP server binds to.")
port = absl.flags.DEFINE_integer(name="port", default=8000, help="Port the HTTP server listens on.")
model_path = absl.flags.DEFINE_string(
    name="model_path", default="artifacts/als.pkl", help="Fitted model written by recsys.models.train."
)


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


def main(argv: list[str]) -> None:
    """Starts the HTTP server."""
    del argv  # Unused.
    absl.logging.info("Serving on %s:%d", host.value, port.value)
    uvicorn.run(create_app(pathlib.Path(model_path.value)), host=host.value, port=port.value)


if __name__ == "__main__":
    absl.app.run(main)
