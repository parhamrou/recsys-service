"""Serves movie recommendations over HTTP so a client app can fill a "Recommended for you" list."""

from typing import Annotated

import absl.app
import absl.flags
import absl.logging
import fastapi
import pydantic
import uvicorn

host = absl.flags.DEFINE_string(name="host", default="0.0.0.0", help="Address the HTTP server binds to.")
port = absl.flags.DEFINE_integer(name="port", default=8000, help="Port the HTTP server listens on.")

# Popular MovieLens titles; a stand-in until a trained model is served.
PLACEHOLDER_MOVIE_IDS: list[int] = [356, 318, 296, 593, 2571, 260, 480, 110, 589, 527]


class HealthResponse(pydantic.BaseModel):
    """Liveness status of the service."""

    status: str


class RecommendResponse(pydantic.BaseModel):
    """Ranked movie recommendations for one user."""

    user_id: int
    movie_ids: list[int]  # Best first.


app = fastapi.FastAPI(title="recsys")


@app.get("/health")
def health() -> HealthResponse:
    """Reports that the service is up."""
    return HealthResponse(status="ok")


@app.get("/recommend")
def recommend(user_id: int, k: Annotated[int, fastapi.Query(ge=1, le=100)] = 10) -> RecommendResponse:
    """Returns the top `k` movies for `user_id`."""
    return RecommendResponse(user_id=user_id, movie_ids=PLACEHOLDER_MOVIE_IDS[:k])


def main(argv: list[str]) -> None:
    """Starts the HTTP server."""
    del argv  # Unused.
    absl.logging.info("Serving on %s:%d", host.value, port.value)
    uvicorn.run(app, host=host.value, port=port.value)


if __name__ == "__main__":
    absl.app.run(main)
