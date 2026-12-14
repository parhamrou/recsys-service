"""Starts the recommendation server: `python -m recsys.serving.main --workers=4`."""

import os

import absl.app
import absl.flags
import absl.logging
import uvicorn

from recsys.serving import app

host = absl.flags.DEFINE_string(name="host", default="0.0.0.0", help="Address the HTTP server binds to.")
port = absl.flags.DEFINE_integer(name="port", default=8000, help="Port the HTTP server listens on.")
model_path = absl.flags.DEFINE_string(
    name="model_path", default="artifacts/als.pkl", help="Fitted model written by recsys.models.train."
)
workers = absl.flags.DEFINE_integer(name="workers", default=1, help="Server processes; each loads its own model copy.")


def main(argv: list[str]) -> None:
    """Starts uvicorn with `--workers` processes, each building the app from `app.create_app_from_env`."""
    del argv  # Unused.
    os.environ[app.MODEL_PATH_ENV] = model_path.value
    absl.logging.info("Serving on %s:%d with %d workers", host.value, port.value, workers.value)
    uvicorn.run(
        "recsys.serving.app:create_app_from_env", factory=True, host=host.value, port=port.value, workers=workers.value
    )


if __name__ == "__main__":
    absl.app.run(main)
