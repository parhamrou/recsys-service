"""Measures /recommend latency from the client side: sends requests for random users and reports percentiles in ms.

Start the server first, then run `python -m recsys.serving.loadtest --concurrency=1` and again with more clients.
"""

import concurrent.futures
import logging
import random
import time

import absl.app
import absl.flags
import absl.logging
import httpx2
import numpy as np

url = absl.flags.DEFINE_string(name="url", default="http://localhost:8000", help="Base URL of the running server.")
requests = absl.flags.DEFINE_integer(name="requests", default=2000, help="Requests to send after the warm-up.")
concurrency = absl.flags.DEFINE_integer(name="concurrency", default=1, help="Clients sending requests in parallel.")
k = absl.flags.DEFINE_integer(name="k", default=10, help="Recommendations asked for per request.")

_WARMUP_REQUESTS = 50
_MAX_KNOWN_USER_ID = 6040  # MovieLens 1M users are 1..6040; ids above that take the popularity fallback.


def percentiles(latencies_ms: list[float]) -> dict[str, float]:
    """Returns p50, p95 and p99 of `latencies_ms`, and the mean."""
    if not latencies_ms:
        raise ValueError("latencies_ms must not be empty")
    p50, p95, p99 = np.percentile(latencies_ms, [50, 95, 99])
    return {"p50": float(p50), "p95": float(p95), "p99": float(p99), "mean": float(np.mean(latencies_ms))}


def _timed_request(client: httpx2.Client, user_id: int) -> float:
    started = time.perf_counter()
    response = client.get("/recommend", params={"user_id": user_id, "k": k.value})
    response.raise_for_status()
    return (time.perf_counter() - started) * 1000


def main(argv: list[str]) -> None:
    """Warms the server up, then sends `--requests` requests from `--concurrency` clients and logs the percentiles."""
    del argv  # Unused.
    logging.getLogger("httpx2").setLevel(logging.WARNING)  # It logs every request, which would slow the clients.
    rng = random.Random(0)
    # 1 in 10 requests is for an unknown user, as a new visitor would be.
    user_ids = [rng.randint(1, int(_MAX_KNOWN_USER_ID * 1.1)) for _ in range(requests.value)]

    with httpx2.Client(base_url=url.value) as client:  # One client reuses connections, as a real caller would.
        for user_id in user_ids[:_WARMUP_REQUESTS]:
            _timed_request(client, user_id)

        started = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency.value) as pool:
            latencies = list(pool.map(lambda user_id: _timed_request(client, user_id), user_ids))
        elapsed = time.perf_counter() - started

    stats = {name: round(value, 2) for name, value in percentiles(latencies).items()}
    absl.logging.info("concurrency=%d: %s ms, %.0f requests/s", concurrency.value, stats, len(latencies) / elapsed)


if __name__ == "__main__":
    absl.app.run(main)
