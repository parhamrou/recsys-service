"""Measures /recommend latency from the client side: sends requests for random users and reports percentiles in ms.

Start the server first, then run e.g. `python -m recsys.serving.loadtest --processes=4 --concurrency=8`. Threads in one
Python process share the GIL and can't keep many requests in flight, so heavy load needs several processes. Check the
log: throughput x mean latency should be close to processes x concurrency, or the load generator is the bottleneck.
"""

import concurrent.futures
import functools
import logging
import multiprocessing
import random
import time

import absl.app
import absl.flags
import absl.logging
import httpx2
import numpy as np

url = absl.flags.DEFINE_string(name="url", default="http://localhost:8000", help="Base URL of the running server.")
requests = absl.flags.DEFINE_integer(name="requests", default=2000, help="Requests to send after the warm-up.")
processes = absl.flags.DEFINE_integer(name="processes", default=1, help="Load-generating processes.")
concurrency = absl.flags.DEFINE_integer(name="concurrency", default=1, help="Parallel clients (threads) per process.")
k = absl.flags.DEFINE_integer(name="k", default=10, help="Recommendations asked for per request.")

_WARMUP_REQUESTS = 50
_MAX_KNOWN_USER_ID = 6040  # MovieLens 1M users are 1..6040; ids above that take the popularity fallback.


def percentiles(latencies_ms: list[float]) -> dict[str, float]:
    """Returns p50, p95 and p99 of `latencies_ms`, and the mean."""
    if not latencies_ms:
        raise ValueError("latencies_ms must not be empty")
    p50, p95, p99 = np.percentile(latencies_ms, [50, 95, 99])
    return {"p50": float(p50), "p95": float(p95), "p99": float(p99), "mean": float(np.mean(latencies_ms))}


def _timed_request(client: httpx2.Client, k: int, user_id: int) -> float:
    started = time.perf_counter()
    response = client.get("/recommend", params={"user_id": user_id, "k": k})
    response.raise_for_status()
    return (time.perf_counter() - started) * 1000


def _run_client(base_url: str, user_ids: list[int], concurrency: int, k: int) -> tuple[list[float], float, float]:
    """One load-generating process: warms up, then sends `user_ids` from `concurrency` threads.

    Returns the latencies in ms and the wall-clock start and end of the timed part. Child processes don't parse flags,
    so everything comes in as arguments.
    """
    logging.getLogger("httpx2").setLevel(logging.WARNING)  # It logs every request, which would slow the clients.
    with httpx2.Client(base_url=base_url) as client:  # One client reuses connections, as a real caller would.
        for user_id in user_ids[:_WARMUP_REQUESTS]:
            _timed_request(client, k, user_id)
        started = time.time()
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
            latencies = list(pool.map(functools.partial(_timed_request, client, k), user_ids))
        return latencies, started, time.time()


def main(argv: list[str]) -> None:
    """Sends `--requests` requests from `--processes` x `--concurrency` clients and logs percentiles and throughput."""
    del argv  # Unused.
    rng = random.Random(0)
    # 1 in 10 requests is for an unknown user, as a new visitor would be.
    user_ids = [rng.randint(1, int(_MAX_KNOWN_USER_ID * 1.1)) for _ in range(requests.value)]
    shares = [user_ids[i :: processes.value] for i in range(processes.value)]

    spawn = multiprocessing.get_context("spawn")  # A fresh interpreter per process, the same on Linux and macOS.
    with concurrent.futures.ProcessPoolExecutor(max_workers=processes.value, mp_context=spawn) as pool:
        futures = [pool.submit(_run_client, url.value, share, concurrency.value, k.value) for share in shares]
        results = [future.result() for future in futures]

    latencies = [ms for result in results for ms in result[0]]
    # Throughput over the window when any process was sending, so process start-up isn't counted.
    elapsed = max(result[2] for result in results) - min(result[1] for result in results)
    stats = {name: round(value, 2) for name, value in percentiles(latencies).items()}
    throughput = len(latencies) / elapsed
    # Little's law: requests in flight = throughput x mean latency. Fewer than the clients means they sat idle.
    in_flight = throughput * stats["mean"] / 1000
    absl.logging.info(
        "processes=%d x concurrency=%d: %s ms, %.0f requests/s, %.1f in flight",
        processes.value,
        concurrency.value,
        stats,
        throughput,
        in_flight,
    )
    clients = processes.value * concurrency.value
    if in_flight < 0.8 * clients:
        absl.logging.warning(
            "Only %.1f of %d clients were busy on average: the load generator is the bottleneck; add --processes.",
            in_flight,
            clients,
        )


if __name__ == "__main__":
    absl.app.run(main)
