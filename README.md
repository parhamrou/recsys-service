# recsys-service

A movie recommender served over HTTP: implicit-feedback ALS trained on MovieLens 1M, evaluated offline against a
popularity baseline with a time-based split, and served by FastAPI in Docker with measured latency.

```
ratings.dat ──► per-user time split ──► tune on validation ──► fit on all ratings ──► artifacts/als.pkl
                (latest 20% = test)      (grid, NDCG@10)         (recsys.models.train)        │
                                                                                               ▼
                         client ──► GET /recommend?user_id=1&k=10 ──► FastAPI (model loaded once at startup)
```

## Results

Offline, on each user's latest 20% of ratings (6,040 users). A rating counts as an interaction; the star value is
ignored, because the list should predict what a user watches next, not the score they give it.

| Model | recall@10 | NDCG@10 |
|---|---|---|
| Popularity (most-rated movies the user hasn't seen) | 0.106 | 0.109 |
| ALS, default settings (64 factors, α 10) | 0.116 | 0.111 |
| **ALS, tuned** (16 factors, regularization 0.1, α 0.5) | **0.133** | **0.133** |

- **No test-set tuning.** Settings were picked on a second time split carved out of the training data; the test set
  was scored once with the winner. The first grid peaked at its edge, so it was extended until the best setting sat
  inside it.
- **Small α and few factors win.** MovieLens users rated many movies in bursts when they signed up (77% of ratings
  share a second with another rating by the same user), so a rating is weaker evidence of taste than α = 10 assumes.
- **Both metrics are capped at min(k, relevant movies)**, so a perfect list scores 1.0 even for users with hundreds of
  test ratings. Numbers from papers that divide by all relevant movies aren't comparable.
- **Paired bootstrap over the 6,040 test users** (10,000 resamples, seed 0) puts the lift well above zero:
  recall@10 **+0.0273** (95% CI +0.0230 to +0.0315), NDCG@10 **+0.0234** (95% CI +0.0191 to +0.0278); no resample
  had a lift ≤ 0. Both models are scored on the same resampled users, so the between-user variance cancels out.

## Latency

Measured from the client with `recsys.serving.loadtest` (random users, 1 in 10 unknown, connections kept alive,
untimed warm-up) on one 8-core laptop that also runs the clients, so treat the numbers as relative.

| Setup | p50 | p95 | p99 | Throughput |
|---|---|---|---|---|
| Model call only, in-process | 0.25 ms | 0.41 ms | 0.54 ms | – |
| 1 worker, 1 client | 2.5 ms | 3.4 ms | 4.1 ms | 379 req/s |
| 1 worker, 32 clients (4 processes × 8) | 47 ms | 62 ms | 167 ms | 640 req/s |
| 4 workers, 32 clients (4 processes × 8) | 20 ms | 34 ms | 42 ms | 1,486 req/s |

- The model is about a tenth of a request's time; the rest is HTTP, validation and JSON.
- One Python process saturates near 650 req/s (the GIL). Extra clients past that only queue: by Little's law,
  in flight = throughput × latency, so 32 clients at 640 req/s wait about 50 ms each.
- More worker processes raise throughput and cut the tail. In a container platform the usual choice is one or two
  workers per container and more replicas behind a load balancer.
- A load generator must not be the bottleneck: 32 threads in one Python process kept only about 15 requests in
  flight. The tool spreads clients over `--processes` and warns when fewer than 80% of them were busy.

## Running it

Python 3.11. Download [MovieLens 1M](https://grouplens.org/datasets/movielens/1m/) and unzip it so that
`data/ml-1m/ratings.dat` exists.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt

scripts/test.sh                                         # all tests
python -m recsys.evaluation.score --model=als           # offline scores (or --model=popularity)
python -m recsys.evaluation.bootstrap                   # paired bootstrap 95% CI on the ALS lift
python -m recsys.evaluation.tune                        # grid search on validation, then one test score
python -m recsys.models.train                           # fit on all ratings -> artifacts/als.pkl
python -m recsys.serving.main --workers=4               # serve on :8000
python -m recsys.serving.loadtest --processes=4 --concurrency=8   # in a second terminal
```

```bash
curl "localhost:8000/recommend?user_id=1&k=5"
# {"user_id":1,"movie_ids":[364,2081,1282,2080,2087]}   The Lion King, The Little Mermaid, Fantasia, ...
```

Users the model hasn't seen get the most popular movies. The server loads the model once at startup and refuses to
start without one.

### Docker

The model file is mounted rather than copied into the image: it contains the MovieLens ratings, which may not be
redistributed, and a retrained model shouldn't need a new image.

```bash
docker build -t recsys .
docker run --rm -p 8000:8000 -v "$PWD/artifacts:/app/artifacts:ro" recsys
```

## Layout

```
recsys/
├── data/          movielens.py (loading) · split.py (per-user time split) · interactions.py (sparse matrix)
├── models/        recommender.py (interface) · popularity.py · als.py · storage.py · train.py
├── evaluation/    metrics.py (recall@k, NDCG@k) · evaluate.py · bootstrap.py · score.py · tune.py
└── serving/       app.py (FastAPI) · main.py (entry point) · loadtest.py
```

Tests sit next to the code they test as `*_test.py`.

## Data

MovieLens 1M is provided by GroupLens Research for non-commercial use and may not be redistributed, so it isn't part
of this repository.

> F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context. ACM Transactions on
> Interactive Intelligent Systems (TiiS) 5, 4, Article 19. https://doi.org/10.1145/2827872
