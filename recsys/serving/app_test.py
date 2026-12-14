import os
import pathlib
from unittest import mock

import absl.testing.absltest
import fastapi.testclient
import pandas as pd

from recsys.models import popularity, storage
from recsys.serving import app


class AppTest(absl.testing.absltest.TestCase):
    def setUp(self) -> None:
        # Popularity order is 30, 20, 10; user 1 saw 30.
        model = popularity.PopularityModel()
        model.fit(pd.DataFrame({"user_id": [1, 2, 3, 2, 3, 3], "movie_id": [30, 30, 30, 20, 20, 10]}))
        path = pathlib.Path(self.create_tempdir().full_path) / "model.pkl"
        storage.save(model, path)
        self.path = path
        # Entering the client as a context manager runs the app's startup, which loads the model.
        self.client = self.enter_context(fastapi.testclient.TestClient(app.create_app(path)))

    def test_health(self) -> None:
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "ok"})

    def test_recommend_serves_the_model(self) -> None:
        response = self.client.get("/recommend", params={"user_id": 1, "k": 2})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"user_id": 1, "movie_ids": [20, 10]})

    def test_recommend_unknown_user_gets_most_popular(self) -> None:
        response = self.client.get("/recommend", params={"user_id": 99, "k": 1})
        self.assertEqual(response.json()["movie_ids"], [30])

    def test_recommend_rejects_k_below_one(self) -> None:
        response = self.client.get("/recommend", params={"user_id": 42, "k": 0})
        self.assertEqual(response.status_code, 422)

    def test_create_app_from_env_loads_the_model_in_the_variable(self) -> None:
        with mock.patch.dict(os.environ, {app.MODEL_PATH_ENV: str(self.path)}):
            served = app.create_app_from_env()
        with fastapi.testclient.TestClient(served) as client:
            response = client.get("/recommend", params={"user_id": 1, "k": 2})
        self.assertEqual(response.json()["movie_ids"], [20, 10])

    def test_startup_fails_without_model_file(self) -> None:
        missing = app.create_app(pathlib.Path(self.create_tempdir().full_path) / "missing.pkl")
        with self.assertRaises(FileNotFoundError), fastapi.testclient.TestClient(missing):
            pass


if __name__ == "__main__":
    absl.testing.absltest.main()
