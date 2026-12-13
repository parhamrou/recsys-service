import absl.testing.absltest
import fastapi.testclient

import recsys.main


class MainTest(absl.testing.absltest.TestCase):
    def setUp(self) -> None:
        """Creates an in-process client, so no server or port is needed."""
        self.client = fastapi.testclient.TestClient(recsys.main.app)

    def test_health(self) -> None:
        # When
        response = self.client.get("/health")
        # Then
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "ok"})

    def test_recommend_returns_k_movies(self) -> None:
        # Given
        params = {"user_id": 42, "k": 3}
        # When
        response = self.client.get("/recommend", params=params)
        # Then
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["user_id"], 42)
        self.assertLen(body["movie_ids"], 3)

    def test_recommend_rejects_k_below_one(self) -> None:
        # Given
        params = {"user_id": 42, "k": 0}
        # When
        response = self.client.get("/recommend", params=params)
        # Then
        self.assertEqual(response.status_code, 422)


if __name__ == "__main__":
    absl.testing.absltest.main()
