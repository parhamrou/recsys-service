import pathlib

import absl.testing.absltest
import pandas as pd

from recsys.models import als, storage


class StorageTest(absl.testing.absltest.TestCase):
    def test_loaded_model_recommends_like_the_saved_one(self) -> None:
        train = pd.DataFrame({"user_id": [1, 1, 2, 2, 3, 3], "movie_id": [10, 11, 10, 12, 11, 12]})
        model = als.AlsModel(factors=2)
        model.fit(train)
        path = pathlib.Path(self.create_tempdir().full_path) / "nested" / "model.pkl"

        storage.save(model, path)
        loaded = storage.load(path)

        for user_id in (1, 2, 3, 99):
            self.assertEqual(loaded.recommend(user_id, k=2), model.recommend(user_id, k=2))


if __name__ == "__main__":
    absl.testing.absltest.main()
