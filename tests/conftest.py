import pytest


# Every test writes its predictions to a throw-away database.
@pytest.fixture(autouse=True, scope="session")
def isolated_prediction_db(tmp_path_factory):
    patch = pytest.MonkeyPatch()
    patch.setenv("PREDICTION_DB", str(tmp_path_factory.mktemp("db") / "predictions.db"))
    yield
    patch.undo()
