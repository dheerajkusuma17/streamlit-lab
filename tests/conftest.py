import pytest

import train
from src.model_utils import MODEL_PATH


@pytest.fixture(scope="session", autouse=True)
def trained_model():
    if not MODEL_PATH.exists():
        train.main()