import sys
import warnings
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore", category=FutureWarning)

from moderation.data import generate_posts  # noqa: E402
from moderation.pipeline import train_moderator  # noqa: E402


@pytest.fixture(scope="session")
def rows():
    return generate_posts(n=2000, seed=3)


@pytest.fixture(scope="session")
def trained(rows):
    moderator, splits = train_moderator(rows, seed=3)
    return moderator, splits


@pytest.fixture(scope="session")
def moderator(trained):
    return trained[0]
