import json

from functools import lru_cache
from typing import Any

from config import DATA_DIR


@lru_cache(maxsize=16)
def load_json(filename: str) -> Any:
    """Завантажує та кешує JSON-дані з директорії data."""

    file_path = DATA_DIR / filename

    with file_path.open(
        mode="r",
        encoding="utf-8"
    ) as file:
        return json.load(file)