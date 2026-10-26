from pathlib import Path

import pytest


@pytest.fixture
def data_root_dir():
    from dynaproto import data

    return str(Path(data.get_data_root_dir(error_on_missing_path=True)).resolve())
