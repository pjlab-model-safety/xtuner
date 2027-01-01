import importlib.util

import pytest

from xtuner.v1.rl.trainer import controller


class TestTrainRayTimeout:
    @pytest.mark.parametrize(("value", "seconds"), [(None, 18000), ("900", 900), ("0.5", 0.5)])
    def test_timeout_is_numeric_seconds(
        self, monkeypatch: pytest.MonkeyPatch, value: str | None, seconds: float
    ) -> None:
        key = "XTUNER_TRAIN_RAY_GET_TIMEOUT"
        if value is None:
            monkeypatch.delenv(key, raising=False)
        else:
            monkeypatch.setenv(key, value)
        spec = importlib.util.find_spec(controller.__name__)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        assert module.TRAIN_RAY_GET_TIMEOUT == seconds
