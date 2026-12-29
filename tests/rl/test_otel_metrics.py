"""CPU tests for optional OpenTelemetry training metrics export."""

from __future__ import annotations

import logging
import os
import subprocess
import sys
from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch

from xtuner.v1.rl.trace.metrics import (
    ENGINE_INTERNAL_METRIC_KEYS,
    MetricsConfig,
    MetricsRecorder,
    get_metrics_recorder,
    normalize_metric_key,
    parse_otlp_headers,
    parse_otlp_metrics_endpoint,
    record_metric,
    record_training_metrics,
    reset_metrics_recorder,
    set_metrics_recorder,
)


_ENV_KEYS = (
    "XTUNER_OTEL_METRICS_ENABLED",
    "OTEL_EXPORTER_OTLP_METRICS_ENDPOINT",
    "OTEL_EXPORTER_OTLP_ENDPOINT",
    "XTUNER_OTEL_METRICS_ENDPOINT",
    "OTEL_EXPORTER_OTLP_HEADERS",
    "XTUNER_OTEL_METRICS_HEADERS",
    "OTEL_SERVICE_NAME",
    "XTUNER_OTEL_RUN_ID",
    "OTEL_METRIC_EXPORT_INTERVAL",
    "OTEL_METRIC_EXPORT_TIMEOUT",
)


@pytest.fixture(autouse=True)
def isolate_metrics(monkeypatch: pytest.MonkeyPatch):
    for key in _ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    reset_metrics_recorder()
    yield
    reset_metrics_recorder()


def _collect_points(reader: Any) -> tuple[dict[str, dict[tuple[tuple[str, Any], ...], Any]], dict[str, Any]]:
    data = reader.get_metrics_data()
    points: dict[str, dict[tuple[tuple[str, Any], ...], Any]] = {}
    resource_attributes: dict[str, Any] = {}
    if data is None:
        return points, resource_attributes
    for resource_metrics in data.resource_metrics:
        resource_attributes = dict(resource_metrics.resource.attributes)
        for scope_metrics in resource_metrics.scope_metrics:
            for metric in scope_metrics.metrics:
                for point in metric.data.data_points:
                    attributes = tuple(sorted(dict(point.attributes).items()))
                    points.setdefault(metric.name, {})[attributes] = point.value
    return points, resource_attributes


class TestDisabledByDefault:
    def test_singleton_is_none_and_helpers_noop(self) -> None:
        assert get_metrics_recorder() is None
        record_metric("grad_norm", 1.0, {"role": "actor", "rank": 0})
        record_training_metrics({"grad_norm": 1.0, "max_memory": 2.0}, role="actor", rank=0)
        assert get_metrics_recorder() is None

    def test_import_and_calls_do_not_import_opentelemetry(self) -> None:
        code = (
            "import sys\n"
            "from xtuner.v1.rl.trace import get_metrics_recorder, record_metric, record_training_metrics\n"
            "assert get_metrics_recorder() is None\n"
            "record_metric('grad_norm', 1.0, {'role': 'actor', 'rank': 0})\n"
            "record_training_metrics({'grad_norm': 1.0}, role='actor', rank=0)\n"
            "assert get_metrics_recorder() is None\n"
            "imported = sorted(m for m in sys.modules if m == 'opentelemetry' or m.startswith('opentelemetry.'))\n"
            "assert not imported, imported\n"
            "print('ok')\n"
        )
        env = {key: value for key, value in os.environ.items() if key not in _ENV_KEYS}
        result = subprocess.run(
            [sys.executable, "-c", code],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, result.stderr
        assert result.stdout.strip() == "ok"


class TestEnvParsing:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("127.0.0.1:4317", ("127.0.0.1:4317", True)),
            ("collector.internal:4317", ("collector.internal:4317", True)),
            ("http://127.0.0.1:4317", ("http://127.0.0.1:4317", True)),
            ("https://collector.example.com:4317", ("https://collector.example.com:4317", False)),
        ],
    )
    def test_endpoint_forms(self, raw: str, expected: tuple[str, bool]) -> None:
        assert parse_otlp_metrics_endpoint(raw) == expected

    @pytest.mark.parametrize(
        "raw",
        [
            "",
            "   ",
            "ftp://host:4317",
            "http://user:pass@host:4317",
            "http://host:4317/v1/metrics",
            "http://host:4317?x=1",
            "http://host:4317#frag",
            "host:0",
            "host:notaport",
            "http://",
            "host name:4317",
        ],
    )
    def test_bad_endpoint_rejected_without_echoing_value(self, raw: str) -> None:
        with pytest.raises(ValueError) as excinfo:
            parse_otlp_metrics_endpoint(raw)
        assert raw.strip() not in str(excinfo.value) or raw.strip() == ""

    def test_header_parsing(self) -> None:
        assert parse_otlp_headers("") == {}
        assert parse_otlp_headers("a=1,, b=two, ") == {"a": "1", "b": "two"}
        assert parse_otlp_headers("authorization=Bearer abc==,x-custom=1") == {
            "authorization": "Bearer abc==",
            "x-custom": "1",
        }

    @pytest.mark.parametrize("raw", ["novalue", "=value", "a=1,novalue"])
    def test_bad_headers_rejected_without_echoing_value(self, raw: str) -> None:
        with pytest.raises(ValueError) as excinfo:
            parse_otlp_headers(raw)
        assert "novalue" not in str(excinfo.value)

    def test_config_from_env_precedence_and_defaults(self) -> None:
        env = {
            "OTEL_EXPORTER_OTLP_METRICS_ENDPOINT": "http://metrics:4317",
            "OTEL_EXPORTER_OTLP_ENDPOINT": "http://base:4317",
            "XTUNER_OTEL_METRICS_ENDPOINT": "http://xtuner:4317",
        }
        config = MetricsConfig.from_env(env)
        assert config.endpoint == "http://metrics:4317"
        assert config.insecure is True
        assert config.service_name == "xtuner-train"
        assert config.run_id is None
        assert config.export_interval_ms == 60000
        assert config.export_timeout_ms == 10000
        assert config.headers == {}

        del env["OTEL_EXPORTER_OTLP_METRICS_ENDPOINT"]
        assert MetricsConfig.from_env(env).endpoint == "http://base:4317"
        del env["OTEL_EXPORTER_OTLP_ENDPOINT"]
        assert MetricsConfig.from_env(env).endpoint == "http://xtuner:4317"

    def test_config_from_env_headers_service_run_id_and_timing(self) -> None:
        env = {
            "XTUNER_OTEL_METRICS_ENDPOINT": "https://collector:4317",
            "OTEL_EXPORTER_OTLP_HEADERS": "authorization=Bearer abc==,x-base=1",
            "XTUNER_OTEL_METRICS_HEADERS": "x-extra=2,x-base=override",
            "OTEL_SERVICE_NAME": "my-service",
            "XTUNER_OTEL_RUN_ID": "run-42",
            "OTEL_METRIC_EXPORT_INTERVAL": "5000",
            "OTEL_METRIC_EXPORT_TIMEOUT": "2500",
        }
        config = MetricsConfig.from_env(env)
        assert config.endpoint == "https://collector:4317"
        assert config.insecure is False
        assert config.headers == {"authorization": "Bearer abc==", "x-base": "override", "x-extra": "2"}
        assert config.service_name == "my-service"
        assert config.run_id == "run-42"
        assert config.export_interval_ms == 5000
        assert config.export_timeout_ms == 2500

    def test_config_from_env_requires_endpoint(self) -> None:
        with pytest.raises(ValueError, match="endpoint"):
            MetricsConfig.from_env({})

    @pytest.mark.parametrize("key", ["OTEL_METRIC_EXPORT_INTERVAL", "OTEL_METRIC_EXPORT_TIMEOUT"])
    @pytest.mark.parametrize("value", ["0", "-1", "abc", "1.5"])
    def test_invalid_timing_env_raises(self, key: str, value: str) -> None:
        with pytest.raises(ValueError, match=key):
            MetricsConfig.from_env({"OTEL_EXPORTER_OTLP_ENDPOINT": "host:4317", key: value})

    def test_bad_endpoint_disables_singleton_without_leaking_secrets(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        monkeypatch.setenv("XTUNER_OTEL_METRICS_ENABLED", "1")
        monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://user:supersecret@host:4317")
        monkeypatch.setenv("OTEL_EXPORTER_OTLP_HEADERS", "authorization=Bearer topsecret")
        with caplog.at_level(logging.WARNING):
            assert get_metrics_recorder() is None
        logged = "\n".join(record.getMessage() for record in caplog.records)
        assert "XTuner OTel metrics disabled" in logged
        assert "supersecret" not in logged
        assert "topsecret" not in logged
        assert "Bearer" not in logged

    def test_missing_endpoint_disables_singleton(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("XTUNER_OTEL_METRICS_ENABLED", "1")
        assert get_metrics_recorder() is None

    def test_recorder_constructor_validation(self) -> None:
        with pytest.raises(ValueError, match="one of"):
            MetricsRecorder()
        from opentelemetry.sdk.metrics.export import InMemoryMetricReader

        reader = InMemoryMetricReader()
        with pytest.raises(ValueError, match="only one"):
            MetricsRecorder(reader=reader, endpoint="host:4317")
        with pytest.raises(ValueError, match="positive"):
            MetricsRecorder(reader=reader, export_interval_ms=0)
        with pytest.raises(ValueError):
            MetricsRecorder(endpoint="http://user:pass@host:4317")


class TestEnabledInMemory:
    def test_record_values_names_and_resource(self) -> None:
        from opentelemetry.sdk.metrics.export import InMemoryMetricReader

        reader = InMemoryMetricReader()
        recorder = MetricsRecorder(reader=reader, service_name="svc", run_id="run-123")
        recorder.record("grad_norm", 1.25, {"role": "actor", "rank": 0})
        recorder.record("efficient_attn_ratio", 0.5, {"role": "actor", "rank": 0})
        recorder.record("xtuner.train.packing_pack_time_s", 2.0, {"role": "actor", "rank": 1})
        recorder.record("Grad/Norm", 9, {"role": "critic", "rank": 2})
        recorder.flush()
        points, resource_attributes = _collect_points(reader)
        assert resource_attributes["service.name"] == "svc"
        assert resource_attributes["run_id"] == "run-123"
        assert points["xtuner.train.grad_norm"][(("rank", 0), ("role", "actor"))] == 1.25
        assert points["xtuner.train.efficient_attn_ratio"][(("rank", 0), ("role", "actor"))] == 0.5
        assert points["xtuner.train.packing_pack_time_s"][(("rank", 1), ("role", "actor"))] == 2.0
        assert points["xtuner.train.grad.norm"][(("rank", 2), ("role", "critic"))] == 9
        recorder.close()
        recorder.record("grad_norm", 3.0, {"role": "actor", "rank": 0})
        recorder.flush()

    def test_record_training_metrics_filters_keys_and_attributes(self) -> None:
        from opentelemetry.sdk.metrics.export import InMemoryMetricReader

        reader = InMemoryMetricReader()
        recorder = MetricsRecorder(reader=reader)
        set_metrics_recorder(recorder)
        record_training_metrics(
            {
                "grad_norm": 2,
                "max_memory": 10.5,
                "efficient_attn_ratio": 0.9,
                "step_consumed_tokens": 100,
                "mtp_grad_parameter_coverage": 0.75,
                "train_entropy": 0.3,
                "reduced_train_policy_loss": 0.1,
                "is_flag": True,
                "non_numeric": "x",
                "unknown_key": 5.0,
            },
            role="critic",
            rank=3,
        )
        recorder.flush()
        points, _ = _collect_points(reader)
        attributes = (("rank", 3), ("role", "critic"))
        assert set(points) == {
            "xtuner.train.grad_norm",
            "xtuner.train.max_memory",
            "xtuner.train.efficient_attn_ratio",
            "xtuner.train.step_consumed_tokens",
            "xtuner.train.mtp_grad_parameter_coverage",
        }
        assert points["xtuner.train.grad_norm"] == {attributes: 2}
        assert points["xtuner.train.max_memory"] == {attributes: 10.5}
        assert points["xtuner.train.step_consumed_tokens"] == {attributes: 100}
        for metric_points in points.values():
            for point_attributes in metric_points:
                assert "step" not in dict(point_attributes)
        assert "grad_norm" in ENGINE_INTERNAL_METRIC_KEYS
        assert "train_entropy" not in ENGINE_INTERNAL_METRIC_KEYS
        reset_metrics_recorder()

    def test_record_metric_uses_singleton(self) -> None:
        from opentelemetry.sdk.metrics.export import InMemoryMetricReader

        reader = InMemoryMetricReader()
        recorder = MetricsRecorder(reader=reader)
        set_metrics_recorder(recorder)
        record_metric("custom/metric-Value", 4.0, {"role": "actor", "rank": 0})
        recorder.flush()
        points, _ = _collect_points(reader)
        assert points["xtuner.train.custom.metric.value"] == {(("rank", 0), ("role", "actor")): 4.0}
        reset_metrics_recorder()

    def test_singleton_created_from_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from opentelemetry.sdk.metrics.export import InMemoryMetricReader

        reader = InMemoryMetricReader()
        recorder = MetricsRecorder(reader=reader)
        calls = {"count": 0}

        def fake_from_env(cls: type[MetricsRecorder]) -> MetricsRecorder:
            calls["count"] += 1
            return recorder

        monkeypatch.setenv("XTUNER_OTEL_METRICS_ENABLED", "1")
        monkeypatch.setattr(MetricsRecorder, "from_env", classmethod(fake_from_env))
        assert get_metrics_recorder() is recorder
        assert get_metrics_recorder() is recorder
        assert calls["count"] == 1
        reset_metrics_recorder()
        assert recorder._closed is True


class TestFailureIsolation:
    def test_raising_instrument_does_not_propagate_and_warns_once(self, caplog: pytest.LogCaptureFixture) -> None:
        from opentelemetry.sdk.metrics.export import InMemoryMetricReader

        class BrokenMeter:
            def create_gauge(self, name: str) -> Any:
                raise RuntimeError(f"create_gauge failed for {name}")

        recorder = MetricsRecorder(reader=InMemoryMetricReader())
        recorder._meter = BrokenMeter()
        with caplog.at_level(logging.WARNING):
            recorder.record("grad_norm", 1.0, {"role": "actor", "rank": 0})
            recorder.record("max_memory", 2.0, {"role": "actor", "rank": 0})
        warnings = [record.getMessage() for record in caplog.records if "record failed" in record.getMessage()]
        assert len(warnings) == 1
        recorder.close()

    def test_raising_recorder_does_not_propagate_from_helpers(self, caplog: pytest.LogCaptureFixture) -> None:
        class RaisingRecorder:
            def record(self, name: str, value: float | int, attributes: Any = None) -> None:
                raise RuntimeError("boom")

            def flush(self) -> None:
                raise RuntimeError("boom")

            def close(self) -> None:
                raise RuntimeError("boom")

        set_metrics_recorder(cast(Any, RaisingRecorder()))
        with caplog.at_level(logging.WARNING):
            record_training_metrics({"grad_norm": 1.0}, role="actor", rank=0)
            record_metric("grad_norm", 1.0, {"role": "actor", "rank": 0})
        warnings = [record.getMessage() for record in caplog.records if "record failed" in record.getMessage()]
        assert len(warnings) == 1
        reset_metrics_recorder()


class _CaptureRecorder:
    def __init__(self) -> None:
        self.records: list[tuple[str, float | int, dict[str, Any]]] = []

    def record(self, name: str, value: float | int, attributes: Any = None) -> None:
        self.records.append((name, value, dict(attributes or {})))

    def flush(self) -> None:
        return None

    def close(self) -> None:
        return None

    def by_name(self) -> dict[str, tuple[float | int, dict[str, Any]]]:
        return {name: (value, attributes) for name, value, attributes in self.records}


class _EngineExtraInfo:
    def __init__(self, values: dict[str, Any]) -> None:
        self._values = values

    def get(self) -> dict[str, Any]:
        return dict(self._values)


class TestEmitterCallSites:
    def test_role_worker_train_update_emits_engine_metrics(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from xtuner.v1.rl.trainer import role_worker
        from xtuner.v1.rl.trainer.actor_worker import ActorWorker
        from xtuner.v1.rl.trainer.critic_worker import CriticWorker

        monkeypatch.setattr(role_worker, "DEVICE_MODULE", SimpleNamespace(reset_peak_memory_stats=lambda: None))
        monkeypatch.setattr(
            role_worker,
            "get_device_memory_stats",
            lambda **kwargs: {"torch_max_allocated": 10.0, "torch_max_reserved": 20.0, "cuda_used": 30.0},
        )

        for worker_cls, expected_role in ((ActorWorker, "actor"), (CriticWorker, "critic")):
            capture = _CaptureRecorder()
            set_metrics_recorder(cast(Any, capture))
            worker = object.__new__(worker_cls)
            worker.rank = 5
            worker._global_train_step = 0
            worker.lr_scheduler = None
            worker.loss_cfg = None
            worker.logger = logging.getLogger("test.otel.metrics")
            worker._profile_step = set()
            worker._mtp_trainable_parameters = [SimpleNamespace(grad=torch.zeros(1))]
            worker._trainable_vision_modules = lambda: ((), False)
            worker.engine = SimpleNamespace(
                train_step=lambda data_batches: {
                    "logs_info": {"reduced_train_policy_loss": 0.1},
                    "extra_info": _EngineExtraInfo({"train_entropy": 0.3}),
                    "total_loss": 0.2,
                    "step_consumed_tokens": 100,
                    "efficient_attn_ratio": 0.9,
                },
                clip_grad_norm=lambda *args, **kwargs: torch.tensor(1.5),
                step_optimizer=lambda grad_norm: True,
            )
            item = worker._train_update([])
            assert item["grad_norm"] == pytest.approx(1.5)
            recorded = capture.by_name()
            attributes = {"role": expected_role, "rank": 5}
            expected_keys = {
                "grad_norm",
                "max_memory",
                "reserved_memory",
                "cuda_used",
                "step_consumed_tokens",
                "efficient_attn_ratio",
            }
            if worker_cls is ActorWorker:
                expected_keys.add("mtp_grad_parameter_coverage")
            assert set(recorded) == expected_keys
            for name, (value, point_attributes) in recorded.items():
                assert point_attributes == attributes, name
            assert recorded["grad_norm"][0] == pytest.approx(1.5)
            assert recorded["max_memory"][0] == 10.0
            assert recorded["reserved_memory"][0] == 20.0
            assert recorded["cuda_used"][0] == 30.0
            assert recorded["step_consumed_tokens"][0] == 100
            assert recorded["efficient_attn_ratio"][0] == 0.9
            if worker_cls is ActorWorker:
                assert recorded["mtp_grad_parameter_coverage"][0] == pytest.approx(1.0)
            reset_metrics_recorder()

    def test_actor_packing_timings_emitted(self) -> None:
        from xtuner.v1.rl.trainer.actor_worker import ActorWorker
        from xtuner.v1.rl.trainer.train_batch import PackSpec

        capture = _CaptureRecorder()
        set_metrics_recorder(cast(Any, capture))
        worker = object.__new__(ActorWorker)
        worker.rank = 7
        worker.loss_cfg = SimpleNamespace(required_loss_keys=(), requires_old_logprobs=True)
        worker._pack_spec = lambda *args, **kwargs: PackSpec(
            need_visual=False, need_routed_experts=False, device="cpu"
        )
        worker._finalize_old_policy_metrics = lambda **kwargs: None
        worker.engine = SimpleNamespace(_maybe_precompute_float8_dynamic_scale_for_fsdp=lambda: None)
        batch = SimpleNamespace(
            plan=SimpleNamespace(steps=[((0,),)]),
            attrs={"rollout_idx": 1, "pack_loss_keys": [], "has_routed_experts": False},
            aux_token_field_dtypes={},
            iter_packs=lambda indices, spec: iter(()),
        )
        worker._collect_old_policy_snapshots(batch, {})  # type: ignore[arg-type]
        recorded = capture.by_name()
        assert set(recorded) == {"packing_pack_time_s", "packing_conversion_time_s"}
        assert recorded["packing_pack_time_s"][0] >= 0.0
        assert recorded["packing_conversion_time_s"][0] == 0.0
        for name, (value, point_attributes) in recorded.items():
            assert point_attributes == {"role": "actor", "rank": 7}, name
        reset_metrics_recorder()


class TestMetricKeyNormalization:
    def test_normalize_metric_key(self) -> None:
        assert normalize_metric_key("efficient_attn_ratio") == "efficient_attn_ratio"
        assert normalize_metric_key("Grad/Norm") == "grad.norm"
        assert normalize_metric_key("packing-pack time") == "packing.pack.time"
