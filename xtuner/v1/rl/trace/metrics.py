"""Optional OpenTelemetry metrics export for XTuner engine diagnostics.

The recorder is disabled unless ``XTUNER_OTEL_METRICS_ENABLED=1``. While disabled, obtaining the recorder and recording
metrics are cheap no-ops that never import OpenTelemetry packages.
"""

from __future__ import annotations

import atexit
import logging
import os
import re
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit


METRICS_ENABLED_ENV = "XTUNER_OTEL_METRICS_ENABLED"
METRICS_ENDPOINT_ENV_KEYS = (
    "OTEL_EXPORTER_OTLP_METRICS_ENDPOINT",
    "OTEL_EXPORTER_OTLP_ENDPOINT",
    "XTUNER_OTEL_METRICS_ENDPOINT",
)
METRICS_HEADERS_ENV_KEYS = ("OTEL_EXPORTER_OTLP_HEADERS", "XTUNER_OTEL_METRICS_HEADERS")
DEFAULT_SERVICE_NAME = "xtuner-train"
METRIC_NAME_PREFIX = "xtuner.train."
DEFAULT_EXPORT_INTERVAL_MS = 60000
DEFAULT_EXPORT_TIMEOUT_MS = 10000

# Diagnostic keys owned by the training engine. Loss-domain statistics (entropy, mismatch, per-token losses) are
# intentionally excluded: this export covers engine internals only.
ENGINE_INTERNAL_METRIC_KEYS = (
    "grad_norm",
    "max_memory",
    "reserved_memory",
    "cuda_used",
    "cuda_free",
    "cuda_total",
    "npu_used",
    "npu_free",
    "npu_total",
    "efficient_attn_ratio",
    "img_efficient_attn_ratio",
    "step_consumed_tokens",
    "step_seqlen_tokens",
    "step_consumed_img_tokens",
    "mtp_grad_parameter_coverage",
    "packing_pack_time_s",
    "packing_conversion_time_s",
)

logger = logging.getLogger(__name__)


def normalize_metric_key(key: str) -> str:
    """Normalize a metric key into an OTel metric name segment.

    Args:
        key (str): Raw metric key such as ``efficient_attn_ratio`` or ``Grad/Norm``.

    Returns:
        str: Lowercase key with ``/``, ``-`` and whitespace collapsed to ``.``.
    """
    normalized = re.sub(r"[\s/\-]+", ".", key.strip().lower())
    return normalized.strip(".")


def parse_otlp_metrics_endpoint(endpoint: str) -> tuple[str, bool]:
    """Parse and validate an OTLP metrics endpoint.

    Accepted forms are a gRPC ``host:port`` address, ``http://host:port`` and ``https://host:port``. Bare addresses and
    ``http`` URLs use an insecure gRPC channel; ``https`` URLs use TLS. Error messages never echo the input value.

    Args:
        endpoint (str): Raw endpoint value.

    Returns:
        tuple[str, bool]: The endpoint passed to the OTLP exporter and whether the channel is insecure.
    """
    invalid_message = "OTLP metrics endpoint must be a gRPC host[:port] or HTTP(S) URL"
    if not endpoint or any(char.isspace() for char in endpoint):
        raise ValueError(invalid_message)
    address = urlsplit(endpoint if "://" in endpoint else f"//{endpoint}")
    try:
        port = address.port
    except ValueError:
        raise ValueError(invalid_message) from None
    if (
        address.scheme not in {"", "http", "https"}
        or not address.hostname
        or address.username is not None
        or address.password is not None
        or address.path not in {"", "/"}
        or address.query
        or address.fragment
        or port == 0
    ):
        raise ValueError(invalid_message)
    return endpoint, address.scheme != "https"


def parse_otlp_headers(raw: str) -> dict[str, str]:
    """Parse comma-separated ``key=value`` OTLP headers.

    The first ``=`` in each entry splits the key from the value. Error messages never echo header content.

    Args:
        raw (str): Raw header string.

    Returns:
        dict[str, str]: Parsed headers in insertion order.
    """
    headers: dict[str, str] = {}
    for item in raw.split(","):
        entry = item.strip()
        if not entry:
            continue
        key, sep, value = entry.partition("=")
        key = key.strip()
        if not sep or not key:
            raise ValueError("OTLP metrics headers must be comma-separated key=value pairs")
        headers[key] = value.strip()
    return headers


@dataclass(frozen=True)
class MetricsConfig:
    """Resolved OpenTelemetry metrics export settings.

    Args:
        endpoint (str): Validated OTLP endpoint (``host:port`` or HTTP(S) URL).
        insecure (bool): Whether the gRPC channel is insecure.
        headers (dict[str, str]): Headers sent to the collector; values are never logged.
        service_name (str): Resource ``service.name`` value.
        run_id (str | None): Optional resource ``run_id`` value.
        export_interval_ms (int): Periodic export interval in milliseconds.
        export_timeout_ms (int): Export timeout in milliseconds.
    """

    endpoint: str
    insecure: bool
    headers: dict[str, str]
    service_name: str
    run_id: str | None
    export_interval_ms: int
    export_timeout_ms: int

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> MetricsConfig:
        """Build configuration from XTuner and standard OpenTelemetry
        environment variables.

        The endpoint is read from ``OTEL_EXPORTER_OTLP_METRICS_ENDPOINT``, then ``OTEL_EXPORTER_OTLP_ENDPOINT``, then
        ``XTUNER_OTEL_METRICS_ENDPOINT``. Headers come from ``OTEL_EXPORTER_OTLP_HEADERS`` with
        ``XTUNER_OTEL_METRICS_HEADERS`` overriding matching keys. ``OTEL_SERVICE_NAME`` defaults to
        ``"xtuner-train"``; ``XTUNER_OTEL_RUN_ID`` becomes the ``run_id`` resource attribute when set. Interval and
        timeout come from ``OTEL_METRIC_EXPORT_INTERVAL`` and ``OTEL_METRIC_EXPORT_TIMEOUT`` in milliseconds.

        Args:
            environ (Mapping[str, str] | None): Environment mapping; defaults to ``os.environ``.

        Returns:
            MetricsConfig: Validated configuration.
        """
        env = os.environ if environ is None else environ
        raw_endpoint = ""
        for key in METRICS_ENDPOINT_ENV_KEYS:
            value = env.get(key)
            if value:
                raw_endpoint = value.strip()
                break
        if not raw_endpoint:
            raise ValueError(
                "XTuner OTel metrics requires an endpoint in OTEL_EXPORTER_OTLP_METRICS_ENDPOINT, "
                "OTEL_EXPORTER_OTLP_ENDPOINT or XTUNER_OTEL_METRICS_ENDPOINT"
            )
        endpoint, insecure = parse_otlp_metrics_endpoint(raw_endpoint)
        headers: dict[str, str] = {}
        for key in METRICS_HEADERS_ENV_KEYS:
            raw_headers = env.get(key)
            if raw_headers:
                headers.update(parse_otlp_headers(raw_headers))
        service_name = env.get("OTEL_SERVICE_NAME") or DEFAULT_SERVICE_NAME
        run_id = env.get("XTUNER_OTEL_RUN_ID") or None
        export_interval_ms = _parse_positive_int_env(env, "OTEL_METRIC_EXPORT_INTERVAL", DEFAULT_EXPORT_INTERVAL_MS)
        export_timeout_ms = _parse_positive_int_env(env, "OTEL_METRIC_EXPORT_TIMEOUT", DEFAULT_EXPORT_TIMEOUT_MS)
        return cls(
            endpoint=endpoint,
            insecure=insecure,
            headers=headers,
            service_name=service_name,
            run_id=run_id,
            export_interval_ms=export_interval_ms,
            export_timeout_ms=export_timeout_ms,
        )


class MetricsRecorder:
    """Process-wide recorder that exports XTuner engine diagnostics as
    OpenTelemetry metrics.

    Observations are set on synchronous OTel gauges named ``xtuner.train.<normalized key>`` (or the normalized name
    itself when it already starts with ``xtuner.``). Each record is a timestamped observation; the training step is not
    an attribute. Export or instrument failures never propagate to the caller and are logged at warning level once per
    recorder.

    Args:
        service_name (str): Value of the ``service.name`` resource attribute.
        run_id (str | None): Optional ``run_id`` resource attribute.
        reader (Any | None): Pre-built OTel ``MetricReader`` (for example ``InMemoryMetricReader``); skips network
            export.
        exporter (Any | None): Pre-built OTel ``MetricExporter`` wrapped in a periodic reader.
        endpoint (str | None): Validated OTLP endpoint used to build the default gRPC exporter.
        headers (Mapping[str, str] | None): Headers for the default gRPC exporter; values are never logged.
        export_interval_ms (int): Periodic export interval in milliseconds.
        export_timeout_ms (int): Export timeout in milliseconds.
    """

    def __init__(
        self,
        *,
        service_name: str = DEFAULT_SERVICE_NAME,
        run_id: str | None = None,
        reader: Any | None = None,
        exporter: Any | None = None,
        endpoint: str | None = None,
        headers: Mapping[str, str] | None = None,
        export_interval_ms: int = DEFAULT_EXPORT_INTERVAL_MS,
        export_timeout_ms: int = DEFAULT_EXPORT_TIMEOUT_MS,
    ) -> None:
        if sum(option is not None for option in (reader, exporter, endpoint)) > 1:
            raise ValueError("MetricsRecorder accepts only one of reader, exporter or endpoint")
        if reader is None and exporter is None and endpoint is None:
            raise ValueError("MetricsRecorder requires one of reader, exporter or endpoint")
        if export_interval_ms <= 0 or export_timeout_ms <= 0:
            raise ValueError("OTEL_METRIC_EXPORT_INTERVAL and OTEL_METRIC_EXPORT_TIMEOUT must be positive")
        try:
            from opentelemetry.sdk.metrics import MeterProvider
            from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader
            from opentelemetry.sdk.resources import Resource
        except ImportError as exc:
            raise RuntimeError(
                "XTuner OTel metrics requires OpenTelemetry packages. Install `opentelemetry-sdk` and "
                "`opentelemetry-exporter-otlp-proto-grpc` before enabling metrics."
            ) from exc

        resource_attributes = {"service.name": service_name}
        if run_id:
            resource_attributes["run_id"] = run_id
        resource = Resource.create(resource_attributes)
        if reader is None:
            if exporter is None:
                endpoint, insecure = parse_otlp_metrics_endpoint(endpoint or "")
                exporter = _build_otlp_metric_exporter(
                    endpoint=endpoint,
                    insecure=insecure,
                    headers=dict(headers or {}),
                    timeout_ms=export_timeout_ms,
                )
            reader = PeriodicExportingMetricReader(
                exporter,
                export_interval_millis=export_interval_ms,
                export_timeout_millis=export_timeout_ms,
            )
        self._export_timeout_ms = export_timeout_ms
        self._provider = MeterProvider(resource=resource, metric_readers=[reader], shutdown_on_exit=False)
        self._meter = self._provider.get_meter("xtuner")
        self._instruments: dict[str, Any] = {}
        self._lock = threading.Lock()
        self._warning_lock = threading.Lock()
        self._warning_emitted = False
        self._closed = False

    @classmethod
    def from_env(cls) -> MetricsRecorder:
        """Create a recorder from environment variables.

        Returns:
            MetricsRecorder: A recorder configured from :meth:`MetricsConfig.from_env`.
        """
        config = MetricsConfig.from_env()
        return cls(
            service_name=config.service_name,
            run_id=config.run_id,
            endpoint=config.endpoint,
            headers=config.headers,
            export_interval_ms=config.export_interval_ms,
            export_timeout_ms=config.export_timeout_ms,
        )

    def record(self, name: str, value: float | int, attributes: Mapping[str, str | int] | None = None) -> None:
        """Record one timestamped observation.

        Args:
            name (str): Metric key; normalized and prefixed with ``xtuner.train.`` unless it already starts with
                ``xtuner.``.
            value (float | int): Observed scalar value.
            attributes (Mapping[str, str | int] | None): Point attributes such as ``role`` and ``rank``.

        Returns:
            None
        """
        if self._closed:
            return
        try:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"metric value must be int or float, got {type(value).__name__}")
            metric_name = _metric_name_for(name)
            instrument = self._instrument(metric_name)
            point_attributes = dict(attributes) if attributes else None
            instrument.set(value, attributes=point_attributes)
        except Exception as exc:
            self._warn_once(f"XTuner OTel metrics record failed ({type(exc).__name__}: {exc})")

    def flush(self) -> None:
        """Force one export of all recorded observations.

        Returns:
            None
        """
        if self._closed:
            return
        try:
            self._provider.force_flush(timeout_millis=self._export_timeout_ms)
        except Exception as exc:
            self._warn_once(f"XTuner OTel metrics flush failed ({type(exc).__name__}: {exc})")

    def close(self) -> None:
        """Flush and shut down the meter provider; safe to call repeatedly.

        Returns:
            None
        """
        if self._closed:
            return
        self.flush()
        self._closed = True
        try:
            self._provider.shutdown()
        except Exception as exc:
            self._warn_once(f"XTuner OTel metrics close failed ({type(exc).__name__}: {exc})")

    def _instrument(self, metric_name: str) -> Any:
        with self._lock:
            instrument = self._instruments.get(metric_name)
            if instrument is None:
                instrument = self._meter.create_gauge(metric_name)
                self._instruments[metric_name] = instrument
            return instrument

    def _warn_once(self, message: str) -> None:
        with self._warning_lock:
            if self._warning_emitted:
                return
            self._warning_emitted = True
        logger.warning(f"{message}; continuing without metrics export")


def get_metrics_recorder() -> MetricsRecorder | None:
    """Return the process-wide metrics recorder, creating it from env on first
    use.

    Returns ``None`` when ``XTUNER_OTEL_METRICS_ENABLED`` is not ``1`` or when configuration or creation fails.
    Failures are logged as warnings without secrets and never raise. The first successful creation registers an
    ``atexit`` shutdown.

    Returns:
        MetricsRecorder | None: The singleton recorder, or ``None`` when metrics export is disabled.
    """
    global _SINGLETON_INITIALIZED, _RECORDER, _ATEXIT_REGISTERED
    if _SINGLETON_INITIALIZED:
        return _RECORDER
    with _SINGLETON_LOCK:
        if _SINGLETON_INITIALIZED:
            return _RECORDER
        if os.environ.get(METRICS_ENABLED_ENV) != "1":
            _SINGLETON_INITIALIZED = True
            _RECORDER = None
            return None
        try:
            recorder = MetricsRecorder.from_env()
        except Exception as exc:
            logger.warning(f"XTuner OTel metrics disabled: {exc}")
            _SINGLETON_INITIALIZED = True
            _RECORDER = None
            return None
        _RECORDER = recorder
        _SINGLETON_INITIALIZED = True
        if not _ATEXIT_REGISTERED:
            atexit.register(_shutdown_singleton)
            _ATEXIT_REGISTERED = True
        return recorder


def set_metrics_recorder(recorder: MetricsRecorder | None) -> None:
    """Install or disable the process-wide recorder, primarily for tests.

    Args:
        recorder (MetricsRecorder | None): Recorder to install, or ``None`` to disable metrics until reset.

    Returns:
        None
    """
    global _SINGLETON_INITIALIZED, _RECORDER, _ATEXIT_REGISTERED
    with _SINGLETON_LOCK:
        _RECORDER = recorder
        _SINGLETON_INITIALIZED = True
        if recorder is not None and not _ATEXIT_REGISTERED:
            atexit.register(_shutdown_singleton)
            _ATEXIT_REGISTERED = True


def reset_metrics_recorder() -> None:
    """Flush, close and clear the process-wide recorder so the next lookup re-
    reads env.

    Returns:
        None
    """
    global _SINGLETON_INITIALIZED, _RECORDER, _HELPER_WARNING_EMITTED
    _shutdown_singleton()
    with _SINGLETON_LOCK:
        _RECORDER = None
        _SINGLETON_INITIALIZED = False
    with _HELPER_WARNING_LOCK:
        _HELPER_WARNING_EMITTED = False


def record_metric(name: str, value: float | int, attributes: Mapping[str, str | int] | None = None) -> None:
    """Record one metric on the process-wide recorder; a no-op when metrics
    export is disabled.

    Args:
        name (str): Metric key.
        value (float | int): Observed scalar value.
        attributes (Mapping[str, str | int] | None): Point attributes such as ``role`` and ``rank``.

    Returns:
        None
    """
    recorder = get_metrics_recorder()
    if recorder is None:
        return
    try:
        recorder.record(name, value, attributes)
    except Exception as exc:
        _warn_helper_once(f"XTuner OTel metrics record failed ({type(exc).__name__}: {exc})")


def record_training_metrics(metrics: Mapping[str, object], *, role: str, rank: int) -> None:
    """Record one optimizer step's engine-internal diagnostics as OpenTelemetry
    metrics.

    Only keys in :data:`ENGINE_INTERNAL_METRIC_KEYS` with int or float values are recorded, with point attributes
    ``{"role": role, "rank": int(rank)}``. The training step number is intentionally not an attribute because it would
    grow cardinality without bound. Non-numeric and loss-domain keys are ignored. The disabled path is a single
    singleton check and never imports OpenTelemetry.

    Args:
        metrics (Mapping[str, object]): Diagnostic key/value pairs produced by the worker step.
        role (str): Training role, for example ``"actor"`` or ``"critic"``.
        rank (int): Worker rank that produced the observations.

    Returns:
        None
    """
    recorder = get_metrics_recorder()
    if recorder is None:
        return
    try:
        attributes: dict[str, str | int] = {"role": role, "rank": int(rank)}
        for key, value in metrics.items():
            if key not in ENGINE_INTERNAL_METRIC_KEYS:
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                continue
            recorder.record(key, value, attributes)
    except Exception as exc:
        _warn_helper_once(f"XTuner OTel metrics record failed ({type(exc).__name__}: {exc})")


def _metric_name_for(name: str) -> str:
    normalized = normalize_metric_key(name)
    if not normalized:
        raise ValueError("metric name must not be empty")
    if normalized.startswith("xtuner."):
        return normalized
    return f"{METRIC_NAME_PREFIX}{normalized}"


def _parse_positive_int_env(environ: Mapping[str, str], key: str, default: int) -> int:
    raw = environ.get(key)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw.strip())
    except ValueError:
        raise ValueError(f"{key} must be a positive integer number of milliseconds") from None
    if value <= 0:
        raise ValueError(f"{key} must be a positive integer number of milliseconds")
    return value


def _build_otlp_metric_exporter(*, endpoint: str, insecure: bool, headers: Mapping[str, str], timeout_ms: int) -> Any:
    try:
        from opentelemetry.exporter.otlp.proto.grpc.metric_exporter import OTLPMetricExporter
    except ImportError as exc:
        raise RuntimeError(
            "XTuner OTel metrics requires the official OpenTelemetry OTLP gRPC metric exporter. Install "
            "`opentelemetry-sdk` and `opentelemetry-exporter-otlp-proto-grpc` before enabling metrics."
        ) from exc
    return OTLPMetricExporter(
        endpoint=endpoint,
        insecure=insecure,
        headers=dict(headers),
        timeout=timeout_ms / 1000.0,
    )


def _warn_helper_once(message: str) -> None:
    global _HELPER_WARNING_EMITTED
    with _HELPER_WARNING_LOCK:
        if _HELPER_WARNING_EMITTED:
            return
        _HELPER_WARNING_EMITTED = True
    logger.warning(f"{message}; continuing without metrics export")


def _shutdown_singleton() -> None:
    recorder = _RECORDER
    if recorder is None:
        return
    try:
        recorder.close()
    except Exception as exc:
        logger.warning(f"XTuner OTel metrics close failed ({type(exc).__name__}: {exc})")


_SINGLETON_LOCK = threading.Lock()
_SINGLETON_INITIALIZED = False
_RECORDER: MetricsRecorder | None = None
_ATEXIT_REGISTERED = False
_HELPER_WARNING_LOCK = threading.Lock()
_HELPER_WARNING_EMITTED = False
