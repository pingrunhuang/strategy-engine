"""Prometheus metrics for gateway health (RH_CN and the other CTP-family gateways).

Every recording helper is exception-safe: a metrics failure is swallowed so it
can never interrupt trading logic. All metrics are labelled by ``gateway``
(for example ``RH_CN``) and ``instance`` (``METRICS_INSTANCE`` or the hostname).

The headless engine exposes these metrics on ``METRICS_PORT`` when that
environment variable is set (see :func:`start_metrics_server_from_env`).
"""

from __future__ import annotations

import os
import socket
import threading
import time
from typing import Any, Callable, Optional

try:
    from prometheus_client import Counter, Gauge, Histogram, start_http_server
except Exception:  # pragma: no cover - metrics stay optional at runtime
    Counter = Gauge = Histogram = start_http_server = None  # type: ignore[assignment]


_LABELS = ("gateway", "instance")


def _metric(factory: Any, name: str, doc: str, **kwargs: Any) -> Any:
    if factory is None:
        return None
    try:
        return factory(name, doc, _LABELS, **kwargs)
    except Exception:
        return None


gateway_connected = _metric(
    Gauge, "gateway_connected", "1 when the engine considers the gateway connected"
)
gateway_td_ready = _metric(
    Gauge, "gateway_td_ready", "1 when the proxy reports the trader session ready"
)
gateway_md_ready = _metric(
    Gauge, "gateway_md_ready", "1 when the proxy reports market data ready"
)
gateway_database_ready = _metric(
    Gauge, "gateway_database_ready", "1 when the proxy reports its order database ready"
)
gateway_trader_session_halted = _metric(
    Gauge,
    "gateway_trader_session_halted",
    "1 when a trader session halt is latched for the gateway",
)
gateway_ping_latency_seconds = _metric(
    Histogram,
    "gateway_ping_latency_seconds",
    "Latency of gateway ping commands to the proxy",
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0),
)
gateway_last_heartbeat_ok_timestamp = _metric(
    Gauge,
    "gateway_last_heartbeat_ok_timestamp",
    "Unix time of the last successful gateway heartbeat/ping",
)
gateway_reconnect_attempts_total = _metric(
    Counter,
    "gateway_reconnect_attempts_total",
    "Number of gateway reconnect attempts",
)
gateway_last_tick_timestamp = _metric(
    Gauge,
    "gateway_last_tick_timestamp",
    "Unix time of the last market-data tick received by the gateway",
)


def metrics_instance() -> str:
    value = os.getenv("METRICS_INSTANCE", "").strip()
    if value:
        return value
    try:
        return socket.gethostname()
    except Exception:
        return "unknown"


def _gateway_label(gateway: Any) -> str:
    if isinstance(gateway, str):
        return gateway
    name = getattr(gateway, "gateway_name", gateway)
    name = getattr(name, "value", name)
    return str(name)


def _safe(fn: Callable[[], Any]) -> None:
    try:
        fn()
    except Exception:
        pass


def _child(metric: Any, gateway: Any) -> Any:
    if metric is None:
        return None
    return metric.labels(gateway=_gateway_label(gateway), instance=metrics_instance())


def _set(metric: Any, gateway: Any, value: float) -> None:
    def apply() -> None:
        child = _child(metric, gateway)
        if child is not None:
            child.set(value)

    _safe(apply)


def _flag(value: Any) -> int:
    return 1 if bool(value) else 0


def init_gateway_metrics(gateway: Any) -> None:
    """Create the gateway's series with connected=0 and halted=0."""
    _set(gateway_connected, gateway, 0)
    _set(gateway_trader_session_halted, gateway, 0)


def set_gateway_connected(gateway: Any, connected: Any) -> None:
    _set(gateway_connected, gateway, _flag(connected))


def observe_ping_latency(gateway: Any, seconds: float) -> None:
    def apply() -> None:
        child = _child(gateway_ping_latency_seconds, gateway)
        if child is not None:
            child.observe(float(seconds))

    _safe(apply)


def record_ping_readiness(gateway: Any, data: Any) -> None:
    """Map ping response readiness fields; missing keys are left unchanged."""
    if not isinstance(data, dict):
        return
    for key, metric in (
        ("td_ready", gateway_td_ready),
        ("md_ready", gateway_md_ready),
        ("database_ready", gateway_database_ready),
    ):
        if data.get(key) is not None:
            _set(metric, gateway, _flag(data.get(key)))


def record_heartbeat_ok(gateway: Any, now: Optional[float] = None) -> None:
    _set(gateway_connected, gateway, 1)
    _set(
        gateway_last_heartbeat_ok_timestamp,
        gateway,
        time.time() if now is None else now,
    )


def set_md_ready(gateway: Any, ready: Any) -> None:
    _set(gateway_md_ready, gateway, _flag(ready))


def record_heartbeat_failed(gateway: Any) -> None:
    _set(gateway_connected, gateway, 0)


def record_reconnect_attempt(gateway: Any) -> None:
    def apply() -> None:
        child = _child(gateway_reconnect_attempts_total, gateway)
        if child is not None:
            child.inc()

    _safe(apply)


def record_trader_session_halt(gateway: Any) -> None:
    _set(gateway_trader_session_halted, gateway, 1)
    _set(gateway_connected, gateway, 0)
    _set(gateway_td_ready, gateway, 0)


def record_tick(gateway: Any, now: Optional[float] = None) -> None:
    _set(gateway_last_tick_timestamp, gateway, time.time() if now is None else now)


_server_lock = threading.Lock()
_server_started = False


def start_metrics_server_from_env(logger: Any = None) -> Optional[int]:
    """Start a Prometheus HTTP server when METRICS_PORT is a positive integer.

    METRICS_HOST defaults to 127.0.0.1. Returns the port when a server is
    running (started now or earlier), otherwise ``None``. Never raises.
    """
    global _server_started
    raw = os.getenv("METRICS_PORT", "").strip()
    if not raw:
        return None
    try:
        port = int(raw)
    except ValueError:
        port = -1
    if port <= 0:
        if raw != "0" and logger is not None:
            _safe(
                lambda: logger.warning(
                    f"Invalid METRICS_PORT={raw!r}; metrics server disabled"
                )
            )
        return None
    host = os.getenv("METRICS_HOST", "").strip() or "127.0.0.1"
    with _server_lock:
        if _server_started:
            return port
        if start_http_server is None:
            return None
        try:
            start_http_server(port, addr=host)
        except Exception as exc:
            if logger is not None:
                _safe(
                    lambda: logger.error(
                        f"Failed to start metrics server on {host}:{port}: {exc}"
                    )
                )
            return None
        _server_started = True
    if logger is not None:
        _safe(
            lambda: logger.info(
                f"Prometheus metrics server listening on {host}:{port}/metrics"
            )
        )
    return port
