import time
from unittest.mock import MagicMock

import pytest
from prometheus_client import REGISTRY

from src import metrics
from src.gateways.rh import RhGateway
from src.models import GatewayName


INSTANCE = "test-instance"


@pytest.fixture(autouse=True)
def _instance(monkeypatch):
    monkeypatch.setenv("METRICS_INSTANCE", INSTANCE)
    monkeypatch.delenv("METRICS_PORT", raising=False)


def sample(name, gateway=GatewayName.RH_CN.value):
    return REGISTRY.get_sample_value(
        name, {"gateway": gateway, "instance": INSTANCE}
    )


def make_gateway(gateway_name=GatewayName.RH_CN.value):
    engine = MagicMock()
    engine.logger = MagicMock()
    engine.halted = False
    gateway = RhGateway(
        engine,
        {
            "ZMQ_HOST": "rh-proxy",
            "ClientID": "engine-rh",
            "StrategyID": "rh-default",
            "Symbols": ["SC2701"],
        },
        gateway_name=gateway_name,
    )
    return gateway, engine


def ok(data):
    return {
        "schema_version": 1,
        "status": "ok",
        "request_id": "test",
        "data": data,
        "error": None,
    }


def test_rh_gateway_inherits_ctp_gateway_and_initializes_metrics():
    from src.gateways.ctp import CtpGateway

    assert issubclass(RhGateway, CtpGateway)
    make_gateway()
    assert sample("gateway_connected") == 0
    assert sample("gateway_trader_session_halted") == 0


def test_ping_success_records_readiness_latency_and_heartbeat():
    gateway, _ = make_gateway()
    gateway._send_command = MagicMock(
        return_value=ok(
            {
                "ready": True,
                "md_ready": True,
                "td_ready": True,
                "database_ready": True,
                "gateway_name": "RH_CN",
            }
        )
    )
    before = time.time()
    count_before = sample("gateway_ping_latency_seconds_count") or 0

    assert gateway.ping() is True

    assert sample("gateway_connected") == 1
    assert sample("gateway_td_ready") == 1
    assert sample("gateway_md_ready") == 1
    assert sample("gateway_database_ready") == 1
    assert sample("gateway_last_heartbeat_ok_timestamp") >= before
    assert sample("gateway_ping_latency_seconds_count") == count_before + 1


def test_ping_not_ready_sets_connected_zero_and_maps_fields():
    gateway, _ = make_gateway()
    gateway._send_command = MagicMock(
        return_value=ok(
            {
                "ready": False,
                "md_ready": True,
                "td_ready": False,
                "database_ready": True,
            }
        )
    )

    assert gateway.ping() is False

    assert sample("gateway_connected") == 0
    assert sample("gateway_td_ready") == 0
    assert sample("gateway_md_ready") == 1


def test_ping_without_readiness_keys_keeps_previous_values():
    gateway, _ = make_gateway()
    metrics.record_ping_readiness(gateway, {"td_ready": True})
    gateway._send_command = MagicMock(
        return_value=ok({"ready": True, "database_ready": True})
    )

    assert gateway.ping() is True
    assert sample("gateway_td_ready") == 1
    assert sample("gateway_connected") == 1


def test_ping_failure_sets_connected_zero_and_reraises():
    gateway, _ = make_gateway()
    metrics.record_heartbeat_ok(gateway)
    gateway._send_command = MagicMock(side_effect=TimeoutError("ping timed out"))
    count_before = sample("gateway_ping_latency_seconds_count") or 0

    with pytest.raises(TimeoutError):
        gateway.ping()

    assert sample("gateway_connected") == 0
    assert sample("gateway_ping_latency_seconds_count") == count_before + 1


def test_ping_success_after_halt_does_not_report_connected():
    gateway, _ = make_gateway()
    gateway._trader_session_halted = True
    gateway._send_command = MagicMock(
        return_value=ok({"ready": True, "database_ready": True})
    )

    gateway.ping()

    assert sample("gateway_connected") == 0


def test_heartbeat_failure_sets_connected_zero():
    gateway, _ = make_gateway()
    gateway.heartbeat_interval_seconds = 0
    metrics.record_heartbeat_ok(gateway)
    gateway.ping = MagicMock(side_effect=RuntimeError("boom"))

    def fail_and_stop(reason):
        gateway.stop_event.set()

    gateway._reconnect = MagicMock(side_effect=fail_and_stop)
    gateway._heartbeat_loop()

    gateway._reconnect.assert_called_once()
    assert sample("gateway_connected") == 0


def test_reconnect_attempts_increment_counter():
    gateway, engine = make_gateway()
    gateway.reconnect_initial_delay = 0
    gateway.reconnect_max_attempts = 2
    gateway._close_sockets = MagicMock()
    gateway._setup_sockets = MagicMock(side_effect=RuntimeError("no proxy"))
    before = sample("gateway_reconnect_attempts_total") or 0

    gateway._reconnect("heartbeat failed")

    assert sample("gateway_reconnect_attempts_total") == before + 2
    engine.fail_gateway.assert_called_once()


def test_trader_session_halt_status_latches_metrics():
    gateway, engine = make_gateway()
    metrics.record_heartbeat_ok(gateway)
    metrics.record_ping_readiness(gateway, {"td_ready": True})

    gateway._process_event(
        "status.RH_CN", "status", {"status": "TD_DISCONNECTED", "reason": 1}
    )

    assert sample("gateway_trader_session_halted") == 1
    assert sample("gateway_connected") == 0
    assert sample("gateway_td_ready") == 0
    engine.halt_trader_session.assert_called_once()


def test_market_data_disconnect_does_not_latch_halt_metric():
    gateway, _ = make_gateway()
    metrics.record_heartbeat_ok(gateway)

    gateway._process_event("status.RH_CN", "status", {"status": "MD_DISCONNECTED"})

    assert sample("gateway_connected") == 0
    assert sample("gateway_md_ready") == 0
    assert sample("gateway_trader_session_halted") == 0


def test_tick_updates_last_tick_timestamp_when_md_enabled():
    gateway, engine = make_gateway()
    assert gateway.md_enabled
    before = time.time()

    gateway._process_event(
        "marketdata.RH_CN.SC2701",
        "marketdata",
        {"symbol": "SC2701", "last_price": 500.0},
    )

    assert sample("gateway_last_tick_timestamp") >= before
    engine.put_tick.assert_called_once()


def test_tick_ignored_when_md_disabled():
    gateway, _ = make_gateway()
    metrics.record_tick(gateway, now=1.0)
    gateway.md_enabled = False

    gateway._process_event(
        "marketdata.RH_CN.SC2701",
        "marketdata",
        {"symbol": "SC2701", "last_price": 500.0},
    )

    assert sample("gateway_last_tick_timestamp") == 1.0


def test_metrics_helpers_never_raise():
    broken = object()
    metrics.init_gateway_metrics(broken)
    metrics.record_ping_readiness(broken, None)
    metrics.observe_ping_latency(broken, "bad")
    metrics.record_tick(broken, now="bad")
    metrics.record_trader_session_halt(broken)


def test_metrics_server_from_env(monkeypatch):
    monkeypatch.delenv("METRICS_PORT", raising=False)
    assert metrics.start_metrics_server_from_env() is None
    monkeypatch.setenv("METRICS_PORT", "0")
    assert metrics.start_metrics_server_from_env() is None
    monkeypatch.setenv("METRICS_PORT", "abc")
    assert metrics.start_metrics_server_from_env() is None

    started = []
    monkeypatch.setattr(
        metrics, "start_http_server", lambda port, addr: started.append((port, addr))
    )
    monkeypatch.setattr(metrics, "_server_started", False)
    monkeypatch.setenv("METRICS_PORT", "19108")
    monkeypatch.delenv("METRICS_HOST", raising=False)
    assert metrics.start_metrics_server_from_env() == 19108
    assert started == [(19108, "127.0.0.1")]


def test_web_server_metrics_is_public_and_exposes_gateway_metrics(monkeypatch):
    from fastapi.testclient import TestClient

    from src.app import web_server

    make_gateway()
    monkeypatch.setenv("MONITOR_AUTH_USER", "admin")
    monkeypatch.setenv("MONITOR_AUTH_PASSWORD", "secret")
    monkeypatch.setenv(
        "MONITOR_SESSION_SECRET", "test-session-secret-with-at-least-32-characters"
    )

    response = TestClient(web_server.app).get("/metrics")

    assert response.status_code == 200
    assert "text/plain" in response.headers["content-type"]
    assert 'gateway_connected{gateway="RH_CN",instance="test-instance"}' in response.text
    assert "gateway_reconnect_attempts_total" in response.text
