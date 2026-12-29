from contextlib import nullcontext
from datetime import timedelta
from unittest.mock import Mock

import pytest

from triton_serve import tasks
from triton_serve.api.services import domain, service_status
from triton_serve.api.services.observe import Observation
from triton_serve.api.services.reconcile import ObservedState
from triton_serve.database.model import APIKey, DesiredState, RuntimeStatus, Service, timezone_aware_now


@pytest.fixture
def recovery(monkeypatch):
    """A service on its last restart, with a shorter idle timeout than the cooldown."""
    now = timezone_aware_now()
    service = Service(
        service_name="svc",
        desired_state=DesiredState.AVAILABLE,
        runtime_status=RuntimeStatus.WARMING,
        restart_attempts=3,
        last_attempt_at=now - timedelta(seconds=60),
        last_active_time=now,
        inactivity_timeout=30,
    )
    db = Mock()
    db.query.return_value.options.return_value.filter.return_value.all.return_value = [service]
    monkeypatch.setattr(tasks.database_manager, "advisory_lock", lambda key: nullcontext(True))
    monkeypatch.setattr(tasks.database_manager, "session", lambda: nullcontext(db))
    monkeypatch.setattr(domain, "get_service_with_key_association", lambda **kw: (service, True))
    client = Mock()
    monkeypatch.setattr(tasks, "get_reconciler_docker_client", lambda: client)

    def tick(state):
        monkeypatch.setattr(tasks, "observe", lambda *args: Observation(state))
        tasks.update_service_status()
        return service.runtime_status

    return service, client.containers.get.return_value, db, tick


def test_last_restart_can_idle_and_wake_before_cooldown(recovery):
    service, container, db, tick = recovery
    assert tick(ObservedState.RUNNING) == RuntimeStatus.READY
    service.last_active_time -= timedelta(seconds=40)
    assert tick(ObservedState.RUNNING) == RuntimeStatus.IDLE
    container.stop.assert_called_once()
    assert tick(ObservedState.EXITED_OK) == RuntimeStatus.IDLE

    response = service_status(service.service_name, db=db, key=APIKey())
    assert response.status_code == 503
    assert "Retry-After" in response.headers
    assert tick(ObservedState.EXITED_OK) == RuntimeStatus.WARMING
    container.start.assert_called_once()
    assert service.restart_attempts == 3
    assert tick(ObservedState.CRASHED) == RuntimeStatus.FAILED


def test_cooldown_returns_budget_while_idle(recovery, monkeypatch):
    service, _, _, tick = recovery
    service.last_active_time -= timedelta(seconds=40)
    assert tick(ObservedState.RUNNING) == RuntimeStatus.IDLE
    later = timezone_aware_now() + timedelta(seconds=tasks.settings.service_restart_cooldown + 1)
    monkeypatch.setattr(tasks, "timezone_aware_now", lambda: later)
    assert tick(ObservedState.EXITED_OK) == RuntimeStatus.IDLE
    assert service.restart_attempts == 0
    assert service.last_attempt_at is None


def test_booting_at_scale_down_keeps_budget_spent(recovery):
    service, _, _, tick = recovery
    assert tick(ObservedState.RUNNING) == RuntimeStatus.READY
    service.last_active_time -= timedelta(seconds=40)
    assert tick(ObservedState.BOOTING) == RuntimeStatus.IDLE
    assert tick(ObservedState.EXITED_OK) == RuntimeStatus.FAILED
    assert service.restart_attempts == 3


@pytest.mark.parametrize("state", [ObservedState.CRASHED, ObservedState.ABSENT])
def test_only_a_clean_exit_keeps_the_recovery_clock(recovery, state):
    service, _, _, tick = recovery
    service.last_active_time -= timedelta(seconds=40)
    assert tick(ObservedState.RUNNING) == RuntimeStatus.IDLE
    assert tick(state) == RuntimeStatus.FAILED
    assert tick(ObservedState.EXITED_OK) == RuntimeStatus.FAILED
    assert service.restart_attempts == 3


def test_failed_stop_does_not_authorize_a_wake(recovery):
    service, container, db, tick = recovery
    assert tick(ObservedState.RUNNING) == RuntimeStatus.READY
    service.last_active_time -= timedelta(seconds=40)
    container.stop.side_effect = RuntimeError("stop failed")
    assert tick(ObservedState.RUNNING) == RuntimeStatus.READY
    db.rollback.assert_called_once()
    assert tick(ObservedState.EXITED_OK) == RuntimeStatus.FAILED
