import logging

from docker import DockerClient
from sqlalchemy.orm import Session

from triton_serve.api.services.container import get_container_by_name, recreate_service_container
from triton_serve.api.services.reconcile import Action, Decision
from triton_serve.builder.registry import pull_auth
from triton_serve.config import get_storage
from triton_serve.config.schema import AppSettings
from triton_serve.database.model import RuntimeStatus, Service, timezone_aware_now

LOG = logging.getLogger(__name__)

_BRING_UP = frozenset({Action.RECREATE, Action.PULL, Action.START})


def _recreate(db: Session, client: DockerClient, service: Service, settings: AppSettings) -> None:
    recreate_service_container(
        db, client, service, settings.service_network, get_storage().worker_repository(), pull_auth(settings)
    )


def _spend_attempt(service: Service) -> None:
    service.restart_attempts += 1
    service.last_attempt_at = timezone_aware_now()
    service.recovered_at = None


def execute(
    db: Session,
    client: DockerClient,
    service: Service,
    decision: Decision,
    settings: AppSettings,
) -> None:
    """Apply a Decision's Action to Docker, then persist the projected runtime_status.

    The only place reconciliation Actions become Docker side effects.

    Args:
        db (Session): The database session.
        client (DockerClient): The docker client.
        service (Service): The service the decision was taken for.
        decision (Decision): The action to apply and the status to project.
        settings (AppSettings): The application settings.
    """
    action = decision.action
    try:
        match action:
            case Action.NONE:
                pass
            case Action.START:
                # resolve by name, not the (possibly stale) stored id; recreate if it vanished
                if (c := get_container_by_name(client, service.service_name)) is not None:
                    c.start()
                else:
                    _recreate(db, client, service, settings)
            case Action.RECREATE | Action.PULL:
                # PULL and RECREATE share the path: recreate resolves the image through
                # get_service_image, which falls back to images.pull when it is not present locally
                _recreate(db, client, service, settings)
            case Action.STOP:
                if (c := get_container_by_name(client, service.service_name)) is not None:
                    c.stop()
                else:
                    service.recovered_at = None
            case Action.REMOVE:
                if (c := get_container_by_name(client, service.service_name)) is not None:
                    c.remove(force=True)
                service.container_id = None
            case Action.FINALIZE:
                # terminal no-op: traefik config + allocation are torn down synchronously by
                # domain.delete_service; nothing is left to do out of band
                pass
            case Action.MARK_FAILED:
                # decide() returns MARK_FAILED on every tick a failed service is still wanted
                if service.runtime_status != RuntimeStatus.FAILED:
                    LOG.warning("Service %s exhausted restart budget -> FAILED", service.service_id)
    except Exception:
        LOG.exception("Action %s failed for service %s", action, service.service_id)
        db.rollback()
        # a bring-up that carries no increment_attempt (ABSENT -> RECREATE, START) would otherwise
        # retry forever: a recreate that removes the container and then fails leaves every later
        # tick observing ABSENT. RECOVERING makes the next tick honor the backoff gate.
        if action in _BRING_UP:
            _spend_attempt(service)
            service.runtime_status = RuntimeStatus.RECOVERING
            db.commit()
            db.refresh(service)
        return

    if decision.increment_attempt:
        _spend_attempt(service)
    elif decision.reset_attempts:
        # reset when a failing service has been edited in order to retry
        service.restart_attempts = 0
        service.last_attempt_at = None
        service.recovered_at = None
    elif action == Action.START:
        service.recovered_at = None
    service.runtime_status = decision.status
    db.commit()
    db.refresh(service)
