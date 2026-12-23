"""AWS Lambda reference handlers: signed webhook intake and scheduled VM-loss recovery.

Only metadata leaves the handler. Raw payloads, signatures and secrets are never logged or stored.
Intake rejects pull_request deliveries unless REVIEW_BOT_ALLOWED_INSTALLATIONS is non-empty.
"""
from __future__ import annotations

import base64
import functools
import hashlib
import json
import os
import re
import time
from collections.abc import Callable, Mapping

from review_bot.adapters.github.webhook import verify_github_signature
from review_bot.application.ondemand import IntakeEvent, OnDemandCoordinator

MAX_PAYLOAD_BYTES = 1024 * 1024
_SIGNATURE_PATTERN = re.compile(r"sha256=[0-9a-f]{64}")
SECRET_CACHE_SECONDS = 300.0
SECRET_REFRESH_COOLDOWN_SECONDS = 60.0


def _response(status: int, outcome: str) -> dict:
    return {"statusCode": status, "headers": {"Content-Type": "application/json"},
        "body": json.dumps({"outcome": outcome})}


def build_intake_handler(coordinator: OnDemandCoordinator, secret: Callable[[], str], *,
    allowed_installations: tuple[int, ...] = (), allowed_repositories: tuple[str, ...] = (),
    refresh_secret: Callable[[], str | None] | None = None) -> Callable:
    def handler(event: dict, _context=None) -> dict:
        headers = {str(k).lower(): v for k, v in (event.get("headers") or {}).items()}
        body = event.get("body") or ""
        raw = base64.b64decode(body) if event.get("isBase64Encoded") else body.encode("utf-8")
        if len(raw) > MAX_PAYLOAD_BYTES:
            return _response(413, "payload_too_large")
        signature = headers.get("x-hub-signature-256")
        if not isinstance(signature, str) or not _SIGNATURE_PATTERN.fullmatch(signature):
            return _response(401, "invalid_signature")
        if not verify_github_signature(raw, signature, secret()):
            refreshed = refresh_secret() if refresh_secret is not None else None
            if refreshed is None or not verify_github_signature(raw, signature, refreshed):
                return _response(401, "invalid_signature")
        delivery_id = headers.get("x-github-delivery")
        kind = headers.get("x-github-event")
        if not delivery_id:
            return _response(400, "missing_delivery")
        if kind == "ping":
            return _response(200, "pong")
        if kind != "pull_request":
            return _response(202, "ignored_event")
        if not allowed_installations:
            return _response(403, "installation_allowlist_unconfigured")
        try:
            payload = json.loads(raw)
            pr = payload["pull_request"]
            intake = IntakeEvent(delivery_id, hashlib.sha256(raw).hexdigest(), str(payload["action"]),
                int(payload["installation"]["id"]), int(payload["repository"]["id"]), int(pr["number"]),
                str(pr["base"]["sha"]), str(pr["head"]["sha"]))
            repository = str(payload["repository"]["full_name"])
        except (ValueError, KeyError, TypeError):
            return _response(400, "invalid_payload")
        if intake.installation_id not in allowed_installations:
            return _response(403, "installation_not_allowed")
        if allowed_repositories and repository not in allowed_repositories:
            return _response(403, "repository_not_allowed")
        decision = coordinator.accept(intake)
        if decision.outcome == "replay_mismatch":
            return _response(409, decision.outcome)
        if decision.launch and decision.job_id:
            coordinator.launch(decision.job_id)
        return _response(202, decision.outcome)

    return handler


def build_recovery_handler(coordinator: OnDemandCoordinator) -> Callable:
    def handler(_event=None, _context=None) -> dict:
        actions = coordinator.recover()
        relaunched = [job_id for job_id, action in actions if action == "requeued" and coordinator.launch(job_id)]
        return {"recovered": len(actions), "relaunched": len(relaunched)}

    return handler


class CachedSecret:
    """Per-instance webhook secret cache with a cooldown-bounded forced refresh for rotation."""

    def __init__(
        self, fetch: Callable[[], str], ttl_seconds: float, *, refresh_cooldown_seconds: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._fetch, self._ttl, self._cooldown, self._clock = fetch, ttl_seconds, refresh_cooldown_seconds, clock
        self._value: str | None = None
        self._fetched_at = 0.0
        self._refresh_attempted_at: float | None = None

    def _load(self, now: float) -> str:
        self._value, self._fetched_at = self._fetch(), now
        return self._value

    def __call__(self) -> str:
        now = self._clock()
        if self._value is None or now - self._fetched_at >= self._ttl:
            return self._load(now)
        return self._value

    def refresh(self) -> str | None:
        """Refetch unless the cached value was fetched within the cooldown; ``None`` means no newer value."""
        now = self._clock()
        if self._value is not None and now - self._fetched_at < self._cooldown:
            return None
        if self._refresh_attempted_at is not None and now - self._refresh_attempted_at < self._cooldown:
            return None
        self._refresh_attempted_at = now
        return self._load(now)


def _launcher_from_environment(
    environ: Mapping[str, str],
    *,
    ec2_client_factory: Callable[..., object],
):
    provider = environ.get("REVIEW_BOT_VM_PROVIDER", "ec2")
    if provider == "ec2":
        from review_bot.adapters.aws.ec2_launcher import Ec2VmLauncher

        region = environ.get("AWS_REGION") or environ.get("AWS_DEFAULT_REGION")
        instance_tags = json.loads(environ.get("REVIEW_BOT_INSTANCE_TAGS", "{}"))
        if not isinstance(instance_tags, dict) or any(
            not isinstance(key, str) or not isinstance(value, str)
            for key, value in instance_tags.items()
        ):
            raise ValueError("REVIEW_BOT_INSTANCE_TAGS must be a string mapping")
        return Ec2VmLauncher(
            ec2_client_factory(region_name=region),
            environ.get("REVIEW_BOT_LAUNCH_TEMPLATE_ID", ""),
            instance_tags=instance_tags,
        )
    if provider == "lxd":
        from review_bot.adapters.lxd.launcher import LxdVmLauncher

        image = environ.get("REVIEW_BOT_LXD_IMAGE")
        if not image:
            raise ValueError("REVIEW_BOT_LXD_IMAGE is required")
        profiles = tuple(
            profile.strip()
            for profile in environ.get("REVIEW_BOT_LXD_PROFILES", "default").split(",")
        )
        instance_config = json.loads(environ.get("REVIEW_BOT_INSTANCE_TAGS", "{}"))
        if not isinstance(instance_config, dict) or any(
            not isinstance(key, str) or not isinstance(value, str)
            for key, value in instance_config.items()
        ):
            raise ValueError("REVIEW_BOT_INSTANCE_TAGS must be a string mapping")
        return LxdVmLauncher(
            image=image,
            profiles=profiles,
            project=environ.get("REVIEW_BOT_LXD_PROJECT") or None,
            instance_config=instance_config,
        )
    if provider == "lxd-guest":
        from review_bot.adapters.lxd.launcher import LxdGuestLauncher

        return LxdGuestLauncher(environ.get("REVIEW_BOT_VM_ID", ""))
    raise ValueError("unsupported_vm_provider")


def _coordinator_from_environment() -> OnDemandCoordinator:  # pragma: no cover - requires AWS
    import boto3

    from review_bot.adapters.aws.dynamodb_job_store import DynamoDbJobStore

    region = os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION")
    store = DynamoDbJobStore(boto3.client("dynamodb", region_name=region), os.environ["REVIEW_BOT_JOB_TABLE"])
    launcher = _launcher_from_environment(
        os.environ,
        ec2_client_factory=lambda **kwargs: boto3.client("ec2", **kwargs),
    )
    return OnDemandCoordinator(store, launcher, clock=time.time,
        max_vm_lifetime_seconds=int(os.environ.get("REVIEW_BOT_MAX_VM_SECONDS", "3600")))


def _secret_from_environment() -> str:  # pragma: no cover - requires AWS
    import boto3

    return boto3.client("secretsmanager").get_secret_value(SecretId=os.environ["REVIEW_BOT_WEBHOOK_SECRET_ARN"])["SecretString"]


_webhook_secret = CachedSecret(
    _secret_from_environment,
    SECRET_CACHE_SECONDS,
    refresh_cooldown_seconds=SECRET_REFRESH_COOLDOWN_SECONDS,
)


@functools.cache
def _intake_coordinator() -> OnDemandCoordinator:  # pragma: no cover - requires AWS
    return _coordinator_from_environment()


def intake(event, context):  # pragma: no cover - Lambda entry point
    ids = tuple(int(v) for v in os.environ.get("REVIEW_BOT_ALLOWED_INSTALLATIONS", "").split(",") if v)
    repos = tuple(v for v in os.environ.get("REVIEW_BOT_ALLOWED_REPOSITORIES", "").split(",") if v)
    return build_intake_handler(_intake_coordinator(), _webhook_secret,
        allowed_installations=ids, allowed_repositories=repos, refresh_secret=_webhook_secret.refresh)(event, context)


def recovery(event, context):  # pragma: no cover - Lambda entry point
    return build_recovery_handler(_coordinator_from_environment())(event, context)
