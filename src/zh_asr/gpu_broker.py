from __future__ import annotations

import json
from contextvars import ContextVar
from http.client import IncompleteRead
import os
import threading
import time
import urllib.error
import urllib.request
from typing import Callable


class GpuBrokerError(RuntimeError):
    pass


class GpuBrokerConflict(GpuBrokerError):
    def __init__(self, message: str, *, owner: str = "unknown", reason: str = "gpu_conflict"):
        super().__init__(message)
        self.owner = owner
        self.reason = reason


class GpuBrokerLeaseLost(GpuBrokerError):
    def __init__(self, message: str, *, reason: str = ""):
        super().__init__(message)
        self.reason = reason


Transport = Callable[[str, dict], dict]
_BROKER_TIMEOUT_SECONDS = 10
_INTERRUPTED = (TimeoutError, ConnectionResetError, ConnectionAbortedError, BrokenPipeError, IncompleteRead)
GPU_BROKER_CHILD_TOKEN_ENV = "ZH_ASR_GPU_BROKER_CHILD_TOKEN"
GPU_BROKER_OWNERS = frozenset({"chineseasr", "chineseasr-cli"})
CAPTION_YIELD = r"Global\ChineseASR.CaptionGpuYield"
_VERIFIED_WORKER_LEASE: ContextVar[dict | None] = ContextVar("asr_verified_worker_lease", default=None)


def request_caption_yield():
    """The broker serializes ASR, but only exposes Ollama waiters in status."""
    if os.name != "nt":
        return
    from .dictation_windows import _WinApi
    api = _WinApi()
    deadline = time.monotonic() + 1
    while api.signal_existing_event(CAPTION_YIELD) and time.monotonic() < deadline:
        time.sleep(.02)  # the caption owner closes its event after returning the lease


def _default_transport(base_url: str) -> Transport:
    def send(action: str, payload: dict) -> dict:
        request = urllib.request.Request(
            f"{base_url}/_gpu_broker/{action}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json; charset=utf-8"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=_BROKER_TIMEOUT_SECONDS) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            try:
                return json.loads(exc.read().decode("utf-8"))
            except Exception:
                raise GpuBrokerError(f"GPU broker HTTP {exc.code}") from exc
        except (OSError, urllib.error.URLError, json.JSONDecodeError) as exc:
            raise GpuBrokerError(f"GPU broker unavailable: {type(exc).__name__}: {exc}") from exc

    return send


def _renew(
    send: Transport, payload: dict, expires_at: float | None, owner: str | None,
    stop: threading.Event | None = None,
) -> dict:
    try:
        result = send("renew", payload)
    except (GpuBrokerConflict, GpuBrokerLeaseLost):
        raise
    except (GpuBrokerError, OSError, IncompleteRead) as exc:
        cause = exc.__cause__ or exc
        if isinstance(cause, urllib.error.URLError):
            cause = cause.reason
        # Only initial handoff has no prior deadline: the worker cannot
        # start computing until this same token and PID are confirmed.
        if (
            not isinstance(cause, _INTERRUPTED)
            or (stop is not None and stop.is_set())
            or (expires_at is not None and time.time() + _BROKER_TIMEOUT_SECONDS >= expires_at)
        ):
            raise
        result = send("renew", payload)
        if result.get("ok") and expires_at is not None and time.time() >= expires_at:
            raise GpuBrokerLeaseLost("GPU broker retry exceeded the confirmed lease deadline")
    if not result.get("ok"):
        return result
    if owner is None and result.get("owner") not in GPU_BROKER_OWNERS:
        raise GpuBrokerError("Inherited GPU broker lease is not owned by ChineseASR.")
    if (
        result.get("token") != payload["token"]
        or (owner is not None and result.get("owner") != owner)
        or not result.get("expires_at", 0) > time.time()
    ):
        raise GpuBrokerError("GPU broker returned an invalid renewal receipt")
    return result


def verify_inherited_gpu_lease(
    token: str,
    *,
    base_url: str | None = None,
    ttl_seconds: int = 120,
    transport: Transport | None = None,
) -> str:
    """Prove that a supervised worker inherited a live ChineseASR lease.

    A plain environment marker is not evidence of serialization. The worker
    must possess the opaque token for the currently live machine-wide lease;
    the broker validates that token by renewing it and returns the authoritative
    owner.
    """
    inherited_token = str(token or "").strip()
    if not inherited_token:
        raise GpuBrokerError("Inherited GPU broker lease token is missing.")
    endpoint = (
        base_url
        or os.environ.get("LOCAL_GPU_BROKER_URL")
        or "http://127.0.0.1:32100"
    ).rstrip("/")
    send = transport or _default_transport(endpoint)
    previous = _VERIFIED_WORKER_LEASE.get() or {}
    if previous.get("token") != inherited_token:
        previous = {}
    result = _renew(
        send,
        {
            "token": inherited_token,
            "ttl_seconds": ttl_seconds,
            "owner_pid": os.getpid(),
        },
        previous.get("expires_at"),
        previous.get("owner"),
    )
    if not result.get("ok"):
        reason = result.get("reason") or "renew_rejected"
        raise GpuBrokerLeaseLost(
            f"Inherited GPU broker lease is not live: {reason}"
        )
    _VERIFIED_WORKER_LEASE.set(result)
    return result["owner"]


def require_worker_gpu_lease(device: str) -> None:
    """Reuse the verified worker context, rechecking the live broker before loading."""
    if not str(device).lower().startswith(("cuda", "gpu")):
        return
    token = (_VERIFIED_WORKER_LEASE.get() or {}).get("token") or os.environ.get(GPU_BROKER_CHILD_TOKEN_ENV, "")
    verify_inherited_gpu_lease(token)


class GpuBrokerLease:
    def __init__(
        self,
        owner: str,
        *,
        base_url: str | None = None,
        ttl_seconds: int = 120,
        renew_interval_seconds: int = 20,
        transport: Transport | None = None,
        caption: bool = False,
    ) -> None:
        self.owner = owner
        self.base_url = (base_url or os.environ.get("LOCAL_GPU_BROKER_URL") or "http://127.0.0.1:32100").rstrip("/")
        self.ttl_seconds = ttl_seconds
        self.renew_interval_seconds = renew_interval_seconds
        self.transport = transport or _default_transport(self.base_url)
        self._prioritize = not caption and transport is None and owner in GPU_BROKER_OWNERS
        self.token = ""
        self._stop = threading.Event()
        self._renew_thread: threading.Thread | None = None
        self._failure_lock = threading.Lock()
        self._lost_error: GpuBrokerLeaseLost | None = None
        self._on_lost: Callable[[GpuBrokerLeaseLost], None] | None = None

    def __enter__(self):
        if self._prioritize:
            request_caption_yield()
        result = self.transport(
            "acquire", {"owner": self.owner, "ttl_seconds": self.ttl_seconds, "owner_pid": os.getpid()}
        )
        if not result.get("ok"):
            active_owner = result.get("owner") or "unknown"
            reason = result.get("reason") or "gpu_conflict"
            raise GpuBrokerConflict(
                f"GPU broker blocked {self.owner}: {reason}; active={active_owner}",
                owner=active_owner, reason=reason,
            )
        self.token = str(result.get("token") or "")
        if not self.token:
            raise GpuBrokerError("GPU broker returned no lease token")
        if self.renew_interval_seconds > 0:
            self._renew_thread = threading.Thread(
                target=self._renew_loop, args=(result.get("expires_at") or 0,), daemon=True
            )
            self._renew_thread.start()
        return self

    @property
    def lost(self) -> bool:
        with self._failure_lock:
            return self._lost_error is not None

    @property
    def loss_error(self) -> GpuBrokerLeaseLost | None:
        with self._failure_lock:
            return self._lost_error

    def set_on_lost(
        self,
        callback: Callable[[GpuBrokerLeaseLost], None],
    ) -> None:
        with self._failure_lock:
            self._on_lost = callback
            existing = self._lost_error
        if existing is not None:
            callback(existing)

    def complete_worker(self) -> None:
        """A caller observed its supervised worker exit with any return code.

        The worker must have exited on its own, not been stopped for lease loss.
        Only lease_not_found from process-exit reclamation is tolerated;
        transport failures and other rejected renewals remain errors.
        """
        self._worker_completed = True
        self._stop.set()
        if self._renew_thread:
            self._renew_thread.join(timeout=2)

    def raise_if_lost(self) -> None:
        error = self.loss_error
        if error is not None:
            if getattr(self, "_worker_completed", False) and error.reason == "lease_not_found":
                return
            raise error

    def _mark_lost(self, error: GpuBrokerLeaseLost) -> None:
        callback = None
        with self._failure_lock:
            if self._lost_error is not None:
                return
            self._lost_error = error
            callback = self._on_lost
        if callback is not None:
            try:
                callback(error)
            except Exception:
                # The original lease loss remains authoritative. The service
                # will also observe it when the context exits.
                pass

    def _renew_loop(self, expires_at: float) -> None:
        payload = {"token": self.token, "ttl_seconds": self.ttl_seconds}
        while not self._stop.wait(self.renew_interval_seconds):
            try:
                result = _renew(self.transport, payload, expires_at, self.owner, self._stop)
                if not result.get("ok"):
                    reason = result.get("reason") or "renew_rejected"
                    active_owner = result.get("owner") or "unknown"
                    self._mark_lost(
                        GpuBrokerLeaseLost(
                            f"GPU broker lease renewal failed for {self.owner}: "
                            f"{reason}; active={active_owner}", reason=reason,
                        )
                    )
                    return
                expires_at = result.get("expires_at", 0)
            except Exception as exc:
                self._mark_lost(
                    GpuBrokerLeaseLost(
                        f"GPU broker lease renewal failed for {self.owner}: "
                        f"{type(exc).__name__}: {exc}"
                    )
                )
                return

    def __exit__(self, exc_type, _exc, _traceback):
        self._stop.set()
        if self._renew_thread:
            self._renew_thread.join(timeout=2)
        release_error: BaseException | None = None
        if self.token:
            try:
                result = self.transport("release", {"token": self.token})
                if not result.get("ok"):
                    reason = result.get("reason") or "release_rejected"
                    if not (reason == "lease_not_found" and getattr(self, "_worker_completed", False)):
                        raise GpuBrokerError(
                            f"GPU broker lease release failed for {self.owner}: {reason}"
                        )
            except BaseException as error:
                release_error = error
            finally:
                self.token = ""
        if exc_type is not None:
            return False
        self.raise_if_lost()
        if release_error is not None:
            raise release_error
        return False

