"""HTTP client that calls the public ``/api/v0/*`` endpoints.

Authenticates via the ``MGA_<key_id>:<secret>`` API key — supplied directly or
read from the ``MACHGEN_API_KEY`` environment variable.
"""

from __future__ import annotations

import base64
import hashlib
import logging
import mimetypes
import os
import re
import threading
import weakref
from concurrent.futures import TimeoutError as FutureTimeoutError
from pathlib import Path
from typing import Literal, Self

import httpx

from machgen.client import _sse_executor
from machgen.client._models import (
    AccountResponse,
    GenerateResponse,
    TaskBillingResponse,
    TaskStatusResponse,
    UploadResponse,
)
from machgen.client.api import TaskInput
from machgen.client.task_handle import (
    TaskHandle,
    UpdateCallback,
    _run_worker,
    _StreamState,
)

_DEFAULT_BASE_URL = "https://api.machgen.ai"
_DEFAULT_TIMEOUT_SECS = 60.0
_LEGACY_UPLOAD_MAX_BYTES = 50 * 1024 * 1024

# A source ref is a public http(s):// URL or an inline data: URL - both
# forwarded untouched - or a local filesystem path, which is uploaded to the
# input bucket on submit.
_HTTP_URL_RE = re.compile(r"^https?://", re.IGNORECASE)

# Raw-byte guard for inline_image_source, matching the server's per-image
# cap for inline data: sources (1 MB raw, ~1.37 MB encoded - base64 inflates
# by ~4/3).
_MAX_INLINE_SOURCE_BYTES = 1 * 1024 * 1024


def _is_http_url(ref: str) -> bool:
    return bool(_HTTP_URL_RE.match(ref))


def inline_image_source(path: str | Path) -> str:
    """Encode a local image file as an inline ``data:`` source ref.

    An inline image travels in the request body and skips the separate
    upload. Use it on ``/api/v0/generate/sync`` or on ``/api/v0/generate``
    for models that support asynchronous inline images.

    Raises ValueError for a missing file, a file over this helper's 1 MiB
    limit, or a file whose type cannot be inferred as an image.
    """
    file = Path(path)
    if not file.is_file():
        raise ValueError(f"Source path does not exist: {str(file.absolute())}")
    if file.stat().st_size > _MAX_INLINE_SOURCE_BYTES:
        raise ValueError(
            f"Inline source exceeds {_MAX_INLINE_SOURCE_BYTES // (1024 * 1024)} MB: "
            f"{str(file.absolute())}. Upload it instead (submit the local path)."
        )
    content_type, _ = mimetypes.guess_type(file.name)
    if not content_type or not content_type.startswith("image/"):
        raise ValueError(
            f"Inline sources must be images; could not infer an image type "
            f"from {file.name!r}."
        )
    encoded = base64.b64encode(file.read_bytes()).decode("ascii")
    return f"data:{content_type};base64,{encoded}"


class SseRetryConfig:
    """
    Reconnect policy applied when the SSE update stream drops.
    """

    __slots__ = (
        "max_attempts",
        "initial_backoff_secs",
        "max_backoff_secs",
        "multiplier",
    )

    def __init__(
        self,
        *,
        max_attempts: int = 5,
        initial_backoff_secs: float = 1.0,
        max_backoff_secs: float = 30.0,
        multiplier: float = 2.0,
    ) -> None:
        if max_attempts < 0:
            raise ValueError("max_attempts must be non-negative")
        if initial_backoff_secs <= 0 or max_backoff_secs <= 0 or multiplier <= 0:
            raise ValueError("backoff parameters must be positive")
        self.max_attempts = max_attempts
        self.initial_backoff_secs = initial_backoff_secs
        self.max_backoff_secs = max_backoff_secs
        self.multiplier = multiplier


class MachGenClient:
    """
    Submit tasks and receive results from the MachGen API.

    Supported tasks depend on the selected model and include:
        - Image generation and editing: T2I, I2I
        - Video generation: T2V, I2V, R2V
        - Audio generation: T2S, T2D, T2SFX, T2M
        - Image or video upscaling: UPSCALE

    `submit_task` returns a TaskHandle without waiting for completion.
    Track the task through polling or server-sent events (SSE):
        - `client.get_task_state(handle)` fetches the current status once.
          Call it repeatedly to poll.
        - `submit_task(task, on_update=callback)` starts a background SSE
          stream and calls the callback with each status update.
        - `client.wait(handle, timeout=300.0)` starts or reuses the SSE stream
          and blocks until COMPLETED or FAILED, or raises TimeoutError.

    `handle.state` reads the final streamed response without a network request.
    It is None until the stream receives a terminal status. Polling alone does
    not start a stream or update `handle.state`.

    ```python
    from machgen.client import MachGenClient, TaskInput, TaskStatus, VideoConfig

    task = TaskInput(
        prompt="A quick brown fox jumps over the lazy dog.",
        model="MiniMax-H3",
        task_type="T2V",
        video_config=VideoConfig(
            fps=24,
            height=768,
            aspect_ratio="16:9",
            duration_secs=5,
        ),
    )

    with MachGenClient() as client:
        handle = client.submit_task(task, on_update=lambda state: print(state.status))
        result = client.wait(handle)
        if result.status == TaskStatus.FAILED:
            raise RuntimeError(result.error_msg)

        with open("output.mp4", "wb") as f:
            f.write(client.download_asset(handle.task_id))
    ```
    """

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        timeout: float = _DEFAULT_TIMEOUT_SECS,
        sse_retry: SseRetryConfig | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        resolved_base_url = (
            base_url or os.environ.get("MACHGEN_API_URL") or _DEFAULT_BASE_URL
        )
        resolved_api_key = api_key or os.environ.get("MACHGEN_API_KEY")
        if not resolved_api_key:
            raise ValueError(
                "MachGenClient requires an api_key — pass api_key=... or set "
                "MACHGEN_API_KEY in the environment."
            )

        self._http = httpx.Client(
            base_url=resolved_base_url.rstrip("/"),
            headers={"Authorization": f"Bearer {resolved_api_key}"},
            timeout=timeout,
            transport=transport,
        )
        self._sse_retry = sse_retry or SseRetryConfig()
        self._closed = False
        # Track every state whose worker is still using ``self._http`` so
        # ``close()`` can stop them before the transport goes away. WeakSet
        # so finished handles drop out automatically once their state is GC'd.
        self._active_states: weakref.WeakSet[_StreamState] = weakref.WeakSet()
        self._states_lock = threading.Lock()

    @property
    def sse_retry(self) -> SseRetryConfig:
        return self._sse_retry

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc) -> None:  # noqa: ANN001
        self.close()

    def close(self) -> None:
        """Stop every in-flight handle, then tear down the connection pool.

        Any handle still streaming has its worker signaled to stop and its
        terminal state forced to a ``RuntimeError`` so a concurrent
        ``client.wait(handle)`` unblocks. Subsequent ``submit_task`` /
        ``get_task_status`` / ``download_asset`` raise.
        """
        with self._states_lock:
            if self._closed:
                return
            self._closed = True
            states = list(self._active_states)

        for state in states:
            state.signal_stop(
                terminal_message=(
                    f"MachGenClient closed before task {state.task_id} reached "
                    "terminal status"
                )
            )
        for state in states:
            fut = state.future
            if fut is None or fut.done():
                continue
            try:
                fut.result(timeout=2.0)
            except FutureTimeoutError:
                pass
            except Exception:
                # Worker exit exceptions are already captured in terminal_exc.
                pass

        self._http.close()

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError(
                "MachGenClient is closed; create a new client to issue requests"
            )

    def _ensure_worker(self, handle: TaskHandle) -> None:
        """Start *handle*'s SSE consumer if not already running. Idempotent.

        Streaming is lazy — submitted on the first of: an ``on_update``
        callback registered at construction, or a ``client.wait(handle)``
        call. A handle that is only ever polled via ``get_task_status``
        never opens an SSE stream.

        Registration into ``_active_states`` and the executor submit happen
        atomically under ``_states_lock`` so a concurrent ``close()`` either
        sees the new state in its snapshot or rejects this call via
        ``_check_open``; the worker can't start on a torn-down transport.
        """
        state = handle._state
        if state.future is not None:
            return  # fast path: worker already running or finished
        with state.lock:
            if state.future is not None:
                return
            with self._states_lock:
                self._check_open()
                self._active_states.add(state)
            _sse_executor.register_state(state)
            state.future = _sse_executor.submit(_run_worker, self._http, state)

    # ── Public API ───────────────────────────────────────────────────

    def submit_task(
        self,
        task: TaskInput,
        *,
        on_update: UpdateCallback | None = None,
    ) -> TaskHandle:
        """
        Submit a task and get a handle.

        If the task input has source references,
        each source ref is either a public http(s):// URL,
        or a local file path, which gets uploaded on submission.

        Args:
            task: the task input to submit
            on_update: optional callback to receive task status updates

        Returns:
            a handle to the submitted task, which can be used to poll for status
        """
        body = self._submit(task, n=1)
        return TaskHandle(body.task_id, self, on_update=on_update)

    def submit_draft_final(
        self, task: TaskInput, *, on_update: UpdateCallback | None = None
    ) -> TaskHandle:
        """Render the completed draft at the requested video height."""
        body = self._submit(task, n=1, draft_final=True)
        return TaskHandle(body.task_id, self, on_update=on_update)

    def submit_image_tasks(self, task: TaskInput, *, n: int) -> list[TaskHandle]:
        """Submit independent, separately billed image tasks and return their handles in order."""
        if (
            task.task_type not in ("T2I", "I2I")
            or type(n) is not int
            or not 1 <= n <= 10
        ):
            raise ValueError("Expected T2I or I2I with an integer n from 1 to 10")
        body = self._submit(task, n=n)
        ids = body.task_ids if body.task_ids is not None else [body.task_id]
        if (
            len(ids) != n
            or len(set(ids)) != n
            or ids[0] != body.task_id
            or any(not task_id.strip() for task_id in ids)
        ):
            raise RuntimeError(
                f"Expected {n} tasks. Check admitted IDs before retrying: "
                f"task_id={body.task_id}, task_ids={ids}"
            )
        return [TaskHandle(task_id, self, on_update=None) for task_id in ids]

    def _submit(
        self, task: TaskInput, *, n: int, draft_final: bool = False
    ) -> GenerateResponse:
        self._check_open()
        if draft_final:
            # A Final inherits media. Local files used for the draft may no longer exist.
            if task.draft or task.src_task_ids or task.continuation_task_id:
                raise ValueError("A Final inherits its sources from the draft")
            payload = task.model_dump(
                mode="json",
                exclude_none=True,
                include={
                    "model",
                    "task_type",
                    "prompt",
                    "draft_source_task_id",
                    "video_config",
                    "moderate",
                    "optimization_level",
                    "priority",
                    "project_ids",
                    "webhook_url",
                    "safety_identifier",
                },
            )
        else:
            payload = self._upload_local_sources(task).model_dump(
                mode="json", exclude_none=True
            )
        if n > 1:
            payload["n"] = n
        path = "/api/v0/generate/final" if draft_final else "/api/v0/generate"
        resp = self._http.post(path, json=payload)
        resp.raise_for_status()
        return GenerateResponse.model_validate(resp.json())

    def _upload_local_sources(self, task: TaskInput) -> TaskInput:
        """Replace every local-file source ref with an uploaded ``@input/...``
        ref, leaving http(s):// URLs untouched. Returns the task unchanged when
        it carries no local sources."""
        updates: dict[str, object] = {}
        for field in (
            "src_image_urls",
            "src_video_urls",
            "src_audio_urls",
            "src_file_urls",
        ):
            refs = getattr(task, field)
            if refs is not None:
                direct_kind: Literal["audio", "video"] | None = None
                if field == "src_video_urls" and task.task_type in {
                    "UPSCALE",
                    "R2V",
                    "VIDEO_DUBBING",
                    "VIDEO_TRANSLATION",
                }:
                    direct_kind = "video"
                elif field == "src_audio_urls":
                    # The server holds each model's audio limit.
                    direct_kind = "audio"
                updates[field] = [
                    self._resolve_source_ref(
                        ref,
                        direct_kind=direct_kind,
                        model=task.model,
                    )
                    for ref in refs
                ]
        for field in ("src_mask_url", "src_markup_url"):
            ref = getattr(task, field)
            if ref and not ref.startswith(("@", "/api/v0/assets/")):
                updates[field] = self._resolve_source_ref(
                    ref, direct_kind=None, model=task.model
                )
        return task.model_copy(update=updates) if updates else task

    def _resolve_source_ref(
        self, ref: str, *, direct_kind: Literal["audio", "video"] | None, model: str
    ) -> str:
        if _is_http_url(ref) or ref.startswith("gs://"):
            return ref
        if ref.startswith("data:"):
            # Inline sources (see inline_image_source) are forwarded verbatim;
            # the server applies the limits for the model and endpoint.
            return ref
        path = Path(ref)
        if not path.is_file():
            raise ValueError(
                f"Source path does not exist: {str(path.absolute())}. Provide a path to a "
                "local file, a public http(s):// URL, or an inline data: URL."
            )
        return self._upload_local_file(path, direct_kind=direct_kind, model=model)

    def _upload_local_file(
        self, path: Path, *, direct_kind: Literal["audio", "video"] | None, model: str
    ) -> str:
        logging.info(f"Uploading input {path}")
        content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        if path.stat().st_size > _LEGACY_UPLOAD_MAX_BYTES:
            if direct_kind is None or not content_type.startswith(f"{direct_kind}/"):
                raise ValueError(
                    "This local file is above the 50 MiB request-body limit and "
                    "the selected input does not support direct upload for this file type"
                )
            return self._upload_direct_file(
                path, content_type, kind=direct_kind, model=model
            )
        resp = self._http.post(
            "/api/v0/upload",
            headers={"X-MachGen-Upload-Model": model},
            files={
                "file": (
                    path.name,
                    path.read_bytes(),
                    content_type,
                )
            },
        )
        resp.raise_for_status()
        artifact_path = UploadResponse.model_validate(resp.json()).artifact_path
        return f"@input/{artifact_path}"

    def _send_storage_request(
        self, method: str, url: str, *, content: bytes, headers: dict[str, str]
    ) -> httpx.Response:
        request = self._http.build_request(
            method, url, content=content, headers=headers
        )
        request.headers.pop("Authorization", None)
        return self._http.send(request)

    @staticmethod
    def _resumable_offset(response: httpx.Response, fallback: int) -> int:
        match = re.search(r"bytes=\d+-(\d+)$", response.headers.get("Range", ""), re.I)
        return int(match.group(1)) + 1 if match else fallback

    def _query_resumable_offset(self, upload_url: str, total_bytes: int) -> int:
        response = self._send_storage_request(
            "PUT",
            upload_url,
            content=b"",
            headers={"Content-Range": f"bytes */{total_bytes}"},
        )
        if response.status_code in (200, 201):
            return total_bytes
        if response.status_code == 308:
            return self._resumable_offset(response, 0)
        response.raise_for_status()
        raise RuntimeError("Unexpected resumable upload status")

    def _upload_resumable(
        self, path: Path, upload_url: str, chunk_size: int, content_type: str
    ) -> None:
        size_bytes = path.stat().st_size
        offset = 0
        with path.open("rb") as source:
            while offset < size_bytes:
                source.seek(offset)
                chunk = source.read(min(chunk_size, size_bytes - offset))
                end = offset + len(chunk)
                last_error: Exception | None = None
                for _ in range(3):
                    try:
                        response = self._send_storage_request(
                            "PUT",
                            upload_url,
                            content=chunk,
                            headers={
                                "Content-Type": content_type,
                                "Content-Range": f"bytes {offset}-{end - 1}/{size_bytes}",
                            },
                        )
                        if response.status_code in (200, 201):
                            offset = size_bytes
                        elif response.status_code == 308:
                            offset = self._resumable_offset(response, end)
                        else:
                            response.raise_for_status()
                        last_error = None
                        break
                    except (httpx.HTTPError, OSError) as error:
                        last_error = error
                        try:
                            offset = self._query_resumable_offset(
                                upload_url, size_bytes
                            )
                        except (httpx.HTTPError, OSError) as query_error:
                            last_error = query_error
                            continue
                        if offset >= size_bytes:
                            last_error = None
                            break
                        source.seek(offset)
                        chunk = source.read(min(chunk_size, size_bytes - offset))
                        end = offset + len(chunk)
                if last_error is not None:
                    raise last_error

    def _upload_direct_file(
        self,
        path: Path,
        content_type: str,
        *,
        kind: Literal["audio", "video"],
        model: str,
    ) -> str:
        size_bytes = path.stat().st_size
        initiated = self._http.post(
            "/api/v0/uploads/direct/initiate",
            json={
                "file_name": path.name,
                "content_type": content_type,
                "size_bytes": size_bytes,
                "kind": kind,
            },
        )
        initiated.raise_for_status()
        session = initiated.json()
        self._upload_resumable(
            path,
            str(session["upload_url"]),
            int(session["chunk_size"]),
            str(session.get("content_type", content_type)),
        )
        completed = self._http.post(
            "/api/v0/uploads/direct/complete",
            headers={"X-MachGen-Upload-Model": model},
            json={"upload_token": session["upload_token"]},
        )
        completed.raise_for_status()
        artifact_path = UploadResponse.model_validate(completed.json()).artifact_path
        return f"@input/{artifact_path}"

    def wait(self, handle: TaskHandle, timeout: float = 300.0) -> TaskStatusResponse:
        """
        Blocks the caller until the handle reaches a terminal status.

        Returns:
            the final task status response
        """
        self._ensure_worker(handle)
        state = handle._state
        if not state.terminal_event.wait(timeout=timeout):
            raise TimeoutError(
                f"Task {handle.task_id} did not complete within {timeout}s"
            )
        if state.terminal_exc is not None:
            raise state.terminal_exc
        assert state.terminal_resp is not None
        return state.terminal_resp

    def get_task_state(self, handle: TaskHandle) -> TaskStatusResponse:
        """
        Get the task's current state.

        Fetches the current status from the server in one request. Does not
        start an SSE stream or update `handle.state`.

        Returns:
            the current task state
        """
        self._check_open()
        resp = self._http.get(f"/api/v0/tasks/{handle.task_id}")
        resp.raise_for_status()
        return TaskStatusResponse.model_validate(resp.json())

    def get_task_billing(self, handle: TaskHandle) -> TaskBillingResponse:
        """
        Get what the task cost, once it has finished.

        The cost is final only after the task is COMPLETED or FAILED. Asking
        earlier raises `httpx.HTTPStatusError` with a 409 response; `wait` for
        the task first.

        Returns:
            the task's cost, Generation Credit and net
        """
        self._check_open()
        resp = self._http.get(f"/api/v0/tasks/{handle.task_id}/billing")
        resp.raise_for_status()
        return TaskBillingResponse.model_validate(resp.json())

    def download_asset(self, task_id: str) -> bytes:
        self._check_open()
        resp = self._http.get(f"/api/v0/assets/{task_id}")
        resp.raise_for_status()
        return resp.content

    def upload_adapter(
        self,
        weights: str | Path,
        adapter_config: dict,
        inference_config: dict,
        *,
        model: str,
    ) -> str:
        self._check_open()
        path = Path(weights)
        md5 = hashlib.md5()
        with path.open("rb") as source:
            while chunk := source.read(8 * 1024 * 1024):
                md5.update(chunk)
        created = self._http.post(
            "/api/v0/adapters",
            params={"model": model},
            json={
                "size_bytes": path.stat().st_size,
                "md5": md5.hexdigest(),
                "adapter_config": adapter_config,
                "inference_config": inference_config,
            },
        )
        created.raise_for_status()
        upload = created.json()
        if upload["status"] != "ready":
            if upload["upload_url"] is not None:
                self._upload_resumable(
                    path,
                    upload["upload_url"],
                    int(upload["chunk_size"]),
                    "application/octet-stream",
                )
            committed = self._http.post(f"/api/v0/adapters/{upload['adapter']}/commit")
            committed.raise_for_status()
        return str(upload["adapter"])

    def get_account(self) -> AccountResponse:
        """
        Get the account's current state, like balances, or current live tasks aggregations.

        Returns:
            Account state.
        """
        self._check_open()
        resp = self._http.get("/api/v0/billing/account")
        resp.raise_for_status()
        return AccountResponse.model_validate(resp.json())
