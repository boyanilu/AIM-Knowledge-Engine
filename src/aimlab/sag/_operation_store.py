"""SQL-backed durable operation, fence, and manifest coordination."""

from __future__ import annotations

import asyncio
import hashlib
import json
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Coroutine
from contextlib import asynccontextmanager, nullcontext
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from functools import wraps
from typing import Any, Concatenate, ParamSpec, TypeVar

from sqlalchemy import and_, or_, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm.attributes import flag_modified

from aimlab.sag._async_tasks import finish_on_cancel
from aimlab.sag._extraction_progress import extraction_progress_summary
from aimlab.sag._sqlite_write_guard import sqlite_coordination_path, sqlite_write_guard
from aimlab.sag._stage_commit import standalone_commit_guard
from aimlab.sag.db import (
    DataSource,
    SAGDataSourceManifest,
    SAGFence,
    SAGOperation,
    SAGSourceManifest,
)
from aimlab.sag.db.clock import database_utcnow
from aimlab.sag.exceptions import (
    InvalidInputError,
    OperationConflictError,
    ResourceBusyError,
    StaleFenceError,
    ValidationError,
)
from aimlab.sag.operations import (
    DeleteDataSourceRequest,
    DeleteSourceRequest,
    OperationCheckpoint,
    OperationResult,
    OperationStatus,
    OperationType,
    ProcessSourceRequest,
)


def _aware(value: datetime) -> datetime:
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)


def _set_receipt_time(row: SAGOperation, now: datetime) -> None:
    # Equal timestamps are common on second-resolution clocks. Include the
    # sampled value in the UPDATE even then, or onupdate can advance it at
    # flush after we have already built the public receipt.
    row.updated_time = now
    flag_modified(row, "updated_time")


def _semantic_payload(request: Any) -> dict[str, Any]:
    payload = request.model_dump(mode="json")
    context = dict(payload["context"])
    for key in ("owner_id", "lease_seconds", "deadline_at", "request_id", "trace_id"):
        context.pop(key, None)
    payload["context"] = context
    return payload


def _payload_digest(request: Any) -> str:
    encoded = json.dumps(
        _semantic_payload(request),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _generation_id(request: ProcessSourceRequest) -> str:
    # Existing checkpoints use this UUID namespace, independent of the Python package name.
    descriptor = request.source.descriptor
    assert descriptor is not None and descriptor.data_source_id and descriptor.source_id
    return str(
        uuid.uuid5(
            uuid.NAMESPACE_URL,
            ":".join(
                (
                    "zleap-sag-generation",
                    descriptor.data_source_id,
                    descriptor.source_id,
                    request.context.operation_id,
                    request.context.request_digest,
                )
            ),
        )
    )


_INPUT_GUARD = "_input_guard"
_P = ParamSpec("_P")
_T = TypeVar("_T")


def _coordinate_sqlite_write(
    method: Callable[Concatenate[OperationStore, _P], Coroutine[Any, Any, _T]],
) -> Callable[Concatenate[OperationStore, _P], Coroutine[Any, Any, _T]]:
    @wraps(method)
    async def coordinated(store: OperationStore, /, *args: _P.args, **kwargs: _P.kwargs) -> _T:
        async with store.write_coordination():
            return await method(store, *args, **kwargs)

    return coordinated


def _terminal_request_payload(row: SAGOperation) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "terminal": True,
        "request_digest": row.request_digest,
        "payload_digest": row.payload_digest,
    }
    guard = (row.request_payload or {}).get(_INPUT_GUARD)
    if guard is not None:
        # Terminal replay still has to reject receipts from before range deletion.
        # Input bytes and resume fingerprints are no longer needed.
        payload[_INPUT_GUARD] = {"delete_epoch": guard["delete_epoch"]}
    return payload


def _process_success(
    row: SAGOperation,
    now: datetime,
    result_payload: dict[str, Any],
    generation_id: str | None,
    identity: str | None,
) -> dict[str, Any]:
    terminal = _terminal_request_payload(row)
    if identity is not None:
        terminal["publication_identity"] = identity
    return {
        "status": OperationStatus.SUCCEEDED.value,
        "checkpoint": OperationCheckpoint.READY.value,
        "generation_id": generation_id,
        "result_payload": result_payload,
        "request_payload": terminal,
        "work_payload": None,
        "retryable": None,
        "error_code": None,
        "error_message": None,
        "owner_id": None,
        "heartbeat_at": now,
        "lease_expires_at": None,
        "updated_time": now,
    }


def _isolation_scope(kind: str, data_source_id: str, source_id: str | None = None) -> str:
    # Old and new workers must address the same persisted fence.
    identity = json.dumps([data_source_id, source_id], separators=(",", ":"))
    return f"zleap-sag:{kind}:{hashlib.sha256(identity.encode()).hexdigest()}"


def _unfinished_operation() -> Any:
    return or_(
        SAGOperation.status.in_(["accepted", "running"]),
        and_(SAGOperation.status == "failed", SAGOperation.retryable.is_(True)),
    )


async def guard_event_cascade(session: Any, *scope: Any, detach: bool = False) -> None:
    """Forbid cascades into a different input or a still-visible generation."""
    from aimlab.sag.db import SourceEvent

    owned_ids = select(SourceEvent.id).where(*scope).correlate(None)
    external_child = await session.scalar(
        select(SourceEvent.id)
        .where(SourceEvent.parent_id.in_(owned_ids), SourceEvent.id.not_in(owned_ids))
        .limit(1)
    )
    if external_child is not None:
        raise OperationConflictError("an event outside the deletion scope references its parent")
    if detach:
        # Generation replacement deletes the complete scoped set in this
        # transaction. Break cycles and avoid database recursion limits.
        await session.execute(
            update(SourceEvent)
            .where(*scope, SourceEvent.parent_id.is_not(None))
            .values(parent_id=None, updated_time=SourceEvent.updated_time)
        )


def _request_fence_scope(request: Any) -> str:
    context = request.context
    if context.isolation is None:
        return context.fence_scope
    source = getattr(request, "source", None)
    source_id = (
        source.descriptor.source_id if source is not None else getattr(request, "source_id", None)
    )
    return _isolation_scope(
        "input" if source_id is not None else "range-delete",
        context.fence_scope,
        source_id,
    )


@dataclass(frozen=True, slots=True)
class OperationExecution:
    state: OperationResult
    request_payload: dict[str, Any]
    work_payload: dict[str, Any]
    owner_id: str | None
    lease_expires_at: datetime | None


@dataclass(frozen=True, slots=True)
class DeleteBatch:
    chunk_ids: tuple[str, ...] = ()
    event_ids: tuple[str, ...] = ()
    association_ids: tuple[str, ...] = ()
    entity_ids: tuple[str, ...] = ()
    parent_link_ids: tuple[str, ...] = ()

    @property
    def empty(self) -> bool:
        return not (
            self.chunk_ids
            or self.event_ids
            or self.association_ids
            or self.entity_ids
            or self.parent_link_ids
        )


_DELETE_BATCH_SIZE = 500


class OperationStore:
    def __init__(self, session_factory: Any, data_source_id: str) -> None:
        self._session_factory = session_factory
        self._data_source_id = data_source_id
        self._chunk_checkpoint_lock = asyncio.Lock()

    @asynccontextmanager
    async def write_coordination(self) -> AsyncIterator[None]:
        """Keep SQLite mutation ordering without holding a SQL write transaction.

        Callers acquire this guard before their relation session. PostgreSQL
        retains its existing transactional guards; lease heartbeats use neither.
        """
        async with self._session_factory() as session:
            database_path = sqlite_coordination_path(session.get_bind())
        async with sqlite_write_guard(database_path, self._data_source_id):
            yield

    async def _get_scoped_operation(
        self,
        session: Any,
        operation_id: str,
        *,
        for_update: bool = False,
        lock_admission: bool = True,
    ) -> SAGOperation | None:
        """Load an operation only inside this store's namespace.

        Operation identifiers are globally unique for replay detection, but they are
        not authorization capabilities.  Every runtime read or mutation through a
        namespace-bound store must therefore include ``data_source_id`` explicitly.
        """

        statement = select(SAGOperation).where(
            SAGOperation.operation_id == operation_id,
            SAGOperation.data_source_id == self._data_source_id,
        )
        if for_update:
            # Admission, commits and deletion all lock range, parent epoch,
            # input fence, then ledger. The range lock must precede the epoch
            # because final range deletion also removes the range relation.
            existing = (await session.scalars(statement)).first()
            if (
                lock_admission
                and existing is not None
                and (existing.request_payload or {}).get(_INPUT_GUARD)
            ):
                await self._lock_range_admission(session)
                for scope in (
                    _isolation_scope("delete-epoch", self._data_source_id),
                    existing.fence_scope,
                ):
                    await session.execute(
                        select(SAGFence).where(SAGFence.fence_scope == scope).with_for_update()
                    )
            # A prior nonlocking lookup can be stale after waiting for the row.
            statement = statement.execution_options(populate_existing=True).with_for_update()
        return (await session.scalars(statement)).first()

    async def guard_execution(self, session: Any, request: Any, *, execution_attempt: int) -> None:
        """Protect a caller-owned relation transaction with the ledger's guard.

        The conditional write also takes SQLite's write lock. It remains held
        until the relation transaction ends, so deletion cannot pass between
        this validation and the actual commit.
        """
        context = request.context
        row = await self._get_scoped_operation(session, context.operation_id, for_update=True)
        if row is None:
            raise OperationConflictError("operation does not exist")
        await self._assert_owner_and_fence(session, row, context.owner_id)
        now = await database_utcnow(session)
        guarded = await session.execute(
            update(SAGOperation)
            .where(
                SAGOperation.operation_id == context.operation_id,
                SAGOperation.data_source_id == self._data_source_id,
                SAGOperation.status == OperationStatus.RUNNING.value,
                SAGOperation.owner_id == context.owner_id,
                SAGOperation.attempts == execution_attempt,
                SAGOperation.lease_expires_at > now,
                self._fence_condition(request),
            )
            .values(updated_time=SAGOperation.updated_time)
        )
        if guarded.rowcount != 1:
            raise ResourceBusyError("operation execution changed before relation commit")

    @asynccontextmanager
    async def guard_vector_write(
        self, request: ProcessSourceRequest | DeleteDataSourceRequest, *, execution_attempt: int
    ) -> AsyncIterator[None]:
        """Order a physical vector write before deletion and lease takeover."""
        async with self.write_coordination():
            async with self._session_factory() as session:
                if (
                    isinstance(request, DeleteDataSourceRequest)
                    and request.context.isolation is None
                ):
                    await self._lock_range_admission(session)
                await self.guard_execution(session, request, execution_attempt=execution_attempt)
                sqlite = session.get_bind().dialect.name == "sqlite"
                if sqlite:
                    # The file guard retains write/delete/takeover ordering.
                    # A SQLite write transaction would block every heartbeat.
                    await session.commit()
                try:
                    yield
                finally:
                    await self._renew_vector_guard(session, request, execution_attempt)
                    await session.commit()

    async def _renew_vector_guard(self, session: Any, request: Any, execution_attempt: int) -> None:
        context = request.context
        now = await database_utcnow(session)
        await session.execute(
            update(SAGOperation)
            .where(
                SAGOperation.operation_id == context.operation_id,
                SAGOperation.data_source_id == self._data_source_id,
                SAGOperation.status == OperationStatus.RUNNING.value,
                SAGOperation.owner_id == context.owner_id,
                SAGOperation.attempts == execution_attempt,
                self._fence_condition(request),
            )
            .values(
                heartbeat_at=now,
                lease_expires_at=now + timedelta(seconds=context.lease_seconds),
                updated_time=now,
            )
        )

    async def _guard_delete_execution(
        self, session: Any, row: SAGOperation, request: Any, execution_attempt: int | None
    ) -> None:
        if execution_attempt is None:
            raise OperationConflictError("delete execution attempt is required")
        if row.attempts != execution_attempt:
            raise ResourceBusyError("delete execution attempt changed")
        await self.guard_execution(session, request, execution_attempt=execution_attempt)

    async def replay_process(self, request: ProcessSourceRequest) -> OperationExecution | None:
        """Validate an existing command without creating or changing durable state."""
        descriptor = request.source.descriptor
        assert descriptor is not None
        async with self._session_factory() as session:
            row = await session.get(SAGOperation, request.context.operation_id)
            if row is None:
                return None
            await self._validate_existing(
                session,
                row,
                request,
                _payload_digest(request),
                operation_type=OperationType.PROCESS_SOURCE,
                source_id=descriptor.source_id,
            )
            return self._execution(row)

    @staticmethod
    def validate_process_resume(
        execution: OperationExecution, runtime_fingerprint: str, input_fingerprint: str
    ) -> None:
        if execution.state.status == "succeeded" or (
            execution.state.status == "failed" and not execution.state.retryable
        ):
            return
        guard = execution.request_payload.get(_INPUT_GUARD) or {}
        if guard.get("runtime_fingerprint") != runtime_fingerprint:
            raise OperationConflictError(
                "unfinished operation runtime changed; submit a new operation",
                details={"reason": "resume_configuration_changed"},
            )
        if guard.get("input_fingerprint") != input_fingerprint:
            raise OperationConflictError(
                "unfinished operation file input changed; submit a new operation",
                details={"reason": "resume_input_changed"},
            )

    async def begin_process(
        self,
        request: ProcessSourceRequest,
        *,
        provision_source: bool = False,
        runtime_fingerprint: str | None = None,
        input_fingerprint: str | None = None,
    ) -> OperationResult:
        descriptor = request.source.descriptor
        assert descriptor is not None and descriptor.source_id is not None
        if descriptor.data_source_id != self._data_source_id:
            raise OperationConflictError("process_source data_source_id does not match engine")

        return await self._begin(
            request,
            operation_type=OperationType.PROCESS_SOURCE,
            source_id=descriptor.source_id,
            generation_id=_generation_id(request),
            provision_source=provision_source,
            runtime_fingerprint=runtime_fingerprint,
            input_fingerprint=input_fingerprint,
        )

    async def begin_delete_source(self, request: DeleteSourceRequest) -> OperationResult:
        if request.data_source_id != self._data_source_id:
            raise OperationConflictError("delete_source data_source_id does not match engine")
        return await self._begin(
            request,
            operation_type=OperationType.DELETE_SOURCE,
            source_id=request.source_id,
            generation_id=None,
        )

    async def begin_delete_data_source(self, request: DeleteDataSourceRequest) -> OperationResult:
        if request.data_source_id != self._data_source_id:
            raise OperationConflictError("delete_data_source target does not match engine")
        return await self._begin(
            request,
            operation_type=OperationType.DELETE_DATA_SOURCE,
            source_id=None,
            generation_id=None,
        )

    @asynccontextmanager
    async def guard_partition_replay(self, request: DeleteDataSourceRequest) -> AsyncIterator[bool]:
        """Only repair old ready receipts while the retired range still has no new writer."""
        async with self.write_coordination(), self._session_factory() as session:
            if request.context.isolation is None:
                await self._lock_range_admission(session)
            row = await self._get_scoped_operation(
                session, request.context.operation_id, for_update=True
            )
            if row is None or row.status != OperationStatus.SUCCEEDED.value:
                raise OperationConflictError("ready deletion receipt no longer exists")
            await self._assert_fence(session, row, lock=True)
            # A current read is required after waiting for the epoch lock, including
            # on MySQL connections with a repeatable-read snapshot.
            manifest = await session.get(
                SAGDataSourceManifest, self._data_source_id, with_for_update=True
            )
            if (
                manifest is None
                or manifest.active
                or manifest.data_source_id != self._data_source_id
            ):
                yield False
                return
            guard = (row.request_payload or {}).get(_INPUT_GUARD)
            if guard is None:
                await self._assert_legacy_allowed(session)
            # Direct restores can provision a new owner without a ledger entry,
            # even when the previous range used input isolation.
            occupied = await session.scalar(
                select(DataSource.id).where(DataSource.id == self._data_source_id).with_for_update()
            )
            if occupied is None and guard is not None:
                # An input may have written vectors without publishing a new manifest yet.
                # Its operation shares the range epoch even with a different input fence.
                occupied = await session.scalar(
                    select(SAGOperation.operation_id)
                    .where(
                        SAGOperation.data_source_id == self._data_source_id,
                        SAGOperation.operation_id != row.operation_id,
                        SAGOperation.request_payload[_INPUT_GUARD]["delete_epoch"].as_integer()
                        == guard["delete_epoch"],
                    )
                    .limit(1)
                    .with_for_update()
                )
            if session.get_bind().dialect.name == "sqlite":
                await session.commit()
            yield occupied is None

    async def _begin(
        self,
        request: Any,
        *,
        operation_type: OperationType,
        source_id: str | None,
        generation_id: str | None,
        provision_source: bool = False,
        runtime_fingerprint: str | None = None,
        input_fingerprint: str | None = None,
    ) -> OperationResult:
        # Replays and an already-active range deletion need no mutation lock.
        # Recheck admission under the guard before accepting a new operation.
        if request.context.fence_scope != self._data_source_id:
            raise OperationConflictError(
                "fence_scope must equal data_source_id so source writes and namespace "
                "deletion share one durable ordering boundary"
            )
        async with self._session_factory() as session:
            existing = await session.get(SAGOperation, request.context.operation_id)
            if existing is not None:
                await self._validate_existing(
                    session,
                    existing,
                    request,
                    _payload_digest(request),
                    operation_type=operation_type,
                    source_id=source_id,
                    runtime_fingerprint=runtime_fingerprint,
                    input_fingerprint=input_fingerprint,
                )
                return self._public(existing)
            standalone_allowed = True
            if request.context.isolation is not None:
                parent = await session.get(
                    SAGFence, _isolation_scope("delete-epoch", self._data_source_id)
                )
                if parent is not None:
                    await self._assert_range_delete_admission(session, request, parent)
                    standalone_allowed = False
        # First adoption must wait for standalone compensation. Once input
        # isolation is active, standalone writes have already been disabled.
        async with (
            standalone_commit_guard(
                self._session_factory,
                self._data_source_id,
                shared_admission=request.context.isolation is not None,
            )
            if standalone_allowed
            else nullcontext()
        ):
            return await self._begin_guarded(
                request,
                operation_type=operation_type,
                source_id=source_id,
                generation_id=generation_id,
                provision_source=provision_source,
                runtime_fingerprint=runtime_fingerprint,
                input_fingerprint=input_fingerprint,
            )

    @_coordinate_sqlite_write
    async def _begin_guarded(
        self,
        request: Any,
        *,
        operation_type: OperationType,
        source_id: str | None,
        generation_id: str | None,
        provision_source: bool = False,
        runtime_fingerprint: str | None = None,
        input_fingerprint: str | None = None,
    ) -> OperationResult:
        payload = request.model_dump(mode="json")
        payload_digest = _payload_digest(request)
        try:
            async with self._session_factory() as session:
                existing = await session.get(SAGOperation, request.context.operation_id)
                if existing is not None:
                    await self._validate_existing(
                        session,
                        existing,
                        request,
                        payload_digest,
                        operation_type=operation_type,
                        source_id=source_id,
                        runtime_fingerprint=runtime_fingerprint,
                        input_fingerprint=input_fingerprint,
                    )
                    return self._public(existing)

                duplicate = (
                    await session.scalars(
                        select(SAGOperation).where(
                            SAGOperation.data_source_id == self._data_source_id,
                            SAGOperation.idempotency_key == request.context.idempotency_key,
                        )
                    )
                ).first()
                if duplicate is not None:
                    if duplicate.operation_id == request.context.operation_id:
                        await self._validate_existing(
                            session,
                            duplicate,
                            request,
                            payload_digest,
                            operation_type=operation_type,
                            source_id=source_id,
                            runtime_fingerprint=runtime_fingerprint,
                            input_fingerprint=input_fingerprint,
                        )
                        return self._public(duplicate)
                    raise OperationConflictError(
                        "idempotency_key already belongs to another operation"
                    )

                if provision_source:
                    await self._provision_process_owner(session)
                if isinstance(request, DeleteDataSourceRequest):
                    # MySQL and OceanBase may match a differently cased or padded ID.
                    # Reject the alias before touching any fence or manifest.
                    owner = await session.get(DataSource, self._data_source_id)
                    previous = await session.get(SAGDataSourceManifest, self._data_source_id)
                    if (
                        owner is not None
                        and owner.id != self._data_source_id
                        or previous is not None
                        and previous.data_source_id != self._data_source_id
                    ):
                        raise OperationConflictError("ambiguous data source deletion target")
                if request.context.isolation is not None:
                    payload[_INPUT_GUARD] = await self._prepare_input_guard(session, request)
                    if runtime_fingerprint is not None:
                        payload[_INPUT_GUARD]["runtime_fingerprint"] = runtime_fingerprint
                        payload[_INPUT_GUARD]["input_fingerprint"] = input_fingerprint
                await self._accept_fence(session, request)
                now = await database_utcnow(session)
                row = SAGOperation(
                    operation_id=request.context.operation_id,
                    data_source_id=self._data_source_id,
                    source_id=source_id,
                    operation_type=operation_type.value,
                    idempotency_key=request.context.idempotency_key,
                    request_digest=request.context.request_digest,
                    payload_digest=payload_digest,
                    fence_scope=_request_fence_scope(request),
                    fence_token=request.context.fence_token,
                    status=OperationStatus.ACCEPTED.value,
                    checkpoint=OperationCheckpoint.ACCEPTED.value,
                    generation_id=generation_id,
                    request_payload=payload,
                    work_payload={},
                    created_time=now,
                    updated_time=now,
                )
                session.add(row)
                # MySQL's first consistent read can predate the winning creator.
                # Read the current manifest after acquiring the admission locks.
                manifest = await session.get(
                    SAGDataSourceManifest,
                    self._data_source_id,
                    with_for_update=session.get_bind().dialect.name in {"mysql", "mariadb"},
                )
                if manifest is not None and manifest.data_source_id != self._data_source_id:
                    raise OperationConflictError("ambiguous data source identifier")
                if manifest is None:
                    session.add(
                        SAGDataSourceManifest(
                            data_source_id=self._data_source_id,
                            revision=0,
                            active=True,
                            created_time=now,
                            updated_time=now,
                        )
                    )
                result = self._public(row)
                await session.commit()
                return result
        except IntegrityError as exc:
            # A concurrent insert must resolve to the exact same immutable command.
            async with self._session_factory() as session:
                existing = await session.get(SAGOperation, request.context.operation_id)
                if existing is not None:
                    await self._validate_existing(
                        session,
                        existing,
                        request,
                        payload_digest,
                        operation_type=operation_type,
                        source_id=source_id,
                        runtime_fingerprint=runtime_fingerprint,
                        input_fingerprint=input_fingerprint,
                    )
                    return self._public(existing)
            raise OperationConflictError("concurrent operation identity conflict") from exc

    async def _validate_existing(
        self,
        session: Any,
        row: SAGOperation,
        request: Any,
        payload_digest: str,
        *,
        operation_type: OperationType,
        source_id: str | None,
        runtime_fingerprint: str | None = None,
        input_fingerprint: str | None = None,
    ) -> None:
        context = request.context
        expected = (
            row.data_source_id == self._data_source_id
            and row.operation_type == operation_type.value
            and row.source_id == source_id
            and row.idempotency_key == context.idempotency_key
            and row.request_digest == context.request_digest
            and row.payload_digest == payload_digest
            and row.fence_scope == _request_fence_scope(request)
            and row.fence_token == context.fence_token
        )
        if not expected:
            raise OperationConflictError("operation_id replay does not match durable command")
        if context.isolation is not None:
            await self._assert_fence(session, row)
            if runtime_fingerprint is not None:
                assert input_fingerprint is not None
                self.validate_process_resume(
                    self._execution(row), runtime_fingerprint, input_fingerprint
                )
            return
        await self._assert_legacy_allowed(session)
        fence = await session.get(SAGFence, context.fence_scope)
        if fence is not None and fence.fence_token > context.fence_token:
            raise StaleFenceError(
                f"fence token {context.fence_token} is stale; current={fence.fence_token}"
            )
        if fence is not None and (
            fence.fence_token != context.fence_token or fence.operation_id != context.operation_id
        ):
            raise OperationConflictError("fence token is owned by another operation")

    async def _provision_process_owner(self, session: Any) -> None:
        """Create the owner in the admission transaction so a rejected writer leaves no row."""
        dialect = session.get_bind().dialect.name
        mysql = dialect in {"mysql", "mariadb"}
        query = select(DataSource.id).where(DataSource.id == self._data_source_id)
        # On MySQL, locking the missing key before concurrent inserts would
        # deadlock the creators on each other's gap locks.
        existing = await session.scalar(query if mysql else query.with_for_update())
        if existing is None:
            source = {
                "id": self._data_source_id,
                "name": f"sag-{uuid.uuid4().hex[:8]}",
                "description": "created by aimlab-sag DataEngine",
            }
            if mysql:
                from sqlalchemy.dialects.mysql import insert as mysql_insert

                await session.execute(
                    mysql_insert(DataSource)
                    .values(**source)
                    .on_duplicate_key_update(id=DataSource.id)
                )
            elif dialect == "postgresql":
                from sqlalchemy.dialects.postgresql import insert as pg_insert

                await session.execute(
                    pg_insert(DataSource)
                    .values(**source)
                    .on_conflict_do_nothing(index_elements=[DataSource.id])
                )
            else:
                # The existing SQLite file guard serializes creators.
                session.add(DataSource(**source))
                await session.flush()
                return
        if mysql or existing is None:
            existing = await session.scalar(query.with_for_update())
        if existing is None:
            raise ResourceBusyError("data source disappeared during admission")
        if existing != self._data_source_id:
            raise OperationConflictError("ambiguous data source identifier")

    async def assert_provision_allowed(self, session: Any) -> None:
        """A direct restore has no request fence to protect it from a pending sweep."""
        # Adopting input isolation is one-way. Once its first range deletion
        # starts, that fence supersedes any terminal legacy deletion.
        isolated = _isolation_scope("range-delete", self._data_source_id)
        status = await session.scalar(
            select(SAGOperation.status)
            .join(SAGFence, SAGFence.operation_id == SAGOperation.operation_id)
            .where(
                SAGFence.fence_scope.in_((self._data_source_id, isolated)),
                SAGOperation.data_source_id == self._data_source_id,
                SAGOperation.operation_type == OperationType.DELETE_DATA_SOURCE.value,
            )
            .order_by((SAGFence.fence_scope == isolated).desc())
            .limit(1)
        )
        if status is not None and status != OperationStatus.SUCCEEDED.value:
            raise ResourceBusyError("storage range deletion must finish before provisioning")

    async def _assert_legacy_allowed(self, session: Any) -> None:
        parent = await session.get(SAGFence, _isolation_scope("delete-epoch", self._data_source_id))
        if parent is not None:
            raise OperationConflictError("this storage range requires input-isolated mutations")

    async def _lock_range_admission(self, session: Any) -> None:
        # The existing range row serializes first adoption with stage writes,
        # including the case where no fence row exists yet. No new state/table.
        await session.execute(
            update(DataSource)
            .where(DataSource.id == self._data_source_id)
            .values(updated_time=DataSource.updated_time)
        )

    async def guard_stage_write(self, session: Any, *, source_id: str | None = None) -> None:
        """Protect an unmanaged stage transaction from racing first adoption."""
        await self._lock_range_admission(session)
        await self._assert_legacy_allowed(session)
        if source_id is not None and await self.is_managed_source(session, source_id):
            raise OperationConflictError("this source requires process_source for managed writes")

    async def is_managed_source(self, session: Any, source_id: str) -> bool:
        manifest = await session.get(SAGSourceManifest, (self._data_source_id, source_id))
        if manifest is not None:
            return True
        pending = await session.scalar(
            select(SAGOperation.operation_id)
            .where(
                SAGOperation.data_source_id == self._data_source_id,
                or_(SAGOperation.source_id == source_id, SAGOperation.source_id.is_(None)),
                _unfinished_operation(),
            )
            .limit(1)
        )
        return pending is not None

    async def _prepare_input_guard(self, session: Any, request: Any) -> dict[str, int]:
        """Serialize adoption with legacy admission; retain a range deletion high-water mark."""
        await self._lock_range_admission(session)
        now = await database_utcnow(session)
        parent_scope = _isolation_scope("delete-epoch", self._data_source_id)
        parent = (
            await session.scalars(
                select(SAGFence).where(SAGFence.fence_scope == parent_scope).with_for_update()
            )
        ).first()
        if parent is None:
            unfinished = (
                await session.scalars(
                    select(SAGOperation.operation_id)
                    .where(
                        SAGOperation.data_source_id == self._data_source_id,
                        SAGOperation.fence_scope == self._data_source_id,
                        _unfinished_operation(),
                    )
                    .limit(1)
                )
            ).first()
            if unfinished is not None:
                raise ResourceBusyError("unfinished operations prevent adopting input isolation")
            parent = SAGFence(
                fence_scope=parent_scope,
                fence_token=1,
                operation_id=request.context.operation_id,
                updated_time=now,
            )
            session.add(parent)
            await session.flush()
        await self._assert_range_delete_admission(session, request, parent)
        if isinstance(request, DeleteDataSourceRequest):
            parent.fence_token += 1
            parent.operation_id = request.context.operation_id
            parent.updated_time = now
            # Advancing the epoch also invalidates deliveries interrupted between
            # acceptance and claim. Retire them in the same admission transaction.
            await session.execute(
                update(SAGOperation)
                .where(
                    SAGOperation.data_source_id == self._data_source_id,
                    _unfinished_operation(),
                )
                .values(
                    status=OperationStatus.FAILED.value,
                    retryable=False,
                    error_code="stale_fence",
                    error_message="operation was superseded by range deletion",
                    owner_id=None,
                    lease_expires_at=None,
                    updated_time=now,
                )
            )
        return {"delete_epoch": parent.fence_token}

    async def _assert_range_delete_admission(
        self, session: Any, request: Any, parent: SAGFence
    ) -> None:
        previous = await self._get_scoped_operation(session, parent.operation_id)
        if (
            previous is not None
            and previous.operation_type == OperationType.DELETE_DATA_SOURCE.value
            and previous.status != OperationStatus.SUCCEEDED.value
            and not (
                isinstance(request, DeleteDataSourceRequest)
                and previous.status == OperationStatus.FAILED.value
                and previous.retryable is False
                and request.context.fence_token > previous.fence_token
            )
        ):
            raise ResourceBusyError("storage range deletion must finish before accepting mutations")

    async def _accept_fence(self, session: Any, request: Any) -> None:
        context = request.context
        if context.isolation is None:
            await self._lock_range_admission(session)
        scope = _request_fence_scope(request)
        fence = (
            await session.scalars(
                select(SAGFence).where(SAGFence.fence_scope == scope).with_for_update()
            )
        ).first()
        if context.isolation is None:
            await self._assert_legacy_allowed(session)
        now = await database_utcnow(session)
        if fence is None:
            session.add(
                SAGFence(
                    fence_scope=scope,
                    fence_token=context.fence_token,
                    operation_id=context.operation_id,
                    updated_time=now,
                )
            )
            return
        if context.fence_token < fence.fence_token:
            raise StaleFenceError(
                f"fence token {context.fence_token} is stale; current={fence.fence_token}"
            )
        if context.fence_token == fence.fence_token:
            if context.operation_id != fence.operation_id:
                raise OperationConflictError("fence token is already owned by another operation")
            return

        prior = await self._get_scoped_operation(
            session, fence.operation_id, for_update=True, lock_admission=False
        )
        if (
            prior is not None
            and prior.status == OperationStatus.RUNNING.value
            and prior.lease_expires_at is not None
            and prior.lease_expires_at > now
            and not (context.isolation is not None and isinstance(request, DeleteSourceRequest))
        ):
            raise ResourceBusyError(
                "previous fenced operation still owns an active execution lease"
            )
        if prior is not None and prior.status != OperationStatus.SUCCEEDED.value:
            # A non-retryable receipt is historical. Record the successor without
            # replacing the original failure or advancing its terminal timestamp.
            values: dict[str, Any] = {
                "result_payload": {
                    **(prior.result_payload or {}),
                    "superseded_by": context.operation_id,
                },
                "updated_time": SAGOperation.updated_time,
            }
            if prior.status != OperationStatus.FAILED.value or prior.retryable:
                values.update(
                    status=OperationStatus.FAILED.value,
                    error_code="stale_fence",
                    error_message="operation was superseded by a higher namespace fence",
                    retryable=False,
                    owner_id=None,
                    lease_expires_at=None,
                    updated_time=now,
                )
            await session.execute(
                update(SAGOperation)
                .where(SAGOperation.operation_id == prior.operation_id)
                .values(**values)
            )
        fence.fence_token = context.fence_token
        fence.operation_id = context.operation_id
        fence.updated_time = now

    async def claim(
        self, request: Any, *, on_claim: Callable[[int], None] | None = None
    ) -> OperationExecution | None:
        async with self._session_factory() as session:
            row = await self._get_scoped_operation(session, request.context.operation_id)
            if row is None:
                return None
            if row.status == OperationStatus.SUCCEEDED.value or (
                row.status == OperationStatus.FAILED.value and not row.retryable
            ):
                await self._assert_fence(session, row, lock_input=False)
                return None
            now = await database_utcnow(session)
            if (
                row.status == OperationStatus.RUNNING.value
                and row.lease_expires_at is not None
                and row.lease_expires_at > now
            ):
                await self._assert_fence(session, row, lock_input=False)
                return None
        return await self._claim_guarded(request, on_claim=on_claim)

    @_coordinate_sqlite_write
    async def _claim_guarded(
        self, request: Any, *, on_claim: Callable[[int], None] | None = None
    ) -> OperationExecution | None:
        context = request.context
        async with self._session_factory() as session:
            row = await self._get_scoped_operation(session, context.operation_id)
            if row is None:
                return None
            await self._assert_fence(session, row, lock=True)
            if row.status == OperationStatus.SUCCEEDED.value:
                return None
            if row.status == OperationStatus.FAILED.value and not row.retryable:
                return None

            now = await database_utcnow(session)
            eligible = or_(
                SAGOperation.status == OperationStatus.ACCEPTED.value,
                and_(
                    SAGOperation.status == OperationStatus.FAILED.value,
                    SAGOperation.retryable.is_(True),
                ),
                and_(
                    SAGOperation.status == OperationStatus.RUNNING.value,
                    or_(
                        SAGOperation.lease_expires_at.is_(None),
                        SAGOperation.lease_expires_at <= now,
                    ),
                ),
            )
            claim = update(SAGOperation).where(
                SAGOperation.operation_id == context.operation_id,
                SAGOperation.data_source_id == self._data_source_id,
                eligible,
                self._fence_condition(request),
            )
            if context.deadline_at is not None and context.deadline_at <= _aware(now):
                # Deadlines belong to deliveries. A late duplicate cannot revoke a
                # lease or overwrite a receipt committed since the preflight read.
                await session.execute(
                    claim.values(
                        status=OperationStatus.FAILED.value,
                        error_code="deadline_exceeded",
                        error_message="operation deadline elapsed before claim",
                        retryable=True,
                        owner_id=None,
                        lease_expires_at=None,
                        updated_time=now,
                    )
                )
                await session.commit()
                return None
            claimed = await session.execute(
                claim.values(
                    status=OperationStatus.RUNNING.value,
                    owner_id=context.owner_id,
                    heartbeat_at=now,
                    lease_expires_at=now + timedelta(seconds=context.lease_seconds),
                    attempts=SAGOperation.attempts + 1,
                    error_code=None,
                    error_message=None,
                    retryable=None,
                    updated_time=now,
                )
            )
            if claimed.rowcount != 1:
                await session.rollback()
                return None
            await session.refresh(row)
            execution = self._execution(row)

            async def commit() -> None:
                await session.commit()
                if on_claim is not None:
                    on_claim(execution.state.attempts)

            # Lock acquisition remains cancellable. Only the commit and its
            # acknowledgement need to settle before the caller can release a lease.
            await finish_on_cancel(commit())
            return execution

    async def heartbeat(
        self, request: Any, *, execution_attempt: int | None = None
    ) -> OperationResult:
        context = request.context
        if execution_attempt is None:
            raise OperationConflictError("heartbeat execution attempt is required")
        async with self._session_factory() as session:
            row = await self._get_scoped_operation(
                session,
                context.operation_id,
                for_update=True,
                lock_admission=False,
            )
            if row is None:
                raise OperationConflictError("operation does not exist")
            if row.status in {
                OperationStatus.SUCCEEDED.value,
                OperationStatus.FAILED.value,
            }:
                return self._public(row)
            # Lock only this operation. Sample live time after any wait on its
            # own vector guard so a delayed heartbeat cannot shorten the lease.
            await self._assert_owner_and_fence(session, row, context.owner_id, lock_input=False)
            if row.attempts != execution_attempt:
                raise ResourceBusyError("heartbeat execution attempt changed")
            now = await database_utcnow(session)
            heartbeat = await session.execute(
                update(SAGOperation)
                .where(
                    SAGOperation.operation_id == context.operation_id,
                    SAGOperation.data_source_id == self._data_source_id,
                    SAGOperation.status == OperationStatus.RUNNING.value,
                    SAGOperation.owner_id == context.owner_id,
                    SAGOperation.fence_scope == _request_fence_scope(request),
                    SAGOperation.fence_token == context.fence_token,
                    or_(
                        SAGOperation.lease_expires_at.is_(None), SAGOperation.lease_expires_at > now
                    ),
                    SAGOperation.attempts == execution_attempt,
                    self._fence_condition(request),
                )
                .values(
                    heartbeat_at=now,
                    lease_expires_at=now + timedelta(seconds=context.lease_seconds),
                    updated_time=now,
                )
            )
            if heartbeat.rowcount != 1:
                # SQLite ignores SELECT ... FOR UPDATE. A terminal write may win
                # after the stale read/assert above; never let this heartbeat
                # overwrite the immutable terminal timestamp or restore a lease.
                await session.rollback()
                current = await self._get_scoped_operation(session, context.operation_id)
                if current is not None and current.status in {
                    OperationStatus.SUCCEEDED.value,
                    OperationStatus.FAILED.value,
                }:
                    return self._public(current)
                raise ResourceBusyError("operation execution lease changed before heartbeat")
            await session.commit()
            current = await self._get_scoped_operation(session, context.operation_id)
            if current is None:  # pragma: no cover - protected by the successful update
                raise OperationConflictError("operation disappeared after heartbeat")
            return self._public(current)

    @_coordinate_sqlite_write
    async def freeze_reuse_baseline(
        self, request: ProcessSourceRequest, *, execution_attempt: int
    ) -> dict[str, Any]:
        """Freeze a ready baseline once, with a bounded generation-owned artifact snapshot."""
        from aimlab.sag._reuse_artifacts import (
            MAX_REUSE_SNAPSHOT_BYTES,
            REUSE_KEY,
            decode_artifact,
            json_size,
            validate_reuse_state,
        )
        from aimlab.sag.db.models import Article, SourceChunk

        options = request.reuse_options
        assert options is not None
        descriptor = request.source.descriptor
        assert descriptor is not None
        async with self._chunk_checkpoint_lock, self._session_factory() as session:
            row = await self._get_scoped_operation(
                session, request.context.operation_id, for_update=True
            )
            if row is None:
                raise OperationConflictError("operation does not exist")
            await self._assert_owner_and_fence(session, row, request.context.owner_id)
            if (
                row.attempts != execution_attempt
                or row.checkpoint != OperationCheckpoint.CHUNKED.value
            ):
                raise OperationConflictError("reuse preparation stage changed")
            work = dict(row.work_payload or {})
            if "reuse_state" in work:
                try:
                    return validate_reuse_state(
                        dict(work["reuse_state"]), expected_data_source_id=self._data_source_id
                    )
                except (ValidationError, ValueError) as exc:
                    raise OperationConflictError("current reuse snapshot is corrupt") from exc
            state: dict[str, Any] = {
                "version": 1,
                "logical_source_id": options.logical_source_id,
                "baseline_source_id": options.baseline_source_id,
                "baseline_generation_id": None,
                "artifacts": {},
                "vectors": {},
                "budget_exhausted": False,
                "miss_reasons": {},
            }
            reason = "no_baseline"
            if options.baseline_source_id is not None:
                carrier = await session.get(Article, options.baseline_source_id)
                if carrier is not None and (
                    carrier.data_source_id != self._data_source_id
                    or carrier.document_id != options.logical_source_id
                ):
                    raise InvalidInputError(
                        "reuse baseline belongs to another logical source or namespace"
                    )
                manifest = await session.get(
                    SAGSourceManifest, (self._data_source_id, options.baseline_source_id)
                )
                if (
                    carrier is not None
                    and manifest is not None
                    and manifest.status == "ready"
                    and manifest.active_generation_id
                ):
                    state["baseline_generation_id"] = manifest.active_generation_id
                    reason = "artifact_missing"
                    # Page scalar artifacts rather than materializing all old vectors.
                    last_id = ""
                    while True:
                        statement = (
                            select(SourceChunk)
                            .where(
                                SourceChunk.data_source_id == self._data_source_id,
                                SourceChunk.source_id == options.baseline_source_id,
                                SourceChunk.generation_id == manifest.active_generation_id,
                                SourceChunk.id > last_id,
                            )
                            .order_by(SourceChunk.id)
                            .limit(128)
                        )
                        chunks = list((await session.execute(statement)).scalars())
                        if not chunks:
                            break
                        for chunk in chunks:
                            value = (chunk.extra_data or {}).get(REUSE_KEY)
                            artifact = decode_artifact(value)
                            if artifact is None:
                                continue
                            if (
                                artifact.data_source_id != self._data_source_id
                                or artifact.logical_source_id != options.logical_source_id
                                or artifact.source_id != options.baseline_source_id
                                or artifact.generation_id != manifest.active_generation_id
                            ):
                                continue  # Untrusted cache provenance is a safe miss, never a new authority.
                            candidate = {
                                **state,
                                "artifacts": {**state["artifacts"], chunk.id: value},
                            }
                            if json_size(candidate) <= MAX_REUSE_SNAPSHOT_BYTES - 1024:
                                state = candidate
                            else:
                                state["miss_reasons"]["snapshot_budget_exceeded"] = (
                                    state["miss_reasons"].get("snapshot_budget_exceeded", 0) + 1
                                )
                        last_id = chunks[-1].id
                    if state["artifacts"]:
                        reason = ""
                else:
                    reason = "baseline_not_ready"
            if reason:
                state["miss_reasons"][reason] = 1
            work["reuse_state"] = state
            await self._write_reuse_work(
                session, row, request, execution_attempt, OperationCheckpoint.CHUNKED, work
            )
            await session.commit()
            return state

    @_coordinate_sqlite_write
    async def save_reuse_vectors(
        self,
        request: ProcessSourceRequest,
        *,
        execution_attempt: int,
        checkpoint: OperationCheckpoint,
        entries: dict[str, Any],
    ) -> dict[str, Any]:
        """Checkpoint complete numeric fields before upsert; over-budget fields stay misses."""
        from aimlab.sag._reuse_artifacts import (
            MAX_REUSE_SNAPSHOT_BYTES,
            json_size,
            validate_reuse_state,
        )

        async with self._chunk_checkpoint_lock, self._session_factory() as session:
            row = await self._get_scoped_operation(
                session, request.context.operation_id, for_update=True
            )
            if row is None:
                raise OperationConflictError("operation does not exist")
            await self._assert_owner_and_fence(session, row, request.context.owner_id)
            if row.attempts != execution_attempt or row.checkpoint != checkpoint.value:
                raise OperationConflictError("reuse vector checkpoint stage changed")
            work = dict(row.work_payload or {})
            try:
                state = validate_reuse_state(
                    dict(work["reuse_state"]), expected_data_source_id=self._data_source_id
                )
            except (ValidationError, ValueError) as exc:
                raise OperationConflictError("current reuse snapshot is corrupt") from exc
            vectors = dict(state["vectors"])
            exhausted = state["budget_exhausted"]
            for key, value in entries.items():
                previous = vectors.get(key)
                if previous is not None and previous.get("values") is not None:
                    if previous != value:
                        raise OperationConflictError("immutable vector checkpoint changed")
                    continue
                if previous is not None and previous.get("key") != value.get("key"):
                    raise OperationConflictError("vector checkpoint identity changed")
                if exhausted:
                    continue
                if previous is None and value.get("miss_reason"):
                    reason = value["miss_reason"]
                    state["miss_reasons"][reason] = state["miss_reasons"].get(reason, 0) + 1
                candidate = {**state, "vectors": {**vectors, key: value}}
                if json_size(candidate) <= MAX_REUSE_SNAPSHOT_BYTES - 1024:
                    vectors[key] = value
                else:
                    exhausted = True
                    state["miss_reasons"]["snapshot_budget_exceeded"] = (
                        state["miss_reasons"].get("snapshot_budget_exceeded", 0) + 1
                    )
            state = {**state, "vectors": vectors, "budget_exhausted": exhausted}
            work["reuse_state"] = state
            await self._write_reuse_work(session, row, request, execution_attempt, checkpoint, work)
            await session.commit()
            return state

    @staticmethod
    def _fence_condition(request: Any):
        context = request.context
        current = (
            select(SAGFence.fence_scope)
            .where(
                SAGFence.fence_scope == _request_fence_scope(request),
                SAGFence.fence_token == context.fence_token,
                SAGFence.operation_id == context.operation_id,
            )
            .exists()
        )
        if context.isolation is None:
            return current
        parent = (
            select(SAGFence.fence_scope)
            .where(
                SAGFence.fence_scope == _isolation_scope("delete-epoch", context.fence_scope),
                SAGFence.fence_token
                == SAGOperation.request_payload[_INPUT_GUARD]["delete_epoch"].as_integer(),
            )
            .correlate(SAGOperation)
            .exists()
        )
        return and_(current, parent)

    async def _write_reuse_work(self, session, row, request, execution_attempt, checkpoint, work):
        now = await database_utcnow(session)
        written = await session.execute(
            update(SAGOperation)
            .where(
                SAGOperation.operation_id == row.operation_id,
                SAGOperation.data_source_id == self._data_source_id,
                SAGOperation.status == OperationStatus.RUNNING.value,
                SAGOperation.checkpoint == checkpoint.value,
                SAGOperation.owner_id == request.context.owner_id,
                SAGOperation.attempts == execution_attempt,
                SAGOperation.fence_scope == _request_fence_scope(request),
                SAGOperation.fence_token == request.context.fence_token,
                self._fence_condition(request),
                SAGOperation.lease_expires_at > now,
            )
            .values(work_payload=work, updated_time=now)
        )
        if written.rowcount != 1:
            raise ResourceBusyError("reuse checkpoint execution changed")

    async def _merge_reuse_artifacts(self, session, request, generation_id, updates):
        from aimlab.sag._reuse_artifacts import (
            MAX_REUSE_SNAPSHOT_BYTES,
            REUSE_KEY,
            ChunkReuseArtifact,
            json_size,
        )
        from aimlab.sag.db.models import SourceChunk

        options = request.reuse_options
        assert options is not None
        for chunk_id, parts in updates.items():
            chunk = await session.get(SourceChunk, chunk_id)
            if (
                chunk is None
                or chunk.data_source_id != self._data_source_id
                or chunk.generation_id != generation_id
            ):
                raise OperationConflictError("candidate artifact chunk ownership changed")
            extra = dict(chunk.extra_data or {})
            value = dict(
                extra.get(REUSE_KEY)
                or {
                    "schema_version": 1,
                    "data_source_id": self._data_source_id,
                    "logical_source_id": options.logical_source_id,
                    "source_id": chunk.source_id,
                    "generation_id": generation_id,
                    "rank": chunk.rank,
                }
            )
            if "extraction" in parts:
                value["extraction"] = parts["extraction"]
            if "vectors" in parts:
                by_field = {
                    (item["record_id"], item["field"]): item for item in value.get("vectors", [])
                }
                by_field.update(
                    {(item["record_id"], item["field"]): item for item in parts["vectors"]}
                )
                value["vectors"] = list(by_field.values())
            value = ChunkReuseArtifact.model_validate(value).model_dump(mode="json")
            if json_size(value) > MAX_REUSE_SNAPSHOT_BYTES - 1024:
                continue  # A complete candidate does not depend on retaining oversized cache artifacts.
            extra[REUSE_KEY] = value
            chunk.extra_data = extra

    @staticmethod
    def extraction_reference_time(execution: OperationExecution) -> datetime | None:
        """Read the input operation's frozen time without changing replay state."""
        work = execution.work_payload
        if "extraction_reference_time" in work:
            reference_time: datetime | None
            try:
                reference_time = datetime.fromisoformat(work["extraction_reference_time"])
            except (TypeError, ValueError):
                reference_time = None
            if (
                reference_time is None
                or reference_time.tzinfo is None
                or reference_time.utcoffset() is None
            ):
                raise OperationConflictError(
                    "unfinished operation extraction time is malformed",
                    details={"reason": "resume_artifacts_changed"},
                )
            return reference_time.astimezone(UTC)
        if "extraction_progress" in work:
            # Earlier input-isolation workers fingerprinted the operation time.
            # Keep it for their already-started extraction, including empty progress.
            return execution.state.created_at
        return None

    @_coordinate_sqlite_write
    async def prepare_extraction_reference_time(
        self,
        request: ProcessSourceRequest,
        *,
        execution_attempt: int,
    ) -> datetime:
        """Freeze input extraction time before composing its fingerprint or prompts."""
        if request.context.isolation is None:
            raise OperationConflictError("input isolation is required to prepare extraction time")
        context = request.context
        async with self._chunk_checkpoint_lock, self._session_factory() as session:
            row = await self._get_scoped_operation(session, context.operation_id, for_update=True)
            if row is None:
                raise OperationConflictError("operation does not exist")
            await self._assert_owner_and_fence(session, row, context.owner_id)
            if (
                row.checkpoint != OperationCheckpoint.INDEXED.value
                or row.attempts != execution_attempt
            ):
                raise OperationConflictError("extraction checkpoint execution has changed")
            reference_time = self.extraction_reference_time(self._execution(row))
            if reference_time is not None:
                return reference_time
            reference_time = _aware(await database_utcnow(session))
            work = {
                **(row.work_payload or {}),
                "extraction_reference_time": reference_time.isoformat(),
            }
            await self._write_reuse_work(
                session, row, request, execution_attempt, OperationCheckpoint.INDEXED, work
            )
            await session.commit()
            return reference_time

    @_coordinate_sqlite_write
    async def save_chunk_checkpoint(
        self,
        request: ProcessSourceRequest,
        *,
        execution_attempt: int,
        fingerprint: str,
        chunk_ids: tuple[str, ...],
        chunk_id: str | None = None,
        outcome: dict[str, Any] | None = None,
        artifact: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Merge one durable outcome into the current JSON under the execution lease."""
        context = request.context
        async with self._chunk_checkpoint_lock, self._session_factory() as session:
            row = await self._get_scoped_operation(session, context.operation_id, for_update=True)
            if row is None:
                raise OperationConflictError("operation does not exist")
            await self._assert_owner_and_fence(session, row, context.owner_id)
            if (
                row.checkpoint != OperationCheckpoint.INDEXED.value
                or row.attempts != execution_attempt
            ):
                raise OperationConflictError("extraction checkpoint execution has changed")
            work = dict(row.work_payload or {})
            progress = work.get("extraction_progress")
            if progress is None:
                progress = {
                    "version": 1,
                    "fingerprint": fingerprint,
                    "created_at": (await database_utcnow(session)).isoformat(),
                    "target_chunk_ids": list(chunk_ids),
                    "chunks": {},
                    "token_usage": {
                        "prompt_tokens": 0,
                        "completion_tokens": 0,
                        "total_tokens": 0,
                        "reported_calls": 0,
                        "unknown_calls": 0,
                        "complete": True,
                    },
                }
            elif (
                progress.get("version") != 1
                or progress.get("fingerprint") != fingerprint
                or progress.get("target_chunk_ids") != list(chunk_ids)
            ):
                raise OperationConflictError("extraction checkpoint input or configuration changed")
            if request.reuse_options is not None:
                progress["token_usage"].setdefault("calls_complete", True)
            records = dict(progress["chunks"])
            if (
                request.reuse_options is not None
                and chunk_id is None
                and outcome is None
                and execution_attempt > 1
            ):
                records = {
                    key: {**item, "checkpoint_restored": True}
                    if item.get("status") == "succeeded"
                    else item
                    for key, item in records.items()
                }
            if chunk_id is None and outcome is None and execution_attempt > 1:
                # An earlier process may have died after a provider billed a
                # request but before its usage could be checkpointed.
                progress = {
                    **progress,
                    "token_usage": {
                        **progress["token_usage"],
                        "complete": False,
                        **({"calls_complete": False} if request.reuse_options is not None else {}),
                    },
                }
            if chunk_id is None and outcome is not None:
                usage = dict(progress["token_usage"])
                if "usage" in outcome:
                    reported = outcome["usage"]
                    if reported is None:
                        usage["unknown_calls"] += 1
                        usage["complete"] = False
                    else:
                        for field in ("prompt_tokens", "completion_tokens", "total_tokens"):
                            usage[field] += int(reported[field])
                        usage["reported_calls"] += 1
                if outcome.get("usage_incomplete"):
                    usage["complete"] = False
                    if request.reuse_options is not None:
                        usage["calls_complete"] = False
                progress = {**progress, "token_usage": usage}
            if chunk_id is not None:
                if chunk_id not in chunk_ids or outcome is None:
                    raise OperationConflictError("invalid chunk checkpoint identity")
                # Successful outcomes are immutable during exact replay, including
                # valid empty results. This also makes duplicate completion safe.
                if records.get(chunk_id, {}).get("status") != "succeeded":
                    records[chunk_id] = outcome
            if artifact is not None and chunk_id is not None:
                await self._merge_reuse_artifacts(
                    session, request, row.generation_id, {chunk_id: {"extraction": artifact}}
                )
            progress = {**progress, "chunks": records}
            work["extraction_progress"] = progress
            now = await database_utcnow(session)
            written = await session.execute(
                update(SAGOperation)
                .where(
                    SAGOperation.operation_id == row.operation_id,
                    SAGOperation.data_source_id == self._data_source_id,
                    SAGOperation.status == OperationStatus.RUNNING.value,
                    SAGOperation.checkpoint == OperationCheckpoint.INDEXED.value,
                    SAGOperation.owner_id == context.owner_id,
                    SAGOperation.attempts == execution_attempt,
                    SAGOperation.fence_token == context.fence_token,
                    self._fence_condition(request),
                    SAGOperation.lease_expires_at > now,
                )
                .values(work_payload=work, updated_time=now)
            )
            if written.rowcount != 1:
                raise ResourceBusyError("operation execution changed before chunk checkpoint")
            await session.commit()
            return progress

    async def _reuse_publication(
        self, session: Any, row: SAGOperation, identity: str, now: datetime
    ) -> dict[str, Any] | None:
        """Reuse a matching published receipt without rewriting its chunks or events."""
        manifest = await session.get(SAGSourceManifest, (self._data_source_id, row.source_id))
        if manifest is None or manifest.status != "ready" or not manifest.active_generation_id:
            return None
        previous = await self._get_scoped_operation(session, manifest.operation_id)
        if (
            previous is None
            or previous.status != OperationStatus.SUCCEEDED.value
            or previous.source_id != row.source_id
            or previous.generation_id != manifest.active_generation_id
            or previous.request_payload.get("publication_identity") != identity
            or not previous.result_payload
        ):
            return None
        result = dict(previous.result_payload)
        result["reused_from_operation_id"] = previous.operation_id
        ref = dict(result["chunk_ref"])
        ref["stats"] = {**ref.get("stats", {}), "relation_reused": True}
        result["chunk_ref"] = ref
        if progress := result.get("extraction_progress"):
            reused_progress = {
                **progress,
                "resume_token": row.operation_id,
                "generation_attempts": 0,
                "token_usage": None,
            }
            result["extraction_progress"] = reused_progress
            event_ref = dict(result["event_ref"])
            event_ref["stats"] = {
                **event_ref.get("stats", {}),
                "extraction_progress": reused_progress,
            }
            result["event_ref"] = event_ref
        return _process_success(row, now, result, manifest.active_generation_id, identity)

    @_coordinate_sqlite_write
    async def checkpoint(
        self,
        request: Any,
        checkpoint: OperationCheckpoint,
        work_payload: dict[str, Any],
        *,
        artifact_updates: dict[str, Any] | None = None,
        execution_attempt: int | None = None,
    ) -> OperationResult:
        context = request.context
        async with self._session_factory() as session:
            row = await self._get_scoped_operation(
                session,
                context.operation_id,
                for_update=True,
            )
            if row is None:
                raise OperationConflictError("operation does not exist")
            await self._assert_owner_and_fence(session, row, context.owner_id)
            now = await database_utcnow(session)
            previous = {
                OperationCheckpoint.PARSED: OperationCheckpoint.ACCEPTED,
                OperationCheckpoint.CHUNKED: OperationCheckpoint.PARSED,
                OperationCheckpoint.INDEXED: OperationCheckpoint.CHUNKED,
                OperationCheckpoint.EXTRACT_PREPARED: OperationCheckpoint.INDEXED,
                OperationCheckpoint.EXTRACTED: OperationCheckpoint.EXTRACT_PREPARED,
            }.get(checkpoint)
            if execution_attempt is None or row.attempts != execution_attempt:
                raise OperationConflictError("stage execution attempt changed")
            if previous is None or row.checkpoint != previous.value:
                raise OperationConflictError("stage checkpoint changed")
            if "reuse_state" in (row.work_payload or {}):
                work_payload = {
                    **work_payload,
                    "reuse_state": (row.work_payload or {})["reuse_state"],
                }
            if artifact_updates:
                await self._merge_reuse_artifacts(
                    session, request, row.generation_id, artifact_updates
                )
            values = None
            if (
                checkpoint == OperationCheckpoint.CHUNKED
                and request.index_options.replace_policy == "reuse_if_same"
                and (identity := work_payload.get("publication_identity"))
            ):
                values = await self._reuse_publication(session, row, identity, now)
            if values is None:
                values = {
                    "checkpoint": checkpoint.value,
                    "work_payload": work_payload,
                    "heartbeat_at": now,
                    "lease_expires_at": now + timedelta(seconds=context.lease_seconds),
                    "updated_time": now,
                }
            written = await session.execute(
                update(SAGOperation)
                .where(
                    SAGOperation.operation_id == row.operation_id,
                    SAGOperation.data_source_id == self._data_source_id,
                    SAGOperation.status == OperationStatus.RUNNING.value,
                    SAGOperation.checkpoint == row.checkpoint,
                    SAGOperation.owner_id == context.owner_id,
                    SAGOperation.attempts == row.attempts,
                    SAGOperation.fence_token == context.fence_token,
                    self._fence_condition(request),
                    SAGOperation.lease_expires_at > now,
                )
                .values(**values)
            )
            if written.rowcount != 1:
                raise ResourceBusyError("stage execution changed")
            result = self._public(row)
            await session.commit()
            return result

    @_coordinate_sqlite_write
    async def complete_process(
        self,
        request: ProcessSourceRequest,
        *,
        work_payload: dict[str, Any],
        result_payload: dict[str, Any],
        source_version: str,
        chunk_version: str,
        extract_version: str,
        chunk_count: int,
        event_count: int,
        execution_attempt: int | None = None,
    ) -> OperationResult:
        descriptor = request.source.descriptor
        assert descriptor is not None and descriptor.source_id is not None
        context = request.context
        source_type = getattr(descriptor.source_type, "value", descriptor.source_type)
        async with self._session_factory() as session:
            row = await self._get_scoped_operation(
                session,
                context.operation_id,
                for_update=True,
            )
            if row is None:
                raise OperationConflictError("operation does not exist")
            await self._assert_owner_and_fence(session, row, context.owner_id)
            now = await database_utcnow(session)
            if execution_attempt is None or row.attempts != execution_attempt:
                raise OperationConflictError("publication execution attempt changed")
            written = await session.execute(
                update(SAGOperation)
                .where(
                    SAGOperation.operation_id == row.operation_id,
                    SAGOperation.data_source_id == self._data_source_id,
                    SAGOperation.status == OperationStatus.RUNNING.value,
                    SAGOperation.checkpoint == OperationCheckpoint.EXTRACTED.value,
                    SAGOperation.owner_id == context.owner_id,
                    SAGOperation.attempts == row.attempts,
                    SAGOperation.fence_token == context.fence_token,
                    self._fence_condition(request),
                    SAGOperation.lease_expires_at > now,
                )
                .values(
                    **_process_success(
                        row,
                        now,
                        result_payload,
                        row.generation_id,
                        work_payload.get("publication_identity"),
                    )
                )
            )
            if written.rowcount != 1:
                raise ResourceBusyError("publication execution changed")
            # Older checkpoints already wrote the carrier while indexing.
            # New operations move it and the generation pointer atomically.
            if "carrier" in work_payload:
                from aimlab.sag._source_carrier import CarrierUpdate

                assert row.generation_id is not None
                await CarrierUpdate(**work_payload["carrier"]).publish(
                    session,
                    descriptor,
                    generation_id=row.generation_id,
                    source_version=source_version,
                    chunk_version=chunk_version,
                    contract_version=work_payload["chunk_ref"]["contract_version"],
                    chunk_count=chunk_count,
                )
            source_manifest = await session.get(
                SAGSourceManifest,
                (self._data_source_id, descriptor.source_id),
            )
            if source_manifest is None:
                source_manifest = SAGSourceManifest(
                    data_source_id=self._data_source_id,
                    source_id=descriptor.source_id,
                    source_type=str(source_type),
                    active_generation_id=row.generation_id,
                    operation_id=row.operation_id,
                    fence_scope=row.fence_scope,
                    fence_token=row.fence_token,
                    status="ready",
                    source_version=source_version,
                    chunk_version=chunk_version,
                    extract_version=extract_version,
                    chunk_count=chunk_count,
                    event_count=event_count,
                    revision=1,
                    pending_cleanup_generations=[],
                    cleanup_required=False,
                    created_time=now,
                    updated_time=now,
                )
                session.add(source_manifest)
            else:
                previous_generation = source_manifest.active_generation_id
                pending_cleanup = list(source_manifest.pending_cleanup_generations or [])
                if (
                    previous_generation is not None
                    and previous_generation != row.generation_id
                    and previous_generation not in pending_cleanup
                ):
                    pending_cleanup.append(previous_generation)
                source_manifest.source_type = str(source_type)
                source_manifest.active_generation_id = row.generation_id
                source_manifest.operation_id = row.operation_id
                source_manifest.fence_scope = row.fence_scope
                source_manifest.fence_token = row.fence_token
                source_manifest.status = "ready"
                source_manifest.source_version = source_version
                source_manifest.chunk_version = chunk_version
                source_manifest.extract_version = extract_version
                source_manifest.chunk_count = chunk_count
                source_manifest.event_count = event_count
                source_manifest.revision = int(source_manifest.revision or 0) + 1
                source_manifest.pending_cleanup_generations = pending_cleanup
                source_manifest.cleanup_required = bool(pending_cleanup)
                source_manifest.cleanup_error = None
                source_manifest.deleted_time = None
                source_manifest.updated_time = now

            data_manifest = await session.get(SAGDataSourceManifest, self._data_source_id)
            if data_manifest is None:
                data_manifest = SAGDataSourceManifest(
                    data_source_id=self._data_source_id,
                    revision=1,
                    active=True,
                    created_time=now,
                    updated_time=now,
                )
                session.add(data_manifest)
            else:
                data_manifest.revision = int(data_manifest.revision or 0) + 1
                data_manifest.active = True
                data_manifest.deleted_time = None
                data_manifest.updated_time = now

            result = self._public(row)
            await session.commit()
            return result

    @_coordinate_sqlite_write
    async def prepare_delete(
        self,
        request: DeleteSourceRequest | DeleteDataSourceRequest,
        *,
        execution_attempt: int | None = None,
    ) -> OperationResult:
        """Hide the target and initialize bounded, resumable delete progress."""
        from sqlalchemy import select

        from aimlab.sag.db import (
            Article,
            ChatConversation,
            DataSource,
            SourceEvent,
        )

        context = request.context
        async with self._session_factory() as session:
            row = await self._get_scoped_operation(
                session,
                context.operation_id,
                for_update=True,
            )
            if row is None:
                raise OperationConflictError("operation does not exist")
            await self._guard_delete_execution(session, row, request, execution_attempt)
            if row.checkpoint != OperationCheckpoint.ACCEPTED.value:
                return self._public(row)

            now = await database_utcnow(session)
            source_id = getattr(request, "source_id", None)
            event_scope = [SourceEvent.data_source_id == self._data_source_id]
            if source_id is not None:
                event_scope.append(SourceEvent.source_id == source_id)
            await guard_event_cascade(session, *event_scope)
            if source_id is None:
                data_source = await session.get(DataSource, self._data_source_id)
                existed = data_source is not None
                data_manifest = await session.get(SAGDataSourceManifest, self._data_source_id)
                if data_manifest is None:
                    data_manifest = SAGDataSourceManifest(
                        data_source_id=self._data_source_id,
                        revision=1,
                        active=False,
                        deleted_time=now,
                        created_time=now,
                        updated_time=now,
                    )
                    session.add(data_manifest)
                else:
                    data_manifest.active = False
                    data_manifest.revision = int(data_manifest.revision or 0) + 1
                    data_manifest.deleted_time = now
                    data_manifest.updated_time = now
                await session.execute(
                    update(SAGSourceManifest)
                    .where(SAGSourceManifest.data_source_id == self._data_source_id)
                    .values(status="deleting", updated_time=now)
                )
            else:
                article = (
                    await session.scalars(
                        select(Article).where(
                            Article.id == source_id,
                            Article.data_source_id == self._data_source_id,
                        )
                    )
                ).first()
                conversation = (
                    await session.scalars(
                        select(ChatConversation).where(
                            ChatConversation.id == source_id,
                            ChatConversation.data_source_id == self._data_source_id,
                        )
                    )
                ).first()
                manifest = await session.get(SAGSourceManifest, (self._data_source_id, source_id))
                existed = (
                    article is not None
                    or conversation is not None
                    or (manifest is not None and manifest.status == "ready")
                )
                source_type = (
                    manifest.source_type
                    if manifest is not None
                    else "article"
                    if article is not None
                    else "chat"
                    if conversation is not None
                    else "unknown"
                )
                if manifest is None:
                    manifest = SAGSourceManifest(
                        data_source_id=self._data_source_id,
                        source_id=source_id,
                        source_type=source_type,
                        operation_id=row.operation_id,
                        fence_scope=row.fence_scope,
                        fence_token=row.fence_token,
                        status="deleting",
                        revision=1,
                        pending_cleanup_generations=[],
                        cleanup_required=False,
                        created_time=now,
                        updated_time=now,
                    )
                    session.add(manifest)
                else:
                    manifest.operation_id = row.operation_id
                    manifest.fence_scope = row.fence_scope
                    manifest.fence_token = row.fence_token
                    manifest.status = "deleting"
                    manifest.revision = int(manifest.revision or 0) + 1
                    manifest.updated_time = now
                data_manifest = await session.get(SAGDataSourceManifest, self._data_source_id)
                if data_manifest is None:
                    session.add(
                        SAGDataSourceManifest(
                            data_source_id=self._data_source_id,
                            revision=1,
                            active=True,
                            created_time=now,
                            updated_time=now,
                        )
                    )
                else:
                    data_manifest.revision = int(data_manifest.revision or 0) + 1
                    data_manifest.updated_time = now

            work = {
                "existed": existed,
                "deleted_chunks": 0,
                "deleted_events": 0,
                "deleted_associations": 0,
                "deleted_entities": 0,
            }
            row.checkpoint = OperationCheckpoint.DELETE_HIDDEN.value
            row.work_payload = work
            _set_receipt_time(row, now)
            row.heartbeat_at = now
            row.lease_expires_at = now + timedelta(seconds=context.lease_seconds)
            result = self._public(row)
            await session.commit()
            return result

    @_coordinate_sqlite_write
    async def next_delete_batch(
        self,
        request: DeleteSourceRequest | DeleteDataSourceRequest,
        *,
        limit: int | None = None,
        execution_attempt: int | None = None,
    ) -> DeleteBatch:
        """Return one deterministic physical batch without loading the full namespace."""

        from sqlalchemy import exists, select

        from aimlab.sag.db import Entity, EventEntity, SourceChunk, SourceEvent

        batch_limit = _DELETE_BATCH_SIZE if limit is None else limit
        if not 1 <= batch_limit <= _DELETE_BATCH_SIZE:
            raise InvalidInputError(
                f"delete batch limit must be between 1 and {_DELETE_BATCH_SIZE}"
            )
        context = request.context
        source_id = getattr(request, "source_id", None)
        async with self._session_factory() as session:
            row = await self._get_scoped_operation(
                session,
                context.operation_id,
                for_update=True,
            )
            if row is None:
                raise OperationConflictError("operation does not exist")
            await self._guard_delete_execution(session, row, request, execution_attempt)
            if row.checkpoint != OperationCheckpoint.DELETE_HIDDEN.value:
                return DeleteBatch()

            event_scope = [SourceEvent.data_source_id == self._data_source_id]
            chunk_scope = [SourceChunk.data_source_id == self._data_source_id]
            if source_id is not None:
                event_scope.append(SourceEvent.source_id == source_id)
                chunk_scope.append(SourceChunk.source_id == source_id)

            associations = (
                await session.execute(
                    select(EventEntity.id, EventEntity.entity_id)
                    .join(SourceEvent, SourceEvent.id == EventEntity.event_id)
                    .where(*event_scope)
                    .order_by(EventEntity.id)
                    .limit(batch_limit)
                )
            ).all()
            association_ids = tuple(str(item.id) for item in associations)
            # Never let FK cascades retire children or associations that were
            # absent from this batch's vector and entity retirement lists.
            parent_link_ids = tuple(
                await session.scalars(
                    select(SourceEvent.id)
                    .where(*event_scope, SourceEvent.parent_id.is_not(None))
                    .order_by(SourceEvent.id)
                    .limit(batch_limit)
                )
            )
            event_ids = ()
            if not parent_link_ids:
                event_ids = tuple(
                    await session.scalars(
                        select(SourceEvent.id)
                        .where(
                            *event_scope,
                            ~exists(
                                select(EventEntity.id).where(EventEntity.event_id == SourceEvent.id)
                            ),
                        )
                        .order_by(SourceEvent.id)
                        .limit(batch_limit)
                    )
                )
            chunk_ids = tuple(
                str(item)
                for item in (
                    await session.scalars(
                        select(SourceChunk.id)
                        .where(*chunk_scope)
                        .order_by(SourceChunk.id)
                        .limit(batch_limit)
                    )
                ).all()
            )
            if source_id is not None:
                # Only associations removed by this batch can create new orphans.
                # Both vector and SQL retirement recheck surviving references.
                entity_ids = tuple(dict.fromkeys(str(item.entity_id) for item in associations))
            else:
                entity_ids = tuple(
                    await session.scalars(
                        select(Entity.id)
                        .where(
                            Entity.data_source_id == self._data_source_id,
                            ~exists(
                                select(EventEntity.id).where(EventEntity.entity_id == Entity.id)
                            ),
                        )
                        .order_by(Entity.id)
                        .limit(batch_limit)
                    )
                )
            return DeleteBatch(
                chunk_ids=chunk_ids,
                event_ids=event_ids,
                association_ids=association_ids,
                entity_ids=entity_ids,
                parent_link_ids=parent_link_ids,
            )

    @_coordinate_sqlite_write
    async def apply_delete_batch(
        self,
        request: DeleteSourceRequest | DeleteDataSourceRequest,
        batch: DeleteBatch,
        *,
        delete_entity_vectors: Callable[[tuple[str, ...]], Awaitable[None]],
        execution_attempt: int | None = None,
    ) -> OperationResult:
        """Delete a batch, retiring shared entity vectors under the admission lock."""

        from sqlalchemy import delete, exists, select

        from aimlab.sag.db import EventEntity, SourceChunk, SourceEvent

        context = request.context
        source_id = getattr(request, "source_id", None)
        delete_entity_vectors = await self._prepare_delete_entity_vectors(
            request, batch, delete_entity_vectors, execution_attempt
        )
        async with self._session_factory() as session:
            await self._lock_range_admission(session)
            row = await self._get_scoped_operation(
                session,
                context.operation_id,
                for_update=True,
            )
            if row is None:
                raise OperationConflictError("operation does not exist")
            await self._guard_delete_execution(session, row, request, execution_attempt)
            if row.checkpoint != OperationCheckpoint.DELETE_HIDDEN.value:
                return self._public(row)

            event_scope = [SourceEvent.data_source_id == self._data_source_id]
            chunk_scope = [SourceChunk.data_source_id == self._data_source_id]
            if source_id is not None:
                event_scope.append(SourceEvent.source_id == source_id)
                chunk_scope.append(SourceChunk.source_id == source_id)
            scoped_event_ids = select(SourceEvent.id).where(*event_scope)

            deleted_associations = 0
            if batch.association_ids:
                result = await session.execute(
                    delete(EventEntity).where(
                        EventEntity.id.in_(batch.association_ids),
                        EventEntity.event_id.in_(scoped_event_ids),
                    )
                )
                deleted_associations = max(int(result.rowcount or 0), 0)
            deleted_events = 0
            if batch.parent_link_ids:
                await session.execute(
                    update(SourceEvent)
                    .where(*event_scope, SourceEvent.id.in_(batch.parent_link_ids))
                    .values(parent_id=None, updated_time=SourceEvent.updated_time)
                )
            if batch.event_ids:
                child = await session.scalar(
                    select(SourceEvent.id)
                    .where(SourceEvent.parent_id.in_(batch.event_ids))
                    .limit(1)
                )
                if child is not None:
                    raise OperationConflictError("event hierarchy changed during deletion")
                result = await session.execute(
                    delete(SourceEvent).where(
                        SourceEvent.id.in_(batch.event_ids),
                        *event_scope,
                        ~exists(
                            select(EventEntity.id).where(EventEntity.event_id == SourceEvent.id)
                        ),
                    )
                )
                deleted_events = max(int(result.rowcount or 0), 0)
            deleted_chunks = 0
            if batch.chunk_ids:
                result = await session.execute(
                    delete(SourceChunk).where(
                        SourceChunk.id.in_(batch.chunk_ids),
                        *chunk_scope,
                    )
                )
                deleted_chunks = max(int(result.rowcount or 0), 0)
            deleted_entities = await self._retire_orphan_entities(
                session, batch.entity_ids, delete_entity_vectors
            )

            work = dict(row.work_payload or {})
            work["deleted_chunks"] = int(work.get("deleted_chunks") or 0) + deleted_chunks
            work["deleted_events"] = int(work.get("deleted_events") or 0) + deleted_events
            work["deleted_associations"] = (
                int(work.get("deleted_associations") or 0) + deleted_associations
            )
            work["deleted_entities"] = int(work.get("deleted_entities") or 0) + deleted_entities
            now = await database_utcnow(session)
            row.work_payload = work
            _set_receipt_time(row, now)
            row.heartbeat_at = now
            row.lease_expires_at = now + timedelta(seconds=context.lease_seconds)
            result = self._public(row)
            await session.commit()
            return result

    async def _prepare_delete_entity_vectors(
        self,
        request: Any,
        batch: DeleteBatch,
        delete_vectors: Callable[[tuple[str, ...]], Awaitable[None]],
        execution_attempt: int | None,
    ) -> Callable[[tuple[str, ...]], Awaitable[None]]:
        """Retire SQLite vectors before the relation transaction, under its file guard."""
        from aimlab.sag.db import EventEntity, SourceEvent

        async with self._session_factory() as session:
            if session.get_bind().dialect.name != "sqlite":
                return delete_vectors
            row = await self._get_scoped_operation(
                session, request.context.operation_id, for_update=True
            )
            if row is None:
                raise OperationConflictError("operation does not exist")
            await self._guard_delete_execution(session, row, request, execution_attempt)
            if row.checkpoint != OperationCheckpoint.DELETE_HIDDEN.value:
                return delete_vectors
            event_scope = [SourceEvent.data_source_id == self._data_source_id]
            source_id = getattr(request, "source_id", None)
            if source_id is not None:
                event_scope.append(SourceEvent.source_id == source_id)
            retiring_associations = tuple(
                await session.scalars(
                    select(EventEntity.id).where(
                        EventEntity.id.in_(batch.association_ids),
                        EventEntity.event_id.in_(select(SourceEvent.id).where(*event_scope)),
                    )
                )
            )
            await session.commit()
        return await self.prepare_entity_vector_retirement(
            batch.entity_ids, retiring_associations, delete_vectors
        )

    async def prepare_entity_vector_retirement(
        self,
        entity_ids: tuple[str, ...],
        retiring_associations: tuple[str, ...],
        delete_vectors: Callable[[tuple[str, ...]], Awaitable[None]],
    ) -> Callable[[tuple[str, ...]], Awaitable[None]]:
        """Keep vector-first rollback semantics without a long SQLite transaction.

        The caller retains write_coordination through vector I/O and relation
        retirement, so another input cannot add a shared reference between them.
        PostgreSQL keeps the original transactional retirement callback.
        """
        from sqlalchemy import exists

        from aimlab.sag.db import Entity, EventEntity

        async with self._session_factory() as session:
            if session.get_bind().dialect.name != "sqlite":
                return delete_vectors
            orphan_ids = tuple(
                await session.scalars(
                    select(Entity.id).where(
                        Entity.data_source_id == self._data_source_id,
                        Entity.id.in_(entity_ids),
                        ~exists(
                            select(EventEntity.id).where(
                                EventEntity.entity_id == Entity.id,
                                EventEntity.id.not_in(retiring_associations),
                            )
                        ),
                    )
                )
            )
        if orphan_ids:
            await self._drain_entity_vector_delete(orphan_ids, delete_vectors)

        async def already_retired(ids: tuple[str, ...]) -> None:
            if not set(ids).issubset(orphan_ids):
                raise OperationConflictError("shared entity retirement changed inside write guard")

        return already_retired

    async def _retire_orphan_entities(
        self,
        session: Any,
        entity_ids: tuple[str, ...],
        delete_vectors: Callable[[tuple[str, ...]], Awaitable[None]],
    ) -> int:
        """Recheck shared references while the caller holds range admission.

        Relation writers take the same lock, so no new reference can commit
        between this check and vector/SQL retirement. A vector failure rolls
        back the SQL transaction and the existing cleanup operation retries.
        """
        from sqlalchemy import delete, exists

        from aimlab.sag.db import Entity, EventEntity

        if not entity_ids:
            return 0
        orphan_ids = tuple(
            await session.scalars(
                select(Entity.id).where(
                    Entity.data_source_id == self._data_source_id,
                    Entity.id.in_(entity_ids),
                    ~exists(select(EventEntity.id).where(EventEntity.entity_id == Entity.id)),
                )
            )
        )
        if not orphan_ids:
            return 0
        await self._drain_entity_vector_delete(orphan_ids, delete_vectors)
        result = await session.execute(delete(Entity).where(Entity.id.in_(orphan_ids)))
        return max(int(result.rowcount or 0), 0)

    @staticmethod
    async def _drain_entity_vector_delete(
        orphan_ids: tuple[str, ...],
        delete_vectors: Callable[[tuple[str, ...]], Awaitable[None]],
    ) -> None:
        # Keep the range lock until the physical delete finishes. Rolling back
        # sooner would let another input reuse an entity about to be erased.
        await finish_on_cancel(delete_vectors(orphan_ids))

    @_coordinate_sqlite_write
    async def mark_delete_vectors_complete(
        self,
        request: DeleteSourceRequest | DeleteDataSourceRequest,
        *,
        execution_attempt: int | None = None,
    ) -> OperationResult:
        context = request.context
        async with self._session_factory() as session:
            row = await self._get_scoped_operation(
                session,
                context.operation_id,
                for_update=True,
            )
            if row is None:
                raise OperationConflictError("operation does not exist")
            await self._guard_delete_execution(session, row, request, execution_attempt)
            if row.checkpoint == OperationCheckpoint.DELETE_HIDDEN.value:
                now = await database_utcnow(session)
                row.checkpoint = OperationCheckpoint.VECTORS_DELETED.value
                _set_receipt_time(row, now)
                row.heartbeat_at = now
                row.lease_expires_at = now + timedelta(seconds=context.lease_seconds)
            result = self._public(row)
            await session.commit()
            return result

    @_coordinate_sqlite_write
    async def delete_relations(
        self,
        request: DeleteSourceRequest | DeleteDataSourceRequest,
        *,
        execution_attempt: int | None = None,
    ) -> OperationResult:
        """Delete parent relations after all bounded vector/child batches are gone."""
        from sqlalchemy import delete, select

        from aimlab.sag.db import (
            Article,
            ArticleSection,
            ChatConversation,
            ChatMessage,
            DataSource,
            Entity,
            EntityType,
            KBDocument,
        )

        context = request.context
        async with self._session_factory() as session:
            if context.isolation is None and isinstance(request, DeleteDataSourceRequest):
                # Default admission also locks range before ledger. Match that
                # order before deleting the range, including lease-expiry races.
                await self._lock_range_admission(session)
            row = await self._get_scoped_operation(
                session,
                context.operation_id,
                for_update=True,
            )
            if row is None:
                raise OperationConflictError("operation does not exist")
            await self._guard_delete_execution(session, row, request, execution_attempt)
            if row.checkpoint == OperationCheckpoint.RELATIONS_DELETED.value:
                return self._public(row)
            if row.checkpoint != OperationCheckpoint.VECTORS_DELETED.value:
                raise OperationConflictError("delete relation stage is out of order")
            work = dict(row.work_payload or {})

            if isinstance(request, DeleteSourceRequest):
                source_id = request.source_id
                article_exists = await session.scalar(
                    select(Article.id).where(
                        Article.id == source_id,
                        Article.data_source_id == self._data_source_id,
                    )
                )
                conversation_exists = await session.scalar(
                    select(ChatConversation.id).where(
                        ChatConversation.id == source_id,
                        ChatConversation.data_source_id == self._data_source_id,
                    )
                )
                if article_exists is not None:
                    await session.execute(
                        delete(ArticleSection).where(ArticleSection.article_id == source_id)
                    )
                    await session.execute(
                        delete(Article).where(
                            Article.id == source_id,
                            Article.data_source_id == self._data_source_id,
                        )
                    )
                if conversation_exists is not None:
                    await session.execute(
                        delete(ChatMessage).where(ChatMessage.conversation_id == source_id)
                    )
                    await session.execute(
                        delete(ChatConversation).where(
                            ChatConversation.id == source_id,
                            ChatConversation.data_source_id == self._data_source_id,
                        )
                    )
            else:
                await session.execute(
                    delete(Entity).where(Entity.data_source_id == self._data_source_id)
                )
                await session.execute(
                    delete(EntityType).where(EntityType.data_source_id == self._data_source_id)
                )
                await session.execute(
                    delete(KBDocument).where(KBDocument.data_source_id == self._data_source_id)
                )
                await session.execute(
                    delete(Article).where(Article.data_source_id == self._data_source_id)
                )
                await session.execute(
                    delete(ChatConversation).where(
                        ChatConversation.data_source_id == self._data_source_id
                    )
                )
                await session.execute(
                    delete(DataSource).where(DataSource.id == self._data_source_id)
                )

            now = await database_utcnow(session)
            row.checkpoint = OperationCheckpoint.RELATIONS_DELETED.value
            row.work_payload = work
            _set_receipt_time(row, now)
            row.heartbeat_at = now
            row.lease_expires_at = now + timedelta(seconds=context.lease_seconds)
            result = self._public(row)
            await session.commit()
            return result

    @_coordinate_sqlite_write
    async def complete_delete(
        self,
        request: DeleteSourceRequest | DeleteDataSourceRequest,
        *,
        execution_attempt: int | None = None,
    ) -> OperationResult:
        context = request.context
        async with self._session_factory() as session:
            row = await self._get_scoped_operation(
                session,
                context.operation_id,
                for_update=True,
            )
            if row is None:
                raise OperationConflictError("operation does not exist")
            await self._guard_delete_execution(session, row, request, execution_attempt)
            if row.checkpoint != OperationCheckpoint.RELATIONS_DELETED.value:
                raise OperationConflictError("delete completion is out of order")
            work = dict(row.work_payload or {})
            now = await database_utcnow(session)
            if isinstance(request, DeleteSourceRequest):
                manifest = await session.get(
                    SAGSourceManifest,
                    (self._data_source_id, request.source_id),
                )
                if manifest is not None:
                    manifest.status = "deleted"
                    manifest.active_generation_id = None
                    manifest.pending_cleanup_generations = []
                    manifest.cleanup_required = False
                    manifest.cleanup_error = None
                    manifest.deleted_time = now
                    manifest.updated_time = now
            else:
                await session.execute(
                    update(SAGSourceManifest)
                    .where(SAGSourceManifest.data_source_id == self._data_source_id)
                    .values(
                        status="deleted",
                        active_generation_id=None,
                        pending_cleanup_generations=[],
                        cleanup_required=False,
                        cleanup_error=None,
                        deleted_time=now,
                        updated_time=now,
                    )
                )

            result_payload = {
                "target": ("source" if isinstance(request, DeleteSourceRequest) else "data_source"),
                "existed": bool(work.get("existed")),
                "deleted_chunks": int(work.get("deleted_chunks") or 0),
                "deleted_events": int(work.get("deleted_events") or 0),
                "deleted_entities": int(work.get("deleted_entities") or 0),
            }
            row.status = OperationStatus.SUCCEEDED.value
            row.checkpoint = OperationCheckpoint.READY.value
            row.result_payload = result_payload
            row.request_payload = _terminal_request_payload(row)
            row.work_payload = None
            row.retryable = None
            row.error_code = None
            row.error_message = None
            row.owner_id = None
            row.heartbeat_at = now
            row.lease_expires_at = None
            _set_receipt_time(row, now)
            result = self._public(row)
            await session.commit()
            return result

    @_coordinate_sqlite_write
    async def fail(
        self,
        operation_id: str,
        *,
        code: str,
        message: str,
        retryable: bool,
        owner_id: str | None = None,
        execution_attempt: int | None = None,
    ) -> OperationResult:
        async with self._session_factory() as session:
            row = await self._get_scoped_operation(session, operation_id, for_update=True)
            if row is None:
                raise OperationConflictError("operation does not exist")
            if row.status != OperationStatus.RUNNING.value:
                # A takeover or expiry can have already retired this attempt.
                return self._public(row)
            if execution_attempt is None or owner_id is None:
                raise OperationConflictError("failure requires an owner and execution attempt")
            if row.attempts != execution_attempt:
                raise ResourceBusyError("operation execution attempt has changed")
            if row.owner_id != owner_id:
                raise ResourceBusyError("operation execution lease is owned by another worker")
            now = await database_utcnow(session)
            values = {
                "status": OperationStatus.FAILED.value,
                "error_code": code,
                "error_message": message[:20_000],
                "retryable": retryable,
                "cleanup_error": None,
                "owner_id": None,
                "heartbeat_at": now,
                "lease_expires_at": None,
                "updated_time": now,
            }
            if (row.work_payload or {}).get("extraction_progress"):
                work = dict(row.work_payload or {})
                progress = dict(work["extraction_progress"])
                progress["token_usage"] = {**progress["token_usage"], "complete": False}
                work["extraction_progress"] = progress
                values["work_payload"] = work
                values["result_payload"] = {
                    "extraction_progress": extraction_progress_summary(progress, row.operation_id)
                }
            if not retryable:
                values["request_payload"] = _terminal_request_payload(row)
                if row.operation_type != OperationType.PROCESS_SOURCE.value:
                    values["work_payload"] = None
                    values["cleanup_completed_at"] = now
            written = await session.execute(
                update(SAGOperation)
                .where(
                    SAGOperation.operation_id == row.operation_id,
                    SAGOperation.data_source_id == self._data_source_id,
                    SAGOperation.status == OperationStatus.RUNNING.value,
                    SAGOperation.attempts == execution_attempt,
                    SAGOperation.owner_id == owner_id,
                )
                .values(**values)
            )
            if written.rowcount != 1:
                raise ResourceBusyError("failure execution attempt changed")
            result = self._public(row)
            await session.commit()
            return result

    async def _superseded(self, session: Any, row: SAGOperation) -> bool:
        # Earlier releases could leave a receipt accepted, running or retryable
        # after a later fence or range deletion made replay impossible.
        if row.status == OperationStatus.SUCCEEDED.value or (
            row.status == OperationStatus.FAILED.value and not row.retryable
        ):
            return False
        advanced = and_(
            SAGFence.fence_scope == row.fence_scope, SAGFence.fence_token > row.fence_token
        )
        guard = (row.request_payload or {}).get(_INPUT_GUARD)
        if guard is not None:
            advanced = or_(
                advanced,
                and_(
                    SAGFence.fence_scope == _isolation_scope("delete-epoch", self._data_source_id),
                    SAGFence.fence_token > guard["delete_epoch"],
                ),
            )
        token = await session.scalar(select(SAGFence.fence_token).where(advanced).limit(1))
        return token is not None

    async def get(self, operation_id: str, *, expire_stale: bool = True) -> OperationResult | None:
        async with self._session_factory() as session:
            row = await self._get_scoped_operation(session, operation_id)
            if row is None:
                return None
            now = await database_utcnow(session)
            expired = (
                row.status == OperationStatus.RUNNING.value
                and row.lease_expires_at is not None
                and row.lease_expires_at <= now
            )
            if not expire_stale or (not expired and not await self._superseded(session, row)):
                return self._public(row)
        return await self._expire_stale_operation(operation_id)

    @_coordinate_sqlite_write
    async def _expire_stale_operation(self, operation_id: str) -> OperationResult | None:
        async with self._session_factory() as session:
            row = await self._get_scoped_operation(session, operation_id, for_update=True)
            if row is None:
                return None
            now = await database_utcnow(session)
            superseded = await self._superseded(session, row)
            if superseded or (
                row.status == OperationStatus.RUNNING.value
                and row.lease_expires_at is not None
                and row.lease_expires_at <= now
            ):
                row.status = OperationStatus.FAILED.value
                row.error_code = "stale_fence" if superseded else "execution_failed"
                row.error_message = (
                    "operation was superseded by a later fence"
                    if superseded
                    else "execution lease expired; exact replay is required"
                )
                row.retryable = not superseded
                row.owner_id = None
                row.lease_expires_at = None
                _set_receipt_time(row, now)
                result = self._public(row)
                await session.commit()
                return result
            return self._public(row)

    async def execution(self, operation_id: str) -> OperationExecution | None:
        async with self._session_factory() as session:
            row = await self._get_scoped_operation(session, operation_id)
            return self._execution(row) if row is not None else None

    async def _assert_fence(
        self, session: Any, row: SAGOperation, *, lock: bool = False, lock_input: bool = True
    ) -> None:
        if row.data_source_id != self._data_source_id:
            raise OperationConflictError("operation does not belong to this data source")
        guard = (row.request_payload or {}).get(_INPUT_GUARD)
        if guard is not None:
            parent_query = select(SAGFence).where(
                SAGFence.fence_scope == _isolation_scope("delete-epoch", self._data_source_id)
            )
            if lock_input:
                parent_query = parent_query.with_for_update()
            parent = (await session.scalars(parent_query)).first()
            if parent is None or parent.fence_token != guard["delete_epoch"]:
                raise StaleFenceError("operation predates the storage range deletion epoch")
            lock = lock_input
        if lock:
            fence = (
                await session.scalars(
                    select(SAGFence)
                    .where(SAGFence.fence_scope == row.fence_scope)
                    .with_for_update()
                )
            ).first()
        else:
            fence = await session.get(SAGFence, row.fence_scope)
        if fence is None:
            raise StaleFenceError("operation fence no longer exists")
        if fence.fence_token > row.fence_token:
            raise StaleFenceError(
                f"operation fence is stale; current={fence.fence_token} operation={row.fence_token}"
            )
        if fence.fence_token != row.fence_token or fence.operation_id != row.operation_id:
            raise OperationConflictError("operation does not own its fence token")

    async def _assert_owner_and_fence(
        self, session: Any, row: SAGOperation, owner_id: str, *, lock_input: bool = True
    ) -> None:
        await self._assert_fence(session, row, lock_input=lock_input)
        if row.status != OperationStatus.RUNNING.value or row.owner_id != owner_id:
            raise ResourceBusyError("operation execution lease is not owned by this worker")
        if row.lease_expires_at is not None and row.lease_expires_at <= await database_utcnow(
            session
        ):
            raise ResourceBusyError("operation execution lease expired")

    def _execution(self, row: SAGOperation) -> OperationExecution:
        return OperationExecution(
            state=self._public(row),
            request_payload=dict(row.request_payload or {}),
            work_payload=dict(row.work_payload or {}),
            owner_id=row.owner_id,
            lease_expires_at=_aware(row.lease_expires_at) if row.lease_expires_at else None,
        )

    def _public(self, row: SAGOperation) -> OperationResult:
        if row.data_source_id != self._data_source_id:
            raise OperationConflictError("operation does not belong to this data source")
        return OperationResult(
            operation_id=row.operation_id,
            idempotency_key=row.idempotency_key,
            request_digest=row.request_digest,
            operation_type=OperationType(row.operation_type),
            data_source_id=row.data_source_id,
            source_id=row.source_id,
            status=OperationStatus(row.status),
            checkpoint=OperationCheckpoint(row.checkpoint),
            fence_scope=row.fence_scope,
            fence_token=row.fence_token,
            generation_id=row.generation_id,
            retryable=row.retryable,
            failure_code=row.error_code,
            failure_message=row.error_message,
            superseded_by=(row.result_payload or {}).get("superseded_by"),
            cleanup_pending=bool(
                row.operation_type == OperationType.PROCESS_SOURCE.value
                and row.status == OperationStatus.FAILED.value
                and row.retryable is False
                and row.cleanup_completed_at is None
            ),
            cleanup_error=row.cleanup_error,
            result=(
                dict(row.result_payload)
                if row.status == OperationStatus.SUCCEEDED.value and row.result_payload is not None
                else None
            ),
            extraction_progress=(
                extraction_progress_summary(
                    row.work_payload["extraction_progress"], row.operation_id
                )
                if row.work_payload and row.work_payload.get("extraction_progress")
                else (row.result_payload or {}).get("extraction_progress")
            ),
            attempts=int(row.attempts or 0),
            created_at=_aware(row.created_time),
            updated_at=_aware(row.updated_time),
        )


__all__ = ["OperationExecution", "OperationStore"]
