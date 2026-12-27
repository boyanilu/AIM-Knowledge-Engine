"""Two ordinary inputs in a fixed storage range: pause A, finish B, resume A.

Set SAG_STORAGE_MODE=normal and the standard model/embedding environment variables,
then run: python packages/sag/examples/08_input_isolation.py
"""

from __future__ import annotations

import asyncio
from hashlib import sha256
from uuid import uuid4

from aimlab.sag import DataEngine, EngineConfig
from aimlab.sag.operations import OperationContext, ProcessSourceRequest
from aimlab.sag.pipeline import (
    CancellationToken,
    ChunkOptions,
    ExtractionOptions,
    SourceDescriptor,
    StageEventType,
    StageName,
    TextSource,
)


def request(data_source_id: str, name: str) -> ProcessSourceRequest:
    text = "\n\n".join(
        f"# {name} project {i}\nAcme completed project {i}'s database migration. "
        + "The engineers verified the test records and approved the release. " * 12
        for i in range(12)
    )
    operation_id = str(uuid4())
    return ProcessSourceRequest(
        context=OperationContext(
            operation_id=operation_id,
            idempotency_key=operation_id,
            request_digest=sha256(text.encode()).hexdigest(),
            fence_scope=data_source_id,
            fence_token=1,
            owner_id="example-worker",
            isolation="input",
        ),
        source=TextSource(
            text=text,
            descriptor=SourceDescriptor(
                data_source_id=data_source_id,
                source_id=str(uuid4()),
                source_type="text",
                title=name,
            ),
        ),
        chunk_options=ChunkOptions(strategy="heading_strict", max_tokens=128),
        extraction_options=ExtractionOptions(
            contract="minimal",
            enable_article_summary=False,
            enable_parent_summary=False,
            execution={"max_concurrency": 1},
        ),
    )


async def demonstrate(config: EngineConfig, data_source_id: str = "ordinary-inputs"):
    a = request(data_source_id, "A")
    b = request(data_source_id, "B")
    token = CancellationToken()

    async def progress(event):
        if (
            event.stage == StageName.EXTRACT
            and event.type == StageEventType.PROGRESS
            and event.completed
        ):
            token.cancel()

    async with DataEngine(config, data_source_id=data_source_id) as engine:
        try:
            await engine.process_source(a, observer=progress, cancellation=token)
        except asyncio.CancelledError:
            pass
        paused_a = await engine.get_operation_status(a.context.operation_id)
        completed_b = await engine.process_source(b)
        completed_a = await engine.process_source(a, cancellation=CancellationToken())
        return paused_a, completed_b, completed_a


async def main():
    paused_a, completed_b, completed_a = await demonstrate(EngineConfig.from_env())
    print("A after pause:", paused_a.status, paused_a.extraction_progress)
    print("B:", completed_b.status)
    print("A after resume:", completed_a.status)


if __name__ == "__main__":
    asyncio.run(main())
