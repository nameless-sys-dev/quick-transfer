import modal

app = modal.App("quick-transfer")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(
        "fastapi>=0.115.6",
        "anyio>=4.4",
        "argon2-cffi>=23.1",
    )
)

volume = modal.Volume.from_name(
    "quick-transfer-data",
    create_if_missing=True,
)

MAX_FILE_BYTES = 2 * 1024**3      # 2 GiB per file; adjust as needed
IO_BLOCK = 4 * 1024**2            # 4 MiB application I/O buffers
MAX_NVME_CACHE_BYTES = 16 * 1024**3  # 16 GiB local ephemeral NVMe read cache


@app.function(
    image=image,
    volumes={"/data": volume},
    cpu=4,
    memory=4096,
    timeout=3600,
    max_containers=1,  # Single storage writer with in-memory + NVMe cache
    scaledown_window=300,
)
@modal.concurrent(max_inputs=64)
@modal.asgi_app()
def web():
    import asyncio
    from collections import OrderedDict
    import json
    import os
    from pathlib import Path
    import secrets
    import shutil
    from typing import Annotated

    import anyio
    from argon2 import PasswordHasher
    from argon2.exceptions import VerifyMismatchError
    from fastapi import (
        FastAPI,
        Header,
        HTTPException,
        Path as APIPath,
        Query,
        Request,
        Response,
    )
    from fastapi.responses import StreamingResponse
    from pydantic import BaseModel

    # Increase default worker threads for concurrent file I/O and hashing.
    anyio.to_thread.current_default_thread_limiter().total_tokens = 64

    api = FastAPI(
        title="Quick Transfer",
        version="1.1.0",
        description=(
            "Public file uploads and downloads. An optional password protects "
            "deletion only. Upload bodies are raw bytes, not multipart/form-data."
        ),
    )

    root = Path("/data/files")
    root.mkdir(parents=True, exist_ok=True)

    # Local ephemeral NVMe directories for fast staging and hot-file reads.
    tmp_root = Path("/tmp/quick-transfer")
    staging_root = tmp_root / "staging"
    cache_root = tmp_root / "cache"
    staging_root.mkdir(parents=True, exist_ok=True)
    cache_root.mkdir(parents=True, exist_ok=True)

    # Only short metadata operations and durable publication/deletion use this
    # lock. Upload/download byte transfers run concurrently outside it.
    gate = asyncio.Lock()
    readers: dict[str, int] = {}
    meta_cache: dict[str, dict] = {}

    # LRU index of cached files on local NVMe: file_id -> size_bytes
    nvme_cache: OrderedDict[str, int] = OrderedDict()
    nvme_cache_bytes = 0

    # PasswordHasher uses salted Argon2id by default.
    hasher = PasswordHasher(
        time_cost=3,
        memory_cost=65536,  # 64 MiB per password operation
        parallelism=1,
    )
    hash_slots = asyncio.Semaphore(4)

    FileID = Annotated[
        str,
        APIPath(pattern=r"^[0-9a-f]{32}$"),
    ]
    DeletePassword = Annotated[
        str | None,
        Header(
            alias="X-Delete-Password",
            min_length=1,
            max_length=1024,
            description="Optional on upload; required to delete a protected file.",
        ),
    ]

    class UploadResult(BaseModel):
        id: str
        filename: str
        size_bytes: int
        delete_protected: bool
        download_url: str

    def evict_nvme_if_needed(incoming_bytes: int) -> None:
        nonlocal nvme_cache_bytes
        while nvme_cache and nvme_cache_bytes + incoming_bytes > MAX_NVME_CACHE_BYTES:
            old_id, old_size = nvme_cache.popitem(last=False)
            nvme_cache_bytes = max(0, nvme_cache_bytes - old_size)
            try:
                (cache_root / old_id).unlink(missing_ok=True)
            except OSError:
                pass

    def register_nvme_cache(file_id: str, size_bytes: int) -> None:
        nonlocal nvme_cache_bytes
        if size_bytes > MAX_NVME_CACHE_BYTES:
            (cache_root / file_id).unlink(missing_ok=True)
            return
        if file_id in nvme_cache:
            nvme_cache_bytes -= nvme_cache.pop(file_id)
        evict_nvme_if_needed(size_bytes)
        nvme_cache[file_id] = size_bytes
        nvme_cache_bytes += size_bytes

    def remove_nvme_cache(file_id: str) -> None:
        nonlocal nvme_cache_bytes
        old_size = nvme_cache.pop(file_id, 0)
        nvme_cache_bytes = max(0, nvme_cache_bytes - old_size)
        try:
            (cache_root / file_id).unlink(missing_ok=True)
        except OSError:
            pass

    def resolve_read_path(file_id: str) -> Path:
        cached = cache_root / file_id
        if file_id in nvme_cache and cached.is_file():
            nvme_cache.move_to_end(file_id)
            return cached
        return root / file_id / "data"

    def read_meta_sync(file_id: str) -> dict:
        cached = meta_cache.get(file_id)
        if cached is not None:
            return cached
        try:
            meta = json.loads(
                (root / file_id / "meta.json").read_text(encoding="utf-8")
            )
            meta_cache[file_id] = meta
            return meta
        except FileNotFoundError:
            raise HTTPException(404, "File not found") from None

    def parse_byte_range(range_header: str, file_size: int) -> tuple[int, int]:
        if not range_header.startswith("bytes="):
            raise HTTPException(400, "Invalid Range header")
        spec = range_header[6:].strip()
        if "," in spec or "-" not in spec:
            raise HTTPException(400, "Multiple or invalid byte ranges")

        start_s, end_s = spec.split("-", 1)
        if not start_s and not end_s:
            raise HTTPException(400, "Invalid Range header")

        try:
            if not start_s:
                suffix = int(end_s)
                if suffix <= 0:
                    raise HTTPException(400, "Invalid suffix range")
                if file_size == 0:
                    raise HTTPException(
                        416,
                        "Requested range not satisfiable",
                        headers={"Content-Range": "bytes */0"},
                    )
                start = max(0, file_size - suffix)
                end = file_size - 1
            else:
                start = int(start_s)
                end = int(end_s) if end_s else file_size - 1
        except ValueError:
            raise HTTPException(400, "Invalid Range bounds") from None

        if start < 0 or end < start or start >= file_size:
            raise HTTPException(
                416,
                "Requested range not satisfiable",
                headers={"Content-Range": f"bytes */{file_size}"},
            )

        end = min(end, file_size - 1)
        return start, end

    async def pipelined_file_stream(
        path: Path,
        start: int,
        length: int,
        cache_target: Path | None = None,
    ):
        """Read ahead on a worker thread while streaming chunks over the network."""
        queue: asyncio.Queue[bytes | BaseException | None] = asyncio.Queue(maxsize=4)
        cancel_event = asyncio.Event()

        def reader_worker(loop: asyncio.AbstractEventLoop) -> None:
            cache_tmp: Path | None = None
            cache_fp = None
            try:
                if cache_target is not None:
                    cache_tmp = cache_target.with_name(
                        f".cache-{cache_target.name}-{secrets.token_hex(4)}"
                    )
                    cache_fp = open(cache_tmp, "wb", buffering=IO_BLOCK)

                with open(path, "rb", buffering=IO_BLOCK) as fp:
                    if start:
                        fp.seek(start)
                    remaining = length
                    while remaining > 0:
                        if cancel_event.is_set():
                            return
                        chunk = fp.read(min(IO_BLOCK, remaining))
                        if not chunk:
                            raise IOError("Unexpected EOF while reading file")
                        remaining -= len(chunk)
                        if cache_fp is not None:
                            cache_fp.write(chunk)
                        fut = asyncio.run_coroutine_threadsafe(
                            queue.put(chunk), loop
                        )
                        fut.result()

                if cache_fp is not None and cache_tmp is not None:
                    cache_fp.close()
                    cache_fp = None
                    os.replace(cache_tmp, cache_target)
                    cache_tmp = None

                asyncio.run_coroutine_threadsafe(queue.put(None), loop).result()
            except BaseException as exc:
                try:
                    asyncio.run_coroutine_threadsafe(queue.put(exc), loop).result()
                except BaseException:
                    pass
            finally:
                if cache_fp is not None:
                    try:
                        cache_fp.close()
                    except OSError:
                        pass
                if cache_tmp is not None:
                    try:
                        cache_tmp.unlink(missing_ok=True)
                    except OSError:
                        pass

        loop = asyncio.get_running_loop()
        reader_task = asyncio.create_task(
            anyio.to_thread.run_sync(reader_worker, loop)
        )

        try:
            while True:
                item = await queue.get()
                if item is None:
                    break
                if isinstance(item, BaseException):
                    raise item
                yield item
        finally:
            cancel_event.set()
            # Drain one item if worker is blocked on queue.put
            while not queue.empty():
                try:
                    queue.get_nowait()
                except asyncio.QueueEmpty:
                    break
            await asyncio.shield(reader_task)

    class PipelinedDownloadResponse(StreamingResponse):
        def __init__(self, file_id: str, **kwargs):
            super().__init__(**kwargs)
            self.file_id = file_id

        async def __call__(self, scope, receive, send):
            try:
                await super().__call__(scope, receive, send)
            finally:
                with anyio.CancelScope(shield=True):
                    async with gate:
                        readers[self.file_id] -= 1
                        if readers[self.file_id] == 0:
                            del readers[self.file_id]

    def write_buffer_sync(fd: int, data: bytes) -> None:
        view = memoryview(data)
        total = 0
        while total < len(view):
            total += os.write(fd, view[total:])

    @api.post(
        "/files",
        status_code=201,
        response_model=UploadResult,
        responses={
            400: {"description": "Invalid or mismatched Content-Length"},
            413: {"description": "File exceeds the configured size limit"},
            415: {"description": "Use Content-Type: application/octet-stream"},
        },
        openapi_extra={
            "requestBody": {
                "required": True,
                "content": {
                    "application/octet-stream": {
                        "schema": {"type": "string", "format": "binary"}
                    }
                },
            }
        },
    )
    async def upload(
        request: Request,
        response: Response,
        filename: Annotated[
            str,
            Query(
                min_length=1,
                max_length=255,
                pattern=r"^[^/\\\x00-\x1f\x7f]+$",
                description="Download filename, without directory components.",
            ),
        ],
        delete_password: DeletePassword = None,
    ):
        media_type = (
            request.headers.get("content-type", "")
            .split(";", 1)[0]
            .strip()
            .lower()
        )
        if media_type != "application/octet-stream":
            raise HTTPException(415, "Send raw bytes as application/octet-stream")

        declared_length = None
        length_header = request.headers.get("content-length")
        if length_header is not None:
            try:
                declared_length = int(length_header)
            except ValueError:
                raise HTTPException(400, "Invalid Content-Length") from None
            if declared_length < 0:
                raise HTTPException(400, "Invalid Content-Length")
            if declared_length > MAX_FILE_BYTES:
                raise HTTPException(413, "File too large")

        delete_hash = None
        if delete_password is not None:
            async with hash_slots:
                delete_hash = await anyio.to_thread.run_sync(
                    hasher.hash, delete_password
                )

        file_id = secrets.token_hex(16)
        local_stage_file = staging_root / f"{file_id}.bin"
        vol_staging = root / f".incoming-{file_id}"
        destination = root / file_id
        size = 0
        fd: int | None = None

        try:
            # Stage incoming stream on local NVMe to avoid per-chunk FUSE latency.
            fd = await anyio.to_thread.run_sync(
                os.open,
                local_stage_file,
                os.O_CREAT | os.O_WRONLY | os.O_TRUNC,
                0o600,
            )

            buffer = bytearray()
            async for chunk in request.stream():
                size += len(chunk)
                if size > MAX_FILE_BYTES:
                    raise HTTPException(413, "File too large")

                buffer.extend(chunk)
                if len(buffer) >= IO_BLOCK:
                    payload = bytes(buffer)
                    buffer.clear()
                    await anyio.to_thread.run_sync(write_buffer_sync, fd, payload)

            if buffer:
                payload = bytes(buffer)
                buffer.clear()
                await anyio.to_thread.run_sync(write_buffer_sync, fd, payload)

            await anyio.to_thread.run_sync(os.close, fd)
            fd = None

            if declared_length is not None and declared_length != size:
                raise HTTPException(400, "Content-Length does not match body")

            meta = {
                "filename": filename,
                "size_bytes": size,
                "delete_hash": delete_hash,
            }

            def stage_to_volume_sync() -> None:
                vol_staging.mkdir()
                # shutil.copyfile uses kernel-space sendfile on Linux.
                shutil.copyfile(local_stage_file, vol_staging / "data")
                (vol_staging / "meta.json").write_text(
                    json.dumps(meta),
                    encoding="utf-8",
                )

            await anyio.to_thread.run_sync(stage_to_volume_sync)

            # Publish atomically, promote staged file to NVMe read cache, and commit.
            with anyio.CancelScope(shield=True):
                async with gate:
                    await anyio.to_thread.run_sync(
                        os.replace, vol_staging, destination
                    )
                    meta_cache[file_id] = meta
                    if size <= MAX_NVME_CACHE_BYTES:
                        await anyio.to_thread.run_sync(
                            os.replace, local_stage_file, cache_root / file_id
                        )
                        register_nvme_cache(file_id, size)
                    await volume.commit.aio()

        except BaseException:
            with anyio.CancelScope(shield=True):
                if fd is not None:
                    try:
                        await anyio.to_thread.run_sync(os.close, fd)
                    except OSError:
                        pass
                await anyio.to_thread.run_sync(
                    shutil.rmtree, vol_staging, True
                )
            raise
        finally:
            with anyio.CancelScope(shield=True):
                await anyio.to_thread.run_sync(
                    local_stage_file.unlink, True
                )

        url = str(request.url_for("download_file", file_id=file_id))
        response.headers["Location"] = url
        response.headers["Cache-Control"] = "no-store"

        return {
            "id": file_id,
            "filename": filename,
            "size_bytes": size,
            "delete_protected": delete_hash is not None,
            "download_url": url,
        }

    @api.head(
        "/files/{file_id}",
        name="head_file",
        response_class=Response,
        responses={404: {"description": "File not found"}},
    )
    @api.get(
        "/files/{file_id}",
        name="download_file",
        responses={
            200: {
                "content": {
                    "application/octet-stream": {
                        "schema": {"type": "string", "format": "binary"}
                    }
                }
            },
            206: {"description": "Partial content for a byte-range request"},
            400: {"description": "Malformed Range header"},
            404: {"description": "File not found"},
            416: {"description": "Requested range is not satisfiable"},
        },
    )
    async def download(
        request: Request,
        file_id: FileID,
        range_header: Annotated[
            str | None,
            Header(alias="Range", description="Example: bytes=0-1048575"),
        ] = None,
    ):
        async with gate:
            meta = await anyio.to_thread.run_sync(read_meta_sync, file_id)
            file_size: int = meta["size_bytes"]
            source_path = resolve_read_path(file_id)

            # Populate local NVMe cache on full-file cold reads from Volume.
            populate_cache_path: Path | None = None
            if (
                request.method == "GET"
                and range_header is None
                and source_path.parent != cache_root
                and file_size <= MAX_NVME_CACHE_BYTES
            ):
                populate_cache_path = cache_root / file_id

            if range_header is not None:
                start, end = parse_byte_range(range_header, file_size)
                length = end - start + 1
                status_code = 206
            else:
                start = 0
                end = max(0, file_size - 1)
                length = file_size
                status_code = 200

            safe_name = meta["filename"].replace('"', "_")
            headers = {
                "Accept-Ranges": "bytes",
                "Content-Length": str(length),
                "Content-Disposition": f'attachment; filename="{safe_name}"',
                "Cache-Control": "no-store",
                "X-Content-Type-Options": "nosniff",
            }
            if status_code == 206:
                headers["Content-Range"] = f"bytes {start}-{end}/{file_size}"

            if request.method == "HEAD":
                return Response(
                    status_code=status_code,
                    media_type="application/octet-stream",
                    headers=headers,
                )

            readers[file_id] = readers.get(file_id, 0) + 1

        async def tracked_stream():
            completed = False
            async for chunk in pipelined_file_stream(
                source_path, start, length, populate_cache_path
            ):
                yield chunk
            completed = True
            if completed and populate_cache_path is not None:
                async with gate:
                    if (
                        file_id in meta_cache
                        and populate_cache_path.is_file()
                    ):
                        register_nvme_cache(file_id, file_size)

        return PipelinedDownloadResponse(
            file_id,
            content=tracked_stream(),
            status_code=status_code,
            media_type="application/octet-stream",
            headers=headers,
        )

    @api.delete(
        "/files/{file_id}",
        status_code=204,
        response_class=Response,
        responses={
            403: {"description": "Missing or incorrect deletion password"},
            404: {"description": "File not found"},
            409: {"description": "File is being downloaded; retry later"},
        },
    )
    async def delete(
        file_id: FileID,
        delete_password: DeletePassword = None,
    ):
        async with gate:
            meta = await anyio.to_thread.run_sync(read_meta_sync, file_id)

        if meta["delete_hash"] is not None:
            if delete_password is None:
                raise HTTPException(403, "Deletion password required")

            try:
                async with hash_slots:
                    await anyio.to_thread.run_sync(
                        hasher.verify,
                        meta["delete_hash"],
                        delete_password,
                    )
            except VerifyMismatchError:
                raise HTTPException(403, "Incorrect deletion password") from None

        with anyio.CancelScope(shield=True):
            async with gate:
                await anyio.to_thread.run_sync(read_meta_sync, file_id)

                if readers.get(file_id, 0):
                    raise HTTPException(
                        409, "File is being downloaded; retry later"
                    )

                meta_cache.pop(file_id, None)
                remove_nvme_cache(file_id)
                await anyio.to_thread.run_sync(
                    shutil.rmtree, root / file_id
                )
                await volume.commit.aio()

        return Response(status_code=204)

    return api