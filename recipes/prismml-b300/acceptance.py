"""Cold-start validation. Keep all evidence, including failures, in a fresh directory."""
import asyncio
import hashlib
import json
from pathlib import Path
import os
import socket
import subprocess
import sys
import time

import aiohttp

from load_check import has_visible_text
from smoke import main as smoke


async def check_server(folder, name):
    mode = "exact" if name == "rollback" else name
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    with (folder / (name + ".log")).open("x") as log:
        process = subprocess.Popen(["bash", "run.sh", "serve", mode], stdout=log, stderr=log, env=dict(os.environ, BONSAI_PORT=str(port)))
        try:
            timeout = aiohttp.ClientTimeout(total=300)
            async with aiohttp.ClientSession(url, timeout=timeout) as client:
                started = time.monotonic()
                while True:
                    if process.poll() is not None or time.monotonic() - started > 180:
                        raise RuntimeError(f"{name} failed to start")
                    try:
                        async with client.get("/ready", timeout=3) as response:
                            status = await response.json()
                            if status["pid"] != process.pid or not status["ready"] or status["mode"] != mode:
                                raise RuntimeError("wrong server instance or mode")
                            break
                    except (aiohttp.ClientConnectionError, asyncio.TimeoutError):
                        await asyncio.sleep(1)

                async def completion(i):
                    data = dict(prompt=[32+i]*1024, max_tokens=256, ignore_eos=True)
                    begin = time.monotonic()
                    async with client.post("/v1/completions", json=data) as response:
                        response.raise_for_status()
                        row = await response.json()
                    text = row["choices"][0]["text"]
                    if not has_visible_text(text) or row["usage"] != dict(prompt_tokens=1024, completion_tokens=256,
                                                        total_tokens=1280):
                        raise ValueError("missing or truncated completion")
                    return dict(index=i, seconds=time.monotonic()-begin,
                                sha256=hashlib.sha256(text.encode()).hexdigest())

                rows = await asyncio.gather(*(completion(i) for i in range(8)))
                (folder / (name + ".json")).write_text(json.dumps(rows, indent=2))
                await smoke(url)
                async with client.post("/admin/drain") as response:
                    if await response.json() != dict(drained=True, inflight=0):
                        raise RuntimeError("drain failed")
                async with client.get("/ready") as response:
                    if response.status != 503:
                        raise RuntimeError("drained worker still ready")
                async with client.post("/v1/completions", json={"prompt": "test"}) as response:
                    if response.status != 503:
                        raise RuntimeError("drained worker accepted work")
                return [r["sha256"] for r in rows]
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
                    raise


async def run(folder):
    folder.mkdir()
    answers = {}
    for name in ("exact", "stock", "paired", "tiles", "quad", "rollback"):
        answers[name] = await check_server(folder, name)
        print(name, "completed", flush=True)
    drift = {name: [i for i, (a, b) in enumerate(zip(answers["exact"], rows, strict=True)) if a != b]
             for name, rows in answers.items()}
    (folder / "drift.json").write_text(json.dumps(drift))
    if any(drift.values()):
        raise RuntimeError(f"greedy output mismatch: {drift}")
    (folder / "passed.json").write_text(json.dumps(answers))


if __name__ == "__main__":
    asyncio.run(run(Path(sys.argv[1])))
