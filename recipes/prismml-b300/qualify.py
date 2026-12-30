"""Load and sampler checks for a dedicated B300, using the installed local service."""
import asyncio
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

import aiohttp

from load_check import run


async def exercise(folder):
    folder.mkdir()
    subprocess.run([sys.executable, "-B", "check_sampler.py"], check=True)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = str(sock.getsockname()[1])
    os.environ["BONSAI_PORT"] = port
    with (folder / "server.log").open("x") as log:
        proc = subprocess.Popen(["bash", "run.sh", "serve", "quad"], stdout=log, stderr=log)
        try:
            async with aiohttp.ClientSession("http://127.0.0.1:" + port) as client:
                deadline = time.monotonic() + 180
                while proc.poll() is None and time.monotonic() < deadline:
                    try:
                        async with client.get("/ready", timeout=3) as r:
                            r.raise_for_status()
                            if (await r.json())["pid"] != proc.pid:
                                raise RuntimeError("wrong process on qualification port")
                            break
                    except (aiohttp.ClientConnectionError, asyncio.TimeoutError):
                        await asyncio.sleep(1)
                else:
                    raise RuntimeError("startup failed")
                await run(folder / "load", 3, [8,32,64,128], 1024, 256, 5.0)
                async with client.post("/admin/drain") as r:
                    r.raise_for_status()
                    if await r.json() != dict(drained=True, inflight=0):
                        raise RuntimeError("drain failed")
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                    raise


if __name__ == "__main__":
    asyncio.run(exercise(Path(sys.argv[1])))
