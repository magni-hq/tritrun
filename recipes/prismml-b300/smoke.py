"""Exercise the running local service. Requires a real model and GPU."""
import asyncio
import json
import os

from aiohttp import ClientSession
from load_check import has_visible_text


async def main(url=None):
    async with ClientSession(url or "http://127.0.0.1:" + os.getenv("BONSAI_PORT", "8000"), raise_for_status=True) as client:
        async with client.get("/health") as r:
            if not (await r.json())["ready"]:
                raise RuntimeError("engine unavailable")

        async def complete(index):
            data = dict(prompt=("Name a city in France. " * 65) + str(index),
                        max_tokens=8, ignore_eos=True, temperature=0.7 if index % 2 else 0,
                        top_p=0.95, seed=index)
            async with client.post("/v1/completions", json=data) as r:
                result = await r.json()
                if result["usage"]["completion_tokens"] != 8 or not has_visible_text(result["choices"][0]["text"]):
                    raise RuntimeError("incomplete generation")
                return result["choices"][0]["text"]

        outputs = await asyncio.gather(*(complete(i) for i in range(8)))
        print(json.dumps(outputs))
        data = dict(messages=[dict(role="user", content="What is two plus two?")],
                    stream=True, max_tokens=64)
        async with client.post("/v1/chat/completions", json=data) as r:
            body = await r.text()
            if not body.endswith("data: [DONE]\n\n") or '"content"' not in body:
                raise RuntimeError("incomplete chat stream")
            print("chat stream completed")


if __name__ == "__main__":
    asyncio.run(main())
