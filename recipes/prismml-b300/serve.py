"""Single-owner continuous batching for Ternary Bonsai on one B300."""
import asyncio
import json
import logging
import math
import os
import random
import time
import uuid
from collections import deque

from aiohttp import web

from sampling import Sampler
from tritrun import Engine

MODEL = "tritrun"
SLOTS = 128
CTX = 4096
READS = 8  # 128-token prompt chunks that may be read between two decode steps


class Request:
    def __init__(self, data, tok, chat, vocab):
        if not isinstance(data, dict) or data.get("model", MODEL) != MODEL:
            raise ValueError("expected a tritrun request")
        field = "messages" if chat else "prompt"
        keys = {field, "model", "max_tokens", "temperature", "top_p", "top_k", "min_p",
                "seed", "stream", "stream_options", "ignore_eos"}
        if data.keys() - keys:
            raise ValueError("unsupported request field")
        prompt = data.get(field)
        if chat:
            if not isinstance(prompt, list) or not prompt:
                raise ValueError("messages required")
            parts = []
            for message in prompt:
                if not isinstance(message, dict) or message.get("role") not in ("system", "user", "assistant") or not isinstance(message.get("content"), str):
                    raise ValueError("invalid message")
                parts.append("<|im_start|>{role}\n{content}<|im_end|>\n".format(**message))
            prompt = "".join(parts) + "<|im_start|>assistant\n"
        self.tokens = tok.encode(prompt) if isinstance(prompt, str) else prompt
        if not isinstance(self.tokens, list) or not self.tokens or any(
                type(t) is not int or not 0 <= t < vocab for t in self.tokens):
            raise ValueError("expected text or nonempty token IDs")
        self.limit = data.get("max_tokens", 256)
        if type(self.limit) is not int or self.limit < 1 or len(self.tokens) + self.limit > CTX:
            raise ValueError("prompt plus positive max_tokens must fit 4096")
        self.stream = data.get("stream", False)
        self.eog = getattr(tok, "eog_ids", (tok.eos_id,))
        self.ignore = data.get("ignore_eos", False)
        seed = data.get("seed")
        if type(self.stream) is not bool or type(self.ignore) is not bool or (seed is not None and type(seed) is not int):
            raise ValueError("invalid flags or seed")
        options = data.get("stream_options", {})
        if ("stream_options" in data and not self.stream or not isinstance(options, dict)
                or options.keys() - {"include_usage"} or type(options.get("include_usage", False)) is not bool):
            raise ValueError("invalid stream_options")
        self.include_usage = options.get("include_usage", False)
        self.rng = random.Random(seed)
        self.temperature = data.get("temperature", 0)
        self.top_p = data.get("top_p", 1)
        self.top_k = data.get("top_k", 0)
        self.min_p = data.get("min_p", 0)
        if (any(type(x) not in (int, float) or not math.isfinite(x)
                for x in (self.temperature, self.top_p, self.min_p))
                or not 0 <= self.temperature <= 100 or not 0 < self.top_p <= 1
                or not 0 <= self.min_p <= 1 or type(self.top_k) is not int or not 0 <= self.top_k <= vocab):
            raise ValueError("invalid sampling controls")
        self.pos = 0
        self.output = []
        self.events = asyncio.Queue()
        self.cancelled = False
        self.reason = None

    def emit(self, token, eos):
        if token in self.eog and self.ignore:
            raise RuntimeError("forced generation selected a suppressed end token")
        if token in self.eog or token == eos:
            self.reason = "stop"
        else:
            self.output.append(token)
            if len(self.output) == self.limit:
                self.reason = "length"
        if self.stream or self.reason:
            self.events.put_nowait((len(self.output), self.reason))


class Server:
    def __init__(self, engine, sampler, vocab, slots=SLOTS, mode="tiles"):
        self.engine, self.sampler, self.vocab = engine, sampler, vocab
        self.pending = deque()
        self.active = {}
        self.free = list(reversed(range(slots)))
        self.wake = asyncio.Event()
        self.failed = False
        self.draining = False
        self.mode = mode
        self.width = {"stock": 1, "exact": 1, "paired": 2, "tiles": 2, "quad": 4}[mode]
        self.completed = 0
        self.inflight = 0

    def step(self):
        for _ in self.iter_step():
            pass

    def admit(self):
        while self.free and self.pending:
            job = self.pending.popleft()
            if not job.cancelled:
                slot = self.free.pop()
                self.engine.force_length(slot, job.ignore)
                self.active[slot] = job

    def iter_step(self):
        decode = [slot for slot, job in self.active.items() if job.output and not job.cancelled]
        if decode:
            self.advance(decode, False)
            yield
        # First a chunk of the oldest prompt, so none starves, then the prompts with the fewest tokens left,
        # each to its end. A crowd starts answering one after another, not all together at the end, and a
        # decode step never waits behind more than READS chunks. Someone who arrives meanwhile joins before
        # the next chunk, so a short question need not wait for a long one.
        reads = 0
        while reads < READS:
            self.admit()
            waiting = [slot for slot, job in self.active.items() if not (job.output or job.reason or job.cancelled)]
            if not waiting:
                break
            left = {slot: len(self.active[slot].tokens) - self.active[slot].pos for slot in waiting}
            first = min(waiting, key=left.get) if reads else waiting[0]
            pos = self.active[first].pos
            others = sorted((s for s in waiting if s != first and self.active[s].pos == pos), key=left.get)
            batch = [first, *others][:min(self.width, READS - reads)]
            yield from self.read(batch, pos)
            reads += len(batch)
        for slot, job in list(self.active.items()):
            if job.reason or job.cancelled:
                self.completed += int(job.reason is not None)
                del self.active[slot]
                self.free.append(slot)

    def read(self, slots, pos):
        """Advance prompts that are all at this position by one chunk, full chunks together."""
        slots = list(slots)
        full = [s for s in slots if len(self.active[s].tokens) - pos >= 128]
        while self.width >= 2 and len(full) >= 2:
            width = 4 if self.width == 4 and len(full) >= 4 else 2
            batch, full = full[:width], full[width:]
            jobs = [self.active[s] for s in batch]
            fn = self.engine.batch_prefill_quad if width == 4 else self.engine.batch_prefill_pair
            emit = any(j.pos + 128 == len(j.tokens) for j in jobs)
            prompts = [j.tokens[pos:pos+128] for j in jobs]
            sampled = [i for i, j in enumerate(jobs) if j.temperature and pos+128 == len(j.tokens)]
            if sampled:
                ids = self.engine.prompt_heads(prompts, batch, pos, self.sampler.rows)
                draws = self.sampler.draw(sampled, [jobs[i] for i in sampled])
                for i, token in zip(sampled, draws, strict=True):
                    ids[i] = token
            else:
                ids = fn(prompts, batch, pos, emit)
                if not emit:
                    ids = [None] * width
            for s, job, token in zip(batch, jobs, ids, strict=True):
                slots.remove(s)
                job.pos += 128
                if job.pos == len(job.tokens):
                    job.emit(token, self.engine.tok.eos_id)
            yield
        for slot in slots:
            if not self.active[slot].cancelled:
                self.advance([slot], True)
                yield

    def advance(self, slots, prompt):
        jobs = [self.active[s] for s in slots]
        if prompt:
            job = jobs[0]
            tokens = job.tokens[job.pos:job.pos+128]
            start = job.pos
            job.pos += len(tokens)
            if job.pos < len(job.tokens) or not job.temperature:
                token = self.engine.batch_prefill(tokens, slots[0], start)
                if job.pos == len(job.tokens):
                    job.emit(token, self.engine.tok.eos_id)
                return
            self.engine.prompt_heads([tokens], slots, start, self.sampler.rows)
            token, = self.sampler.draw([0], jobs)
            job.emit(token, self.engine.tok.eos_id)
            return
        tokens = [j.output[-1] for j in jobs]
        positions = [len(j.tokens) + len(j.output) - 1 for j in jobs]
        sampled = [i for i, j in enumerate(jobs) if j.temperature]
        if sampled:
            ids = self.engine.batch_step_with_logits(tokens, slots, positions, self.sampler.rows)
            draws = self.sampler.draw(sampled, [jobs[i] for i in sampled])
            for i, token in zip(sampled, draws, strict=True):
                ids[i] = token
        else:
            ids = self.engine.batch_step(tokens, slots, positions)
        for job, token in zip(jobs, ids, strict=True):
            job.emit(token, self.engine.tok.eos_id)

    async def run(self):
        try:
            while True:
                await self.wake.wait()
                self.wake.clear()
                while self.active or self.pending:
                    for _ in self.iter_step():
                        await asyncio.sleep(0)
        except Exception:
            logging.exception("Engine stopped")
            self.failed = True
            for job in [*self.active.values(), *self.pending]:
                job.events.put_nowait(None)
        finally:
            self.sampler.close()

    async def handle(self, request):
        chat = request.path.endswith("/chat/completions")
        try:
            job = Request(await request.json(), self.engine.tok, chat, self.vocab)
        except (ValueError, OverflowError) as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        if self.failed or self.draining or len(self.pending) >= SLOTS:
            raise web.HTTPServiceUnavailable()
        self.inflight += 1
        self.pending.append(job)
        self.wake.set()
        meta = dict(id="cmpl-" + uuid.uuid4().hex, created=int(time.time()), model=MODEL)
        previous = ""
        try:
            if job.stream:
                response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
                await response.prepare(request)
            while True:
                event = await job.events.get()
                if event is None:
                    if job.stream:
                        await response.write(b'data: {"error":"engine stopped"}\n\n')
                        return response
                    raise web.HTTPServiceUnavailable()
                count, reason = event
                text = self.engine.tok.decode(job.output[:count])
                choice = dict(index=0, finish_reason=reason)
                if not job.stream:
                    if chat:
                        choice["message"] = dict(role="assistant", content=text)
                    else:
                        choice["text"] = text
                    usage = dict(prompt_tokens=len(job.tokens), completion_tokens=count,
                                 total_tokens=len(job.tokens)+count)
                    return web.json_response(dict(**meta, choices=[choice], usage=usage,
                                                  object="chat.completion" if chat else "text_completion"))
                if not reason and text.endswith("\ufffd"):
                    continue
                delta = text[len(previous):]
                if chat:
                    choice["delta"] = dict(content=delta)
                else:
                    choice["text"] = delta
                previous = text
                row = dict(**meta, choices=[choice], object="chat.completion.chunk" if chat else "text_completion")
                await response.write(("data: " + json.dumps(row) + "\n\n").encode())
                if reason:
                    if job.include_usage:
                        row["choices"] = []
                        row["usage"] = dict(prompt_tokens=len(job.tokens), completion_tokens=count,
                                            total_tokens=len(job.tokens)+count)
                        await response.write(("data: " + json.dumps(row) + "\n\n").encode())
                    await response.write(b"data: [DONE]\n\n")
                    return response
        finally:
            self.inflight -= 1
            job.cancelled = True

    def app(self):
        app = web.Application()

        async def lifecycle(app):
            task = asyncio.create_task(self.run())
            yield
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

        async def health(request):
            return web.json_response({"ready": not self.failed}, status=503 if self.failed else 200)

        async def ready(request):
            ok = not self.failed and not self.draining
            return web.json_response(dict(ready=ok, mode=self.mode, inflight=self.inflight,
                                          queued=len(self.pending), active=len(self.active),
                                          completed=self.completed, pid=os.getpid()),
                                     status=200 if ok else 503)

        async def drain(request):
            self.draining = True
            deadline = time.monotonic() + 120
            while self.inflight or self.active or self.pending:
                if self.failed or time.monotonic() >= deadline:
                    raise web.HTTPServiceUnavailable(text="drain incomplete")
                await asyncio.sleep(0.05)
            if self.failed:
                raise web.HTTPServiceUnavailable()
            return web.json_response(dict(drained=True, inflight=0))

        app.cleanup_ctx.append(lifecycle)
        app.router.add_get("/ready", ready)
        app.router.add_post("/admin/drain", drain)
        app.router.add_get("/health", health)
        for path in ("/v1/completions", "/v1/chat/completions"):
            app.router.add_post(path, self.handle)
        return app


if __name__ == "__main__":
    import ctypes
    engine = Engine("bonsai.gguf", ctx=CTX, mtp=False)
    engine.batch_init(SLOTS)
    if engine.batch_prefill_groups != 4:
        raise RuntimeError("Rebuild with quad support")
    engine.lib.tr_vocab.argtypes = [ctypes.c_void_p]
    vocab = engine.lib.tr_vocab(engine.h)
    server = Server(engine, Sampler(SLOTS, vocab), vocab, mode=os.environ.get("BONSAI_MODE", "tiles"))
    web.run_app(server.app(), host="127.0.0.1", port=int(os.getenv("BONSAI_PORT", "8000")), handler_cancellation=True)
