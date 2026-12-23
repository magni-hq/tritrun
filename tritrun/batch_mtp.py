"""Opt-in one-token speculation on independent Engine.batch_init slots."""
import ctypes
from time import perf_counter


class _Cost:
    """Compare wall seconds per emitted token at the same active width."""
    def __init__(self):
        self.plain = self.seconds = 0.
        self.tokens = self.rounds = 0
        self.disabled = False

    def observe(self, seconds, tokens):
        self.seconds += seconds
        self.tokens += tokens
        self.rounds += 1
        if self.rounds >= 4 and self.seconds >= self.tokens * self.plain:
            self.disabled = True



class BatchMTP:
    def __init__(self, engine, adaptive=False):
        self.engine = engine
        self.capacity = engine.capacity
        lib = engine.lib
        i, h = ctypes.c_int, ctypes.c_void_p
        p = ctypes.POINTER(i)
        lib.tr_batch_mtp_prefill.argtypes = [h, i, p, i, i, p]
        lib.tr_batch_mtp_step.argtypes = [h, i, p, p, p, p, p]
        self._prefix = getattr(lib, "tr_batch_mtp_prefill_prefix", None)
        if self._prefix is not None:
            self._prefix.argtypes = [h, i, p, i, i]
        self.drafted = self.accepted = 0
        self.adaptive = adaptive
        self.costs = {}
        self.off = set()
        if adaptive:
            lib.tr_batch_mtp_probe.argtypes = [h, i, p, p, p, p, ctypes.POINTER(ctypes.c_double)]

    def prefill(self, tokens, slot, position=0):
        """Fill one chunk and retain hidden states for the next proposal."""
        return self._fill(tokens, slot, position, True)

    def prefill_prefix(self, tokens, slot, position=0):
        """Advance target and draft history without sampling an intermediate chunk."""
        self._fill(tokens, slot, position, False)

    def _fill(self, tokens, slot, position, emit):
        e = self.engine
        if not 0 <= slot < self.capacity or not 0 <= position <= e.ctx - len(tokens) or not 1 <= len(tokens) <= 128:
            raise ValueError("invalid chunk")
        out = ctypes.c_int()
        args = (e.h, len(tokens), e._batch_array(tokens), slot, position)
        if emit or self._prefix is None:
            rc = e.lib.tr_batch_mtp_prefill(*args, ctypes.byref(out))
        else:
            rc = self._prefix(*args)
        if rc == -2:
            raise MemoryError("MTP batch allocation failed")
        if rc:
            raise ValueError("invalid prompt or missing draft head")
        if not position:
            self.off.discard(slot)
        return out.value

    def step(self, tokens, slots, positions):
        """Return one or two verified tokens per slot. Require two free output positions.

        For the last token or after disabling speculation use engine.batch_step.
        Such slots need a fresh prefill before another speculative step.
        """
        e = self.engine
        n = len(tokens)
        if not 1 <= n <= self.capacity or len(slots) != n or len(positions) != n:
            raise ValueError("invalid row count")
        if not self.adaptive:
            return self._draft(tokens, slots, positions)
        if len(set(slots)) != n or any(not 1 <= p < e.ctx-1 for p in positions):
            raise ValueError("invalid draft positions or duplicate slot")
        key = (n, max(positions).bit_length())
        cost = self.costs.setdefault(key, _Cost())
        # Plain decode invalidates MTP history. Never re-enable such a slot
        # mid-request, even when other slots retire or the context grows.
        if cost.disabled or self.off.intersection(slots):
            rows = e.batch_step(tokens, slots, positions)
            self.off.update(slots)
            return [[t] for t in rows]
        if not cost.plain:
            out = (ctypes.c_int * n)()
            seconds = ctypes.c_double()
            if e.lib.tr_batch_mtp_probe(e.h, n, e._batch_array(tokens), e._batch_array(slots),
                                        e._batch_array(positions), out, ctypes.byref(seconds)):
                raise ValueError("invalid draft probe")
            cost.plain = seconds.value / n
            return [[t] for t in out]
        start = perf_counter()
        rows = self._draft(tokens, slots, positions)
        cost.observe(perf_counter()-start, sum(map(len, rows)))
        return rows

    def _draft(self, tokens, slots, positions):
        e, n = self.engine, len(tokens)
        pairs = (ctypes.c_int * (2*n))()
        counts = (ctypes.c_int * n)()
        if e.lib.tr_batch_mtp_step(e.h, n, e._batch_array(tokens), e._batch_array(slots),
                                   e._batch_array(positions), pairs, counts):
            raise ValueError("invalid or stale draft rows")
        self.drafted += n
        self.accepted += sum(counts) - n
        return [pairs[2*i:2*i+k] for i, k in enumerate(counts)]
