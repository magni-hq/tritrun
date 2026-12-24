"""Opt-in speculation on independent Engine.batch_init slots."""
import ctypes


class BatchMTP:
    def __init__(self, engine):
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
        return out.value

    def step(self, tokens, slots, positions):
        """Return one or two verified tokens per slot. Require two free output positions.

        For the last token or after disabling speculation use engine.batch_step.
        Such slots need a fresh prefill before another speculative step.
        """
        return self.step_chain(tokens, slots, positions, 1)

    def step_chain(self, tokens, slots, positions, depth):
        """Propose depth tokens per slot and emit the accepted prefix plus one.

        Group slots by remaining budget before calling. Each needs room for
        depth + 1 outputs. Submitted proposals include rejected suffixes.
        """
        if type(depth) is not int or not 1 <= depth <= 3:
            raise ValueError("invalid draft depth")
        width = depth + 1
        e = self.engine
        n = len(tokens)
        if not 1 <= n <= self.capacity or len(slots) != n or len(positions) != n:
            raise ValueError("invalid row count")
        rows = (ctypes.c_int * (width*n))()
        counts = (ctypes.c_int * n)()
        args = (e.h, n, e._batch_array(tokens), e._batch_array(slots), e._batch_array(positions))
        if depth == 1:
            rc = e.lib.tr_batch_mtp_step(*args, rows, counts)
        else:
            chain = e.lib.tr_batch_mtp_chain
            i = ctypes.c_int
            p = ctypes.POINTER(i)
            chain.argtypes = [ctypes.c_void_p, i, p, p, p, i, p, p]
            rc = chain(*args, depth, rows, counts)
        if rc:
            raise ValueError("invalid or stale draft rows")
        if any(k < 1 or k > width for k in counts):
            raise RuntimeError("invalid verified count")
        self.drafted += depth*n
        self.accepted += sum(counts) - n
        return [rows[width*i:width*i+k] for i, k in enumerate(counts)]
