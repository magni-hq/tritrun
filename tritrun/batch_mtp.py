"""Opt-in speculation on independent Engine.batch_init slots."""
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
        self.drafted = self.accepted = 0
        self.adaptive = adaptive
        self.costs = {}
        self.off = set()
        self.prefilling = set()
        if adaptive:
            lib.tr_batch_mtp_probe.argtypes = [h, i, p, p, p, p, ctypes.POINTER(ctypes.c_double)]

    def prefill(self, tokens, slot, position=0):
        """Fill one chunk and retain hidden states for the next proposal."""
        e = self.engine
        if not 0 <= slot < self.capacity or not 0 <= position < e.ctx or not 1 <= len(tokens) <= 128:
            raise ValueError("invalid chunk")
        out = ctypes.c_int()
        rc = e.lib.tr_batch_mtp_prefill(e.h, len(tokens), e._batch_array(tokens), slot, position, ctypes.byref(out))
        if rc == -2:
            raise MemoryError("MTP batch allocation failed")
        if rc:
            raise ValueError("invalid prompt or missing draft head")
        if self.adaptive:
            self.prefilling.add(slot)
        if not position:
            self.off.discard(slot)
        return out.value

    def defer_join(self, slot):
        """Ignore this prompt as a source of new decode rows for this step."""
        self.prefilling.discard(slot)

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
        e = self.engine
        n = len(tokens)
        if not 1 <= n <= self.capacity or len(slots) != n or len(positions) != n:
            raise ValueError("invalid row count")
        if not self.adaptive:
            return self._draft(tokens, slots, positions, depth)
        if len(set(slots)) != n or any(not 1 <= p < e.ctx-depth for p in positions):
            raise ValueError("invalid draft positions or duplicate slot")
        # A retired draft slot has stale draft KV. Keep it plain without
        # disabling fresh requests that happen to share its next batch.
        plain = [i for i, slot in enumerate(slots) if slot in self.off]
        if len(plain) == n:
            rows = e.batch_step(tokens, slots, positions)
            self.prefilling.clear()
            return [[t] for t in rows]
        if plain:
            active = [i for i, slot in enumerate(slots) if slot not in self.off]

            # A disabled group with pending arrivals only needs ordinary
            # decode plus history maintenance. Never calibrate an active
            # width with a timing sample that includes retired rows.
            growing = bool(self.prefilling.difference(slots[i] for i in active))
            key = (len(active), max(positions[i] for i in active).bit_length(), depth)
            cost = self.costs.get(key)
            validate = e.lib.tr_batch_mtp_validate_plain
            ptr = ctypes.POINTER(ctypes.c_int)
            validate.argtypes = [ctypes.c_void_p, ctypes.c_int, ptr, ptr, ptr]
            if cost is not None and cost.disabled:
                if not growing:
                    # Retire the remaining slots together if one ordinary
                    # step fits. Otherwise validate the subsets below.
                    if not validate(e.h, n, *(e._batch_array(x) for x in (tokens, slots, positions))):
                        rows = e.batch_step(tokens, slots, positions)
                        self.prefilling.clear()
                        self.off.update(slots)
                        return [[t] for t in rows]
                elif cost.plain:
                    joint = getattr(e.lib, "tr_batch_mtp_keep", None)
                    if joint is not None:
                        ptr = ctypes.POINTER(ctypes.c_int)
                        joint.argtypes = [ctypes.c_void_p, ctypes.c_int, ptr, ptr, ptr, ptr, ptr]
                        out = (ctypes.c_int * n)()
                        keep = [int(slot not in self.off) for slot in slots]
                        rc = joint(e.h, n, e._batch_array(tokens), e._batch_array(slots),
                                   e._batch_array(positions), out, e._batch_array(keep))
                        if rc == 0:
                            self.prefilling.clear()
                            return [[token] for token in out]
                        if rc != 1:
                            raise ValueError("invalid mixed history rows")

            def gather(indices):
                return tuple([column[i] for i in indices] for column in (tokens, slots, positions))

            # Validate the plain subset before either subset changes state.
            # The active call validates its own rows before committing them.
            args = gather(plain)
            if validate(e.h, len(plain), *(e._batch_array(x) for x in args)):
                raise ValueError("invalid plain rows")
            rows = [None] * n
            for i, row in zip(active, self.step_chain(*gather(active), depth)):
                rows[i] = row
            for i, token in zip(plain, e.batch_step(*args)):
                rows[i] = [token]
            return rows
        key = (n, max(positions).bit_length(), depth)
        cost = self.costs.get(key)
        if cost is None:
            # Publish a new bucket only after native validation succeeds.
            cost = _Cost()
        # Plain decode invalidates MTP history. Never re-enable such a slot
        # mid-request, even when other slots retire or the context grows.
        # Another prompt advanced since the last call. Keep its neighbours'
        # history current without making proposals at a known losing width.
        # Stop maintaining history immediately when prefill stops.
        growing = bool(self.prefilling.difference(slots))
        if cost.disabled and not growing:
            rows = e.batch_step(tokens, slots, positions)
            self.prefilling.clear()
            self.off.update(slots)
            return [[t] for t in rows]
        if not cost.plain or cost.disabled:
            out = (ctypes.c_int * n)()
            seconds = ctypes.c_double()
            if e.lib.tr_batch_mtp_probe(e.h, n, e._batch_array(tokens), e._batch_array(slots),
                                        e._batch_array(positions), out, ctypes.byref(seconds)):
                raise ValueError("invalid draft probe")
            self.prefilling.clear()
            if not cost.plain:
                cost.plain = seconds.value / n
                self.costs[key] = cost
            return [[t] for t in out]
        start = perf_counter()
        rows = self._draft(tokens, slots, positions, depth)
        cost.observe(perf_counter()-start, sum(map(len, rows)))
        self.prefilling.clear()
        return rows

    def _draft(self, tokens, slots, positions, depth):
        e, n, width = self.engine, len(tokens), depth + 1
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
