"""ctypes wrapper around libtritrun.so plus a tokenizer built from the GGUF vocabulary."""
import ctypes
import os
from itertools import islice
from operator import index
from typing import List, Optional

from .gguf_meta import read_meta


class Tokenizer:
    """Byte-level BPE (Qwen style) built from the vocabulary embedded in the GGUF file."""

    # Qwen pre-tokenisation regex (contractions, letters, single digits, punctuation, whitespace runs)
    PATTERN = (
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}|"
        r" ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    )

    def __init__(self, gguf_path: str, meta: Optional[dict] = None):
        from tokenizers import AddedToken, Regex, Tokenizer as HFTokenizer
        from tokenizers import decoders, models, normalizers, pre_tokenizers

        meta = meta if meta is not None else read_meta(gguf_path)
        tokens = meta["tokenizer.ggml.tokens"]
        merges = meta["tokenizer.ggml.merges"]
        types = meta.get("tokenizer.ggml.token_type", [1] * len(tokens))
        self.eos_id = int(meta.get("tokenizer.ggml.eos_token_id", -1))
        vocab = {t: i for i, t in enumerate(tokens)}
        pairs = [tuple(m.split(" ", 1)) for m in merges]
        t = HFTokenizer(models.BPE(vocab=vocab, merges=pairs, byte_fallback=False))
        t.normalizer = normalizers.NFC()
        t.pre_tokenizer = pre_tokenizers.Sequence([
            pre_tokenizers.Split(Regex(self.PATTERN), behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ])
        t.decoder = decoders.ByteLevel()
        # control / user-defined tokens are matched literally
        special = [AddedToken(tok, special=True, normalized=False)
                   for tok, ty in zip(tokens, types) if ty in (3, 4)]
        t.add_special_tokens(special)
        self._t = t

    def encode(self, text: str) -> List[int]:
        return self._t.encode(text, add_special_tokens=False).ids

    def decode(self, ids: List[int]) -> str:
        return self._t.decode(ids, skip_special_tokens=True)

    def chat(self, user: str, system: Optional[str] = None) -> List[int]:
        s = ""
        if system:
            s += f"<|im_start|>system\n{system}<|im_end|>\n"
        s += f"<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"
        return self.encode(s)


class Engine:
    """Loads a PTQ1_0 GGUF into GPU memory and decodes greedily, with optional MTP speculation.

    ctx: context in tokens, up to the model's trained context (what fits in VRAM is the practical limit).  Above 8192 the
    K/V cache is stored in 8 bits (TR_KV8=0/1 forces FP16 / 8-bit); multiples of 4096 above 4096 map the cache as it fills.
    """

    def __init__(self, gguf_path: str, ctx: int = 4096, mtp: bool = True, lib: Optional[str] = None):
        meta = read_meta(gguf_path)
        ctx_max = int(next((v for k, v in meta.items() if k.endswith(".context_length")), 262144))
        if not 16 <= ctx <= ctx_max:
            raise ValueError(f"ctx must be between 16 and {ctx_max}")
        lib = lib or os.environ.get("TRITRUN_LIB") or os.path.join(os.path.dirname(__file__), "libtritrun.so")
        self.lib = ctypes.CDLL(lib)
        L = self.lib
        L.tr_load.restype = ctypes.c_void_p
        L.tr_load.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
        L.tr_generate.restype = ctypes.c_int
        L.tr_generate.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int,
                                  ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int,
                                  ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double)]
        L.tr_device_bytes.restype = ctypes.c_longlong
        L.tr_device_bytes.argtypes = [ctypes.c_void_p]
        self.ctx = ctx
        self.h = L.tr_load(gguf_path.encode(), ctx, 1 if mtp else 0)
        if not self.h:
            raise RuntimeError("tr_load failed")
        self.tok = Tokenizer(gguf_path, meta)

    @property
    def batch_prefill_groups(self) -> int:
        """Maximum prompt group size, or one for unverified older libraries."""
        query = getattr(self.lib, "tr_batch_prefill_groups", None)
        if query is None:
            return 1
        query.argtypes = [ctypes.c_void_p]
        query.restype = ctypes.c_int
        return query(self.h)

    def batch_init(self, capacity: int):
        """Allocate independent slots once. Serialize all calls on this engine."""
        if not 1 <= capacity <= 128:
            raise ValueError("capacity must be in [1, 128]")
        lib = self.lib
        ip = ctypes.POINTER(ctypes.c_int)
        lib.tr_batch_init.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.tr_batch_step.argtypes = [ctypes.c_void_p, ctypes.c_int, ip, ip, ip, ip,
                                      ctypes.POINTER(ctypes.c_float)]
        lib.tr_batch_prefill.argtypes = [ctypes.c_void_p, ctypes.c_int, ip, ctypes.c_int, ctypes.c_int, ip]
        rc = lib.tr_batch_init(self.h, capacity)
        if rc == -2:
            raise MemoryError("batch allocation failed")
        if rc:
            raise ValueError("batch already initialized")
        self.capacity = capacity

    def batch_set_eog(self, slot: int, ids):
        """Exclude up to eight end tokens from greedy IDs for one slot.

        Set this before the first prompt chunk on each admission. The mask
        persists across calls, including position zero. Pass () to clear it.
        Raw logits are unchanged, so external samplers apply their own mask.
        """
        slot = index(slot)
        if not 0 <= slot < getattr(self, "capacity", 0):
            raise ValueError("initialize batch and supply a valid slot")
        values = tuple(map(index, islice(ids, 9)))
        if len(values) > 8 or len(set(values)) != len(values):
            raise ValueError("expected at most eight distinct end tokens")
        tokens = self._batch_array(values)
        update = self.lib.tr_batch_set_eog
        update.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        if update(self.h, slot, tokens, len(values)):
            raise ValueError("invalid end tokens for this vocabulary")

    @staticmethod
    def _batch_array(values):
        if any(not 0 <= x < 2**31 for x in values):
            raise ValueError("expected nonnegative int32 values")
        return (ctypes.c_int * len(values))(*values)

    def batch_step(self, tokens, slots, positions, *, tokenwise=False) -> List[int]:
        """One contiguous run per slot. Position zero starts a fresh sequence.

        Set tokenwise=True to treat repeated rows as consecutive decode
        tokens instead of a prompt chunk. Requires the exact decode grid.
        """
        return self._batch_step(tokens, slots, positions, False, tokenwise=tokenwise)

    def batch_step_logits(self, tokens, slots, positions, *, tokenwise=False):
        """Advance the same state as batch_step and return a NumPy float32 matrix."""
        return self._batch_step(tokens, slots, positions, True, tokenwise=tokenwise)

    def batch_step_with_logits(self, tokens, slots, positions, *, tokenwise=False):
        """Advance once and return both native greedy IDs and float32 logits."""
        return self._batch_step(tokens, slots, positions, True, return_ids=True, tokenwise=tokenwise)

    def batch_step_with_logit_row(self, tokens, slots, positions, row):
        """Return native IDs for every token and raw logits for just one input row."""
        row = index(row)
        if not 0 <= row < len(tokens):
            raise ValueError("invalid logit row")
        if not hasattr(self.lib, "tr_batch_step_row"):
            ids, scores = self.batch_step_with_logits(tokens, slots, positions)
            return ids, scores[row]
        ids, scores = self._batch_step(tokens, slots, positions, True, return_ids=True, row=row)
        return ids, scores[0]

    def batch_step_with_logit_rows(self, tokens, slots, positions, rows):
        """Return all greedy IDs and compact logits in ascending input order."""
        rows = [index(r) for r in islice(rows, 129)]
        if (not rows or len(rows) > 128 or rows[0] < 0 or rows[-1] >= len(tokens)
                or any(a >= b for a, b in zip(rows, rows[1:]))):
            raise ValueError("expected distinct increasing logit rows")
        if not hasattr(self.lib, "tr_batch_step_rows"):
            ids, scores = self.batch_step_with_logits(tokens, slots, positions)
            return ids, scores[rows]
        return self._batch_step(tokens, slots, positions, True, return_ids=True, selected=rows)

    def _batch_step(self, tokens, slots, positions, logits, *, return_ids=False, tokenwise=False,
                    row=None, selected=None):
        n = len(tokens)
        if not hasattr(self, "capacity") or not 1 <= n <= 128 or n != len(slots) or n != len(positions):
            raise ValueError("initialize batch and supply 1..128 aligned rows")
        step = self.lib.tr_batch_step
        extra = ()
        if selected is not None:
            step = self.lib.tr_batch_step_rows
            step.argtypes = self.lib.tr_batch_step.argtypes + [ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
            extra = (len(selected), self._batch_array(selected))
        elif row is not None:
            if tokenwise:
                raise ValueError("single logit row requires the ordinary step")
            step = self.lib.tr_batch_step_row
            step.argtypes = self.lib.tr_batch_step.argtypes + [ctypes.c_int]
            extra = (row,)
        elif tokenwise:
            step = getattr(self.lib, "tr_batch_step_tokenwise", None)
            if step is None:
                raise RuntimeError("rebuild libtritrun for tokenwise steps")
            step.argtypes = self.lib.tr_batch_step.argtypes
        out = (ctypes.c_int * n)()
        ptr = None
        if logits:
            import numpy as np
            self.lib.tr_vocab.argtypes = [ctypes.c_void_p]
            count = len(selected) if selected is not None else (n if row is None else 1)
            scores = np.empty((count, self.lib.tr_vocab(self.h)), dtype=np.float32)
            ptr = scores.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        rc = step(self.h, n, self._batch_array(tokens), self._batch_array(slots),
                  self._batch_array(positions), out, ptr, *extra)
        if rc == -2 and tokenwise:
            raise RuntimeError("tokenwise steps require TR_BATCH_EXACT=1 and a supported decode grid")
        if rc:
            raise ValueError("invalid batch token, slot, position, width or run order")
        if not logits:
            return list(out)
        return (list(out), scores) if return_ids else scores

    def batch_prefill_pair(self, prompts, slots, position=0, emit=True):
        """Two 128-token chunks at one position. Requires -DTR_PAIR_PREFILL."""
        def integer(value):
            if isinstance(value, bool):
                raise ValueError("expected integer, got bool")
            return index(value)

        # Validate the actual elements passed to ctypes, even for custom sequences.
        try:
            rows = [[integer(t) for t in islice(row, 129)] for row in islice(prompts, 3)]
            slots = [integer(s) for s in islice(slots, 3)]
            position = integer(position)
        except TypeError as exc:
            raise ValueError("expected integer tokens, slots and position") from exc
        if len(rows) != 2 or any(len(row) != 128 for row in rows):
            raise ValueError("expected two 128-token chunks")
        capacity = getattr(self, "capacity", 0)
        if len(slots) != 2 or slots[0] == slots[1] or any(not 0 <= s < capacity for s in slots):
            raise ValueError("expected two distinct allocated slots")
        if not 0 <= position < 2**31:
            raise ValueError("invalid position")
        ip = ctypes.POINTER(ctypes.c_int)
        fn = self.lib.tr_batch_prefill_pair
        fn.argtypes = [ctypes.c_void_p, ip, ctypes.c_int, ctypes.c_int, ctypes.c_int, ip]
        out = (ctypes.c_int * 2)() if emit else None
        tokens = self._batch_array(rows[0] + rows[1])
        if fn(self.h, tokens, *slots, position, out):
            raise ValueError("invalid prompt pair or pair support disabled")
        return list(out) if emit else None

    def batch_prefill(self, tokens, slot: int, position: int = 0) -> int:
        """Consume one prompt chunk and return only its last prediction."""
        if not 0 <= slot < getattr(self, "capacity", 0) or not 1 <= len(tokens) <= 128 or not 0 <= position < self.ctx:
            raise ValueError("invalid prompt chunk")
        out = ctypes.c_int()
        if self.lib.tr_batch_prefill(self.h, len(tokens), self._batch_array(tokens), slot, position, ctypes.byref(out)):
            raise ValueError("invalid prompt token, position or width")
        return out.value

    def device_bytes(self) -> int:
        return int(self.lib.tr_device_bytes(self.h))

    def generate(self, prompt_ids: List[int], max_new: int = 256, drafts: int = 3, eos: Optional[List[int]] = None):
        """Greedy decode.  Returns (token_ids, stats dict)."""
        eos = [self.tok.eos_id] if eos is None else eos
        if len(prompt_ids) + max_new > self.ctx:
            raise ValueError("prompt + max_new exceeds the context")
        arr = (ctypes.c_int * len(prompt_ids))(*prompt_ids)
        out = (ctypes.c_int * (max_new + 8))()
        e = (ctypes.c_int * max(1, len(eos)))(*eos)
        st = (ctypes.c_double * 5)()
        n = self.lib.tr_generate(self.h, arr, len(prompt_ids), max_new, e, len(eos), drafts, out, st)
        ids = [out[i] for i in range(n)]
        return ids, {
            "rounds": st[0], "accepted_drafts": st[1], "drafted": st[2], "decode_seconds": st[4],
            "decode_tok_s": (n - 1) / st[4] if st[4] > 0 and n > 1 else 0.0,
        }

    def chat(self, user: str, max_new: int = 512, drafts: int = 3, system: Optional[str] = None) -> str:
        out, _ = self.generate(self.tok.chat(user, system), max_new=max_new, drafts=drafts)
        return self.tok.decode(out)
