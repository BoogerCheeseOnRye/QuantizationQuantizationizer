"""Weight sharing (k-means codebooks), entropy coding (canonical Huffman),
and the end-to-end compression pipeline.

Unlike a pure estimator, ``ModelCompressor`` emits a self-contained archive
that :meth:`ModelCompressor.decompress` can turn back into a state dict.  All
reported sizes are measured from the serialized artifact, not extrapolated.
"""
from __future__ import annotations

import hashlib
import heapq
import io
import json
import os
import struct
import zlib
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from quantization import (
    BITS_PER_FP32,
    OneBitQuantizer,
    StructuredPruner,
    UniformQuantizer,
    flatten_out_channels,
)

# Code lengths above this make table-driven decoding impractically large; the
# Huffman builder flattens the distribution until it fits (see _code_lengths).
MAX_CODE_LENGTH = 16
MIN_CODEBOOK_SIZE = 2
MAX_CODEBOOK_SIZE = 256

# Per-layer threshold search. The reference threshold spends the budget: a layer may
# pick any tau whose payload fits inside what the reference tau would cost it.
AUTO_REFERENCE = 0.2
AUTO_GRID = (0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
AUTO_OBJECTIVES = ("sse", "cosine")
# The budgets the loosened 'auto:SAVE:BAND' guard is allowed to walk down to.
ROW_AUTO_SHARES = (1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6, 0.55, 0.5)
# The block layer's 'auto' policy: at most this many groups, at this budget, taken only when
# the block payload is smaller than the single codebook's on the same tensor.
BLOCK_AUTO_GROUPS = 16
BLOCK_AUTO_BUDGET = 0.8
BLOCK_AUTO_BAND = 1.0
BLOCK_BANDS = (0.5, 1.0, 2.0, 4.0)


def _check_layer_codebook_sizes(sizes: Dict[str, int]) -> None:
    """Reject a per-tensor size the k-means codebook cannot build."""
    for name, size in sizes.items():
        if not MIN_CODEBOOK_SIZE <= int(size) <= MAX_CODEBOOK_SIZE:
            raise ValueError(
                f"layer_codebook_sizes[{name!r}] must be in "
                f"[{MIN_CODEBOOK_SIZE}, {MAX_CODEBOOK_SIZE}], got {size}"
            )


def _row_auto_knobs(share) -> Optional[Tuple[float, float]]:
    """Parse 'auto' or 'auto:SAVE:BAND', or return ``None`` for a plain budget fraction."""
    if share == "auto":
        return (0.0, 0.0)
    if not (isinstance(share, str) and share.startswith("auto:")):
        return None
    parts = share.split(":")
    try:
        saving, band = float(parts[1]), float(parts[2])
    except (IndexError, ValueError) as exc:
        raise ValueError(
            f"row_codebook_shares value {share!r} must be 'auto:SAVE:BAND'"
        ) from exc
    if len(parts) != 3 or not 0.0 <= saving < 1.0 or band < 0.0:
        raise ValueError(
            f"row_codebook_shares value {share!r} must be 'auto:SAVE:BAND' with "
            "0 <= SAVE < 1 and BAND >= 0"
        )
    return (saving, band)


def _canonical_row_share(share) -> object:
    """One spelling per policy, so an artifact records what the CLI would write."""
    knobs = _row_auto_knobs(share)
    if knobs is None:
        return float(share)
    saving, band = knobs
    if not saving and not band:
        return "auto"
    return f"auto:{saving:g}:{band:g}"


def _check_codebook_blocks(blocks: int, share: float, mode: str,
                           row_shares: Dict[str, object]) -> None:
    """Reject a block count that cannot be a set of row groups, or that clashes."""
    if blocks and not 2 <= blocks <= 4096:
        raise ValueError(f"codebook_blocks must be 0 (off) or in [2, 4096], got {blocks!r}")
    if blocks and mode != "codebook":
        raise ValueError("block codebooks are a codebook-mode feature")
    if blocks and row_shares:
        raise ValueError("codebook_blocks and row_codebook_shares are alternatives")
    if not 0.0 < share <= 1.0:
        raise ValueError(f"block_share must be in (0, 1], got {share!r}")
    if share != 1.0 and not blocks:
        raise ValueError("block_share needs codebook_blocks")


def _check_block_policies(policies: Dict[str, object], mode: str, blocks: int,
                          row_shares: Dict[str, object]) -> None:
    """Validate the per-tensor block map and its clash rules before any encoding."""
    if not policies:
        return
    if mode != "codebook":
        raise ValueError("block policies are a codebook-mode feature")
    if blocks or row_shares:
        raise ValueError("block_policies is an alternative to the global block and row options")
    for policy in policies.values():
        _check_block_policy(policy)


def _check_block_policy(policy: object) -> None:
    """A block policy is 'auto', 'auto:BAND' or 'N:SHARE'; reject anything else early."""
    if policy == "auto":
        return
    if isinstance(policy, str) and policy.startswith("auto:"):
        try:
            band = float(policy.partition(":")[2])
        except ValueError as exc:
            raise ValueError(f"auto band must be a number, got {policy!r}") from exc
        if band < 0:
            raise ValueError(f"auto band must be non-negative, got {band}")
        return
    if not isinstance(policy, str) or ":" not in policy:
        raise ValueError(f"block policy must be 'auto' or 'N:SHARE', got {policy!r}")
    blocks, _, share = policy.partition(":")
    try:
        count, fraction = int(blocks), float(share)
    except ValueError as exc:
        raise ValueError(f"block policy must be 'auto' or 'N:SHARE', got {policy!r}") from exc
    if not 2 <= count <= 4096:
        raise ValueError(f"block policy needs 2..4096 blocks, got {count}")
    if not 0.0 < fraction <= 1.0:
        raise ValueError(f"block policy share must be in (0, 1], got {fraction}")


def _check_lossless_options(mode, prune_ratio, side_dtype, layer_codebook_sizes,
                            row_codebook_shares, block_policies, codebook_blocks) -> None:
    """A lossless archive has to decode to its input, so every lossy option is refused."""
    if mode != "lossless":
        return
    if float(prune_ratio) > 0.0:
        raise ValueError("lossless mode cannot prune: pruning zeroes weights, which is a loss")
    if side_dtype == "fp16":
        raise ValueError(
            "lossless mode stores tensors whole, so --side-dtype fp16 would round them"
        )
    if layer_codebook_sizes or row_codebook_shares or block_policies or codebook_blocks:
        raise ValueError(
            "lossless mode has no codebooks: drop the per-layer, per-row and block options"
        )


def _check_row_codebook_shares(shares: Dict[str, object]) -> None:
    """Reject a row budget that is not a fraction of the all-rows-at-K cost, or 'auto'."""
    for name, share in shares.items():
        if _row_auto_knobs(share) is not None:
            continue
        if not 0.0 < float(share) <= 1.0:
            raise ValueError(
                f"row_codebook_shares[{name!r}] must be in (0, 1], got {share}"
            )


def _to_numpy(value) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


# -- container -------------------------------------------------------------
# Two serialisations of the same artifact. "zip" is torch.save: portable and
# inspectable, but every tensor object costs roughly 290 bytes of framing, which on
# a model with 225 tensors swamps the payload. "packed" writes a zlib-compressed
# JSON header followed by the raw tensor bytes, so the framing is paid once.
PACKED_MAGIC = b"THEBAT-PACKED\x00"
PACKED_VERSION = 1
DEFLATE_MAGIC = b"THEBAT-DEFLATE\x00"
CONTAINERS = ("zip", "packed", "deflate")
_TUPLE_KEY = "__tuple__"
_TENSOR_KEY = "__tensor__"
_NUMPY_NATIVE = {
    torch.float32, torch.float64, torch.int64, torch.int32,
    torch.int16, torch.int8, torch.uint8, torch.bool,
}


def _numpy_dtype(dtype: torch.dtype):
    return torch.empty(0, dtype=dtype).numpy().dtype


def _torch_save_bytes(artifact: Dict) -> bytes:
    buffer = io.BytesIO()
    torch.save(artifact, buffer)
    return buffer.getvalue()


def _pack_node(node, blobs, cursor):
    """Replace tensors with byte-range descriptions; collect their raw bytes."""
    if isinstance(node, torch.Tensor):
        tensor = node.detach().cpu().contiguous()
        view = tensor if tensor.dtype in _NUMPY_NATIVE else tensor.view(torch.int16)
        raw = view.numpy().tobytes()
        blobs.append(raw)
        spec = [str(tensor.dtype).replace("torch.", ""), list(tensor.shape),
                cursor[0], len(raw)]
        cursor[0] += len(raw)
        return {_TENSOR_KEY: spec}
    if isinstance(node, tuple):
        return {_TUPLE_KEY: [_pack_node(item, blobs, cursor) for item in node]}
    if isinstance(node, list):
        return [_pack_node(item, blobs, cursor) for item in node]
    if isinstance(node, dict):
        return {str(key): _pack_node(value, blobs, cursor) for key, value in node.items()}
    if isinstance(node, np.generic):
        return node.item()
    if isinstance(node, (bool, int, float, str)) or node is None:
        return node
    raise TypeError(f"cannot pack {type(node)!r} into a .thebat container")


def pack_artifact(artifact: Dict) -> bytes:
    """Serialise an archive as one header plus contiguous tensor bytes."""
    blobs: list = []
    header = {"version": PACKED_VERSION, "value": _pack_node(artifact, blobs, [0])}
    encoded = zlib.compress(
        json.dumps(header, separators=(",", ":")).encode("utf-8"), 9
    )
    return PACKED_MAGIC + struct.pack("<I", len(encoded)) + encoded + b"".join(blobs)


def _unpack_node(node, payload):
    if isinstance(node, dict):
        if _TENSOR_KEY in node:
            name, shape, offset, length = node[_TENSOR_KEY]
            dtype = getattr(torch, name)
            storage = dtype if dtype in _NUMPY_NATIVE else torch.int16
            count = length // storage.itemsize
            array = np.frombuffer(payload, dtype=_numpy_dtype(storage), count=count,
                                  offset=offset).copy()
            tensor = torch.from_numpy(array)
            if storage is not dtype:
                tensor = tensor.view(dtype)
            return tensor.reshape(shape)
        if _TUPLE_KEY in node:
            return tuple(_unpack_node(item, payload) for item in node[_TUPLE_KEY])
        return {key: _unpack_node(value, payload) for key, value in node.items()}
    if isinstance(node, list):
        return [_unpack_node(item, payload) for item in node]
    return node


def pack_deflated(artifact: Dict) -> bytes:
    """Packed stream, then zlib -9 over the whole thing.

    The entropy coder only prices the symbols it is given: the per-channel scales,
    passthrough tensors and the sparse value stream are stored as raw bytes, and an
    order-0 code cannot see repeated byte patterns in its own output. A deflate pass
    over the packed stream recovers 4% of a ternary archive and up to 30% of a sparse
    one (paper section 5.22), which is why this container exists.
    """
    return DEFLATE_MAGIC + zlib.compress(pack_artifact(artifact), 9)


def unpack_deflated(data: bytes) -> Dict:
    """Rebuild an archive written by :func:`pack_deflated`."""
    if not data.startswith(DEFLATE_MAGIC):
        raise ValueError("not a deflated .thebat container")
    return unpack_artifact(zlib.decompress(data[len(DEFLATE_MAGIC):]))


def unpack_artifact(data: bytes) -> Dict:
    """Rebuild an archive written by :func:`pack_artifact`."""
    if not data.startswith(PACKED_MAGIC):
        raise ValueError("not a packed .thebat container")
    start = len(PACKED_MAGIC)
    (header_length,) = struct.unpack("<I", data[start:start + 4])
    body = start + 4
    header = json.loads(zlib.decompress(data[body:body + header_length]).decode("utf-8"))
    if header.get("version") != PACKED_VERSION:
        raise ValueError(f"unsupported packed container version {header.get('version')!r}")
    return _unpack_node(header["value"], memoryview(data)[body + header_length:])


def _huffman_lengths(freqs: np.ndarray) -> np.ndarray:
    """Code length per symbol for a Huffman tree built from ``freqs``."""
    freqs = np.asarray(freqs, dtype=np.float64)
    lengths = np.zeros(len(freqs), dtype=np.uint8)
    used = np.flatnonzero(freqs > 0)
    if used.size == 0:
        return lengths
    if used.size == 1:
        lengths[used[0]] = 1
        return lengths

    # Heap entries are (frequency, node id). Node ids at or above ``next_id``
    # are internal nodes; leaves keep their symbol index.
    next_id = int(used.size) + len(freqs)
    heap = [(float(freqs[i]), int(i)) for i in used]
    heapq.heapify(heap)
    children: Dict[int, Tuple[int, int]] = {}
    node_id = next_id

    while len(heap) > 1:
        f_left, left = heapq.heappop(heap)
        f_right, right = heapq.heappop(heap)
        children[node_id] = (left, right)
        heapq.heappush(heap, (f_left + f_right, node_id))
        node_id += 1

    root = heap[0][1]
    stack = [(root, 0)]
    while stack:
        node, depth = stack.pop()
        if node in children:
            left, right = children[node]
            stack.append((left, depth + 1))
            stack.append((right, depth + 1))
        else:
            lengths[node] = min(depth, 255)
    return lengths


def code_lengths_from_frequencies(
    freqs: np.ndarray, max_length: int = MAX_CODE_LENGTH
) -> np.ndarray:
    """Huffman code lengths, flattened if the tree would exceed ``max_length``.

    Squaring the frequencies would *sharpen* the distribution; taking square
    roots flattens it, which shortens the deepest codes.  If that still does not
    fit, a fixed-length code is used, which is still a valid prefix code.
    """
    freqs = np.asarray(freqs, dtype=np.float64)
    used = int(np.count_nonzero(freqs > 0))
    if used == 0:
        return np.zeros(len(freqs), dtype=np.uint8)

    current = freqs.copy()
    for _ in range(16):
        lengths = _huffman_lengths(current)
        if int(lengths.max()) <= max_length:
            return lengths
        current = np.sqrt(np.maximum(current, 1.0))

    width = max(1, int(np.ceil(np.log2(used))))
    lengths = np.zeros(len(freqs), dtype=np.uint8)
    lengths[freqs > 0] = width
    return lengths


def _canonical_codes(lengths: np.ndarray) -> np.ndarray:
    """Assign canonical codes: shortest codes first, symbol order within a length."""
    codes = np.zeros(len(lengths), dtype=np.uint32)
    if lengths.size == 0:
        return codes
    code = 0
    for length in range(1, int(lengths.max()) + 1):
        for symbol in np.flatnonzero(lengths == length):
            codes[symbol] = code
            code += 1
        code <<= 1
    return codes


class HuffmanCoder:
    """Canonical Huffman encoder/decoder over a fixed symbol alphabet."""

    def __init__(self, lengths):
        self.lengths = _to_numpy(lengths).astype(np.uint8).reshape(-1)
        self.num_symbols = int(self.lengths.size)
        self.max_length = int(self.lengths.max()) if self.num_symbols else 0
        if self.max_length > MAX_CODE_LENGTH:
            raise ValueError(
                f"max code length {self.max_length} exceeds {MAX_CODE_LENGTH}"
            )
        self.codes = _canonical_codes(self.lengths)
        self._lut_symbol, self._lut_length = self._build_lut()
        self._packed = None
        self._uniform = None

    @classmethod
    def from_frequencies(cls, freqs) -> "HuffmanCoder":
        return cls(code_lengths_from_frequencies(_to_numpy(freqs).reshape(-1)))

    @classmethod
    def from_symbols(cls, symbols, num_symbols: int) -> "HuffmanCoder":
        symbols = _to_numpy(symbols).astype(np.int64).reshape(-1)
        freqs = np.bincount(symbols, minlength=num_symbols)
        return cls.from_frequencies(freqs[:num_symbols])

    def _build_lut(self) -> Tuple[np.ndarray, np.ndarray]:
        """Lookup table from the next ``max_length`` bits to (symbol, length)."""
        if self.max_length == 0:
            return np.zeros(1, dtype=np.int64), np.zeros(1, dtype=np.int64)
        size = 1 << self.max_length
        lut_symbol = np.full(size, -1, dtype=np.int64)
        lut_length = np.zeros(size, dtype=np.int64)
        for symbol in range(self.num_symbols):
            length = int(self.lengths[symbol])
            if length == 0:
                continue
            span = 1 << (self.max_length - length)
            start = int(self.codes[symbol]) << (self.max_length - length)
            lut_symbol[start : start + span] = symbol
            lut_length[start : start + span] = length
        return lut_symbol, lut_length

    def encoded_bits(self, symbols) -> int:
        symbols = _to_numpy(symbols).astype(np.int64).reshape(-1)
        if symbols.size == 0:
            return 0
        return int(self.lengths[symbols].astype(np.int64).sum())

    def encode(self, symbols) -> Tuple[np.ndarray, int]:
        """Encode symbols into big-endian packed bytes plus the exact bit count."""
        symbols = _to_numpy(symbols).astype(np.int64).reshape(-1)
        if symbols.size == 0:
            return np.zeros(0, dtype=np.uint8), 0

        if int(symbols.max()) >= self.num_symbols:
            raise ValueError(
                f"symbol {int(symbols.max())} is outside the {self.num_symbols}-symbol "
                "alphabet of this code"
            )

        lengths = self.lengths[symbols].astype(np.int64)
        if np.any(lengths == 0):
            bad = int(symbols[lengths == 0][0])
            raise ValueError(f"symbol {bad} has no code (zero frequency)")

        codes = self.codes[symbols].astype(np.int64)
        offsets = np.cumsum(lengths) - lengths
        total_bits = int(lengths.sum())
        bits = np.zeros(total_bits, dtype=np.uint8)
        for bit_index in range(int(lengths.max())):
            active = lengths > bit_index
            shift = lengths[active] - 1 - bit_index
            bits[offsets[active] + bit_index] = ((codes[active] >> shift) & 1).astype(
                np.uint8
            )

        # packbits pads the final byte with zeros; ``total_bits`` records the
        # real length so the padding is ignored on decode.
        return np.packbits(bits), total_bits

    def decode(self, data, nbits: int, count: int, bit_offset: int = 0) -> np.ndarray:
        """Decode ``count`` symbols from ``data`` (exactly ``nbits`` valid bits).

        ``bit_offset`` starts decoding at that bit, which is how a symbol checkpoint
        recorded by :meth:`encode_checkpointed` is used: the prefix is never touched.
        """
        count = int(count)
        nbits = int(nbits)
        bit_offset = int(bit_offset)
        if count == 0:
            return np.zeros(0, dtype=np.int64)
        if self.max_length == 0:
            raise ValueError("cannot decode with an empty code")

        bits = np.unpackbits(_to_numpy(data).astype(np.uint8).reshape(-1))
        if nbits > bits.size:
            raise ValueError(f"need {nbits} bits but only {bits.size} are available")
        if not 0 <= bit_offset <= nbits:
            raise ValueError(f"bit offset {bit_offset} outside the {nbits}-bit stream")

        width, table = self._uniform_length()
        if width:
            return self._decode_uniform(bits, nbits, count, bit_offset, width, table)

        stream = bits[bit_offset:nbits]
        available = stream.size

        # Only build windows for the bits these symbols can occupy. Without this a
        # 1,024-symbol seek into a 4M-weight layer still builds a window per remaining
        # bit, which is where the whole saving goes.
        limit = min(available, max(self.max_length * count, 1))
        while True:
            out, complete = self._decode_windows(stream, limit, count, bit_offset)
            if complete or limit >= available:
                break
            limit = min(available, max(2 * limit, limit + 1024))
        if len(out) < count:
            raise ValueError(f"bitstream exhausted after {len(out)} of {count} symbols")
        return np.array(out, dtype=np.int64)

    def _uniform_length(self):
        """``(width, table)`` when every symbol has the same code length, else ``(0, None)``.

        A single width makes the code stream a fixed-stride array, so decoding is a
        reshape and one table lookup instead of a per-symbol walk. Codebook alphabets
        with a power-of-two size land here: sixteen equiprobable symbols are four bits
        each, which is the mode §5.49 spent its round on.
        """
        if self._uniform is None:
            used = self.lengths[self.lengths > 0]
            width = int(used[0]) if used.size and bool(np.all(used == used[0])) else 0
            table = None
            if width:
                table = np.full(1 << width, -1, dtype=np.int64)
                for symbol in range(self.num_symbols):
                    if self.lengths[symbol]:
                        table[int(self.codes[symbol])] = symbol
            self._uniform = (width, table)
        return self._uniform

    def uniform_width(self) -> int:
        """The code width every symbol shares, or 0 when the lengths differ."""
        return self._uniform_length()[0]

    def _decode_uniform(self, bits, nbits: int, count: int, bit_offset: int,
                        width: int, table) -> np.ndarray:
        """Vectorised decode for a fixed code width, bit-exact with the walk below."""
        end = bit_offset + count * width
        if end > nbits:
            available = max(nbits - bit_offset, 0) // width
            raise ValueError(
                f"bitstream exhausted after {available} of {count} symbols"
            )
        block = bits[bit_offset:end]
        if width == 1:
            index = block.astype(np.int64)
        else:
            index = block.reshape(count, width).dot(1 << np.arange(width - 1, -1, -1))
        out = table[index]
        bad = np.flatnonzero(out < 0)
        if bad.size:
            raise ValueError(
                f"invalid code at bit offset {bit_offset + int(bad[0]) * width}"
            )
        return out

    def _decode_windows(self, stream, limit: int, count: int, base_offset: int):
        """Decode from the first ``limit`` bits of ``stream``; say whether it finished."""
        max_length = self.max_length
        padded = np.concatenate(
            [stream[: limit + max_length], np.zeros(max_length, dtype=np.uint8)]
        )
        windows = np.zeros(limit, dtype=np.uint16)
        for offset in range(max_length):
            windows = (windows << 1) | padded[offset : offset + limit].astype(np.uint16)

        # A single packed table (symbol << 5 | length) plus Python lists is about
        # 4x faster than two numpy lookups per symbol: numpy scalar indexing costs
        # ~100ns on its own, which dominated decoding. Symbols are converted to a
        # list in chunks so a large layer never holds one giant Python list.
        table = self._packed_table()
        out: list = []
        append = out.append
        position = 0
        index = 0
        chunk = self._CHUNK
        base = 0
        while index < count and base < limit:
            block = windows[base : base + chunk].tolist()
            end = base + len(block)
            while position < end and index < count:
                entry = table[block[position - base]]
                if entry < 0:
                    raise ValueError(
                        f"invalid code at bit offset {base_offset + position}"
                    )
                append(entry >> 5)
                position += entry & 31
                index += 1
            base += chunk
        return out, index >= count

    def encode_checkpointed(self, symbols, every: int = 4096):
        """Encode, plus ``(symbol_index, bit_offset)`` seek points every ``every`` symbols.

        Huffman codes are not self-synchronising, so a decoder cannot find a symbol
        boundary on its own. Recording one every few thousand symbols costs a few bytes
        and turns a whole-layer decode into a seek plus a short decode.
        """
        data, nbits = self.encode(symbols)
        return data, nbits, self.checkpoints_for(symbols, every)

    def checkpoints_for(self, symbols, every: int = 4096):
        """Seek points for an already-coded symbol stream (no re-encoding)."""
        symbols = _to_numpy(symbols).astype(np.int64).reshape(-1)
        if every <= 0 or symbols.size == 0:
            return []
        lengths = self.lengths[symbols].astype(np.int64)
        offsets = np.cumsum(lengths) - lengths
        return [
            (int(index), int(offsets[index]))
            for index in range(0, symbols.size, int(every))
        ]

    _CHUNK = 1 << 18

    def _packed_table(self) -> list:
        """Cache of ``symbol << 5 | length`` per window, as a Python list."""
        if self._packed is None:
            self._packed = ((self._lut_symbol << 5) | self._lut_length).tolist()
        return self._packed

    def average_bits(self, symbols) -> float:
        symbols = _to_numpy(symbols).astype(np.int64).reshape(-1)
        if symbols.size == 0:
            return 0.0
        return self.encoded_bits(symbols) / symbols.size


class RansCoder:
    """Static order-0 range coder (byte-wise rANS) over a fixed alphabet.

    Huffman charges a whole number of bits per symbol, which on a three-symbol alphabet
    costs up to 12% of the payload when the distribution is skewed (paper section 5.47).
    This coder charges -log2 p, so its rate is the entropy of the stream it is given.

    The model is static and per layer: the caller quantises the symbol counts to a
    12-bit frequency table, which is stored beside the stream. Encoding walks the
    symbols backwards and pushes bytes with the usual rANS renormalisation, so a
    decoder reads the stream forwards: a 4-byte initial state followed by the
    renormalisation bytes. ``decode`` is exact — the round trip is asserted in the
    test suite and in the probe that measured it.
    """

    SCALE_BITS = 12
    SCALE = 1 << SCALE_BITS
    L = 1 << 23

    @classmethod
    def frequencies(cls, symbols, alphabet: int) -> np.ndarray:
        """Symbol counts scaled to sum to ``SCALE``, every present symbol kept."""
        symbols = _to_numpy(symbols).astype(np.int64).reshape(-1)
        counts = np.bincount(symbols, minlength=int(alphabet)).astype(np.int64)
        freqs = np.zeros(int(alphabet), dtype=np.int64)
        present = counts > 0
        freqs[present] = np.maximum(1, np.floor(counts[present] * cls.SCALE / counts.sum()))
        while freqs.sum() < cls.SCALE:
            freqs[int(np.argmax(counts))] += 1
        while freqs.sum() > cls.SCALE:
            room = np.flatnonzero(freqs > 1)
            freqs[room[int(np.argmax(freqs[room]))]] -= 1
        return freqs

    @classmethod
    def encode(cls, symbols, freqs) -> bytes:
        """Encode ``symbols``; returns the initial state followed by the payload bytes."""
        symbols = _to_numpy(symbols).astype(np.int64).reshape(-1)
        freqs = _to_numpy(freqs).astype(np.int64).reshape(-1)
        cumulative = np.concatenate(([0], np.cumsum(freqs)[:-1]))
        freq_list, cum_list = freqs.tolist(), cumulative.tolist()
        state = cls.L
        emitted = bytearray()
        x_max_base = (cls.L >> cls.SCALE_BITS) << 8
        for symbol in symbols[::-1].tolist():
            freq = freq_list[symbol]
            x_max = x_max_base * freq
            while state >= x_max:
                emitted.append(state & 0xFF)
                state >>= 8
            state = ((state // freq) << cls.SCALE_BITS) + (state % freq) + cum_list[symbol]
        return state.to_bytes(4, "little") + bytes(emitted[::-1])

    @classmethod
    def decode(cls, stream, count: int, freqs) -> np.ndarray:
        """Decode exactly ``count`` symbols from a stream written by :meth:`encode`."""
        if isinstance(stream, (bytes, bytearray, memoryview)):
            stream = bytes(stream)
        else:
            stream = bytes(_to_numpy(stream).astype(np.uint8).reshape(-1))
        freqs = _to_numpy(freqs).astype(np.int64).reshape(-1)
        cumulative = np.concatenate(([0], np.cumsum(freqs)[:-1]))
        lut = np.repeat(np.arange(freqs.size), freqs).tolist()
        cum_list = cumulative.tolist()
        state = int.from_bytes(stream[:4], "little")
        position = 4
        mask = cls.SCALE - 1
        out = np.empty(int(count), dtype=np.int64)
        for index in range(int(count)):
            slot = state & mask
            symbol = lut[slot]
            state = freqs[symbol] * (state >> cls.SCALE_BITS) + slot - cum_list[symbol]
            while state < cls.L:
                if position >= len(stream):
                    raise ValueError(
                        f"rANS stream exhausted after {index} of {count} symbols"
                    )
                state = (state << 8) | stream[position]
                position += 1
            out[index] = symbol
        if position != len(stream):
            raise ValueError(f"rANS stream has {len(stream) - position} unused bytes")
        return out


class EntropyCoder:
    """Shannon entropy measurement plus Huffman coding helpers."""

    @staticmethod
    def entropy(values, num_symbols: Optional[int] = None) -> float:
        """Empirical entropy of ``values`` in bits/symbol."""
        values = _to_numpy(values).astype(np.int64).reshape(-1)
        if values.size == 0:
            return 0.0
        minlength = 0 if num_symbols is None else int(num_symbols)
        counts = np.bincount(values, minlength=minlength).astype(np.float64)
        probs = counts[counts > 0] / counts.sum()
        return float(-(probs * np.log2(probs)).sum())

    @staticmethod
    def estimate_compression(indices, codebook_bits: float) -> Dict[str, float]:
        """Entropy of an index stream versus a fixed-width encoding."""
        entropy = EntropyCoder.entropy(indices)
        return {
            "uniform_bits": float(codebook_bits),
            "entropy_bits": entropy,
            "savings_percent": (1.0 - entropy / codebook_bits) * 100.0
            if codebook_bits > 0
            else 0.0,
        }

    @staticmethod
    def huffman(symbols, num_symbols: int) -> HuffmanCoder:
        return HuffmanCoder.from_symbols(symbols, num_symbols)


class CodebookGenerator:
    """K-means codebook for weight sharing.

    Centroids are *signed* (weights are clustered as they are, not by
    magnitude), so negative weights are preserved.
    """

    def __init__(
        self,
        codebook_size: int = 64,
        iterations: int = 12,
        max_fit_samples: int = 65536,
        seed: int = 0,
    ):
        if not MIN_CODEBOOK_SIZE <= codebook_size <= MAX_CODEBOOK_SIZE:
            raise ValueError(
                f"codebook_size must be in [{MIN_CODEBOOK_SIZE}, {MAX_CODEBOOK_SIZE}], "
                f"got {codebook_size}"
            )
        self.codebook_size = int(codebook_size)
        self.iterations = int(iterations)
        self.max_fit_samples = int(max_fit_samples)
        self.seed = int(seed)

    def _init_centroids(self, data: torch.Tensor) -> torch.Tensor:
        k = self.codebook_size
        if data.numel() == 0:
            return torch.zeros(k)
        steps = (torch.arange(k, dtype=torch.float64) + 0.5) / k
        init = torch.quantile(data.to(torch.float64), steps)
        # Duplicate centroids (e.g. mostly-zero tensors) are replaced by values
        # drawn from the data so clusters stay distinct.
        if torch.unique(init).numel() < k:
            generator = torch.Generator().manual_seed(self.seed)
            picks = torch.randint(0, data.numel(), (k,), generator=generator)
            jittered = data.reshape(-1).to(torch.float64)[picks]
            mask = torch.zeros(k, dtype=torch.bool)
            seen = set()
            for index, value in enumerate(init.tolist()):
                rounded = round(float(value), 12)
                if rounded in seen:
                    mask[index] = True
                else:
                    seen.add(rounded)
            init[mask] = jittered[mask]
        return init.to(torch.float32)

    def assign(self, flat: torch.Tensor, codebook: torch.Tensor, chunk: int = 1 << 20):
        """Nearest-centroid index for each element (chunked to bound memory)."""
        k = int(codebook.numel())
        flat = flat.to(torch.float32).reshape(-1)
        indices = torch.empty(flat.numel(), dtype=torch.int64)
        step = max(1, chunk // max(k, 1))
        centroids = codebook.reshape(1, k)
        for start in range(0, flat.numel(), step):
            segment = flat[start : start + step].unsqueeze(1)
            indices[start : start + step] = (segment - centroids).abs().argmin(dim=1)
        return indices

    def fit(self, tensor: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (codebook, indices reshaped like ``tensor``)."""
        flat = tensor.detach().to(torch.float32).reshape(-1)
        if flat.numel() == 0:
            return torch.zeros(self.codebook_size), torch.zeros_like(flat, dtype=torch.int64)

        if flat.numel() > self.max_fit_samples:
            stride = flat.numel() // self.max_fit_samples
            sample = flat[::stride][: self.max_fit_samples]
        else:
            sample = flat

        centroids = self._init_centroids(sample)
        for _ in range(self.iterations):
            assignment = self.assign(sample, centroids)
            totals = torch.zeros(self.codebook_size, dtype=torch.float32)
            totals.scatter_add_(0, assignment, sample.to(torch.float32))
            counts = torch.bincount(assignment, minlength=self.codebook_size).to(
                torch.float32
            )
            nonempty = counts > 0
            # Empty clusters keep their previous centroid.
            centroids[nonempty] = totals[nonempty] / counts[nonempty]

        indices = self.assign(flat, centroids)
        return centroids, indices.reshape(tensor.shape)

    # Backwards-compatible name used by the original API.
    def build_codebook(self, tensor: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.fit(tensor)

    def reconstruct(self, codebook: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        return codebook.reshape(-1)[indices.reshape(-1)].reshape(indices.shape)


class StructuredWeightSharing:
    """Encode one weight tensor as a codebook plus Huffman-coded indices."""

    def __init__(self, codebook_size: int = 64):
        self.codebook_gen = CodebookGenerator(codebook_size)
        self.entropy_coder = EntropyCoder()
        self.codebook_size = codebook_size

    def compress_layer(self, weight: torch.Tensor) -> Dict[str, object]:
        original_bits = int(weight.numel()) * BITS_PER_FP32
        codebook, indices = self.codebook_gen.fit(weight)
        flat_indices = indices.reshape(-1).to(torch.int64).numpy()

        coder = HuffmanCoder.from_symbols(flat_indices, self.codebook_size)
        data, nbits = coder.encode(flat_indices)
        codebook_bits = int(codebook.numel()) * BITS_PER_FP32
        compressed_bits = nbits + codebook_bits + int(coder.lengths.size) * 8

        return {
            "codebook": codebook,
            "indices": indices,
            "code_lengths": torch.from_numpy(coder.lengths.copy()),
            "data": torch.from_numpy(data.copy()),
            "nbits": nbits,
            "original_bits": original_bits,
            "compressed_bits": compressed_bits,
            "compression_ratio": original_bits / max(compressed_bits, 1),
            "bits_per_weight": compressed_bits / max(weight.numel(), 1),
            "entropy_analysis": self.entropy_coder.estimate_compression(
                flat_indices, float(np.log2(self.codebook_size))
            ),
        }

    def decompress_layer(self, layer: Dict[str, object]) -> torch.Tensor:
        coder = HuffmanCoder(_to_numpy(layer["code_lengths"]))
        count = int(layer["numel"]) if "numel" in layer else int(
            torch.as_tensor(layer["shape"]).prod().item()
        )
        symbols = coder.decode(_to_numpy(layer["data"]), int(layer["nbits"]), count)
        codebook = torch.as_tensor(layer["codebook"])
        indices = torch.from_numpy(symbols.astype(np.int64))
        return codebook.reshape(-1)[indices].reshape(tuple(layer["shape"]))


def _gap_symbols(gaps: torch.Tensor) -> np.ndarray:
    """Encode position gaps as symbols below 256; larger gaps become 255-chunks."""
    symbols: list = []
    for gap in gaps.tolist():
        while gap >= 255:
            symbols.append(255)
            gap -= 255
        symbols.append(int(gap))
    return np.asarray(symbols, dtype=np.uint8)


def _positions_from_symbols(symbols: np.ndarray) -> np.ndarray:
    """Absolute positions from gap symbols, where 255 chunks extend the current gap.

    The walk this replaced was a Python loop over every symbol, which is the wrong shape
    for a layer with 30k of them: the 255s accumulate into the next gap, and a cumulative
    sum over the gaps is the same answer without the loop.
    """
    symbols = np.asarray(symbols, dtype=np.int64).reshape(-1)
    stops = np.flatnonzero(symbols != 255)
    if stops.size == 0:
        return np.zeros(0, dtype=np.int64)
    # runs[i] is the number of 255s in symbols[:i], so the chunks attached to a stop sit
    # between it and the stop before it.
    runs = np.zeros(symbols.size + 1, dtype=np.int64)
    np.cumsum(symbols == 255, out=runs[1:])
    previous = np.concatenate(([0], stops[:-1] + 1))
    gaps = symbols[stops] + 255 * (runs[stops + 1] - runs[previous])
    return np.cumsum(gaps)


class SparseIndexCoder:
    """Sparse storage: 8-bit values at Huffman-coded positions.

    Only the largest-magnitude weights are kept. This is the code the rate-floor
    section asks for: at 95% sparsity the average gap between survivors is 20, so a
    fixed-width index would cost more than the value it addresses. Positions are
    therefore delta-encoded and Huffman-coded, with gaps of 255 or more split into
    255-chunks so the alphabet stays at 256 symbols.
    """

    def __init__(self, sparsity: float = 0.95, value_bits: int = 8):
        if not 0.0 < float(sparsity) < 1.0:
            raise ValueError(f"sparsity must be in (0, 1), got {sparsity}")
        self.sparsity = float(sparsity)
        self.value_bits = int(value_bits)
        self.quantizer = UniformQuantizer(self.value_bits)

    def compress_layer(self, weight: torch.Tensor) -> Dict[str, object]:
        """Quantise the surviving weights and code their positions."""
        flat = flatten_out_channels(weight).to(torch.float32)
        codes, scale = self.quantizer.quantize_tensor(weight)
        numel = int(flat.numel())
        keep = max(1, min(int(round((1.0 - self.sparsity) * numel)), numel))

        magnitude = flat.reshape(-1).abs()
        indices = torch.topk(magnitude, keep).indices.sort().values
        gaps = torch.diff(indices, prepend=torch.zeros(1, dtype=indices.dtype))
        symbols = _gap_symbols(gaps)

        coder = HuffmanCoder.from_symbols(symbols, 256)
        data, nbits = coder.encode(symbols)
        # Codes are integers in [-127, 127] at 8 bits; shift them into bytes.
        stored = (codes.reshape(-1)[indices] + 128).clamp(0, 255).to(torch.uint8)

        # The value stream is stored raw here. ModelCompressor optionally Huffman-codes
        # it once per archive, from a table shared by every sparse layer: a per-layer
        # table costs 256 bytes, which swallows the gain on small tensors.
        layer = {
            "scale": scale.to(torch.float32),
            "values": stored,
            "data": torch.from_numpy(np.asarray(data).copy()),
            "nbits": int(nbits),
            "code_lengths": torch.from_numpy(coder.lengths.copy()),
            "position_symbols": int(symbols.size),
            "nnz": keep,
            "channels": int(scale.numel()),
        }
        layer["payload_bits"] = int(
            keep * self.value_bits
            + int(nbits)
            + len(coder.lengths) * 8
            + int(scale.numel()) * BITS_PER_FP32
        )
        return layer

    def decode_layer(self, layer: Dict[str, object]) -> torch.Tensor:
        """Rebuild the dense tensor from positions and values."""
        shape = tuple(int(d) for d in layer["shape"])
        numel = int(torch.as_tensor(shape).prod().item())
        coder = HuffmanCoder(_to_numpy(layer["code_lengths"]))
        symbols = coder.decode(
            _to_numpy(layer["data"]), int(layer["nbits"]), int(layer["position_symbols"])
        )

        # Gaps are cumulative: 255-chunks contribute to the current gap, and each
        # terminating symbol closes it at the running absolute position.
        indices = torch.as_tensor(_positions_from_symbols(symbols), dtype=torch.int64)

        scale = torch.as_tensor(layer["scale"], dtype=torch.float32)
        channels = max(int(scale.numel()), 1)
        rest = max(numel // channels, 1)
        if "value_data" in layer:
            value_coder = HuffmanCoder(_to_numpy(layer["value_lengths"]))
            symbols = value_coder.decode(
                _to_numpy(layer["value_data"]), int(layer["value_nbits"]), int(layer["nnz"])
            )
            codes = torch.as_tensor(symbols, dtype=torch.int64) - 128
        else:
            codes = torch.as_tensor(layer["values"], dtype=torch.int64) - 128

        dense = torch.zeros(numel, dtype=torch.float32)
        dense[indices] = codes.to(torch.float32) * scale[indices // rest]
        dtype = getattr(torch, str(layer.get("dtype", "float32")), torch.float32)
        return dense.reshape(shape).to(dtype)


PATCH_FORMAT = "the-bat-patch"


class ModelCompressor:
    """End-to-end: pruning + 1-bit quantization or weight sharing + Huffman.

    The result is an archive dict that can be saved with :meth:`save` and read
    back with :meth:`load`; :meth:`decompress` rebuilds the state dict.
    """

    FORMAT = "the-bat"
    # Version 2 is the Huffman format; version 3 adds the optional rANS coder (§5.47).
    # A reader accepts anything up to MAX_VERSION and refuses newer archives.
    VERSION = 2
    MAX_VERSION = 3
    MODES = ("ternary", "codebook", "sparse", "lossless")
    ENTROPY_CODERS = ("huffman", "rans")

    def __init__(
        self,
        mode: str = "ternary",
        threshold: float = 0.1,
        codebook_size: int = 64,
        block_size: int = 8,
        prune_ratio: float = 0.0,
        sparsity: float = 0.95,
        scale: str = "mean",
        container: str = "zip",
        auto_objective: str = "sse",
        min_weight_numel: int = 64,
        dtype_aware: bool = True,
        checkpoint_every: int = 0,
        code_values: bool = False,
        side_dtype: str = "fp32",
        entropy: str = "huffman",
        flat: bool = False,
        layer_codebook_sizes: Optional[Dict[str, int]] = None,
        row_codebook_shares: Optional[Dict[str, float]] = None,
        codebook_blocks: int = 0,
        block_share: float = 1.0,
        block_policies: Optional[Dict[str, object]] = None,
    ):
        if mode not in self.MODES:
            raise ValueError(f"mode must be one of {self.MODES}, got {mode!r}")
        if container not in CONTAINERS:
            raise ValueError(f"container must be one of {CONTAINERS}, got {container!r}")
        if auto_objective not in AUTO_OBJECTIVES:
            raise ValueError(
                f"auto_objective must be one of {AUTO_OBJECTIVES}, got {auto_objective!r}"
            )
        if not 0.0 <= prune_ratio < 1.0:
            raise ValueError(f"prune_ratio must be in [0, 1), got {prune_ratio}")
        if not 0.0 < float(sparsity) < 1.0:
            raise ValueError(f"sparsity must be in (0, 1), got {sparsity}")
        if side_dtype not in ("fp32", "fp16"):
            raise ValueError(f"side_dtype must be 'fp32' or 'fp16', got {side_dtype!r}")
        _check_lossless_options(mode, prune_ratio, side_dtype, layer_codebook_sizes,
                                row_codebook_shares, block_policies, codebook_blocks)
        if flat and entropy != "huffman":
            raise ValueError("flat codes are Huffman-only; rANS stores a frequency table")
        if entropy not in self.ENTROPY_CODERS:
            raise ValueError(
                f"entropy must be one of {self.ENTROPY_CODERS}, got {entropy!r}"
            )
        if entropy == "rans" and mode == "sparse":
            raise ValueError(
                "entropy='rans' covers ternary and codebook modes; sparse mode stores "
                "positions and values, which are still Huffman-coded"
            )
        if entropy == "rans" and int(checkpoint_every) > 0:
            raise ValueError(
                "random-access checkpoints are a Huffman feature; an rANS stream is "
                "decoded from its start, so entropy='rans' cannot seek"
            )
        if scale not in ("mean", "ls"):
            raise ValueError(f"scale must be 'mean' or 'ls', got {scale!r}")
        if isinstance(threshold, str):
            if threshold != "auto":
                raise ValueError(f"threshold must be a float or 'auto', got {threshold!r}")
            self.auto_threshold = True
            threshold = AUTO_REFERENCE
        else:
            self.auto_threshold = False
        self.mode = mode
        self.sparsity = float(sparsity)
        self.scale_mode = str(scale)
        self.threshold = float(threshold)
        self.codebook_size = int(codebook_size)
        self.block_size = int(block_size)
        self.prune_ratio = float(prune_ratio)
        self.container = str(container)
        self.auto_objective = str(auto_objective)
        self.min_weight_numel = int(min_weight_numel)
        self.dtype_aware = bool(dtype_aware)
        self.checkpoint_every = int(checkpoint_every)
        self.code_values = bool(code_values)
        self.side_dtype = str(side_dtype)
        self.entropy = str(entropy)
        self.flat = bool(flat)

        self.quantizer = OneBitQuantizer(self.threshold)
        self.pruner = StructuredPruner(self.block_size)
        self.sharer = StructuredWeightSharing(self.codebook_size)
        self.layer_codebook_sizes = {
            str(name): int(size) for name, size in (layer_codebook_sizes or {}).items()
        }
        _check_layer_codebook_sizes(self.layer_codebook_sizes)
        self.row_codebook_shares = {
            str(name): _canonical_row_share(share)
            for name, share in (row_codebook_shares or {}).items()
        }
        _check_row_codebook_shares(self.row_codebook_shares)
        if self.row_codebook_shares and mode != "codebook":
            raise ValueError("row codebooks are a codebook-mode feature")
        self.codebook_blocks = int(codebook_blocks)
        self.block_share = float(block_share)
        _check_codebook_blocks(self.codebook_blocks, self.block_share, mode,
                               self.row_codebook_shares)
        self.block_policies = dict(block_policies or {})
        _check_block_policies(self.block_policies, mode, self.codebook_blocks,
                              self.row_codebook_shares)
        self.sparse_coder = SparseIndexCoder(self.sparsity)

    # -- helpers ---------------------------------------------------------
    @staticmethod
    def state_dict_of(model) -> Dict[str, torch.Tensor]:
        """Accept an ``nn.Module``, a state dict, or a dict wrapping one."""
        if isinstance(model, nn.Module):
            return {k: v.detach().clone() for k, v in model.state_dict().items()}
        if isinstance(model, dict):
            for key in ("state_dict", "model"):
                inner = model.get(key)
                if isinstance(inner, nn.Module):
                    return {k: v.detach().clone() for k, v in inner.state_dict().items()}
                if isinstance(inner, dict) and inner and all(
                    isinstance(v, torch.Tensor) for v in inner.values()
                ):
                    return {k: v.detach().clone() for k, v in inner.items()}
            if model and all(isinstance(v, torch.Tensor) for v in model.values()):
                return {k: v.detach().clone() for k, v in model.items()}
        raise TypeError(
            "expected an nn.Module or a dict of tensors (state dict), "
            f"got {type(model)!r}"
        )

    @staticmethod
    def artifact_bytes(artifact: Dict, container: str = "zip") -> int:
        """Size of the archive when serialised in ``container``.

        ``zip`` is torch.save (within a few dozen bytes of the file on disk, since
        the zip records the file name); ``packed`` is the byte-exact packed stream.
        """
        if container == "packed":
            return len(pack_artifact(artifact))
        if container == "deflate":
            return len(pack_deflated(artifact))
        if container != "zip":
            raise ValueError(f"container must be one of {CONTAINERS}, got {container!r}")
        return len(_torch_save_bytes(artifact))

    def _encode_lossless(self, name: str, tensor: torch.Tensor) -> Dict[str, object]:
        """Store a tensor whole, with its bytes split into significance planes.

        The bytes are exact: nothing is rounded and the profile is the dtype's own. What
        changes is their order. A float32 weight interleaves four bytes per weight, so a
        generic back end sees a fast-alternating stream; writing byte *j* of every weight
        contiguously instead groups the exponent byte with the exponents, which is where
        the redundancy is. Decoding is the inverse permutation plus a reinterpret, so
        ``save -> load -> decompress`` returns the tensor bit for bit.
        """
        whole = tensor.detach().cpu().contiguous()
        itemsize = int(whole.element_size())
        count = int(whole.numel())
        if count:
            planes = whole.reshape(-1).view(torch.uint8).numpy().reshape(count, itemsize).T
        else:
            planes = np.zeros((itemsize, 0), dtype=np.uint8)
        # One stream per plane, because a single deflate stream lets the exponent bytes
        # of one tensor share a Huffman block with the mantissas of the next. That costs
        # 0.5-2.2% on the measured models (paper section 5.75). The exponent plane is the
        # only one with structure, so it is also offered to the rANS coder and kept there
        # when its stream plus the frequency table is smaller than deflate's stream.
        streams, sizes, coders, tables = [], [], [], []
        for index in range(itemsize):
            plane = np.ascontiguousarray(planes[index])
            payload = zlib.compress(plane.tobytes(), 9)
            coder = "deflate"
            if count and index == itemsize - 1:
                freqs = RansCoder.frequencies(plane, 256)
                coded = RansCoder.encode(plane, freqs)
                if len(coded) + freqs.nbytes < len(payload):
                    payload, coder = coded, "rans"
                    tables.append(freqs.astype(np.int16))
            streams.append(payload)
            sizes.append(len(payload))
            coders.append(coder)
        layer = {
            "name": name,
            "kind": "planes",
            "shape": tuple(whole.shape),
            "dtype": str(whole.dtype).replace("torch.", ""),
            "numel": count,
            "itemsize": itemsize,
            "streams": torch.from_numpy(np.frombuffer(b"".join(streams), dtype=np.uint8).copy()),
            "stream_sizes": sizes,
            "coders": coders,
            "payload_bits": itemsize * count * 8,
        }
        if tables:
            layer["tables"] = torch.from_numpy(np.concatenate(tables))
        return layer

    @staticmethod
    def _decode_lossless(layer: Dict[str, object]) -> torch.Tensor:
        """Rebuild the exact tensor from its significance planes."""
        shape = tuple(int(d) for d in layer["shape"])
        dtype = getattr(torch, str(layer.get("dtype", "float32")), torch.float32)
        itemsize = int(layer["itemsize"])
        count = int(layer.get("numel", 0))
        if not count:
            return torch.empty(shape, dtype=dtype)
        if "streams" in layer:
            blob = _to_numpy(layer["streams"]).astype(np.uint8).tobytes()
            tables = _to_numpy(layer.get("tables", torch.zeros(0, dtype=torch.int16)))
            parts, cursor, table_cursor = [], 0, 0
            for size, coder in zip(layer["stream_sizes"], layer["coders"]):
                chunk = blob[cursor:cursor + int(size)]
                cursor += int(size)
                if coder == "rans":
                    table = tables[table_cursor:table_cursor + 256].astype(np.int64)
                    table_cursor += 256
                    parts.append(RansCoder.decode(chunk, count, table).astype(np.uint8))
                else:
                    parts.append(np.frombuffer(zlib.decompress(chunk), dtype=np.uint8))
            planes = np.concatenate(parts) if parts else np.zeros(0, dtype=np.uint8)
        else:
            # Archives written before the per-plane streams keep their single plane array.
            planes = _to_numpy(layer["planes"]).reshape(-1)
        raw = planes.reshape(itemsize, -1).T.reshape(-1).tobytes()
        # The byte order is the machine's, little-endian on every platform this runs on.
        array = np.frombuffer(bytearray(raw), dtype=_numpy_dtype(dtype)).copy()
        return torch.from_numpy(array).reshape(shape)

    def _should_encode(self, tensor: torch.Tensor) -> bool:
        return (
            tensor.is_floating_point()
            and tensor.dim() >= 2
            and tensor.numel() >= self.min_weight_numel
        )

    def _encode_weight(self, name: str, tensor: torch.Tensor) -> Dict[str, object]:
        if self.mode == "lossless":
            return self._encode_lossless(name, tensor)
        weight = tensor.detach().to(torch.float64 if tensor.dtype == torch.float64 else torch.float32)
        original_dtype = str(tensor.dtype).replace("torch.", "")

        if self.prune_ratio > 0.0:
            weight = self.pruner.prune_by_saliency(weight, self.prune_ratio)

        shape = tuple(weight.shape)
        base = {
            "name": name,
            "kind": self.mode,
            "shape": shape,
            "dtype": original_dtype if self.dtype_aware else "float32",
            "numel": int(weight.numel()),
        }

        if self.mode == "ternary":
            ternary, scale = self.quantizer.quantize_tensor(weight)
            if self.scale_mode == "ls":
                scale = self._least_squares_scale(weight, ternary, scale)
            channels = flatten_out_channels(ternary).shape[0]
            # Shift {-1, 0, +1} to the symbol alphabet {0, 1, 2}.
            codes = (flatten_out_channels(ternary) + 1).to(torch.int64).numpy()
            entry = {"scale": scale.to(torch.float32)}
            entry.update(self._code_stream(codes, 3))
            entry.update({"zeros": int((codes == 1).sum()), "channels": channels})
            base.update(entry)
        elif self.mode == "sparse":
            comp = self.sparse_coder.compress_layer(weight)
            # Key order is part of the packed format: the header is JSON, so inserting a
            # field earlier changes how it compresses and with it every published size.
            # ``values`` therefore keeps its original position, and the value-coding
            # fields are only added behind it when the option is on.
            entry = {"scale": comp["scale"]}
            if "values" in comp:
                entry["values"] = comp["values"]
            entry.update(
                {
                    "data": comp["data"],
                    "nbits": int(comp["nbits"]),
                    "code_lengths": comp["code_lengths"],
                    "position_symbols": int(comp["position_symbols"]),
                    "nnz": int(comp["nnz"]),
                    "zeros": int(weight.numel() - int(comp["nnz"])),
                    "channels": int(comp["channels"]),
                }
            )
            for key in ("value_data", "value_nbits", "value_lengths"):
                if key in comp:
                    entry[key] = comp[key]
            base.update(entry)
            base["payload_bits"] = int(comp["payload_bits"])
            return base
        else:
            return self._codebook_layer(name, weight, base)

        side_bits = 0
        if "code_lengths" in base:
            side_bits += int(base["code_lengths"].numel()) * 8
        if "freqs" in base:
            side_bits += int(base["freqs"].numel()) * 16
        base["payload_bits"] = (
            int(base["data"].numel()) * 8
            + side_bits
            + (int(base["scale"].numel()) if "scale" in base else 0) * BITS_PER_FP32
            + (int(base["codebook"].numel()) if "codebook" in base else 0) * BITS_PER_FP32
        )
        return base

    def _codebook_layer(self, name: str, weight: torch.Tensor, base: Dict[str, object]):
        """One codebook, the row layer, or the block layer, in that order of precedence."""
        share = self.row_codebook_shares.get(name)
        if share is None:
            share = self.row_codebook_shares.get("*")
        if share is not None:
            entry, row_bits = self._encode_row_arm(weight, share)
            if entry is not None:
                base.update(entry)
                base["payload_bits"] = int(row_bits)
                return base
        policy = self.block_policies.get(name)
        if policy is None:
            policy = self.block_policies.get("*")
        if policy is not None:
            entry, bits = self._apply_block_policy(name, weight, policy)
            if entry is not None:
                base.update(entry)
                base["payload_bits"] = int(bits)
                return base
        if self.codebook_blocks:
            return self._blocked_layer(weight, base)
        sharer = self.sharer
        size = self.layer_codebook_sizes.get(name)
        if size is not None and size != self.codebook_size:
            sharer = StructuredWeightSharing(size)
        comp = sharer.compress_layer(weight)
        codebook = torch.as_tensor(comp["codebook"]).to(torch.float32)
        entry = {"codebook": codebook}
        if self.entropy == "rans" or (self.flat and int(codebook.numel()) > 1):
            entry.update(self._code_stream(_to_numpy(comp["indices"]), int(codebook.numel())))
        else:
            entry.update(
                {
                    "code_lengths": comp["code_lengths"],
                    "data": comp["data"],
                    "nbits": int(comp["nbits"]),
                }
            )
        entry.update({"zeros": 0, "channels": int(codebook.numel())})
        base.update(entry)
        side_bits = 0
        if "code_lengths" in base:
            side_bits += int(base["code_lengths"].numel()) * 8
        if "freqs" in base:
            side_bits += int(base["freqs"].numel()) * 16
        base["payload_bits"] = (
            int(base["data"].numel()) * 8
            + side_bits
            + int(base["codebook"].numel()) * BITS_PER_FP32
        )
        return base

    def _apply_block_policy(self, name: str, weight: torch.Tensor, policy):
        """The block layer this tensor's policy writes, or ``(None, 0)`` when it declines."""
        if not str(policy).startswith("auto"):
            blocks, _, share = str(policy).partition(":")
            return self._encode_blocks(weight, int(blocks), float(share))
        band = BLOCK_AUTO_BAND
        if str(policy).startswith("auto:"):
            band = float(str(policy).partition(":")[2])
        # 'auto' blocks only when the block payload is smaller than the one codebook's: the
        # promise is bytes, checkable on the tensor, and the decoder only has to read the kind.
        rows = int(weight.shape[0])
        blocks = min(BLOCK_AUTO_GROUPS, max(2, rows // 4))
        entry, bits = self._encode_blocks(weight, blocks, BLOCK_AUTO_BUDGET)
        sharer = self.sharer
        size = self.layer_codebook_sizes.get(name)
        if size is not None and size != self.codebook_size:
            sharer = StructuredWeightSharing(size)
        plain = sharer.compress_layer(weight)
        plain_bits = (int(np.asarray(plain["data"]).size) * 8
                      + int(np.asarray(plain["code_lengths"]).size) * 8
                      + int(np.asarray(plain["codebook"]).size) * BITS_PER_FP32)
        if bits >= plain_bits:
            return None, 0
        # The byte promise alone let the output layers through, where the loss of K hurts the
        # model. The second promise is the row guard's: squared error within the band.
        flat = weight.reshape(-1).to(torch.float64)
        codebook = torch.as_tensor(plain["codebook"]).to(torch.float64).reshape(-1)
        indices = torch.as_tensor(plain["indices"]).reshape(-1).to(torch.int64)
        plain_error = float((flat - codebook[indices]).pow(2).mean())
        decoded = self._decode_block_layer(entry, tuple(weight.shape), weight.numel())
        block_error = float((flat - decoded.reshape(-1).to(torch.float64)).pow(2).mean())
        if block_error > plain_error * (1.0 + band):
            return None, 0
        return entry, bits

    def _blocked_layer(self, weight: torch.Tensor, base: Dict[str, object]):
        entry, block_bits = self._encode_blocks(weight)
        base.update(entry)
        base["payload_bits"] = int(block_bits)
        return base

    def _encode_blocks(self, weight: torch.Tensor, blocks=None, share=None):
        """Contiguous blocks of rows, each with its own codebook and Huffman table.

        The per-row layer pays one table per row, which at 64 weights a row is more than
        the weights cost (§5.63). Here the rows are cut into ``codebook_blocks`` groups and
        the group shares one table, so adaptivity is bought in N tables instead of one per
        row. Blocks differ only in size by at most one row. ``block_share`` gives every
        block its own K through the same budget walk the row layer uses: at 1.0 each block
        takes the full codebook and the layer is §5.64's, byte for byte.
        """
        rows = int(weight.shape[0])
        blocks = int(self.codebook_blocks if blocks is None else blocks)
        share = float(self.block_share if share is None else share)
        blocks = min(blocks, rows)
        bounds = [(rows * index) // blocks for index in range(blocks + 1)]
        counts = [bounds[index + 1] - bounds[index] for index in range(blocks)]
        levels = self._row_levels()
        options = self._block_options(weight, bounds, levels)
        chosen = self._row_plan(options, share)
        return self._assemble_blocks(options, chosen, levels, counts)

    def _block_options(self, weight: torch.Tensor, bounds, levels) -> list:
        """Fit every block at every level once, with the row walk's cost and error."""
        options = []
        for index in range(len(bounds) - 1):
            piece = weight[bounds[index]: bounds[index + 1]]
            flat = piece.reshape(-1).to(torch.float64)
            choices = []
            for level in levels:
                comp = StructuredWeightSharing(level).compress_layer(piece)
                codebook = np.asarray(comp["codebook"], dtype=np.float32).reshape(-1)
                data = np.asarray(comp["data"], dtype=np.uint8).reshape(-1)
                lengths = np.asarray(comp["code_lengths"], dtype=np.uint8).reshape(-1)
                indices = torch.as_tensor(comp["indices"]).reshape(-1).to(torch.int64)
                restored = torch.from_numpy(codebook).to(torch.float64)[indices]
                choices.append({
                    "codebook": codebook,
                    "data": data,
                    "lengths": lengths,
                    "nbits": int(comp["nbits"]),
                    "bits": (int(data.size) * 8 + int(lengths.size) * 8
                             + int(codebook.size) * BITS_PER_FP32),
                    "error": float((flat - restored).pow(2).mean()),
                })
            options.append(choices)
        return options

    @staticmethod
    def _assemble_blocks(options, chosen, levels, counts):
        blocks = len(options)
        picked = [options[index][chosen[index]] for index in range(blocks)]
        sizes = [int(levels[chosen[index]]) for index in range(blocks)]
        padded = np.zeros((blocks, max(sizes)), dtype=np.uint8)
        for index, option in enumerate(picked):
            padded[index, : option["lengths"].size] = option["lengths"]
        entry = {
            "kind": "codebook-blocks",
            "block_codebooks": torch.from_numpy(
                np.concatenate([option["codebook"] for option in picked])),
            "block_lengths": torch.from_numpy(padded),
            "block_data": torch.from_numpy(
                np.concatenate([option["data"] for option in picked])),
            "block_sizes": torch.from_numpy(np.asarray(sizes, dtype=np.int32)),
            "block_nbits": torch.from_numpy(
                np.asarray([option["nbits"] for option in picked], dtype=np.int32)),
            "block_bytes": torch.from_numpy(
                np.asarray([option["data"].size for option in picked], dtype=np.int32)),
            "block_rows": torch.from_numpy(np.asarray(counts, dtype=np.int32)),
            "zeros": 0,
            "channels": blocks,
        }
        # One size, bit count and byte count per block, and the padded tables, are payload.
        bits = (int(entry["block_data"].numel()) * 8
                + int(padded.size) * 8
                + int(entry["block_codebooks"].numel()) * BITS_PER_FP32
                + blocks * (32 + 32 + 32))
        return entry, bits

    def _row_levels(self) -> Tuple[int, ...]:
        """The family each row may take: a quarter, a half, and all of K."""
        k = self.codebook_size
        levels = {max(MIN_CODEBOOK_SIZE, k // 4), max(MIN_CODEBOOK_SIZE, k // 2), k}
        return tuple(sorted(level for level in levels if level <= MAX_CODEBOOK_SIZE))

    def _row_options(self, weight: torch.Tensor, levels) -> list:
        """Fit every row at every level once; the walk and the auto policy share the fits."""
        options = []
        for index in range(int(weight.shape[0])):
            row = weight[index: index + 1]
            flat = row.reshape(-1).to(torch.float64)
            choices = []
            for level in levels:
                comp = StructuredWeightSharing(level).compress_layer(row)
                codebook = np.asarray(comp["codebook"], dtype=np.float32).reshape(-1)
                data = np.asarray(comp["data"], dtype=np.uint8).reshape(-1)
                lengths = np.asarray(comp["code_lengths"], dtype=np.uint8).reshape(-1)
                indices = torch.as_tensor(comp["indices"]).reshape(-1).to(torch.int64)
                restored = torch.from_numpy(codebook).to(torch.float64)[indices]
                choices.append({
                    "codebook": codebook,
                    "data": data,
                    "lengths": lengths,
                    "nbits": int(comp["nbits"]),
                    "bits": (int(data.size) * 8 + int(lengths.size) * 8
                             + int(codebook.size) * BITS_PER_FP32),
                    "error": float((flat - restored).pow(2).mean()),
                })
            options.append(choices)
        return options

    def _encode_row_arm(self, weight: torch.Tensor, share):
        """The layer the row arm writes, or ``(None, 0)`` when 'auto' declines it."""
        knobs = _row_auto_knobs(share)
        if knobs is not None:
            return self._row_auto(weight, *knobs)
        return self._encode_rows(weight, share)

    def _encode_rows(self, weight: torch.Tensor, share: float):
        """One codebook per row, each row's K chosen by a budget walk.

        ``share`` is a fraction of what every row at the full K would cost. Each row is
        fitted at every level in :meth:`_row_levels`; a row is then downgraded one level at a
        time, cheapest squared error added per byte saved first, until the layer fits the
        budget. The chosen size of every row is stored, so decoding never re-runs the policy.
        """
        levels = self._row_levels()
        options = self._row_options(weight, levels)
        chosen = self._row_plan(options, float(share))
        return self._assemble_rows(options, chosen, levels)

    def _row_auto(self, weight: torch.Tensor, saving: float = 0.0, band: float = 0.0):
        """Rows only where they keep a promise that can be checked at encode time.

        Bare 'auto' -- both knobs zero -- is §5.59's guard: fit the single codebook this
        archive would have written, give the row walk exactly its payload, and keep the rows
        only if the reconstruction error is lower. The two-number form, 'auto:SAVE:BAND',
        is the looser trade §5.60 left open: walk the row budgets down and take the smallest
        archive that gives up at least ``saving`` of the single codebook's payload while its
        reconstruction error stays within ``band`` of that codebook's. Either way the
        decision uses no data outside the tensor, and the kind and per-row K are stored, so
        a decoder never re-runs it.
        """
        levels = self._row_levels()
        comp = StructuredWeightSharing(self.codebook_size).compress_layer(weight)
        codebook = np.asarray(comp["codebook"], dtype=np.float32).reshape(-1)
        single_bits = (int(np.asarray(comp["data"]).size) * 8
                       + int(np.asarray(comp["code_lengths"]).size) * 8
                       + int(codebook.size) * BITS_PER_FP32)
        indices = torch.as_tensor(comp["indices"]).reshape(-1).to(torch.int64)
        single_error = float((weight.reshape(-1).to(torch.float64)
                              - torch.from_numpy(codebook).to(torch.float64)[indices]
                              ).pow(2).mean())
        options = self._row_options(weight, levels)
        rows = len(options)
        overhead = rows * (8 + 32 + 32)
        if not saving and not band:
            top = sum(row[-1]["bits"] for row in options)
            budget = max(int(single_bits) - overhead, 1)
            chosen = self._row_plan(options, min(1.0, budget / max(top, 1)))
            row_error = sum(row[index]["error"] for row, index in zip(options, chosen)) / rows
            if row_error >= single_error:
                return None, 0
            return self._assemble_rows(options, chosen, levels)
        best = None
        for share in ROW_AUTO_SHARES:
            chosen = self._row_plan(options, share)
            entry, bits = self._assemble_rows(options, chosen, levels)
            if bits > single_bits * (1.0 - saving):
                continue
            row_error = sum(row[index]["error"] for row, index in zip(options, chosen)) / rows
            if row_error > single_error * (1.0 + band):
                continue
            if best is None or bits < best[0]:
                best = (bits, entry)
        if best is None:
            return None, 0
        return best[1], int(best[0])

    @staticmethod
    def _assemble_rows(options, chosen, levels):
        rows = len(options)
        picked = [options[index][chosen[index]] for index in range(rows)]
        sizes = [int(levels[chosen[index]]) for index in range(rows)]
        lengths = np.zeros((rows, max(sizes)), dtype=np.uint8)
        for index, option in enumerate(picked):
            lengths[index, : option["lengths"].size] = option["lengths"]
        entry = {
            "kind": "codebook-rows",
            "row_sizes": torch.from_numpy(np.asarray(sizes, dtype=np.uint8)),
            "row_codebooks": torch.from_numpy(
                np.concatenate([option["codebook"] for option in picked])),
            "row_lengths": torch.from_numpy(lengths),
            "row_nbits": torch.from_numpy(
                np.asarray([option["nbits"] for option in picked], dtype=np.int32)),
            "row_bytes": torch.from_numpy(
                np.asarray([option["data"].size for option in picked], dtype=np.int32)),
            "data": torch.from_numpy(np.concatenate([option["data"] for option in picked])),
            "zeros": 0,
            "channels": rows,
        }
        # The per-row bookkeeping is payload too: one size byte, one length and one byte
        # count per row, charged at their stored widths.
        bits = (int(entry["data"].numel()) * 8
                + int(lengths.size) * 8
                + int(entry["row_codebooks"].numel()) * BITS_PER_FP32
                + rows * (8 + 32 + 32))
        return entry, bits

    @staticmethod
    def _row_plan(options, share: float) -> list:
        chosen = [len(row) - 1 for row in options]
        total = sum(row[index]["bits"] for row, index in zip(options, chosen))
        target = float(share) * total
        while total > target:
            best, best_rate = None, None
            for index, row in enumerate(options):
                if chosen[index] == 0:
                    continue
                lower = chosen[index] - 1
                added = row[lower]["error"] - row[chosen[index]]["error"]
                saved = row[chosen[index]]["bits"] - row[lower]["bits"]
                rate = added / max(saved, 1)
                if best_rate is None or rate < best_rate:
                    best, best_rate = index, rate
            if best is None:
                break
            total -= (options[best][chosen[best]]["bits"]
                      - options[best][chosen[best] - 1]["bits"])
            chosen[best] -= 1
        return chosen

    @staticmethod
    def _decode_block_layer(layer, shape, count) -> torch.Tensor:
        sizes = _to_numpy(layer["block_sizes"]).astype(np.int64).reshape(-1)
        codebooks = _to_numpy(layer["block_codebooks"]).astype(np.float32).reshape(-1)
        lengths = _to_numpy(layer["block_lengths"])
        nbits = _to_numpy(layer["block_nbits"]).astype(np.int64).reshape(-1)
        nbytes = _to_numpy(layer["block_bytes"]).astype(np.int64).reshape(-1)
        counts = _to_numpy(layer["block_rows"]).astype(np.int64).reshape(-1)
        data = _to_numpy(layer["block_data"]).reshape(-1)
        width = count // int(counts.sum())
        pieces, cursor, table_at = [], 0, 0
        for index, size in enumerate(sizes):
            chunk = data[cursor: cursor + int(nbytes[index])]
            cursor += int(nbytes[index])
            coder = HuffmanCoder(lengths[index, : int(size)].copy())
            symbols = coder.decode(chunk, int(nbits[index]),
                                   int(counts[index]) * width).astype(np.int64)
            table = codebooks[table_at: table_at + int(size)]
            table_at += int(size)
            pieces.append(table[symbols])
        return torch.from_numpy(np.concatenate(pieces)).reshape(shape)

    @staticmethod
    def _decode_row_layer(layer, shape, count) -> torch.Tensor:
        sizes = _to_numpy(layer["row_sizes"]).astype(np.int64).reshape(-1)
        codebooks = _to_numpy(layer["row_codebooks"]).astype(np.float32).reshape(-1)
        lengths = _to_numpy(layer["row_lengths"])
        nbits = _to_numpy(layer["row_nbits"]).astype(np.int64).reshape(-1)
        row_bytes = _to_numpy(layer["row_bytes"]).astype(np.int64).reshape(-1)
        data = _to_numpy(layer["data"]).reshape(-1)
        per_row = count // int(sizes.size)
        pieces, cursor, table_at = [], 0, 0
        for index, size in enumerate(sizes):
            chunk = data[cursor: cursor + int(row_bytes[index])]
            cursor += int(row_bytes[index])
            coder = HuffmanCoder(lengths[index, : int(size)].copy())
            symbols = coder.decode(chunk, int(nbits[index]), per_row).astype(np.int64)
            table = codebooks[table_at: table_at + int(size)]
            table_at += int(size)
            pieces.append(table[symbols])
        return torch.from_numpy(np.concatenate(pieces)).reshape(shape)

    def _code_stream(self, symbols, alphabet: int) -> Dict[str, object]:
        """Encode one layer's symbols with the archive's entropy coder.

        Huffman stores code lengths plus the bitstream; rANS stores a quantised frequency
        table plus the rANS bytes and no code lengths (the table is the model). The field
        names of the Huffman branch are unchanged, so every existing archive keeps its
        bytes.
        """
        symbols = np.asarray(symbols, dtype=np.int64).reshape(-1)
        if self.entropy == "huffman":
            if self.flat and int(alphabet) > 1:
                # Every symbol the same width, so decoding is a reshape and a table
                # lookup instead of a per-symbol walk. §5.49 prices it: +1.8% of the
                # bits for codebook 16, and 12.7x less decode time.
                width = max(1, int(np.ceil(np.log2(int(alphabet)))))
                coder = HuffmanCoder(np.full(int(alphabet), width))
            else:
                coder = HuffmanCoder.from_symbols(symbols, int(alphabet))
            data, nbits = coder.encode(symbols)
            return {
                "code_lengths": torch.from_numpy(coder.lengths.copy()),
                "data": torch.from_numpy(data.copy()),
                "nbits": nbits,
            }
        freqs = RansCoder.frequencies(symbols, int(alphabet))
        stream = RansCoder.encode(symbols, freqs)
        return {
            "data": torch.from_numpy(np.frombuffer(stream, dtype=np.uint8).copy()),
            "nbits": len(stream) * 8,
            "freqs": torch.from_numpy(freqs.astype(np.int16)),
            "coder": "rans",
        }

    # -- public API ------------------------------------------------------
    def compress(self, model) -> Dict[str, object]:
        """Compress a model/state dict; returns ``{"artifact", "report"}``."""
        state = self.state_dict_of(model)
        layers: Dict[str, Dict[str, object]] = {}
        layer_reports: Dict[str, Dict[str, float]] = {}

        original_bytes = 0
        encoded_weights = 0
        total_zeros = 0
        thresholds: Dict[str, float] = {}

        for name, tensor in state.items():
            original_bytes += int(tensor.numel()) * int(tensor.element_size())
            if self.mode == "lossless":
                layer = self._encode_lossless(name, tensor)
                layers[name] = layer
                layer_reports[name] = {
                    "kind": "lossless",
                    "shape": list(layer["shape"]),
                    "numel": int(layer["numel"]),
                    "payload_bits": int(layer["payload_bits"]),
                    "bits_per_weight": float(tensor.element_size()) * 8,
                    "ratio": 1.0,
                }
            elif self._should_encode(tensor):
                if self.auto_threshold and self.mode == "ternary":
                    layer, chosen = self._allocate_threshold(name, tensor)
                    thresholds[name] = chosen
                else:
                    layer = self._encode_weight(name, tensor)
                if self.checkpoint_every and layer.get("kind") in ("ternary", "codebook"):
                    coder = HuffmanCoder(_to_numpy(layer["code_lengths"]))
                    symbols = coder.decode(
                        _to_numpy(layer["data"]), int(layer["nbits"]), int(layer["numel"])
                    )
                    points = coder.checkpoints_for(symbols, self.checkpoint_every)
                    if points:
                        layer["checkpoints"] = torch.tensor(points, dtype=torch.int32)
                layers[name] = layer
                numel = int(layer["numel"])
                encoded_weights += numel
                total_zeros += int(layer["zeros"])
                layer_reports[name] = {
                    "kind": self.mode,
                    "shape": list(layer["shape"]),
                    "numel": numel,
                    "zeros": int(layer["zeros"]),
                    "sparsity": int(layer["zeros"]) / numel if numel else 0.0,
                    "payload_bits": int(layer["payload_bits"]),
                    "bits_per_weight": int(layer["payload_bits"]) / numel if numel else 0.0,
                    "ratio": (numel * BITS_PER_FP32) / max(int(layer["payload_bits"]), 1),
                }
                if name in thresholds:
                    layer_reports[name]["threshold"] = thresholds[name]
            else:
                layers[name] = {
                    "kind": "raw",
                    "tensor": tensor.detach().clone(),
                    "shape": tuple(tensor.shape),
                    "dtype": str(tensor.dtype).replace("torch.", ""),
                }
                layer_reports[name] = {
                    "kind": "raw",
                    "shape": list(tensor.shape),
                    "numel": int(tensor.numel()),
                    "payload_bits": int(tensor.numel()) * BITS_PER_FP32,
                    "bits_per_weight": float(BITS_PER_FP32),
                    "ratio": 1.0,
                }

        artifact = {
            "format": self.FORMAT,
            "version": self.VERSION if self.entropy == "huffman" else self.MAX_VERSION,
            "mode": self.mode,
            "config": {
                "mode": self.mode,
                "threshold": "auto" if self.auto_threshold else self.threshold,
                "codebook_size": self.codebook_size,
                "block_size": self.block_size,
                "prune_ratio": self.prune_ratio,
                "sparsity": self.sparsity,
                "scale": self.scale_mode,
                "dtype_aware": self.dtype_aware,
            },
            "layers": layers,
            "tensor_order": list(state.keys()),
        }
        self._record_options(artifact)
        if self.side_dtype == "fp16":
            # The uncoded side channels -- per-channel scales, codebooks and passthrough
            # tensors -- are the only float32 payload left in an encoded archive. Storing
            # them as fp16 halves them; the fields keep their position in the layer dict
            # so the packed header and every earlier archive stay byte-identical.
            half = torch.float16
            for layer in layers.values():
                for key in ("scale", "codebook", "tensor", "row_codebooks", "block_codebooks"):
                    value = layer.get(key)
                    if isinstance(value, torch.Tensor) and value.is_floating_point():
                        layer[key] = value.to(half)
                if layer["kind"] == "raw" or any(
                    k in layer for k in ("scale", "codebook", "row_codebooks", "block_codebooks")
                ):
                    layer["stored_dtype"] = "float16"
            # Only recorded when it is not the default: an extra config key would change
            # the header bytes and with them every published archive size.
            artifact["config"]["side_dtype"] = "fp16"
        if self.entropy != "huffman":
            # Only recorded when it is not the default, for the same reason as side_dtype:
            # a new config key would change every earlier archive's header bytes.
            artifact["config"]["entropy"] = self.entropy
        if self.code_values:
            self._share_value_code(artifact)

        compressed_bytes = self.artifact_bytes(artifact, self.container)
        report = {
            "format": self.FORMAT,
            "version": artifact["version"],
            "mode": self.mode,
            "config": artifact["config"],
            "tensors": len(state),
            "encoded_layers": sum(
                1 for layer in layers.values() if layer["kind"] not in ("raw", "planes")),
            "raw_layers": sum(
                1 for layer in layers.values() if layer["kind"] in ("raw", "planes")),
            "encoded_params": encoded_weights,
            "total_params": int(sum(t.numel() for t in state.values())),
            "sparsity": total_zeros / encoded_weights if encoded_weights else 0.0,
            "original_bytes": original_bytes,
            "compressed_bytes": compressed_bytes,
            "ratio": original_bytes / max(compressed_bytes, 1),
            "bits_per_weight": compressed_bytes * 8 / max(sum(t.numel() for t in state.values()), 1),
            "layers": layer_reports,
        }
        return {"artifact": artifact, "report": report}

    def _record_layer_codebooks(self, artifact: Dict[str, object],
                                layers: Dict[str, Dict[str, object]]) -> None:
        """Record which tensor asked for which codebook size.

        A mixture needs no format version of its own: every layer already stores the
        codebook it was encoded against, so any reader of this format decodes a mixed
        archive with the same code it decodes a uniform one. The map is here so a report can
        say what was asked for; it is written only when the option is used, so no earlier
        archive's header bytes move.
        """
        missing = [name for name in self.layer_codebook_sizes if name not in layers]
        if missing:
            raise ValueError(f"layer_codebook_sizes names tensors not in the model: {missing}")
        raw = [name for name in self.layer_codebook_sizes
               if layers[name].get("kind") == "raw"]
        if raw:
            raise ValueError(
                "layer_codebook_sizes names tensors stored raw (below the encoding "
                f"floor): {raw}"
            )
        artifact["config"]["codebook_sizes"] = dict(self.layer_codebook_sizes)

    def _record_options(self, artifact: Dict[str, object]) -> None:
        """Write the optional choices this archive was asked for into its header."""
        if self.layer_codebook_sizes or self.row_codebook_shares:
            self._record_codebook_map(artifact, artifact["layers"])
        if self.codebook_blocks:
            artifact["config"]["codebook_blocks"] = self.codebook_blocks
        if self.block_share != 1.0:
            artifact["config"]["block_share"] = self.block_share
        if self.block_policies and any(
            layer["kind"] == "codebook-blocks" for layer in artifact["layers"].values()
        ):
            # A policy that declined every tensor must leave the archive byte-identical to the
            # plain one, so the map is written only when some layer actually took it.
            artifact["config"]["block_policies"] = self.block_policies

    def _record_codebook_map(self, artifact: Dict[str, object],
                             layers: Dict[str, Dict[str, object]]) -> None:
        """Write both codebook choices into the header: what was asked for, not dispatch."""
        if self.layer_codebook_sizes:
            self._record_layer_codebooks(artifact, layers)
        if self.row_codebook_shares:
            self._record_row_codebooks(artifact, layers)

    def _record_row_codebooks(self, artifact: Dict[str, object],
                              layers: Dict[str, Dict[str, object]]) -> None:
        """Record which tensor took a row budget, and reject names that cannot take one."""
        named = [name for name in self.row_codebook_shares if name != "*"]
        missing = [name for name in named if name not in layers]
        if missing:
            raise ValueError(f"row_codebook_shares names tensors not in the model: {missing}")
        raw = [name for name in named if layers[name].get("kind") == "raw"]
        if raw:
            raise ValueError(
                "row_codebook_shares names tensors stored raw (below the encoding "
                f"floor): {raw}"
            )
        accepted = {name for name, layer in layers.items()
                    if layer.get("kind") == "codebook-rows"}
        # 'auto' may decline every tensor: record nothing then, so asking for the policy is
        # never more expensive than not asking for it.
        if "*" in self.row_codebook_shares:
            effective = {"*": self.row_codebook_shares["*"]} if accepted else {}
        else:
            effective = {name: share for name, share in self.row_codebook_shares.items()
                         if name in accepted}
        if effective:
            artifact["config"]["row_codebook_shares"] = effective

    @staticmethod
    def _least_squares_scale(
        weight: torch.Tensor, ternary: torch.Tensor, fallback: torch.Tensor
    ) -> torch.Tensor:
        """Optimal per-channel scale for fixed codes (Proposition 1).

        ``s* = (q . w) / (q . q)`` needs the original weights at encode time, which
        is why it is an encoding choice rather than something the decoder can do.
        Channels whose codes are all zero keep the fallback scale.
        """
        flat_w = flatten_out_channels(weight).to(torch.float32)
        flat_q = flatten_out_channels(ternary).to(torch.float32)
        numerator = (flat_q * flat_w).sum(dim=1)
        denominator = (flat_q * flat_q).sum(dim=1)
        scale = fallback.clone().to(torch.float32)
        usable = denominator > 0
        scale[usable] = numerator[usable] / denominator[usable]
        return scale

    def _layer_error(self, layer: Dict[str, object], tensor: torch.Tensor) -> float:
        """Distortion of one encoded layer against its source tensor.

        ``sse`` sums squared error; ``cosine`` is one minus the cosine similarity, so
        the allocator can be pointed at the metric it is meant to improve.
        """
        rebuilt = self._decode_layer(layer).reshape(-1).float()
        original = tensor.reshape(-1).float()
        if self.auto_objective == "cosine":
            return 1.0 - float(F.cosine_similarity(rebuilt, original, dim=0))
        return float((rebuilt - original).pow(2).sum())

    def _allocate_threshold(self, name: str, tensor: torch.Tensor):
        """Choose this layer's threshold under the reference threshold's bit budget.

        The reference threshold is always a candidate and no other candidate may
        exceed its payload, so the result is never larger or worse than compressing
        every layer at the reference.
        """
        best = self._encode_weight(name, tensor)
        best_bits = int(best["payload_bits"])
        best_error = self._layer_error(best, tensor)
        chosen = self.threshold

        for tau in AUTO_GRID:
            if tau == self.threshold:
                continue
            self.quantizer.threshold = tau
            try:
                candidate = self._encode_weight(name, tensor)
            finally:
                self.quantizer.threshold = self.threshold
            bits = int(candidate["payload_bits"])
            if bits > best_bits:
                continue
            error = self._layer_error(candidate, tensor)
            if error < best_error - 1e-12 or (
                abs(error - best_error) <= 1e-12 and bits < best_bits
            ):
                best, best_bits, best_error, chosen = candidate, bits, error, tau
        return best, chosen

    def decompress_slice(
        self,
        artifact: Dict[str, object],
        name: str,
        start: int = 0,
        stop: int | None = None,
    ) -> torch.Tensor:
        """Decode only ``[start, stop)`` of one tensor's flattened weights.

        With ``checkpoint_every`` set at compress time this seeks to the nearest
        recorded symbol boundary and decodes from there, so the cost is proportional to
        the slice plus one checkpoint interval rather than to the whole layer. Slicing
        is over the flattened tensor in the codec's own order, which for a 2-D weight is
        row-major.
        """
        layer = artifact["layers"][name]
        shape = tuple(int(d) for d in layer["shape"])
        count = int(torch.as_tensor(shape).prod().item())
        stop = count if stop is None else int(stop)
        start = int(start)
        if not 0 <= start <= stop <= count:
            raise ValueError(f"slice [{start}, {stop}) outside tensor of {count} weights")

        kind = layer["kind"]
        if kind == "raw":
            flat = torch.as_tensor(layer["tensor"]).reshape(-1)
            return flat[start:stop].clone()
        if kind == "planes":
            return self._decode_lossless(layer).reshape(-1)[start:stop].clone()
        if kind == "sparse":
            raise ValueError("sparse layers index positions, not a dense symbol stream")
        if kind in ("codebook-rows", "codebook-blocks"):
            raise ValueError(
                "row- and block-coded layers keep one stream per table; decode the whole "
                "layer instead"
            )
        if layer.get("coder") == "rans":
            raise ValueError(
                "rANS layers carry no symbol checkpoints; decode the whole layer instead"
            )

        coder = HuffmanCoder(_to_numpy(layer["code_lengths"]))
        symbol0, bit0 = 0, 0
        checkpoints = layer.get("checkpoints")
        if checkpoints is not None:
            points = np.asarray(checkpoints).reshape(-1, 2)
            index = int(np.searchsorted(points[:, 0], start, side="right"))
            if index > 0:
                symbol0, bit0 = int(points[index - 1, 0]), int(points[index - 1, 1])

        symbols = coder.decode(
            _to_numpy(layer["data"]),
            int(layer["nbits"]),
            stop - symbol0,
            bit_offset=bit0,
        )
        picked = symbols[start - symbol0 :].astype(np.int64)

        if kind == "ternary":
            scale = torch.as_tensor(layer["scale"], dtype=torch.float32).reshape(-1)
            channels = int(scale.numel())
            row = max(count // channels, 1)
            positions = torch.arange(start, stop, dtype=torch.int64) // row
            return (torch.from_numpy(picked).to(torch.float32) - 1) * scale[positions]
        if kind == "codebook":
            codebook = torch.as_tensor(layer["codebook"], dtype=torch.float32).reshape(-1)
            return codebook[torch.from_numpy(picked)]
        raise ValueError(f"unknown layer kind {kind!r}")

    @staticmethod
    def replace_scales(artifact: Dict, scales: Dict[str, torch.Tensor]) -> Dict:
        """Return a copy of the archive with new per-channel scales.

        The codes are untouched, so this is how a scale-only recovery stage is written
        back: the archive keeps its size and decodes to the recovered weights.
        """
        updated = dict(artifact)
        updated["layers"] = {}
        for name, layer in artifact["layers"].items():
            if name not in scales:
                updated["layers"][name] = layer
                continue
            if layer.get("kind") == "raw" or "scale" not in layer:
                raise KeyError(f"{name} has no scale to replace")
            replacement = dict(layer)
            replacement["scale"] = torch.as_tensor(scales[name]).detach().to(torch.float32)
            updated["layers"][name] = replacement
        return updated

    def _decode_layer(self, layer: Dict[str, object]) -> torch.Tensor:
        if layer.get("stored_dtype") == "float16":
            layer = {
                key: value.to(torch.float32)
                if isinstance(value, torch.Tensor) and value.is_floating_point()
                else value
                for key, value in layer.items()
            }
        shape = tuple(int(d) for d in layer["shape"])
        count = int(torch.as_tensor(shape).prod().item())

        if layer["kind"] == "raw":
            return torch.as_tensor(layer["tensor"]).clone()
        if layer["kind"] == "planes":
            return self._decode_lossless(layer)
        if layer["kind"] == "sparse":
            return self.sparse_coder.decode_layer(layer)
        if layer["kind"] == "codebook-rows":
            weight = self._decode_row_layer(layer, shape, count)
            dtype = getattr(torch, str(layer.get("dtype", "float32")), torch.float32)
            return weight.to(dtype)
        if layer["kind"] == "codebook-blocks":
            weight = self._decode_block_layer(layer, shape, count)
            dtype = getattr(torch, str(layer.get("dtype", "float32")), torch.float32)
            return weight.to(dtype)

        if layer.get("coder") == "rans":
            symbols = RansCoder.decode(layer["data"], count, layer["freqs"])
        else:
            coder = HuffmanCoder(_to_numpy(layer["code_lengths"]))
            symbols = coder.decode(_to_numpy(layer["data"]), int(layer["nbits"]), count)

        if layer["kind"] == "ternary":
            codes = torch.from_numpy(symbols.astype(np.int64)).reshape(shape) - 1
            scale = torch.as_tensor(layer["scale"], dtype=torch.float32)
            flat = flatten_out_channels(codes.to(torch.float32))
            weight = (flat * scale.reshape(-1, 1)).reshape(shape)
        elif layer["kind"] == "codebook":
            codebook = torch.as_tensor(layer["codebook"], dtype=torch.float32)
            indices = torch.from_numpy(symbols.astype(np.int64))
            weight = codebook.reshape(-1)[indices].reshape(shape)
        else:
            raise ValueError(f"unknown layer kind {layer['kind']!r}")

        dtype = getattr(torch, str(layer.get("dtype", "float32")), torch.float32)
        return weight.to(dtype)

    def _share_value_code(self, artifact: Dict[str, object]) -> None:
        """Huffman-code every sparse layer's value stream with one shared table.

        Surviving weights are the largest ones, so their 8-bit codes cluster near the
        ends of the range and the order-0 entropy is well under 8 bits. One table for
        the whole archive keeps the 256-byte cost from swamping small layers.
        """
        sparse = [(name, layer) for name, layer in artifact["layers"].items()
                  if layer.get("kind") == "sparse" and "values" in layer]
        if not sparse:
            return
        pooled = torch.cat([layer["values"] for _, layer in sparse]).numpy()
        coder = HuffmanCoder.from_symbols(pooled, 256)
        encoded = []
        coded_bits = int(coder.lengths.size) * 8
        for _, layer in sparse:
            symbols = layer["values"].numpy()
            data, nbits = coder.encode(symbols)
            encoded.append((layer, data, int(nbits), int(symbols.size)))
            coded_bits += int(nbits)

        # A 256-byte table is real overhead on a small model: leave the stream raw
        # rather than make an archive bigger for the sake of a format flag.
        if coded_bits >= int(pooled.size) * 8:
            return

        artifact["value_lengths"] = torch.from_numpy(coder.lengths.copy())
        artifact["value_table_bits"] = int(coder.lengths.size) * 8
        for layer, data, nbits, symbols in encoded:
            del layer["values"]
            layer["value_data"] = torch.from_numpy(np.asarray(data).copy())
            layer["value_nbits"] = int(nbits)
            # Replace the raw 8 bits/symbol with the coded length; the shared table is
            # charged once, at artifact level, so per-layer totals stay honest.
            layer["payload_bits"] = int(
                int(layer["payload_bits"]) - symbols * self.sparse_coder.value_bits + nbits
            )

    def decompress(self, artifact: Dict[str, object]) -> Dict[str, torch.Tensor]:
        """Rebuild the state dict from an archive produced by :meth:`compress`."""
        if artifact.get("format") != self.FORMAT:
            raise ValueError(f"not a {self.FORMAT} archive: {artifact.get('format')!r}")
        if int(artifact.get("version", 0)) > self.MAX_VERSION:
            raise ValueError(
                f"archive version {artifact.get('version')} is newer than {self.MAX_VERSION}"
            )
        layers = artifact["layers"]
        table = artifact.get("value_lengths")

        def decode(name):
            layer = layers[name]
            if table is not None and "value_data" in layer:
                # The value table is stored once per archive, not once per layer.
                layer = {**layer, "value_lengths": table}
            return self._decode_layer(layer)

        return {name: decode(name) for name in artifact["tensor_order"]}

    def verify(
        self, artifact: Dict[str, object], reference: Dict[str, torch.Tensor]
    ) -> Dict[str, object]:
        """Compare a decompressed archive against the original tensors."""
        rebuilt = self.decompress(artifact)
        reference = {k: v.detach() for k, v in reference.items()}

        missing = [k for k in reference if k not in rebuilt]
        shape_mismatch = [
            k
            for k in reference
            if k in rebuilt and tuple(rebuilt[k].shape) != tuple(reference[k].shape)
        ]

        originals = []
        reconstructions = []
        squared_error = 0.0
        absolute_error = 0.0
        max_abs_error = 0.0
        numel = 0
        for name, tensor in reference.items():
            if name not in rebuilt or name in shape_mismatch:
                continue
            candidate = rebuilt[name].to(torch.float32)
            target = tensor.to(torch.float32)
            diff = (candidate - target).abs()
            squared_error += float(diff.pow(2).sum().item())
            absolute_error += float(diff.sum().item())
            max_abs_error = max(max_abs_error, float(diff.max().item()) if diff.numel() else 0.0)
            numel += target.numel()
            originals.append(target.reshape(-1))
            reconstructions.append(candidate.reshape(-1))

        metrics: Dict[str, object] = {
            "tensors": len(reference),
            "missing": missing,
            "shape_mismatch": shape_mismatch,
            "numel": numel,
            "max_abs_error": max_abs_error,
            "mean_abs_error": 0.0,
            "rmse": 0.0,
            "cosine_similarity": 0.0,
        }
        if numel:
            metrics["mean_abs_error"] = absolute_error / numel
            metrics["rmse"] = (squared_error / numel) ** 0.5
        if originals:
            left = torch.cat(originals)
            right = torch.cat(reconstructions)
            denominator = float(left.norm() * right.norm())
            metrics["cosine_similarity"] = (
                float((left * right).sum().item()) / denominator
                if denominator
                else (1.0 if torch.equal(left, right) else 0.0)
            )

        # Fidelity over the tensors that were actually quantised. Exactly-stored
        # biases and normalisation parameters have large magnitudes relative to
        # most weight matrices, so including them inflates the headline cosine
        # and dilutes the RMSE.
        layers = artifact.get("layers", {})
        encoded = [
            name
            for name in reference
            if layers.get(name, {}).get("kind") not in (None, "raw", "planes")
            and name not in shape_mismatch
        ]
        metrics["encoded_numel"] = 0
        metrics["cosine_similarity_encoded"] = 1.0
        metrics["rmse_encoded"] = 0.0
        if encoded:
            left = torch.cat([reference[n].float().reshape(-1) for n in encoded])
            right = torch.cat([rebuilt[n].float().reshape(-1) for n in encoded])
            denominator = float(left.norm() * right.norm())
            metrics["cosine_similarity_encoded"] = (
                float((left * right).sum().item()) / denominator
                if denominator
                else (1.0 if torch.equal(left, right) else 0.0)
            )
            metrics["rmse_encoded"] = float((left - right).pow(2).mean().sqrt())
            metrics["encoded_numel"] = int(left.numel())
        return metrics

    @classmethod
    def save(cls, artifact: Dict[str, object], path,
             container: str = "zip") -> int:
        """Write the archive and return its exact size in bytes."""
        if container in ("packed", "deflate"):
            data = pack_deflated(artifact) if container == "deflate" else pack_artifact(artifact)
            with open(path, "wb") as handle:
                handle.write(data)
            return len(data)
        if container != "zip":
            raise ValueError(f"container must be one of {CONTAINERS}, got {container!r}")
        torch.save(artifact, path)
        return int(os.path.getsize(path))

    @classmethod
    def load(cls, path) -> Dict[str, object]:
        """Read either container; the magic bytes decide which."""
        with open(path, "rb") as handle:
            head = handle.read(len(DEFLATE_MAGIC))
        if head == DEFLATE_MAGIC:
            with open(path, "rb") as handle:
                artifact = unpack_deflated(handle.read())
        elif head.startswith(PACKED_MAGIC):
            with open(path, "rb") as handle:
                artifact = unpack_artifact(handle.read())
        else:
            try:
                artifact = torch.load(path, map_location="cpu", weights_only=True)
            except Exception:
                artifact = torch.load(path, map_location="cpu", weights_only=False)
        if not isinstance(artifact, dict) or artifact.get("format") != cls.FORMAT:
            raise ValueError(f"{path} is not a {cls.FORMAT} archive")
        return artifact

    # -- delta patches ---------------------------------------------------
    @staticmethod
    def artifact_digest(artifact: Dict[str, object]) -> str:
        """SHA-256 of the packed serialisation, binding a patch to its base.

        Hashing the packed stream rather than torch.save bytes keeps the digest
        independent of which container the archive was written in, and of the file
        name a zip happens to record.
        """
        return hashlib.sha256(pack_artifact(artifact)).hexdigest()

    @classmethod
    def make_patch(cls, artifact: Dict[str, object], edits: Dict[str, tuple]) -> Dict:
        """Record intended weight values so they can be replayed on load.

        ``edits`` maps a tensor name to ``(indices, values)`` over the flattened
        tensor. The patch stores the intended values, not code changes: applying it
        re-encodes only the tensors that were touched.
        """
        payload: Dict[str, Dict[str, torch.Tensor]] = {}
        for name, (indices, values) in edits.items():
            if name not in artifact["layers"]:
                raise KeyError(f"{name} is not in this archive")
            payload[name] = {
                "indices": torch.as_tensor(indices, dtype=torch.int64),
                "values": torch.as_tensor(values, dtype=torch.float32),
            }
        return {
            "format": PATCH_FORMAT,
            "version": 1,
            "base_digest": cls.artifact_digest(artifact),
            "config": dict(artifact.get("config", {})),
            "edits": payload,
        }

    @classmethod
    def apply_patch(cls, artifact: Dict[str, object], patch: Dict[str, object]) -> Dict:
        """Return a new archive with the patched tensors re-encoded."""
        if patch.get("format") != PATCH_FORMAT:
            raise ValueError(f"not a {PATCH_FORMAT} patch: {patch.get('format')!r}")
        if patch.get("base_digest") != cls.artifact_digest(artifact):
            raise ValueError("patch was made for a different archive")

        compressor = cls(**dict(patch.get("config", {})))
        patched = dict(artifact)
        patched["layers"] = dict(artifact["layers"])
        for name, edit in patch["edits"].items():
            weight = compressor._decode_layer(artifact["layers"][name])
            flat = flatten_out_channels(weight).reshape(-1)
            flat[edit["indices"]] = edit["values"].to(flat.dtype)
            encoded = compressor._encode_weight(name, flat.reshape(weight.shape))
            encoded["shape"] = tuple(weight.shape)
            encoded["dtype"] = str(weight.dtype).replace("torch.", "")
            encoded["numel"] = int(weight.numel())
            patched["layers"][name] = encoded
        return patched

    @classmethod
    def save_patch(cls, patch: Dict[str, object], path) -> int:
        """Write a patch and return its exact size in bytes."""
        torch.save(patch, path)
        return int(os.path.getsize(path))

    @classmethod
    def load_patch(cls, path) -> Dict[str, object]:
        try:
            patch = torch.load(path, map_location="cpu", weights_only=True)
        except Exception:
            patch = torch.load(path, map_location="cpu", weights_only=False)
        if not isinstance(patch, dict) or patch.get("format") != PATCH_FORMAT:
            raise ValueError(f"{path} is not a {PATCH_FORMAT} file")
        return patch
