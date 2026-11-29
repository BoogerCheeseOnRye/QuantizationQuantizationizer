"""A Weissman score for these archives, and why it should not be taken seriously.

The score comes from *Silicon Valley* and was defined by Tsachy Weissman and Vinith
Misra:

    W = alpha * (r / r_ref) * log(T_ref) / log(T)

where ``r`` is the compression ratio and ``T`` the time to compress, the reference
quantities come from a standard compressor for the same data (gzip here), and alpha is
a scaling constant. The 2026 Algorithmic Information Theory challenge uses the total
time (compress + decompress) and ``log(T + 1)`` so short times stay finite:

    W = (R_c / R_g) * log(T_g + 1) / log(T_c + 1)

Both are reported, because they disagree. Two things make the number flattering and
neither is a property of this codec:

  * the score is defined for lossless compression, and this pipeline is lossy;
  * gzip cannot compress float32 mantissas, so the reference ratio is near 1 and the
    ratio term carries almost the entire score.

The honest reading is the payload-level comparison in the last table section: gzip
against the ternary payload *before* Huffman coding isolates what the coder adds.

    python scripts/weissman.py
"""
from __future__ import annotations

import gzip
import io
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from weight_sharing import ModelCompressor  # noqa: E402
from make_report import build_models  # noqa: E402

ALPHA = 1.0
REPEATS = 5
SETTINGS = [
    {"mode": "ternary", "threshold": 0.2},
    {"mode": "codebook", "codebook_size": 16},
    {"mode": "sparse", "sparsity": 0.95},
]


def best_time(fn):
    fn()
    times = []
    for _ in range(REPEATS):
        start = time.perf_counter()
        result = fn()
        times.append(time.perf_counter() - start)
    return min(times), result


def gzip_roundtrip(raw: bytes):
    def run():
        packed = gzip.compress(raw, 9)
        with gzip.GzipFile(fileobj=io.BytesIO(packed)) as handle:
            handle.read()
        return packed

    seconds, packed = best_time(run)
    return seconds, len(packed)


def score(r, r_ref, t, t_ref, shift: float) -> float:
    """Weissman score; ``shift`` is 1 for the log(T+1) form, 0 for the show's."""
    numerator = math.log10(t_ref + shift)
    denominator = math.log10(t + shift)
    return ALPHA * (r / r_ref) * (numerator / denominator if denominator else float("nan"))


def main() -> None:
    entry = build_models()[0]
    state = {k: v.float() for k, v in entry["model"].state_dict().items()}
    raw = b"".join(t.detach().cpu().numpy().tobytes() for t in state.values())
    fp32_bytes = len(raw)

    gzip_seconds, gzip_bytes = gzip_roundtrip(raw)
    r_ref = fp32_bytes / gzip_bytes

    rows = []
    for setting in SETTINGS:
        compressor = ModelCompressor(**setting)
        artifact = compressor.compress(state)["artifact"]
        encode_seconds, _ = best_time(lambda: compressor.compress(state))
        decode_seconds, _ = best_time(lambda: compressor.decompress(artifact))
        archive_bytes = ModelCompressor.artifact_bytes(artifact)
        r = fp32_bytes / archive_bytes
        total = encode_seconds + decode_seconds

        # The same payload with its entropy coding removed: what gzip could have done.
        bare_bytes = bare_payload_bytes(artifact)
        bare_gzip = len(gzip.compress(_bare_payload(artifact), 1))

        rows.append(
            {
                "setting": f"{setting['mode']} "
                + str(setting.get("threshold") or setting.get("codebook_size") or setting.get("sparsity")),
                "params": int(sum(t.numel() for t in state.values())),
                "fp32_bytes": fp32_bytes,
                "archive_bytes": archive_bytes,
                "ratio": round(r, 2),
                "encode_seconds": round(encode_seconds, 4),
                "decode_seconds": round(decode_seconds, 4),
                "total_seconds": round(total, 4),
                "W_total": round(score(r, r_ref, total, gzip_seconds, 1.0), 2),
                "W_compress_only": round(score(r, r_ref, encode_seconds, gzip_seconds, 1.0), 2),
                "W_show_form": round(score(r, r_ref, total, gzip_seconds, 0.0), 2),
                "bare_payload_bytes": bare_bytes,
                "bare_payload_gzip_bytes": bare_gzip,
            }
        )

    payload = {
        "alpha": ALPHA,
        "reference": {
            "name": "gzip -9 on the raw float32 state dict",
            "ratio": round(r_ref, 3),
            "seconds": round(gzip_seconds, 4),
            "bytes": gzip_bytes,
            "fp32_bytes": fp32_bytes,
        },
        "formula": "W = alpha * (r / r_ref) * log10(T_ref + 1) / log10(T + 1); total time",
        "caveats": [
            "the score is defined for lossless compression and this pipeline is lossy",
            "gzip cannot compress float32 mantissas, so the ratio term dominates",
            "archive sizes include torch.save container overhead",
        ],
        "rows": rows,
    }

    out = ROOT / "docs" / "data" / "weissman.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n")
    out.with_suffix(".js").write_text("window.BAT_WEISSMAN = " + json.dumps(payload) + ";\n")

    print(f"reference gzip: {fp32_bytes:,} -> {gzip_bytes:,} B  r={r_ref:.3f}  {gzip_seconds*1e3:.0f} ms")
    for row in rows:
        print(
            f"{row['setting']:14s} r={row['ratio']:6.2f}  total {row['total_seconds']*1e3:6.1f} ms  "
            f"W={row['W_total']:6.2f}  (compress-only {row['W_compress_only']:.2f}, "
            f"show form {row['W_show_form']:.2f})"
        )
    print(f"wrote {out}")


def _bare_payload(artifact) -> bytes:
    """Concatenated entropy-coded streams, with no container and no tables."""
    return b"".join(
        bytes(layer["data"]) for layer in artifact["layers"].values() if "data" in layer
    )


def bare_payload_bytes(artifact) -> int:
    return len(_bare_payload(artifact))


if __name__ == "__main__":
    main()
