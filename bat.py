"""CLI: The Bat - model compression utility.

``compress`` writes a real archive (measured, reloadable), ``decompress``
rebuilds a state dict from it, and ``verify`` reports reconstruction accuracy.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import click
import torch
import torch.nn as nn

from weight_sharing import ModelCompressor

DEFAULT_CRITERIA = "ternary"


def get_model_size(model, in_bytes: bool = False) -> float:
    """Size of a model or state dict in MB (or bytes when ``in_bytes``)."""
    if isinstance(model, nn.Module):
        tensors = model.state_dict().values()
    elif isinstance(model, dict):
        tensors = model.values()
    else:
        raise TypeError(f"cannot size object of type {type(model)!r}")
    size_bytes = sum(t.numel() * t.element_size() for t in tensors if isinstance(t, torch.Tensor))
    return float(size_bytes) if in_bytes else size_bytes / (1024 * 1024)


def human_bytes(count: float) -> str:
    """Format a byte count with a sensible unit."""
    value = float(count)
    for unit in ("B", "KB", "MB", "GB"):
        if abs(value) < 1024.0 or unit == "GB":
            return f"{value:.1f} {unit}" if unit != "B" else f"{int(value)} B"
        value /= 1024.0
    return f"{value:.1f} GB"


def load_tensors(path: str) -> Dict[str, torch.Tensor]:
    """Load a model file as a state dict, accepting modules or plain dicts."""
    try:
        try:
            obj = torch.load(path, map_location="cpu", weights_only=True)
        except Exception:
            # Older checkpoints (and pickled nn.Modules) need full unpickling.
            obj = torch.load(path, map_location="cpu", weights_only=False)
        return ModelCompressor.state_dict_of(obj)
    except click.ClickException:
        raise
    except Exception as exc:  # noqa: BLE001 - surfaced as a clean CLI error
        raise click.ClickException(f"could not read {path}: {exc}") from exc


def parse_layer_codebook(pairs) -> dict:
    """Turn repeated ``--layer-codebook LAYER=K`` options into a mapping."""
    sizes = {}
    for pair in pairs:
        name, _, raw = str(pair).rpartition("=")
        if not name or not raw:
            raise click.BadParameter(f"--layer-codebook takes LAYER=K, got {pair!r}")
        try:
            sizes[name] = int(raw)
        except ValueError as exc:
            raise click.BadParameter(f"--layer-codebook {pair!r}: K must be an integer") from exc
    return sizes


def _row_auto_sentinel(raw, pair) -> str:
    """Normalise 'auto' or 'auto:SAVE:BAND' so an artifact records one spelling."""
    text = str(raw).lower()
    if text == "auto":
        return "auto"
    if text.startswith("auto:"):
        parts = text.split(":")
        try:
            saving, band = float(parts[1]), float(parts[2])
        except (IndexError, ValueError) as exc:
            raise click.BadParameter(
                f"--row-codebook {pair!r}: 'auto' takes no numbers, or auto:SAVE:BAND, "
                "e.g. auto:0.10:0.25") from exc
        if len(parts) != 3 or not 0.0 <= saving < 1.0 or band < 0.0:
            raise click.BadParameter(
                f"--row-codebook {pair!r}: 'auto:SAVE:BAND' needs 0 <= SAVE < 1 "
                "and BAND >= 0")
        return f"auto:{saving:g}:{band:g}"
    raise click.BadParameter(f"--row-codebook {pair!r}: SHARE must be a number or 'auto'")


def parse_row_codebook(pairs) -> dict:
    """Turn repeated ``--row-codebook LAYER=SHARE`` options into a mapping."""
    shares = {}
    for pair in pairs:
        text = str(pair)
        if "=" not in text:
            shares["*"] = _row_auto_sentinel(text, pair)
            continue
        name, _, raw = text.rpartition("=")
        if not name or not raw:
            raise click.BadParameter(f"--row-codebook takes LAYER=SHARE, got {pair!r}")
        if raw.lower().startswith("auto"):
            shares[name] = _row_auto_sentinel(raw, pair)
            continue
        try:
            shares[name] = float(raw)
        except ValueError as exc:
            raise click.BadParameter(
                f"--row-codebook {pair!r}: SHARE must be a number or 'auto'") from exc
    return shares


def parse_block_policy(pairs) -> dict:
    """LAYER=auto or LAYER=N:SHARE, repeatable, like the row policy but for blocks."""
    policies = {}
    for pair in pairs:
        name, _, value = pair.partition("=")
        if not name or not value:
            raise click.BadParameter(f"expected LAYER=auto or LAYER=N:SHARE, got {pair!r}")
        if value.startswith("auto"):
            band = value.partition(":")[2] or "0"
            try:
                if float(band) < 0:
                    raise ValueError
            except ValueError as exc:
                raise click.BadParameter(f"auto band must be non-negative: {pair!r}") from exc
        else:
            blocks, _, share = value.partition(":")
            try:
                count, fraction = int(blocks), float(share)
            except ValueError as exc:
                raise click.BadParameter(
                    f"expected LAYER=auto or LAYER=N:SHARE, got {pair!r}") from exc
            if not 2 <= count <= 4096 or not 0.0 < fraction <= 1.0:
                raise click.BadParameter(f"block count or share out of range: {pair!r}")
        policies[name] = value
    return policies


def build_compressor(
    mode, threshold, codebook_size, block_size, prune_ratio, sparsity=0.95,
    scale="mean", container="deflate", code_values=False, side_dtype="fp32",
    entropy="huffman", flat=False, layer_codebook_sizes=None, row_codebook_shares=None,
    codebook_blocks=0, block_share=1.0, block_policies=None,
) -> ModelCompressor:
    if isinstance(threshold, str) and threshold != "auto":
        try:
            threshold = float(threshold)
        except ValueError as exc:
            raise click.BadParameter(f"threshold must be a number or 'auto': {threshold!r}") from exc
    try:
        return ModelCompressor(
            mode=mode,
            threshold=threshold,
            codebook_size=codebook_size,
            block_size=block_size,
            prune_ratio=prune_ratio,
            sparsity=sparsity,
            scale=scale,
            container=container,
            code_values=code_values,
            side_dtype=side_dtype,
            entropy=entropy,
            flat=flat,
            layer_codebook_sizes=layer_codebook_sizes,
            row_codebook_shares=row_codebook_shares,
            codebook_blocks=codebook_blocks,
            block_share=block_share,
            block_policies=block_policies,
        )
    except ValueError as exc:
        raise click.BadParameter(str(exc)) from exc


def compressor_options(function):
    """Shared compression options for every measurement command."""
    options = [
        click.option(
            "--mode",
            type=click.Choice(ModelCompressor.MODES),
            default=DEFAULT_CRITERIA,
            show_default=True,
            help=(
                "ternary: 1-bit codes; codebook: k-means weight sharing; lossless: every "
                "tensor stored whole and split into significance planes, so the archive "
                "decodes to the original weights bit for bit."
            ),
        ),
        click.option(
            "--threshold",
            default="0.1",
            show_default=True,
            help="Relative zero cut-off (ternary mode), or 'auto' for a per-layer search.",
        ),
        click.option("--codebook-size", default=64, show_default=True, help="Codebook entries (codebook mode)."),
        click.option(
            "--layer-codebook",
            "layer_codebook",
            multiple=True,
            metavar="LAYER=K",
            help=(
                "Give one tensor its own codebook size, repeatable: "
                "--layer-codebook conv1.weight=4. Tensors not named keep --codebook-size. "
                "Recorded in the header; needs no new archive version, because every layer "
                "already stores the codebook it was encoded against (paper §5.52)."
            ),
        ),
        click.option(
            "--row-codebook",
            "row_codebook",
            multiple=True,
            metavar="LAYER=SHARE",
            help=(
                "Give every row of one tensor its own codebook, spending SHARE of what "
                "all its rows at --codebook-size would cost: --row-codebook fc1.weight=0.8, "
                "or --row-codebook auto to let every tensor decide (paper §5.59); "
                "auto:SAVE:BAND accepts only rows that save SAVE of the plain payload "
                "within BAND of its error (paper §5.61). "
                "Rows are downgraded to K/2 and K/4 where that adds least error per byte "
                "saved; each row's size is stored, so decoding needs no policy (paper §5.57)."
            ),
        ),
        click.option(
            "--codebook-blocks",
            "codebook_blocks",
            default=0,
            show_default=True,
            metavar="N",
            help=(
                "Cut every encoded 2-D tensor into N contiguous blocks of rows, one codebook "
                "and Huffman table per block, so a group of rows shares the tables the "
                "per-row layer gives each of them (paper §5.64). 0 is off."
            ),
        ),
        click.option(
            "--block-codebook",
            "block_codebook",
            multiple=True,
            metavar="LAYER=auto|N:SHARE",
            help=(
                "Block one tensor, or '*' for every encoded tensor, at N groups and a budget "
                "share. 'auto' takes the block layer only when its payload is smaller than "
                "the single codebook's, which is the per-tensor form (paper §5.67)."
            ),
        ),
        click.option(
            "--block-share",
            "block_share",
            default=1.0,
            show_default=True,
            metavar="F",
            help=(
                "Budget for the block layer's per-block K, as a fraction of every block at "
                "the full codebook; below 1 each block is walked down the same levels the "
                "row layer uses (paper §5.65). Needs --codebook-blocks."
            ),
        ),
        click.option("--block-size", default=8, show_default=True, help="Output channels per prune block."),
        click.option("--prune-ratio", default=0.0, show_default=True, help="Fraction of blocks to prune (0-1)."),
        click.option("--sparsity", default=0.95, show_default=True, help="Target sparsity (sparse mode)."),
        click.option(
            "--scale",
            "scale_mode",
            type=click.Choice(["mean", "ls"]),
            default="mean",
            show_default=True,
            help="Ternary scale rule: mean magnitude or least squares.",
        ),
        click.option(
            "--container",
            type=click.Choice(["zip", "packed", "deflate"]),
            default="deflate",
            show_default=True,
            help=(
                "zip: torch.save framing; packed: one header plus raw tensor bytes; "
                "deflate: packed, then zlib -9 (smallest, 4% over ternary / 20% over sparse)."
            ),
        ),
        click.option(
            "--code-values",
            is_flag=True,
            default=False,
            help="Sparse mode: Huffman-code the 8-bit value stream too (paper §5.26).",
        ),
        click.option(
            "--side-dtype",
            type=click.Choice(["fp32", "fp16"]),
            default="fp32",
            show_default=True,
            help=(
                "Precision of the uncoded side channels (scales, codebook, passthrough). "
                "fp16 halves them: -43% on sparse archives with --code-values and deflate "
                "(paper §5.30). Lossy, so opt-in."
            ),
        ),
        click.option(
            "--entropy",
            type=click.Choice(ModelCompressor.ENTROPY_CODERS),
            default="huffman",
            show_default=True,
            help=(
                "Payload coder for ternary and codebook layers: huffman (prefix code, "
                "archive version 2) or rans (static order-0 arithmetic coding, version 3, "
                "3.9-9.5% smaller at usable fidelity but ~3x slower to decode and not "
                "seekable; paper §5.47)."
            ),
        ),
    ]
    for option in reversed(options):
        function = option(function)
    return function


@click.group()
def cli():
    """The Bat: extreme model compression (1-bit + pruning + sharing + Huffman)."""


ARCHIVE_SUFFIX = ".thebat"


def reject_batch_suffix(path) -> None:
    """Refuse to write ``.bat``: Windows runs that extension as a script."""
    if str(path).lower().endswith(".bat"):
        raise click.ClickException(
            f"{path} ends in .bat, which Windows treats as a batch script. "
            f"Use another name; the default suffix is {ARCHIVE_SUFFIX}."
        )


@cli.command()
@click.argument("model_path", type=click.Path(exists=True, dir_okay=False))
@click.option("--output", "-o", default="compressed.thebat", show_default=True, help="Archive path.")
@click.option("--report", "report_path", default=None, help="JSON report path (default: <output>_report.json).")
@click.option(
    "--flat",
    is_flag=True,
    help=(
        "Fixed-width codes, every symbol the same bits: +1.8% of the code stream for a "
        "16-entry codebook, 12.7x faster decode (§5.49)."
    ),
)
@compressor_options
def compress(
    model_path,
    output,
    report_path,
    mode,
    threshold,
    codebook_size,
    block_size,
    prune_ratio,
    sparsity,
    scale_mode,
    container,
    code_values,
    side_dtype,
    entropy,
    flat,
    layer_codebook,
    row_codebook,
    codebook_blocks,
    block_share,
    block_codebook,
):
    """Compress a model into a .thebat archive."""
    reject_batch_suffix(output)
    click.echo(f"🦇 Loading {model_path}...")
    state = load_tensors(model_path)
    original_bytes = int(get_model_size(state, in_bytes=True))
    click.echo(f"   {len(state)} tensors, {human_bytes(original_bytes)} of FP32")

    per_layer = parse_layer_codebook(layer_codebook)
    per_row = parse_row_codebook(row_codebook)
    compressor = build_compressor(
        mode, threshold, codebook_size, block_size, prune_ratio, sparsity, scale_mode,
        container, code_values, side_dtype, entropy, flat, per_layer, per_row, codebook_blocks,
        block_share, parse_block_policy(block_codebook),
    )
    click.echo(
        f"   mode={mode} threshold={threshold} codebook={codebook_size} "
        f"block={block_size} prune={prune_ratio} sparse={sparsity} scale={scale_mode}"
        + (" flat" if flat else "")
    )
    if per_layer:
        click.echo("   per-layer codebook: " + ", ".join(f"{name}={size}" for name, size in per_layer.items()))
    if per_row:
        click.echo("   per-row codebook:   " + ", ".join(
            f"{name} at {share:.0%} of all rows" for name, share in per_row.items()))
    result = compressor.compress(state)
    artifact, report = result["artifact"], result["report"]

    written = ModelCompressor.save(artifact, output, container=container)
    # Report the size of the file we just wrote, not the in-memory estimate.
    report["compressed_bytes"] = written
    report["ratio"] = original_bytes / max(written, 1)

    click.echo("\n✅ Compression results")
    click.echo(f"   original:   {human_bytes(original_bytes)}")
    click.echo(f"   archive:    {human_bytes(written)}")
    click.echo(f"   ratio:      {report['ratio']:.2f}x")
    click.echo(f"   bits/weight: {report['bits_per_weight']:.2f} (vs 32 for FP32)")
    click.echo(f"   sparsity:    {report['sparsity'] * 100:.1f}% of encoded weights")

    report_file = (
        Path(report_path)
        if report_path
        else Path(output).with_name(Path(output).stem + "_report.json")
    )
    with open(report_file, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, default=str)
    click.echo(f"\n💾 Archive: {output}")
    click.echo(f"📊 Report:  {report_file}")


@cli.command()
@click.argument("archive_path", type=click.Path(exists=True, dir_okay=False))
@click.option("--output", "-o", default="decompressed.pt", show_default=True, help="State dict output path.")
def decompress(archive_path, output):
    """Rebuild a state dict from a .thebat archive."""
    try:
        artifact = ModelCompressor.load(archive_path)
    except Exception as exc:  # noqa: BLE001 - clean CLI error
        raise click.ClickException(f"could not read archive {archive_path}: {exc}") from exc

    compressor = ModelCompressor(mode=artifact.get("mode", DEFAULT_CRITERIA))
    state = compressor.decompress(artifact)
    total = sum(t.numel() for t in state.values())
    torch.save(state, output)

    click.echo(f"🦇 Decompressed {archive_path} ({artifact.get('mode')} mode)")
    click.echo(f"   {len(state)} tensors, {total:,} parameters")
    click.echo(f"💾 Saved state dict to {output}")


@cli.command()
@click.argument("model_path", type=click.Path(exists=True, dir_okay=False))
@click.option("--threshold", default=0.1, show_default=True, help="Relative zero cut-off.")
@click.option("--limit", default=40, show_default=True, help="Maximum layers to print (0 = all).")
def analyze(model_path, threshold, limit):
    """Measure per-layer compression without writing an archive."""
    state = load_tensors(model_path)
    compressor = build_compressor("ternary", threshold, 64, 8, 0.0)
    report = compressor.compress(state)["report"]

    click.echo(f"🔍 {model_path}: {human_bytes(report['original_bytes'])} of FP32")
    click.echo(f"{'Layer':<40} {'Params':>12} {'Sparsity':>10} {'Bits/w':>8} {'Ratio':>8}")
    click.echo("-" * 82)

    rows = sorted(report["layers"].items(), key=lambda item: -item[1]["numel"])
    shown = rows if limit <= 0 else rows[:limit]
    for name, stats in shown:
        click.echo(
            f"{name[:40]:<40} {stats['numel']:>12,} "
            f"{stats.get('sparsity', 0.0) * 100:>9.1f}% "
            f"{stats['bits_per_weight']:>8.2f} {stats['ratio']:>7.2f}x"
        )
    if limit > 0 and len(rows) > limit:
        click.echo(f"... {len(rows) - limit} more layers")

    click.echo("-" * 82)
    click.echo(
        f"{'TOTAL':<40} {report['total_params']:>12,} "
        f"{report['sparsity'] * 100:>9.1f}% "
        f"{report['bits_per_weight']:>8.2f} {report['ratio']:>7.2f}x"
    )


@cli.command()
@click.argument("model_path", type=click.Path(exists=True, dir_okay=False))
@compressor_options
def estimate(
    model_path, mode, threshold, codebook_size, block_size, prune_ratio, sparsity,
    scale_mode, container, code_values, side_dtype, entropy, layer_codebook, row_codebook,
    codebook_blocks, block_share, block_codebook,
):
    """Encode in memory and report the measured compression (no file written)."""
    state = load_tensors(model_path)
    compressor = build_compressor(
        mode, threshold, codebook_size, block_size, prune_ratio, sparsity, scale_mode,
        container, code_values, side_dtype, entropy, False,
        parse_layer_codebook(layer_codebook), parse_row_codebook(row_codebook), codebook_blocks,
        block_share, parse_block_policy(block_codebook),
    )
    report = compressor.compress(state)["report"]

    click.echo(f"🦇 Measured on {model_path} ({mode} mode)")
    click.echo(f"   FP32:    {human_bytes(report['original_bytes'])}")
    click.echo(f"   Archive: {human_bytes(report['compressed_bytes'])}")
    click.echo(f"   Ratio:   {report['ratio']:.2f}x")
    click.echo(f"   Bits/w:  {report['bits_per_weight']:.2f}")

    best = min(
        (layer for layer in report["layers"].values() if layer["kind"] != "raw"),
        key=lambda layer: layer["bits_per_weight"],
        default=None,
    )
    worst = max(
        (layer for layer in report["layers"].values() if layer["kind"] != "raw"),
        key=lambda layer: layer["bits_per_weight"],
        default=None,
    )
    if best and worst:
        click.echo(
            f"   Best layer:  {best['bits_per_weight']:.2f} bits/w ({best['ratio']:.1f}x); "
            f"worst: {worst['bits_per_weight']:.2f} bits/w ({worst['ratio']:.1f}x)"
        )


@cli.command()
@click.argument("model_path", type=click.Path(exists=True, dir_okay=False))
@compressor_options
def verify(
    model_path, mode, threshold, codebook_size, block_size, prune_ratio, sparsity,
    scale_mode, container, code_values, side_dtype, entropy, layer_codebook, row_codebook,
    codebook_blocks, block_share, block_codebook,
):
    """Compress, decompress and compare against the original weights."""
    state = load_tensors(model_path)
    compressor = build_compressor(
        mode, threshold, codebook_size, block_size, prune_ratio, sparsity, scale_mode,
        container, code_values, side_dtype, entropy, False,
        parse_layer_codebook(layer_codebook), parse_row_codebook(row_codebook), codebook_blocks,
        block_share, parse_block_policy(block_codebook),
    )
    artifact = compressor.compress(state)["artifact"]
    metrics = compressor.verify(artifact, state)

    click.echo(f"🦇 Round trip: {model_path} ({mode} mode)")
    click.echo(f"   tensors:          {metrics['tensors']}")
    click.echo(f"   missing tensors:  {len(metrics['missing'])}")
    click.echo(f"   shape mismatches: {len(metrics['shape_mismatch'])}")
    click.echo(f"   cosine (encoded): {metrics['cosine_similarity_encoded']:.4f}")
    click.echo(f"   cosine (all):     {metrics['cosine_similarity']:.4f}")
    click.echo(f"   rmse (encoded):   {metrics['rmse_encoded']:.6f}")
    click.echo(f"   max |error|:      {metrics['max_abs_error']:.6f}")

    if metrics["missing"] or metrics["shape_mismatch"]:
        raise click.ClickException("round trip did not preserve the state dict structure")
    click.echo("✅ Structure preserved")


@cli.command()
@click.argument("archive_path", type=click.Path(exists=True, dir_okay=False))
@click.argument("edits_path", type=click.Path(exists=True, dir_okay=False))
@click.option("--output", "-o", default=None, help="Patched archive (default: <archive>.patched.thebat).")
@click.option("--patch-out", "patch_path", default="edits.patch", show_default=True, help="Delta sidecar path.")
@click.option(
    "--container",
    type=click.Choice(["zip", "packed"]),
    default="zip",
    show_default=True,
    help="Container for the rewritten archive.",
)
def patch(archive_path, edits_path, output, patch_path, container):
    """Apply recorded weight edits to an archive as a small delta.

    EDITS is a JSON object mapping tensor names to {"indices": [...], "values": [...]}.
    """
    try:
        artifact = ModelCompressor.load(archive_path)
    except Exception as exc:  # noqa: BLE001 - clean CLI error
        raise click.ClickException(f"could not read archive {archive_path}: {exc}") from exc

    try:
        edits = json.loads(Path(edits_path).read_text(encoding="utf-8"))
        payload = {
            name: (spec["indices"], spec["values"]) for name, spec in edits.items()
        }
    except (ValueError, KeyError, TypeError) as exc:
        raise click.ClickException(f"could not parse {edits_path}: {exc}") from exc

    try:
        delta = ModelCompressor.make_patch(artifact, payload)
        patched = ModelCompressor.apply_patch(artifact, delta)
    except (KeyError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc

    sidecar = ModelCompressor.save_patch(delta, patch_path)
    destination = output or str(Path(archive_path).with_suffix(".patched.thebat"))
    reject_batch_suffix(destination)
    written = ModelCompressor.save(patched, destination, container=container)

    total_edits = sum(len(spec["indices"]) for spec in edits.values())
    click.echo(f"🦇 Patched {len(edits)} tensor(s), {total_edits} weights")
    click.echo(f"   sidecar:  {human_bytes(sidecar)}  ({patch_path})")
    click.echo(f"   archive:  {human_bytes(written)}  ({destination})")


if __name__ == "__main__":
    cli()
