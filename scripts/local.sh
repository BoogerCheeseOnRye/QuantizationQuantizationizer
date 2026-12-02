#!/usr/bin/env bash
# One entry point for running The Bat on a small machine.
#
# The published numbers were measured on two CPU threads (§5.36: two threads reproduces them
# exactly, four thrash), the tests and probes need PyTorch, and a CPU-only torch install is
# about 1.1 GB — more than a 32 GB eMMC wants to give. So this script pins the threads, keeps
# every byte it downloads on a disk you choose, and runs one job at a time, logging each.
#
#   ./scripts/local.sh setup              venv + CPU torch + pytest/flake8   (once, ~10 min)
#   ./scripts/local.sh test               the test suite and flake8            (~4 min)
#   ./scripts/local.sh conv               the conv-net frontier, §5.48       (~2 min/seed)
#   ./scripts/local.sh convdom            the conv-dominant frontier, §5.49   (~3 min/seed)
#   ./scripts/local.sh loadcost           what each container costs at load  (~2 min)
#   ./scripts/local.sh decodespeed        price a flat code against the walk (~2 min)
#   ./scripts/local.sh containers         where a small archive spends its bytes, §5.49
#   ./scripts/local.sh entropy            prefix tax vs rANS, §5.47          (~1 min)
#   ./scripts/local.sh hardware           conv + sweep + probes, tagged by machine
#   ./scripts/local.sh lossless           exact archives vs the lossy corner, §5.73–5.75 (~2 min)
#   ./scripts/local.sh toolrx             a tool router stored in the weights, §5.76 (~10 s)
#   ./scripts/local.sh calculator         arithmetic stored in the weights, §5.77 (~5 s)
#   ./scripts/local.sh agent              one archive that routes and adds, §5.78 (~10 s)
#   ./scripts/local.sh gates              a gate netlist in one tensor, §5.79 (~10 s)
#   ./scripts/local.sh machine            a machine with a clock, §5.80 (~10 s)
#   ./scripts/local.sh program            code and datapath, §5.81 (~10 s)
#   ./scripts/local.sh alu                the program as data, §5.82 (~20 s)
#   ./scripts/local.sh grids              lossless on other people's grids, §5.83 (~40 s)
#   ./scripts/local.sh grids4             the same six grids on four models, §5.84 (~60 s)
#   ./scripts/local.sh clock               the machine's clock unrolled into rows, §5.86 (~90 s)
#   ./scripts/local.sh jump                a jump and a store that writes an instruction, §5.87 (~40 s)
#   ./scripts/local.sh loop                a countdown loop with a conditional exit, §5.88 (~30 s)
#   ./scripts/local.sh price               all nine machines priced against connections, §5.89 (~15 s)
#   ./scripts/local.sh check               four held-out circuits against that price, §5.90 (~10 s)
#   ./scripts/local.sh centre              a second held-out set and the bias correction, §5.91 (~10 s)
#   ./scripts/local.sh width               a width sweep at fixed weights, and the price, §5.92 (~10 s)
#   ./scripts/local.sh floor               the archive floor, and whether it decomposes, §5.93 (~10 s)
#   ./scripts/local.sh baseline            the archive against two plain formats, §5.94 (~10 s)
#   ./scripts/local.sh context             the sparse stream's order-1 floor, §5.95 (~10 s)
#   ./scripts/local.sh coded               an order-1 coder that round-trips, §5.96 (~10 s)
#   ./scripts/local.sh hybrid              LZ77 plus that coder, §5.97 (~10 s)
#   ./scripts/local.sh machines            the nine machines read three ways, §5.98 (~10 s)
#   ./scripts/local.sh edges               the edge writer against the archive, §5.99 (~10 s)
#   ./scripts/local.sh priceedges          the edge format's price, held out, §5.100 (~10 s)
#   ./scripts/local.sh deflate             the width sweep and byte split, §5.101 (~10 s)
#   ./scripts/local.sh entropyprice        the corrected price and the entropy term, §5.102 (~10 s)
#   ./scripts/local.sh roworder            four row orders, and the row delta, §5.103 (~10 s)
#   ./scripts/local.sh header              what the archive header spends, §5.104 (~10 s)
#   ./scripts/local.sh floorfields         the 289 B floor itemised, §5.105 (~10 s)
#   ./scripts/local.sh sparseideal        the ideal sparse code, stored, §5.106 (~15 s)
#   ./scripts/local.sh memory             a machine with memory, §5.85 (~30 s)
#   ./scripts/local.sh all                test, then conv at seeds 0 1 2, then entropy
#   ./scripts/local.sh drives             which disks are mounted and writable (start here
#                                         if --home is refused)
#   ./scripts/local.sh shell              a shell with the venv active
#
# Options, in any position:
#   --home DIR      where .venv, logs, pip cache and build temp live (default: this repo;
#                   point it at an SD card — `./scripts/local.sh drives` prints the path).
#                   A successful setup remembers it in .bat-home, so later jobs need no
#                   flag; --home overrides the memory.
#   --threads N     torch threads (default 2, the protocol the paper was measured under; a
#                   4 GB machine can pass 4, but the results stop matching the paper)
#   --seeds "0 1 2" seeds for the conv and sweep jobs (default "0"; `hardware` defaults
#                   to 0 1 2)
#   --tag NAME      suffix every output with NAME, and default it to the CPU model for
#                   `hardware` (e.g. intel-atom-x5-z8350), so a hardware run cannot
#                   overwrite the published seed files; it covers conv, sweep,
#                   decodespeed, layout, entropy, containers, loadcost and gaps
#   --epochs N      epochs for the conv and sweep jobs (default 3, as in §5.48)
#   --venv DIR      put the venv somewhere other than --home (e.g. when the card is exFAT)
#   --torch auto|system|pip   auto uses a system PyTorch if one imports, else pip's CPU wheel
#   --force         rebuild the venv even if it looks ready
#   --dry-run       print the commands instead of running them
#
# Android/Termux: PyTorch has no pip wheel there. Install it from the Termux repository
# (pkg install python python-pip python-torch), then run
# `./scripts/local.sh setup --torch system`.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
JOB="${1:-test}"
[ "$#" -gt 0 ] && shift

HOME_DIR="$REPO"
HOME_GIVEN=0
REMEMBERED=0
VENV_OVERRIDE=""
THREADS=2
SEEDS="0"
EPOCHS=3
TORCH_MODE="auto"
FORCE=0
DRY_RUN=0
TAG=""
SEEDS_GIVEN=0

while [ "$#" -gt 0 ]; do
  case "$1" in
    --home) HOME_DIR="${2:?--home needs a directory}"; HOME_GIVEN=1; shift 2 ;;
    --venv) VENV_OVERRIDE="${2:?--venv needs a directory}"; shift 2 ;;
    --threads) THREADS="${2:?--threads needs a number}"; shift 2 ;;
    --seeds) SEEDS="${2:?--seeds needs a list}"; SEEDS_GIVEN=1; shift 2 ;;
    --tag) TAG="${2:?--tag needs a name}"; shift 2 ;;
    --epochs) EPOCHS="${2:?--epochs needs a number}"; shift 2 ;;
    --torch) TORCH_MODE="${2:?--torch needs auto, system or pip}"; shift 2 ;;
    --force) FORCE=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) JOB="help"; shift ;;
    *) echo "unknown option: $1 (try --help)" >&2; exit 2 ;;
  esac
done

if [ "$HOME_GIVEN" = 0 ] && [ -f "$REPO/.bat-home" ]; then
  RECORDED="$(head -1 "$REPO/.bat-home")"
  if [ -n "$RECORDED" ]; then
    HOME_DIR="$RECORDED"
    REMEMBERED=1
  fi
fi

VENV="$HOME_DIR/.venv"
PYTHON="$VENV/bin/python"
LOGDIR="$HOME_DIR/logs"
export PIP_CACHE_DIR="$HOME_DIR/.pip-cache"
export TMPDIR="$HOME_DIR/tmp"
export OMP_NUM_THREADS="$THREADS"
export MKL_NUM_THREADS="$THREADS"
export MALLOC_ARENA_MAX=2
export PYTHONUNBUFFERED=1

say() { printf '%s\n' "$*"; }

usage() {
  cat <<'EOF'
./scripts/local.sh <job> [options]

jobs
  setup      create .venv, install CPU-only torch, pytest and flake8   (once, ~10 min)
  drives     list mounted disks, writable paths and free space (for --home)
  test       run the 260-test suite and flake8                          (~4 min)
  conv       train and charge the conv net (paper §5.48)                (~2 min/seed)
  convdom    train and charge the conv-dominant net (paper §5.49)      (~3 min/seed)
  containers measure payload vs container overhead on both conv nets (§5.49)
  loadcost   price the inflate pass: load and decode time per container (§5.49)
  decodespeed price a fixed-width code against the per-symbol walk (§5.49)
  gaps       the sparse gap-to-index step against its Python walk (§5.49)
  overhead   archive bytes by field, and a shared table priced (§5.49)
  layout     what the layout costs and what a v4 header would buy (§5.49)
  sweep      the codebook sweep: accuracy and bytes at each K (§5.50)
  hardware   conv + sweep at every seed, then the decode, layout and entropy probes;
             files tagged by machine, and reruns skip tagged outputs already on disk
             (the reference seed files are never touched)
  frontier   rebuild the scatter points from docs/data (§5.50 figures)
  layerchoice per-tensor codebook choice, three seeds and the means (§5.51)
  mixed      write the per-tensor mixed archive in every container (§5.52)
  search     enumerate every per-tensor assignment at two levels (§5.53)
  grid       the same enumeration with K = 8 allowed per tensor (§5.54)
  convgrid   the same enumeration on the 52k conv net (§5.55)
  rows       per-row codebooks inside fc1 of that net (§5.56)
  rowarchive the row layer measured as real archives (§5.57)
  rowsmall   the same sweep where rows are 432, 288 and 144 weights (§5.58)
  rowauto    the 'auto' policy on both nets (§5.59)
  rowbare    bare 'auto' on three models, MLP rows (§5.60)
  rowguard   the loosened 'auto:SAVE:BAND' guard swept (§5.61)
  transformerrows the row layer on a transformer, both row directions (§5.62)
  narrowrows the row layer at 1,024 rows of 64 (§5.63)
  blockrows  grouped codebooks on the conv and narrow nets (§5.64)
  blockbudget grouped codebooks with a per-block K budget (§5.65)
  blockwidths the budgeted blocks at 384 and 96 weights a row (§5.66)
  blockdigit the budgeted blocks on a second 784-wide tensor (§5.66)
  blockauto  the per-tensor block policy on four models (§5.67)
  blockbands the auto guard's error band swept on four models (§5.68)
  blockrows784 the block policy at 784 weights and four row counts (§5.69)
  blockwidthrows the block policy on 384/96-wide tensors at four row counts (§5.70)
  blockwide  the block policy on 1024/2048-wide tensors (§5.71)
  blockabsolute  both error yardsticks against the accuracy cost (§5.72)
  entropy    measure the prefix tax against rANS (paper §5.47)          (~1 min)
  all        test, then conv at seeds 0 1 2, then entropy
  shell      open a shell with the venv active

options
  --home DIR      put .venv, logs, pip cache and build temp on another disk
                  (e.g. an SD card; ./scripts/local.sh drives lists the paths)
                  setup remembers it in .bat-home, so later jobs need no flag
  --venv DIR      put the venv somewhere other than --home
                  (needed when the card is exFAT or NTFS: no symlinks, no exec bits)
  --threads N     torch threads (default 2, the protocol the paper was measured under)
  --seeds "0 1 2" seeds for the conv and sweep jobs (default "0"; hardware uses 0 1 2)
  --tag NAME      suffix outputs with NAME (conv, sweep, decodespeed, layout, entropy;
                  `hardware` defaults to the CPU slug)
  --epochs N      epochs for the conv and sweep jobs (default 3, as in §5.48)
  --torch MODE    auto (default), system, or pip
  --force         rebuild the venv even if it looks ready
  --dry-run       print the commands instead of running them

Android/Termux has no PyTorch wheel on PyPI: pkg install python python-pip python-torch,
then ./scripts/local.sh setup --torch system
EOF
  exit 0
}

drives() {
  local candidate
  say "disks and their mount points:"
  if command -v lsblk >/dev/null 2>&1; then
    lsblk -o NAME,SIZE,FSTYPE,LABEL,MOUNTPOINT 2>/dev/null | sed 's/^/  /'
  else
    df -h 2>/dev/null | sed 's/^/  /'
  fi
  say ""
  say "candidate --home targets that already exist and are writable:"
  for candidate in "$HOME" "$REPO" /run/media/"$(id -un)"/* /media/* /mnt/* /run/media/*/*; do
    if [ -d "$candidate" ] && [ -w "$candidate" ]; then
      say "  $candidate  ($(df -Ph "$candidate" 2>/dev/null | awk 'NR==2 {print $4}') free)"
    fi
  done
  say ""
  say "if the card is plugged in but not listed as a mount point:"
  say "  udisksctl mount -b /dev/mmcblk0p1     # or: sudo mount /dev/mmcblk0p1 /mnt"
  say "  sudo chown -R $(id -un) /mnt          # only if it mounted root-owned"
  say "then: ./scripts/local.sh setup --home <that path>/bat"
}

venv_capable() {
  case "$1" in
    vfat|msdos|exfat|ntfs|ntfs3|fuseblk) return 1 ;;
    *) return 0 ;;
  esac
}

resolve_venv() {
  local fs home_free
  if [ "$REMEMBERED" = 1 ] && [ ! -d "$HOME_DIR" ]; then
    say ""
    say "setup last used $HOME_DIR, and it is not there now (card unplugged?)."
    say "plug it back in, or: ./scripts/local.sh setup --home <another disk>"
    exit 2
  fi
  ensure_home
  if [ "$HOME_GIVEN" = 1 ] && [ -x "$HOME_DIR/.venv/bin/python" ]; then record_home; fi
  [ -n "$VENV_OVERRIDE" ] && { VENV="$VENV_OVERRIDE"; PYTHON="$VENV/bin/python"; return 0; }
  fs="$(stat -f -c %T "$HOME_DIR" 2>/dev/null || echo unknown)"
  venv_capable "$fs" && return 0
  home_free="$(df -Pk "$HOME" | awk 'NR==2 {printf "%d", $4 / 1024 / 1024}')"
  say ""
  say "note: $HOME_DIR is $fs, which cannot hold a Python venv — that filesystem has no"
  say "      symlinks and no executable bits, so .venv/bin/python would not run."
  if [ "$home_free" -lt 3 ]; then
    say "      format the card as ext4, or free space on $HOME (it has ${home_free} GiB, the"
    say "      venv needs about 2.5). Nothing was installed."
    exit 2
  fi
  VENV="$HOME/.bat-venv"
  PYTHON="$VENV/bin/python"
  say "      keeping the venv at $VENV (${home_free} GiB free there) and the caches, logs"
  say "      and build temp on the card. --venv chooses another place instead."
}

ensure_home() {
  local probe
  if ! mkdir -p "$HOME_DIR" 2>/dev/null; then
    say ""
    say "cannot create $HOME_DIR — that path is not writable."
    say ""
    drives
    exit 2
  fi
  probe="$(mktemp -d "$HOME_DIR/.bat-probe.XXXXXX" 2>/dev/null)" || probe=""
  if [ -z "$probe" ]; then
    say ""
    say "$HOME_DIR exists but cannot be written to — mounted read-only, or owned by root?"
    say ""
    drives
    exit 2
  fi
  rmdir "$probe"
  mkdir -p "$LOGDIR" "$TMPDIR"
}

preflight() {
  local cores mem_kb mem_gib free_gib cpu
  cores="$(nproc 2>/dev/null || echo '?')"
  mem_kb="$(awk '/MemTotal/ {print $2}' /proc/meminfo 2>/dev/null || echo 0)"
  mem_gib="$((mem_kb / 1024 / 1024))"
  cpu="$(awk -F': ' '/model name/ {print $2; exit}' /proc/cpuinfo 2>/dev/null || uname -m)"
  resolve_venv
  free_gib="$(df -Pk "$HOME_DIR" | awk 'NR==2 {printf "%d", $4 / 1024 / 1024}')"
  say "repo     $REPO"
  say "disk     $HOME_DIR — ${free_gib} GiB free"
  say "cpu      ${cores} x ${cpu} (using ${THREADS} threads)"
  say "memory   ${mem_gib} GiB total"
  if [ "$free_gib" -lt 3 ]; then
    say "warning: a CPU torch install needs about 1.5 GiB with the pip cache; point --home at a"
    say "         bigger disk, or delete \$HOME_DIR/.pip-cache after setup."
  fi
}

system_torch() { python3 -c 'import torch' >/dev/null 2>&1; }

run() {
  local name="$1" cwd="$2"
  shift 2
  local log="$LOGDIR/${name}-$(date +%Y%m%d-%H%M%S).log"
  local start=$SECONDS
  say ""
  say "-> $name: $*"
  if [ "$DRY_RUN" = 1 ]; then
    say "   (dry run, not executed)"
    return 0
  fi
  set +e
  ( cd "$cwd" && "$@" ) 2>&1 | tee "$log"
  local status="${PIPESTATUS[0]}"
  set -e
  say "<- $name finished in $((SECONDS - start))s, exit $status — log: $log"
  return "$status"
}

venv_hint() {
  if [ "$HOME_DIR" = "$REPO" ] || [ "$REMEMBERED" = 1 ]; then
    say "no venv in $HOME_DIR — run: ./scripts/local.sh setup"
  else
    say "no venv yet — run: ./scripts/local.sh setup --home $HOME_DIR"
  fi
}

need_venv() {
  if [ ! -x "$PYTHON" ]; then
    venv_hint
    exit 2
  fi
}

record_home() {
  [ "$DRY_RUN" = 1 ] && return 0
  printf '%s\n' "$HOME_DIR" > "$REPO/.bat-home"
}

setup() {
  if [ "$FORCE" = 0 ] && [ -x "$PYTHON" ] \
     && "$PYTHON" -c 'import torch, numpy, click' >/dev/null 2>&1; then
    record_home
    say "venv is ready: $("$PYTHON" -V 2>&1) at $VENV"
    "$PYTHON" -c 'import torch; print("torch", torch.__version__)'
    return 0
  fi

  if [ "$TORCH_MODE" = "system" ] || { [ "$TORCH_MODE" = "auto" ] && system_torch; }; then
    say "using the system PyTorch (venv with --system-site-packages)"
    run venv "$REPO" python3 -m venv --system-site-packages "$VENV"
  else
    if [ "$(uname -o 2>/dev/null || true)" = "Android" ]; then
      say "This looks like Termux, and PyTorch has no pip wheel for Android."
      say "  pkg install python python-pip python-torch"
      say "  ./scripts/local.sh setup --torch system"
      return 2
    fi
    run venv "$REPO" python3 -m venv "$VENV"
  fi

  run pip-upgrade "$REPO" "$PYTHON" -m pip install --upgrade pip
  if ! "$PYTHON" -c 'import torch' >/dev/null 2>&1; then
    say ""
    say "installing CPU-only torch — the big download, about 1 GiB"
    run torch "$REPO" "$PYTHON" -m pip install \
      --index-url https://download.pytorch.org/whl/cpu torch
  fi
  run requirements "$REPO" "$PYTHON" -m pip install -r "$REPO/requirements.txt"
  run devtools "$REPO" "$PYTHON" -m pip install pytest flake8
  say ""
  if [ "$DRY_RUN" = 1 ]; then say "dry run: nothing was installed"; return 0; fi
  record_home
  say "done: $("$PYTHON" -c 'import torch; print("torch", torch.__version__)' 2>&1)"
  if [ "$HOME_DIR" = "$REPO" ]; then
    say "next: ./scripts/local.sh test"
  else
    say "remembered $HOME_DIR in .bat-home; next: ./scripts/local.sh test"
  fi
}

job_test() {
  need_venv
  local failed=0
  run pytest "$REPO" "$PYTHON" -m pytest tests/ -q || failed=1
  run flake8 "$REPO" "$PYTHON" -m flake8 tests/ scripts/ quantization.py weight_sharing.py \
    analysis.py bat.py example.py lossy_score.py recovery.py steering.py || failed=1
  say ""
  if [ "$failed" = 0 ]; then say "both clean"; else say "something failed, see the logs above"; fi
  return "$failed"
}

machine_tag() {
  local cpu
  cpu="$(awk -F': ' '/model name/ {print $2; exit}' /proc/cpuinfo 2>/dev/null || echo unknown)"
  printf '%s' "$cpu" \
    | sed -e 's/([Rr])//g' -e 's/([Tt][Mm])//g' -e 's/[Cc][Pp][Uu].*//' -e 's/@.*//' \
    | tr '[:upper:]' '[:lower:]' \
    | sed -e 's/[^a-z0-9][^a-z0-9]*/-/g' -e 's/^-//' -e 's/-$//'
}

seed_tag() {
  # $1 is the seed; TAG is the machine name, empty for a reference run.
  if [ -n "$TAG" ]; then
    if [ "$1" = 0 ]; then printf '_%s' "$TAG"; else printf '_%s_s%s' "$TAG" "$1"; fi
  elif [ "$1" = 0 ]; then
    printf ''
  else
    printf '_s%s' "$1"
  fi
}

job_conv() {
  need_venv
  local seed tag output
  for seed in $SEEDS; do
    tag="$(seed_tag "$seed")"
    output="docs/data/conv_task${tag}.json"
    if [ -n "$TAG" ] && [ -f "$REPO/$output" ]; then
      say "skip conv seed $seed: $output already exists"
      continue
    fi
    run "conv-seed$seed" "$REPO" "$PYTHON" scripts/conv_task.py \
      --epochs "$EPOCHS" --seed "$seed" --tag "$tag" || return 1
  done
  say ""
  say "wrote docs/data/conv_task${TAG:+_$TAG}*.json for seeds: $SEEDS"
  say "the docs quote the three-seed means, so diff before committing:"
  say "  git diff --stat docs/data/"
}

job_convdom() {
  need_venv
  local seed tag
  for seed in $SEEDS; do
    if [ "$seed" = 0 ]; then tag=""; else tag="_s$seed"; fi
    run "convdom-seed$seed" "$REPO" "$PYTHON" scripts/conv_dominant.py \
      --epochs "$EPOCHS" --seed "$seed" --tag "$tag" || return 1
  done
  say ""
  say "wrote docs/data/conv_dominant*.json for seeds: $SEEDS"
  say "the docs quote the three-seed means, so diff before committing:"
  say "  git diff --stat docs/data/"
}

job_containers() {
  need_venv
  if [ -n "$TAG" ] && [ -f "$REPO/docs/data/conv_containers_$TAG.json" ]; then
    say "skip containers: docs/data/conv_containers_$TAG.json already exists"
    return 0
  fi
  run containers "$REPO" "$PYTHON" scripts/conv_containers.py --tag "$TAG"
}

job_loadcost() {
  need_venv
  if [ -n "$TAG" ] && [ -f "$REPO/docs/data/container_decode_$TAG.json" ]; then
    say "skip loadcost: docs/data/container_decode_$TAG.json already exists"
    return 0
  fi
  run loadcost "$REPO" "$PYTHON" scripts/container_decode.py --tag "$TAG"
}

job_frontier() {
  need_venv
  run frontier "$REPO" "$PYTHON" scripts/frontier_points.py
}

job_sweep() {
  need_venv
  local seed tag output
  for seed in $SEEDS; do
    tag="$(seed_tag "$seed")"
    output="docs/data/codebook_sweep${tag}.json"
    if [ -n "$TAG" ] && [ -f "$REPO/$output" ]; then
      say "skip sweep seed $seed: $output already exists"
      continue
    fi
    run "sweep-seed$seed" "$REPO" "$PYTHON" scripts/codebook_sweep.py \
      --epochs "$EPOCHS" --seed "$seed" --tag "$TAG" || return 1
  done
  say ""
  say "wrote docs/data/codebook_sweep${TAG:+_$TAG}*.json for seeds: $SEEDS"
}

job_layerchoice() {
  need_venv
  local seed tag
  for seed in $SEEDS; do
    if [ "$seed" = 0 ]; then tag=""; else tag="_s$seed"; fi
    run "layerchoice-seed$seed" "$REPO" "$PYTHON" scripts/layer_choice.py \
      --epochs "$EPOCHS" --seed "$seed" --tag "$tag" || return 1
  done
  run layerchoice-means "$REPO" "$PYTHON" scripts/layer_choice.py --means
}

job_search() {
  need_venv
  local seed tag
  for seed in $SEEDS; do
    if [ "$seed" = 0 ]; then tag=""; else tag="_s$seed"; fi
    run "search-seed$seed" "$REPO" "$PYTHON" scripts/layer_search.py \
      --epochs "$EPOCHS" --seed "$seed" --tag "$tag" || return 1
  done
  run search-means "$REPO" "$PYTHON" scripts/layer_search.py --means
}

job_grid() {
  need_venv
  local seed tag
  for seed in $SEEDS; do
    if [ "$seed" = 0 ]; then tag=""; else tag="_s$seed"; fi
    run "grid-seed$seed" "$REPO" "$PYTHON" scripts/layer_search.py \
      --epochs "$EPOCHS" --seed "$seed" --tag "$tag" \
      --levels 4 8 16 --output layer_frontier || return 1
  done
  run grid-means "$REPO" "$PYTHON" scripts/layer_search.py --means --output layer_frontier
}

job_convgrid() {
  need_venv
  local seed tag
  for seed in $SEEDS; do
    if [ "$seed" = 0 ]; then tag=""; else tag="_s$seed"; fi
    run "convgrid-seed$seed" "$REPO" "$PYTHON" scripts/layer_search.py \
      --model conv --epochs "$EPOCHS" --seed "$seed" --tag "$tag" \
      --levels 4 8 16 --output conv_grid || return 1
  done
  run convgrid-means "$REPO" "$PYTHON" scripts/layer_search.py --means --output conv_grid
}

job_rowarchive() {
  need_venv
  local seed tag
  for seed in $SEEDS; do
    if [ "$seed" = 0 ]; then tag=""; else tag="_s$seed"; fi
    if [ ! -f "$REPO/tmp/conv_grid_state$tag.pt" ]; then
      run "rows-train$seed" "$REPO" "$PYTHON" scripts/layer_search.py --model conv \
        --epochs "$EPOCHS" --seed "$seed" --tag "$tag" --train-only || return 1
    fi
    run "rowarchive-seed$seed" "$REPO" "$PYTHON" scripts/row_archive.py \
      --seed "$seed" --tag "$tag" --reuse || return 1
  done
  run rowarchive-means "$REPO" "$PYTHON" scripts/row_archive.py --means
}

job_rowsmall() {
  need_venv
  local seed tag
  for seed in $SEEDS; do
    if [ "$seed" = 0 ]; then tag=""; else tag="_s$seed"; fi
    if [ ! -f "$REPO/tmp/layer_choice_state$tag.pt" ]; then
      run "rowsmall-train$seed" "$REPO" "$PYTHON" scripts/layer_search.py \
        --model conv-dominant --epochs "$EPOCHS" --seed "$seed" --tag "$tag" --train-only \
        || return 1
    fi
    run "rowsmall-seed$seed" "$REPO" "$PYTHON" scripts/row_archive.py --model conv-dominant \
      --targets fc.weight,conv3.weight,conv2.weight --seed "$seed" --tag "$tag" \
      --output row_small --reuse || return 1
  done
  run rowsmall-means "$REPO" "$PYTHON" scripts/row_archive.py --means --output row_small
}

job_rowauto() {
  need_venv
  local seed tag
  for seed in $SEEDS; do
    if [ "$seed" = 0 ]; then tag=""; else tag="_s$seed"; fi
    run "rowauto-big$seed" "$REPO" "$PYTHON" scripts/row_archive.py --auto-only \
      --output row_auto --seed "$seed" --tag "$tag" --reuse || return 1
    run "rowauto-small$seed" "$REPO" "$PYTHON" scripts/row_archive.py --model conv-dominant \
      --targets fc.weight,conv3.weight,conv2.weight --auto-only --output row_auto_small \
      --seed "$seed" --tag "$tag" --reuse || return 1
  done
  run rowauto-big-means "$REPO" "$PYTHON" scripts/row_archive.py --means --output row_auto
  run rowauto-small-means "$REPO" "$PYTHON" scripts/row_archive.py --means \
    --output row_auto_small
}

job_rowbare() {
  need_venv
  local seed tag out
  for seed in $SEEDS; do
    if [ "$seed" = 0 ]; then tag=""; else tag="_s$seed"; fi
    run "rowbare-conv$seed" "$REPO" "$PYTHON" scripts/row_archive.py --bare-auto \
      --output row_bare --seed "$seed" --tag "$tag" --reuse || return 1
    run "rowbare-small$seed" "$REPO" "$PYTHON" scripts/row_archive.py --model conv-dominant \
      --bare-auto --output row_bare_small --seed "$seed" --tag "$tag" --reuse || return 1
    run "rowbare-mlp$seed" "$REPO" "$PYTHON" scripts/row_archive.py --model digit \
      --bare-auto --train --output row_bare_mlp --seed "$seed" --tag "$tag" || return 1
    run "rowmlp$seed" "$REPO" "$PYTHON" scripts/row_archive.py --model digit \
      --train --output row_mlp --seed "$seed" --tag "$tag" || return 1
  done
  for out in row_bare row_bare_small row_bare_mlp row_mlp; do
    run "rowbare-$out-means" "$REPO" "$PYTHON" scripts/row_archive.py --means \
      --output "$out"
  done
}

job_rowguard() {
  need_venv
  local seed tag out
  for seed in $SEEDS; do
    if [ "$seed" = 0 ]; then tag=""; else tag="_s$seed"; fi
    run "rowguard-conv$seed" "$REPO" "$PYTHON" scripts/row_archive.py --bare-auto \
      --policy auto:0.10:0.25 --policy auto:0.10:0.50 --policy auto:0.10:0.75 \
      --policy auto:0.10:1.00 --output row_guard --seed "$seed" --tag "$tag" --reuse || return 1
    run "rowguard-small$seed" "$REPO" "$PYTHON" scripts/row_archive.py --model conv-dominant \
      --bare-auto --policy auto:0.10:0.25 --policy auto:0.10:0.50 --policy auto:0.10:0.75 \
      --policy auto:0.10:1.00 --output row_guard_small --seed "$seed" --tag "$tag" --reuse || return 1
    run "rowguard-mlp$seed" "$REPO" "$PYTHON" scripts/row_archive.py --model digit \
      --bare-auto --policy auto:0.10:0.25 --policy auto:0.10:0.50 --policy auto:0.10:0.75 \
      --policy auto:0.10:1.00 --output row_guard_mlp --seed "$seed" --tag "$tag" --train || return 1
  done
  for out in row_guard row_guard_small row_guard_mlp; do
    run "rowguard-$out-means" "$REPO" "$PYTHON" scripts/row_archive.py --means \
      --output "$out"
  done
}

job_transformerrows() {
  need_venv
  local seed tag
  for seed in $SEEDS; do
    if [ "$seed" = 0 ]; then tag=""; else tag="_s$seed"; fi
    run "transformerrows$seed" "$REPO" "$PYTHON" scripts/transformer_rows.py \
      --seed "$seed" --tag "$tag" --train || return 1
  done
  run transformerrows-means "$REPO" "$PYTHON" scripts/transformer_rows.py --means
}

job_narrowrows() {
  need_venv
  local seed tag
  for seed in $SEEDS; do
    if [ "$seed" = 0 ]; then tag=""; else tag="_s$seed"; fi
    run "narrowrows$seed" "$REPO" "$PYTHON" scripts/narrow_rows.py \
      --seed "$seed" --tag "$tag" --train || return 1
  done
  run narrowrows-means "$REPO" "$PYTHON" scripts/narrow_rows.py --means
}

job_blockrows() {
  need_venv
  local seed tag model
  for model in conv narrow; do
    for seed in $SEEDS; do
      if [ "$seed" = 0 ]; then tag=""; else tag="_s$seed"; fi
      run "blockrows-$model$seed" "$REPO" "$PYTHON" scripts/block_archive.py \
        --model "$model" --seed "$seed" --tag "$tag" --train || return 1
    done
    run "blockrows-$model-means" "$REPO" "$PYTHON" scripts/block_archive.py \
      --model "$model" --means --output "block_$model" || return 1
  done
}

job_blockbudget() {
  need_venv
  local seed tag model
  for model in conv narrow; do
    for seed in $SEEDS; do
      if [ "$seed" = 0 ]; then tag=""; else tag="_s$seed"; fi
      run "blockbudget-$model$seed" "$REPO" "$PYTHON" scripts/block_budget.py \
        --model "$model" --seed "$seed" --tag "$tag" --train || return 1
    done
    run "blockbudget-$model-means" "$REPO" "$PYTHON" scripts/block_budget.py \
      --model "$model" --means --output "block_budget_$model" || return 1
  done
}

job_blockwidths() {
  need_venv
  local seed tag
  for seed in $SEEDS; do
    if [ "$seed" = 0 ]; then tag=""; else tag="_s$seed"; fi
    run "blockwidths$seed" "$REPO" "$PYTHON" scripts/block_widths.py \
      --seed "$seed" --tag "$tag" --reuse || return 1
  done
  run blockwidths-means "$REPO" "$PYTHON" scripts/block_widths.py --means || return 1
  for seed in $SEEDS; do
    if [ "$seed" = 0 ]; then tag=""; else tag="_s$seed"; fi
    run "blocksingle$seed" "$REPO" "$PYTHON" scripts/block_single.py \
      --seed "$seed" --tag "$tag" --reuse || return 1
  done
  run blocksingle-means "$REPO" "$PYTHON" scripts/block_single.py --means
}

job_blockdigit() {
  need_venv
  local seed tag
  for seed in $SEEDS; do
    if [ "$seed" = 0 ]; then tag=""; else tag="_s$seed"; fi
    run "blockdigit$seed" "$REPO" "$PYTHON" scripts/block_digit.py \
      --seed "$seed" --tag "$tag" --reuse || return 1
  done
  run blockdigit-means "$REPO" "$PYTHON" scripts/block_digit.py --means
}

job_blockauto() {
  need_venv
  local seed tag model
  for model in conv digit narrow transformer; do
    for seed in $SEEDS; do
      if [ "$seed" = 0 ]; then tag=""; else tag="_s$seed"; fi
      run "blockauto-$model$seed" "$REPO" "$PYTHON" scripts/block_auto.py \
        --model "$model" --seed "$seed" --tag "$tag" --reuse || return 1
    done
    run "blockauto-$model-means" "$REPO" "$PYTHON" scripts/block_auto.py \
      --model "$model" --means || return 1
  done
  for seed in $SEEDS; do
    if [ "$seed" = 0 ]; then tag=""; else tag="_s$seed"; fi
    run "blockparts$seed" "$REPO" "$PYTHON" scripts/block_parts.py \
      --seed "$seed" --tag "$tag" --reuse || return 1
  done
  run blockparts-means "$REPO" "$PYTHON" scripts/block_parts.py --means
}

job_blockbands() {
  need_venv
  local seed tag model
  for model in conv digit narrow transformer; do
    for seed in $SEEDS; do
      if [ "$seed" = 0 ]; then tag=""; else tag="_s$seed"; fi
      run "blockbands-$model$seed" "$REPO" "$PYTHON" scripts/block_auto.py \
        --model "$model" --seed "$seed" --tag "$tag" --reuse --bands || return 1
    done
    run "blockbands-$model-means" "$REPO" "$PYTHON" scripts/block_auto.py \
      --model "$model" --bands --means || return 1
  done
}

job_blockrows784() {
  need_venv
  local seed tag
  for seed in $SEEDS; do
    if [ "$seed" = 0 ]; then tag=""; else tag="_s$seed"; fi
    run "blockrows784$seed" "$REPO" "$PYTHON" scripts/block_rows784.py \
      --seed "$seed" --tag "$tag" --train || return 1
  done
  run blockrows784-means "$REPO" "$PYTHON" scripts/block_rows784.py --means
}

job_blockwidthrows() {
  need_venv
  local width seed tag
  for width in 384 96; do
    for seed in $SEEDS; do
      if [ "$seed" = 0 ]; then tag=""; else tag="_s$seed"; fi
      run "blockwidthrows-$width-$seed" "$REPO" "$PYTHON" scripts/block_widths_rows.py \
        --width "$width" --seed "$seed" --tag "$tag" --train || return 1
    done
    run "blockwidthrows-$width-means" "$REPO" "$PYTHON" scripts/block_widths_rows.py \
      --width "$width" --means || return 1
  done
}

job_blockwide() {
  need_venv
  local width seed tag
  for width in 1024 2048; do
    for seed in $SEEDS; do
      if [ "$seed" = 0 ]; then tag=""; else tag="_s$seed"; fi
      run "blockwide-$width-$seed" "$REPO" "$PYTHON" scripts/block_wide.py \
        --width "$width" --seed "$seed" --tag "$tag" --train || return 1
    done
    run "blockwide-$width-means" "$REPO" "$PYTHON" scripts/block_wide.py \
      --width "$width" --means || return 1
  done
}

job_blockabsolute() {
  need_venv
  run blockabsolute "$REPO" "$PYTHON" scripts/block_absolute.py
}

job_agent() {
  need_venv
  run agent "$REPO" "$PYTHON" scripts/tool_agent.py
}

job_calculator() {
  need_venv
  run calculator "$REPO" "$PYTHON" scripts/calculator_weights.py
}

job_gates() {
  need_venv
  run gates "$REPO" "$PYTHON" scripts/gate_netlist.py
}

job_machine() {
  need_venv
  run machine "$REPO" "$PYTHON" scripts/gate_machine.py
}

job_program() {
  need_venv
  run program "$REPO" "$PYTHON" scripts/gate_program.py
}

job_alu() {
  need_venv
  run alu "$REPO" "$PYTHON" scripts/gate_alu.py
}

job_grids() {
  need_venv
  run grids "$REPO" "$PYTHON" scripts/lossless_grids.py
}

job_grids4() {
  need_venv
  run grids4 "$REPO" "$PYTHON" scripts/lossless_grids_models.py
}

job_clock() {
  need_venv
  run clock "$REPO" "$PYTHON" scripts/gate_clock.py
}

job_jump() {
  need_venv
  run jump "$REPO" "$PYTHON" scripts/gate_jump.py
}

job_loop() {
  need_venv
  run loop "$REPO" "$PYTHON" scripts/gate_loop.py
}

job_price() {
  need_venv
  run price "$REPO" "$PYTHON" scripts/price_machines.py
}

job_check() {
  need_venv
  run check "$REPO" "$PYTHON" scripts/price_check.py
}

job_centre() {
  need_venv
  run centre "$REPO" "$PYTHON" scripts/price_centre.py
}

job_width() {
  need_venv
  run width "$REPO" "$PYTHON" scripts/price_width.py
}

job_floor() {
  need_venv
  run floor "$REPO" "$PYTHON" scripts/price_floor.py
}

job_baseline() {
  need_venv
  run baseline "$REPO" "$PYTHON" scripts/netlist_baseline.py
}

job_context() {
  need_venv
  run context "$REPO" "$PYTHON" scripts/netlist_context.py
}

job_coded() {
  need_venv
  run coded "$REPO" "$PYTHON" scripts/netlist_coded.py
}

job_hybrid() {
  need_venv
  run hybrid "$REPO" "$PYTHON" scripts/netlist_hybrid.py
}

job_machines() {
  need_venv
  run machines "$REPO" "$PYTHON" scripts/netlist_machines.py
}

job_edges() {
  need_venv
  run edges "$REPO" "$PYTHON" scripts/netlist_writer.py
}

job_priceedges() {
  need_venv
  run priceedges "$REPO" "$PYTHON" scripts/price_edges.py
}

job_deflate() {
  need_venv
  run deflate "$REPO" "$PYTHON" scripts/price_deflate.py
}

job_entropyprice() {
  need_venv
  run entropyprice "$REPO" "$PYTHON" scripts/price_entropy.py
}

job_roworder() {
  need_venv
  run roworder "$REPO" "$PYTHON" scripts/order_rows.py
}

job_header() {
  need_venv
  run header "$REPO" "$PYTHON" scripts/header_cost.py
}

job_floorfields() {
  need_venv
  run floorfields "$REPO" "$PYTHON" scripts/floor_fields.py
}

job_sparseideal() {
  need_venv
  run sparseideal "$REPO" "$PYTHON" scripts/sparse_ideal.py
}

job_memory() {
  need_venv
  run memory "$REPO" "$PYTHON" scripts/gate_memory.py
}

job_toolrx() {
  need_venv
  run toolrx "$REPO" "$PYTHON" scripts/toolrx_weights.py
}

job_lossless() {
  need_venv
  run lossless "$REPO" "$PYTHON" scripts/lossless_probe.py || return 1
  run lossless-floor "$REPO" "$PYTHON" scripts/lossless_floor.py
}

job_rows() {
  need_venv
  local seed tag
  for seed in $SEEDS; do
    if [ "$seed" = 0 ]; then tag=""; else tag="_s$seed"; fi
    run "rows-seed$seed" "$REPO" "$PYTHON" scripts/row_codebook.py \
      --epochs "$EPOCHS" --seed "$seed" --tag "$tag" || return 1
  done
  run rows-means "$REPO" "$PYTHON" scripts/row_codebook.py --means
}

job_mixed() {
  need_venv
  local seed tag
  for seed in $SEEDS; do
    if [ "$seed" = 0 ]; then tag=""; else tag="_s$seed"; fi
    run "mixed-seed$seed" "$REPO" "$PYTHON" scripts/mixed_archive.py \
      --epochs "$EPOCHS" --seed "$seed" --tag "$tag" || return 1
  done
  run mixed-means "$REPO" "$PYTHON" scripts/mixed_archive.py --means
}

job_layout() {
  need_venv
  if [ -n "$TAG" ] && [ -f "$REPO/docs/data/layout_cost_$TAG.json" ]; then
    say "skip layout: docs/data/layout_cost_$TAG.json already exists"
    return 0
  fi
  run layout "$REPO" "$PYTHON" scripts/layout_cost.py --tag "$TAG"
}

job_overhead() {
  need_venv
  run overhead "$REPO" "$PYTHON" scripts/archive_overhead.py
}

job_gaps() {
  need_venv
  if [ -n "$TAG" ] && [ -f "$REPO/docs/data/sparse_positions_$TAG.json" ]; then
    say "skip gaps: docs/data/sparse_positions_$TAG.json already exists"
    return 0
  fi
  run gaps "$REPO" "$PYTHON" scripts/sparse_positions.py --tag "$TAG"
}

job_decodespeed() {
  need_venv
  if [ -n "$TAG" ] && [ -f "$REPO/docs/data/decode_speed_$TAG.json" ]; then
    say "skip decodespeed: docs/data/decode_speed_$TAG.json already exists"
    return 0
  fi
  run decodespeed "$REPO" "$PYTHON" scripts/decode_speed.py --tag "$TAG"
}

job_entropy() {
  need_venv
  if [ -n "$TAG" ] && [ -f "$REPO/docs/data/entropy_$TAG.json" ]; then
    say "skip entropy: docs/data/entropy_$TAG.json already exists"
    return 0
  fi
  run entropy "$REPO" "$PYTHON" scripts/entropy_probe.py --tag "$TAG"
}

job_hardware() {
  need_venv
  if [ -z "$TAG" ]; then TAG="$(machine_tag)"; fi
  [ -n "$TAG" ] || TAG="unknown"
  if [ "$SEEDS_GIVEN" = 0 ]; then SEEDS="0 1 2"; fi
  say "hardware check tagged '$TAG'; the reference seed files stay untouched"
  job_conv || return 1
  job_sweep || return 1
  job_decodespeed || return 1
  job_layout || return 1
  job_entropy || return 1
  job_containers || return 1
  job_loadcost || return 1
  job_gaps || return 1
  say ""
  say "wrote docs/data/*_${TAG}*.json; compare them with the untagged reference files"
}

job_all() {
  job_test
  SEEDS="0 1 2"
  job_conv
  job_entropy
  say ""
  say "all jobs finished; docs/data/ has fresh JSON and the docs quote the three-seed means"
}

case "$JOB" in
  help|-h|--help) usage ;;
  drives) drives ;;
  setup) preflight; setup ;;
  test) preflight; job_test ;;
  conv) preflight; job_conv ;;
  convdom) preflight; job_convdom ;;
  containers) preflight; job_containers ;;
  loadcost) preflight; job_loadcost ;;
  decodespeed) preflight; job_decodespeed ;;
  gaps) preflight; job_gaps ;;
  overhead) preflight; job_overhead ;;
  layout) preflight; job_layout ;;
  sweep) preflight; job_sweep ;;
  hardware) preflight; job_hardware ;;
  frontier) preflight; job_frontier ;;
  layerchoice) preflight; job_layerchoice ;;
  mixed) preflight; job_mixed ;;
  search) preflight; job_search ;;
  grid) preflight; job_grid ;;
  convgrid) preflight; job_convgrid ;;
  rows) preflight; job_rows ;;
  rowarchive) preflight; job_rowarchive ;;
  rowsmall) preflight; job_rowsmall ;;
  rowauto) preflight; job_rowauto ;;
  rowbare) preflight; job_rowbare ;;
  rowguard) preflight; job_rowguard ;;
  transformerrows) preflight; job_transformerrows ;;
  narrowrows) preflight; job_narrowrows ;;
  blockrows) preflight; job_blockrows ;;
  blockbudget) preflight; job_blockbudget ;;
  blockwidths) preflight; job_blockwidths ;;
  blockdigit) preflight; job_blockdigit ;;
  blockauto) preflight; job_blockauto ;;
  blockbands) preflight; job_blockbands ;;
  blockrows784) preflight; job_blockrows784 ;;
  blockwidthrows) preflight; job_blockwidthrows ;;
  blockwide) preflight; job_blockwide ;;
  blockabsolute) preflight; job_blockabsolute ;;
  lossless) preflight; job_lossless ;;
  toolrx) preflight; job_toolrx ;;
  calculator) preflight; job_calculator ;;
  agent) preflight; job_agent ;;
  gates) preflight; job_gates ;;
  machine) preflight; job_machine ;;
  program) preflight; job_program ;;
  alu) preflight; job_alu ;;
  grids) preflight; job_grids ;;
  grids4) preflight; job_grids4 ;;
  clock) preflight; job_clock ;;
  jump) preflight; job_jump ;;
  loop) preflight; job_loop ;;
  price) preflight; job_price ;;
  check) preflight; job_check ;;
  centre) preflight; job_centre ;;
  width) preflight; job_width ;;
  floor) preflight; job_floor ;;
  baseline) preflight; job_baseline ;;
  context) preflight; job_context ;;
  coded) preflight; job_coded ;;
  hybrid) preflight; job_hybrid ;;
  machines) preflight; job_machines ;;
  edges) preflight; job_edges ;;
  priceedges) preflight; job_priceedges ;;
  deflate) preflight; job_deflate ;;
  entropyprice) preflight; job_entropyprice ;;
  roworder) preflight; job_roworder ;;
  header) preflight; job_header ;;
  floorfields) preflight; job_floorfields ;;
  sparseideal) preflight; job_sparseideal ;;
  memory) preflight; job_memory ;;
  entropy) preflight; job_entropy ;;
  all) preflight; job_all ;;
  shell)
    resolve_venv
    need_venv
    say "activating $VENV (exit to leave)"
    # shellcheck disable=SC1091
    . "$VENV/bin/activate"
    cd "$REPO"
    exec "${SHELL:-bash}"
    ;;
  *) echo "unknown job: $JOB (try --help)" >&2; exit 2 ;;
esac
