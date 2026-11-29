"""The local runner is the documented way to reproduce the numbers on a small machine.

These tests are cheap on purpose: they check that the script parses, that every job it names
runs a file that exists, and that the one protocol default the paper depends on — two threads
(§5.36) — is still the default. They do not train anything.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "local.sh"


def test_the_local_runner_exists_and_is_executable():
    assert SCRIPT.exists(), "scripts/local.sh is the entry point the README points at"
    assert SCRIPT.stat().st_mode & 0o111, "scripts/local.sh must be executable"


def test_the_local_runner_parses():
    done = subprocess.run(["bash", "-n", str(SCRIPT)], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


def test_the_local_runner_documents_every_job():
    done = subprocess.run(["bash", str(SCRIPT), "--help"], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    for job in ("setup", "drives", "test", "conv", "entropy", "all", "shell"):
        assert job in done.stdout, f"--help must list the {job} job"
    for option in ("--home", "--threads", "--seeds", "--epochs", "--dry-run"):
        assert option in done.stdout, f"--help must document {option}"
    assert "Termux" in done.stdout, "the phone path is the one people get stuck on"


def test_the_local_runner_refuses_an_unwritable_home_with_guidance():
    """The E200HA failure: --home pointed at a path the card was not mounted on."""
    done = subprocess.run(
        ["bash", str(SCRIPT), "test", "--home", "/proc/self/no-such-dir"],
        capture_output=True, text=True, timeout=120,
    )
    assert done.returncode == 2, done.stdout + done.stderr
    output = done.stdout + done.stderr
    assert "not writable" in output, "it must say why it stopped"
    assert "lsblk" in output or "mount" in output, "it must show what is mounted instead"
    assert "cannot create" in output


def test_a_filesystem_that_cannot_hold_a_venv_is_detected():
    """exFAT and NTFS have no symlinks and no exec bits, so .venv/bin/python would not run."""
    text = SCRIPT.read_text(encoding="utf-8")
    start = text.index("venv_capable() {")
    body = text[start:text.index("\n}\n", start) + 3]
    probe = body + (
        'for fs in ext2/ext3 ext4 btrfs xfs overlay exfat vfat ntfs ntfs3 fuseblk; do\n'
        '  if venv_capable "$fs"; then echo "$fs ok"; else echo "$fs no"; fi\n'
        'done\n')
    done = subprocess.run(["bash", "-c", probe], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    for good in ("ext2/ext3 ok", "ext4 ok", "btrfs ok", "overlay ok"):
        assert good in done.stdout, f"{good.split()[0]} must be accepted"
    for bad in ("exfat no", "vfat no", "ntfs no", "fuseblk no"):
        assert bad in done.stdout, f"{bad.split()[0]} must be refused"
    assert "cannot hold a Python venv" in text, "the refusal has to explain itself"


def test_the_local_runner_points_at_files_that_exist():
    text = SCRIPT.read_text(encoding="utf-8")
    assert "set -euo pipefail" in text
    for name in ("conv_task.py", "entropy_probe.py"):
        assert name in text, f"the script must name {name}"
        assert (ROOT / "scripts" / name).exists(), f"{name} moved, the script would fail at runtime"
    assert "requirements.txt" in text and (ROOT / "requirements.txt").exists()


def test_the_local_runner_defaults_to_two_threads():
    """§5.36: the published runs are two threads; the default must not drift."""
    text = SCRIPT.read_text(encoding="utf-8")
    assert "THREADS=2" in text
    assert 'OMP_NUM_THREADS="$THREADS"' in text
    assert "MALLOC_ARENA_MAX=2" in text, "a small machine needs the arena cap"


def test_the_readme_points_at_the_local_runner():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "scripts/local.sh" in readme
