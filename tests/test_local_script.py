"""The local runner is the documented way to reproduce the numbers on a small machine.

These tests are cheap on purpose: they check that the script parses, that every job it names
runs a file that exists, and that the one protocol default the paper depends on — two threads
(§5.36) — is still the default. They do not train anything.
"""
from __future__ import annotations

import importlib.util
import shutil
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
    for job in ("setup", "drives", "test", "conv", "convdom", "containers", "sweep",
                "hardware", "entropy", "all", "shell"):
        assert job in done.stdout, f"--help must list the {job} job"
    for option in ("--home", "--threads", "--seeds", "--tag", "--epochs", "--dry-run"):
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


def test_the_new_figures_have_runner_jobs_pointing_at_real_scripts():
    """§5.49 is reproducible from the same entry point as everything else."""
    text = SCRIPT.read_text(encoding="utf-8")
    root = SCRIPT.parent.parent
    for script in ("scripts/conv_dominant.py", "scripts/conv_containers.py"):
        assert (root / script).exists(), script
        assert Path(script).name in text, f"the runner has to call {script}"
    assert "job_convdom()" in text and "job_containers()" in text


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


def test_setup_remembers_its_home_so_later_jobs_need_no_flag(tmp_path):
    """The E200HA run: setup --home /mnt/v10/bat succeeded, then plain `test` looked in the repo."""
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    local = scripts / "local.sh"
    shutil.copy(SCRIPT, local)
    local.chmod(0o755)
    disk = tmp_path / "disk" / "bat"
    disk.mkdir(parents=True)
    (tmp_path / ".gitignore").write_text(".bat-home\n")

    (tmp_path / ".bat-home").write_text(str(disk) + "\n")
    done = subprocess.run([str(local), "test"], capture_output=True, text=True,
                          cwd=tmp_path, timeout=120)
    output = done.stdout + done.stderr
    assert done.returncode == 2, output
    assert str(disk) in output, "it must look in the remembered home, not the repo"
    assert "no venv in" in output
    assert "--home" not in output, "a remembered home needs no flag"

    fake = disk / ".venv" / "bin" / "python"
    fake.parent.mkdir(parents=True)
    fake.write_text("#!/bin/sh\nexit 0\n")
    fake.chmod(0o755)
    (tmp_path / ".bat-home").unlink()
    subprocess.run([str(local), "test", "--home", str(disk)], capture_output=True,
                   text=True, cwd=tmp_path, timeout=120)
    assert (tmp_path / ".bat-home").read_text().strip() == str(disk), \
        "a --home that already holds a venv must be remembered by the next job"

    gone = tmp_path / "unplugged" / "bat"
    (tmp_path / ".bat-home").write_text(str(gone) + "\n")
    done = subprocess.run([str(local), "test"], capture_output=True, text=True,
                          cwd=tmp_path, timeout=120)
    output = done.stdout + done.stderr
    assert done.returncode == 2, output
    assert "not there now" in output, "a vanished card must be named, not silently recreated"
    assert not gone.exists(), "it must not create the path on whatever disk took the mount's place"


def test_a_dry_run_does_not_remember_a_home(tmp_path):
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    local = scripts / "local.sh"
    shutil.copy(SCRIPT, local)
    local.chmod(0o755)
    done = subprocess.run([str(local), "setup", "--dry-run", "--home", str(tmp_path / "disk" / "bat")],
                          capture_output=True, text=True, cwd=tmp_path, timeout=120)
    assert done.returncode == 0, done.stdout + done.stderr
    assert not (tmp_path / ".bat-home").exists(), "nothing was installed, so nothing to remember"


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


def test_the_hardware_job_tags_every_seed_it_writes(tmp_path):
    """A hardware run must not overwrite the seed files the published means come from."""
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    local = scripts / "local.sh"
    shutil.copy(SCRIPT, local)
    local.chmod(0o755)
    disk = tmp_path / "disk" / "bat"
    fake = disk / ".venv" / "bin" / "python"
    fake.parent.mkdir(parents=True)
    fake.write_text("#!/bin/sh\nexit 0\n")
    fake.chmod(0o755)

    done = subprocess.run(
        [str(local), "hardware", "--dry-run", "--home", str(disk), "--seeds", "0 1",
         "--tag", "e200ha", "--epochs", "3"],
        capture_output=True, text=True, cwd=tmp_path, timeout=120,
    )
    output = done.stdout + done.stderr
    assert done.returncode == 0, output
    assert "--seed 0 --tag _e200ha" in output, output
    assert "--seed 1 --tag _e200ha_s1" in output, output
    assert "--seed 1 --tag e200ha" in output, output
    assert "codebook_sweep.py" in output
    assert "scripts/decode_speed.py --tag e200ha" in output, output
    assert "scripts/layout_cost.py --tag e200ha" in output, output
    assert "scripts/entropy_probe.py --tag e200ha" in output, output
    assert "scripts/conv_containers.py --tag e200ha" in output, output
    assert "scripts/container_decode.py --tag e200ha" in output, output
    assert "scripts/sparse_positions.py --tag e200ha" in output, output
    assert "reference seed files stay untouched" in output


def test_a_hardware_rerun_skips_seeds_already_on_disk(tmp_path):
    """An interrupted hardware run resumes instead of repeating a 12-minute seed."""
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    local = scripts / "local.sh"
    shutil.copy(SCRIPT, local)
    local.chmod(0o755)
    disk = tmp_path / "disk" / "bat"
    fake = disk / ".venv" / "bin" / "python"
    fake.parent.mkdir(parents=True)
    fake.write_text("#!/bin/sh\nexit 0\n")
    fake.chmod(0o755)
    data = tmp_path / "docs" / "data"
    data.mkdir(parents=True)
    for name in ("conv_task_e200ha.json", "codebook_sweep_e200ha.json",
                 "decode_speed_e200ha.json", "layout_cost_e200ha.json",
                 "entropy_e200ha.json"):
        (data / name).write_text("{}")

    done = subprocess.run(
        [str(local), "hardware", "--dry-run", "--home", str(disk), "--seeds", "0 1",
         "--tag", "e200ha"],
        capture_output=True, text=True, cwd=tmp_path, timeout=120,
    )
    output = done.stdout + done.stderr
    assert done.returncode == 0, output
    assert "skip conv seed 0" in output, output
    assert "skip sweep seed 0" in output, output
    assert "skip decodespeed" in output, output
    assert "skip layout" in output, output
    assert "skip entropy" in output, output
    assert "--seed 0 --tag _e200ha" not in output
    assert "--seed 0 --tag e200ha" not in output
    assert "scripts/decode_speed.py" not in output
    assert "scripts/layout_cost.py" not in output
    assert "scripts/entropy_probe.py" not in output
    assert "--seed 1 --tag _e200ha_s1" in output, output
    assert "--seed 1 --tag e200ha" in output, output


def test_the_probes_keep_reference_names_unless_tagged():
    """decode/layout/entropy write their published file only on the reference run."""
    for script, stem in (("decode_speed", "decode_speed"), ("layout_cost", "layout_cost"),
                         ("entropy_probe", "entropy"), ("conv_containers", "conv_containers"),
                         ("container_decode", "container_decode"),
                         ("sparse_positions", "sparse_positions")):
        path = ROOT / "scripts" / f"{script}.py"
        spec = importlib.util.spec_from_file_location(f"probe_{script}", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        assert module.output_name(None) == stem
        assert module.output_name("") == stem
        assert module.output_name("e200ha") == f"{stem}_e200ha"


def test_the_probe_jobs_pass_the_tag_through(tmp_path):
    """`local.sh decodespeed --tag e200ha` must not write the reference decode_speed.json."""
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    local = scripts / "local.sh"
    shutil.copy(SCRIPT, local)
    local.chmod(0o755)
    disk = tmp_path / "disk" / "bat"
    fake = disk / ".venv" / "bin" / "python"
    fake.parent.mkdir(parents=True)
    fake.write_text("#!/bin/sh\nexit 0\n")
    fake.chmod(0o755)

    for job, script in (("decodespeed", "decode_speed.py"), ("layout", "layout_cost.py"),
                        ("entropy", "entropy_probe.py"), ("containers", "conv_containers.py"),
                        ("loadcost", "container_decode.py"), ("gaps", "sparse_positions.py")):
        done = subprocess.run(
            [str(local), job, "--dry-run", "--home", str(disk), "--tag", "e200ha"],
            capture_output=True, text=True, cwd=tmp_path, timeout=120,
        )
        output = done.stdout + done.stderr
        assert done.returncode == 0, output
        assert f"scripts/{script} --tag e200ha" in output, output


def test_machine_tags_are_filename_slugs():
    text = SCRIPT.read_text(encoding="utf-8")
    start = text.index("machine_tag() {")
    body = text[start:text.index("\n}\n", start) + 3]
    done = subprocess.run(["bash", "-c", body + "\nmachine_tag\n"],
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    slug = done.stdout.strip()
    assert slug, "every machine has a tag, even if /proc/cpuinfo does not name one"
    assert slug == slug.lower()
    assert all(character.isalnum() or character == "-" for character in slug), slug
    assert "(" not in slug and " " not in slug


def test_the_readme_points_at_the_local_runner():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "scripts/local.sh" in readme
