"""Run a train/gpu configuration on a rented host over SSH: send the bundle, start or find the run, back up, collect."""

import contextlib
import hashlib
import importlib.util
import io
import json
import logging
import subprocess
import sys
import tarfile
import time
from collections.abc import Callable
from pathlib import Path, PurePosixPath
from types import ModuleType

import audit_dpo.config
import audit_dpo.log
from audit_dpo import pins
from audit_dpo.train import config

logger = logging.getLogger(__name__)

BUNDLE_DIR = "/root/training_bundle"  # where the bundle unpacks on the host
MARK = "--- audit_dpo host ---"  # printed before a command's output, after any banner the host's shell prints
BACKUPS = "gpu_backup"  # the folder under runs/ of each host run's latest copy of its outputs
STORED = "stored.json"  # a run's last checkpoint copied off the host (train/gpu/checkpoint_store.py)


def ssh(host: str) -> list[str]:
    """Return the ssh command for a host given as user@address:port."""
    address, port = host.rsplit(":", 1)
    # a new host's key is accepted on first contact; a lost connection ends ssh within 2 minutes instead of hanging
    options = ["BatchMode=yes", "ConnectTimeout=30", "StrictHostKeyChecking=accept-new", "ServerAliveInterval=30"]
    return ["ssh", "-p", port, *(x for option in options for x in ("-o", option)), address]


def run(host: str, command: str, stdin: bytes | None = None) -> bytes:
    """Run a shell command on the host and return what it printed; stop if ssh or the command fails."""
    done = subprocess.run(
        [*ssh(host), f"echo '{MARK}'; {command}"], input=stdin or b"", capture_output=True, timeout=1800, check=False
    )
    if done.returncode != 0:
        raise SystemExit(f"host: `{command}` failed on {host}: {done.stderr.decode(errors='replace')[-300:]}")
    return done.stdout.split(MARK.encode() + b"\n", 1)[-1]


def running(host: str) -> bool:
    """Return whether the host's run, run_and_stop_vast.sh's tmux session, is up."""
    return b"up" in run(host, "tmux has-session -t train 2>/dev/null && echo up || true")


def session(host: str) -> str:
    """Return the command the host's tmux session runs, as tmux shows it."""
    return run(host, "tmux display -p -t train '#{pane_start_command}'").decode().strip().strip('"')


def exits(host: str) -> list[str]:
    """Return the exit lines run_and_stop_vast.sh wrote to the host's run log, one per run that ended."""
    log = f"{BUNDLE_DIR}/out/run.log"
    return run(host, f"grep -o 'exited with code [0-9]*' {log} 2>/dev/null || true").decode().split("\n")[:-1]


def send_bundle(host: str) -> None:
    """Copy runs/training_bundle.tar to the host and unpack it, unless the host already has the same bundle."""
    if not config.BUNDLE.exists():
        raise SystemExit(f"host: no {config.BUNDLE}; run make train-bundle first")
    data = config.BUNDLE.read_bytes()
    there = run(host, f"sha256sum {BUNDLE_DIR}.tar 2>/dev/null || true").split(b" ")[0].decode()
    if there == hashlib.sha256(data).hexdigest():
        return
    run(host, f"cat > {BUNDLE_DIR}.tar && tar -xf {BUNDLE_DIR}.tar -C {Path(BUNDLE_DIR).parent}", stdin=data)
    logger.info("host: sent and unpacked %s on %s", config.BUNDLE.name, host)


def start(host: str, args: str) -> None:
    """Set the host up and start the run in its tmux session, showing setup's warnings; each stage skips work done."""
    # nohup: a lost connection during setup does not stop it; the script returns once its tmux session is up
    log = "/root/setup.log"
    started = f"nohup ./run_and_stop_vast.sh {args} > {log} 2>&1 < /dev/null"
    run(host, f"cd {BUNDLE_DIR} && {started} || {{ tail {log} >&2; exit 1; }}")  # setup's error, if it fails
    for line in run(host, f"grep WARNING {log} || true").decode().splitlines():  # a missing key: no upload
        logger.warning("host: %s", line)
    logger.info("host: started %s on %s", args, host)


def outputs(host: str, partial: bool) -> bytes:
    """Return a tar of the host's outputs under out/<model>/ below 100 MB a file, with or without partial replies."""
    skip = "" if partial else "! -name replies.partial.jsonl"
    # no weights, nor a checkpoint's or a model's small files, which a new host given them would take for whole ones
    found = f"find out -mindepth 2 -type f -size -100M ! -path '*/trainer_tmp/*' ! -path '*/model/*' {skip} -print0"
    return run(host, f"cd {BUNDLE_DIR} && {found} | tar --null -T - -cf - || [ $? -eq 1 ]")  # 1: a file grew meanwhile


def save(backup: Path, archive: bytes) -> None:
    """Write a copy of the host's outputs whole, so that a reader of it never finds half of one."""
    part = backup.with_name(backup.name + ".part")
    part.write_bytes(archive)
    part.replace(backup)


def follow(on_backup: Callable[[Path], None], backup: Path) -> None:
    """Hand a new copy to on_backup, the dashboards; a failure there is logged and stops neither the wait nor the run."""
    try:
        on_backup(backup)
    except Exception as e:  # the dashboards are a view of the copy: the copy matters, they can be refreshed later
        logger.warning("host: the dashboards were not updated: %s: %s", type(e).__name__, e)


def stored(archive: bytes) -> dict[str, int]:
    """Return the step of each run's last checkpoint copied off the host, by run, from a copy of its outputs."""
    found = {}
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        for member in tar.getmembers():
            path = PurePosixPath(member.name)
            if member.isfile() and path.name == STORED:
                with contextlib.suppress(ValueError):  # copied as the host wrote it: the next copy has it
                    found[path.parent.relative_to("out").as_posix()] = json.loads(tar.extractfile(member).read())[
                        "step"
                    ]
    return found


def wait(
    host: str, backup: Path, every: float = 300, misses: int = 6, on_backup: Callable[[Path], None] | None = None
) -> None:
    """Back up the host's outputs every 5 minutes until its run ends; stop if the host is lost for 30 minutes."""
    lost, copied = 0, {}
    while True:
        try:
            up = running(host)
            archive = outputs(host, partial=True)
            save(backup, archive)
            lost = 0
        except (SystemExit, subprocess.TimeoutExpired) as e:  # a lost connection: the run goes on on the host
            lost += 1
            logger.warning("host: %s unreachable (%s of %s): %s", host, lost, misses, e)
            if lost == misses:
                raise SystemExit(f"host: {host} unreachable {misses} times; the run may go on: run this again") from e
            up = True
        else:
            if (found := stored(archive)) != copied:
                logger.info(
                    "host: checkpoints copied off the host: %s",
                    ", ".join(f"{r} step {s}" for r, s in found.items()) or "none",
                )
                copied = found
            if on_backup:
                follow(on_backup, backup)
        if not up:
            return
        time.sleep(every)


def files(archive: bytes) -> dict[PurePosixPath, bytes]:
    """Return the files of a tar of out/, by their path under runs/; stop on a path outside out/<model>/."""
    found = {}
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        for member in tar.getmembers():
            path = PurePosixPath(member.name)
            if path.parts[0] != "out" or len(path.parts) < 3 or ".." in path.parts or not member.isfile():
                raise SystemExit(f"host: {member.name} is not a file under out/<model>/")
            found[PurePosixPath(*path.parts[1:])] = tar.extractfile(member).read()
    return found


def collect(archive: bytes) -> list[str]:
    """Copy a tar of the host's outputs into runs/: a new file, or one extending the local one; stop on any other."""
    root, found = audit_dpo.config.RUNS_DIR, files(archive)
    clashes = [
        p.as_posix() for p, x in found.items() if (root / p).exists() and not x.startswith((root / p).read_bytes())
    ]
    if clashes:
        raise SystemExit(f"host: these host files differ from runs/'s, not only by lines added: {clashes}; none copied")
    for path, data in found.items():
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_bytes(data)
    logger.info("host: copied %s files into %s", len(found), root)
    return sorted(p.as_posix() for p in found)


def checkpoints(collected: list[str]) -> dict[str, dict[str, str]]:
    """Return each collected run's checkpoint, model -> arm -> commit: the one its replies name, else its upload's."""
    found: dict[str, dict[str, str]] = {}
    for name in collected:
        path, record = PurePosixPath(name), audit_dpo.config.RUNS_DIR / name
        if path.name.startswith("gen_summary") and path.parts[1] in audit_dpo.config.TRAINING_SETS:
            revision = json.loads(record.read_text(encoding="utf-8"))["revision"]
            if revision is None:  # dpo.py uploads each run before it answers, unless the host has no token
                raise SystemExit(f"host: {name} names no published checkpoint; was /etc/secrets/hf on the host?")
        # A run trained without answering; one that answered may have uploaded its replies since, as a later commit.
        elif path.name == "published.json" and path.parts[1] in ("sft", *audit_dpo.config.TRAINING_SETS):
            if any(record.parent.glob("gen_summary*.json")):
                continue
            revision = json.loads(record.read_text(encoding="utf-8"))["revision"]
        else:
            continue
        found.setdefault(path.parts[0], {})[path.parts[1]] = revision
    return found


def gpu_settings(name: str) -> ModuleType:
    """Return train/gpu/config.py as the host loads it for a configuration; stop with the choices on another name."""
    spec = importlib.util.spec_from_file_location(f"gpu_config_{name}", config.GPU / "config.py")
    module = importlib.util.module_from_spec(spec)
    argv, sys.argv = sys.argv, ["config.py", name]  # it reads the configuration from the command line, as on the host
    try:
        spec.loader.exec_module(module)
    finally:
        sys.argv = argv
    return module


def restore(host: str, gpu_config: str) -> None:
    """Give a host without a spot configuration's outputs the newest copy of them a lost host left, to go on from."""
    settings = gpu_settings(gpu_config)
    copies = sorted((audit_dpo.config.RUNS_DIR / BACKUPS).glob(f"{gpu_config}_*.tar"), key=lambda p: p.stat().st_mtime)
    there = f"test -d {BUNDLE_DIR}/out/{settings.MODEL_SLUG} && echo found || true"
    if not settings.SAVE_MINUTES or not copies or run(host, there).strip():
        return
    run(host, f"mkdir -p {BUNDLE_DIR} && tar -xf - -C {BUNDLE_DIR}", stdin=copies[-1].read_bytes())
    logger.info("host: gave %s the outputs in %s; its run goes on from them", host, copies[-1].name)


def check_token(host: str, gpu_config: str, methods: tuple[str, ...]) -> None:
    """Stop before a run that trains unless the host has the Hugging Face token its checkpoints are published with."""
    settings = gpu_settings(gpu_config)
    trains = "dpo" in (settings.ARM_STAGES if methods else settings.STAGES)
    if trains and not run(host, f"test -s {settings.HF_TOKEN_FILE} && echo found || true").strip():
        raise SystemExit(f"host: {host} has no {settings.HF_TOKEN_FILE} to publish its checkpoints with; copy it first")


def main(
    host: str, gpu_config: str, methods: tuple[str, ...] = (), on_backup: Callable[[Path], None] | None = None
) -> list[str]:
    """Run a configuration on the host unless it runs there, wait, copy its outputs into runs/ and pin new runs."""
    args = " ".join([gpu_config, *methods])
    backup = audit_dpo.config.RUNS_DIR / BACKUPS / f"{gpu_config}_{host.replace('@', '_').replace(':', '_')}.tar"
    backup.parent.mkdir(parents=True, exist_ok=True)
    ended = len(exits(host))  # the runs that ended before this one
    if not running(host):
        check_token(host, gpu_config, methods)
        restore(host, gpu_config)
        send_bundle(host)
        start(host, args)
    elif not (command := session(host)).endswith(f"run_and_stop_vast.sh {args}"):
        raise SystemExit(f"host: {host} runs `{command}`, not {args}; wait for it to end, or stop it, first")
    wait(host, backup, on_backup=on_backup)
    if (last := exits(host)[ended:]) != ["exited with code 0"]:
        raise SystemExit(f"host: the run on {host} ended with {last or 'no exit line'}; see out/run.log there")
    collected = collect(outputs(host, partial=False))
    pins.pin_checkpoints(checkpoints(collected))
    return collected


if __name__ == "__main__":
    audit_dpo.log.setup()
    main(sys.argv[1], sys.argv[2], tuple(sys.argv[3:]))
