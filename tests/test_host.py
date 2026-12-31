"""Tests of train/host.py with a fake host: its banner, the start, the session, the wait, the exit and the files."""

import io
import json
import logging
import os
import subprocess
import sys
import tarfile

import pytest

import audit_dpo.config
from audit_dpo import pins
from audit_dpo.train import config, host

HOST = "root@203.0.113.7:18588"
REPLIES = "qwen3-1.7b/sft/seed42/generations.jsonl"


def tar(files):
    """Return a tar of {path: bytes}."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as archive:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


class Fake:
    """A host answering host.run: its tmux session up or not at each check in turn, an exit line once it ended."""

    def __init__(self, up, code=0, args="qwen3-1.7b-arena-hard", warning=b"", outputs=None, token=True):
        self.up, self.code, self.sent, self.stdin = list(up), code, [], []
        self.args, self.warning, self.token = args, warning, token
        self.outputs = outputs or {f"out/{REPLIES}": b"published\nnew\n"}

    def __call__(self, address, command, stdin=None):
        self.sent.append(command)
        self.stdin.append(stdin)
        if "tmux has-session" in command:
            return b"up\n" if self.up.pop(0) else b""
        if "tmux display" in command:  # quoted, as tmux 3.4 shows it
            return f'"TRAIN_IN_TMUX=1 AUTO_STOP=0 /root/training_bundle/run_and_stop_vast.sh {self.args}"\n'.encode()
        if "grep WARNING" in command:
            return self.warning
        if "exited with code" in command:
            return f"exited with code {self.code}\n".encode() if not self.up else b""
        if "find out" in command:
            return tar(self.outputs)
        if "test -s" in command:
            return b"found\n" if self.token else b""
        return b""


@pytest.fixture
def runs(monkeypatch, tmp_path):
    """Point runs/ and the bundle at tmp_path, with one published reply file pulled; skip the 5-minute waits."""
    monkeypatch.setattr(audit_dpo.config, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(config, "BUNDLE", tmp_path / "training_bundle.tar")
    monkeypatch.setattr(host.time, "sleep", lambda seconds: None)
    config.BUNDLE.write_bytes(b"bundle")
    (tmp_path / "runs" / REPLIES).parent.mkdir(parents=True)
    (tmp_path / "runs" / REPLIES).write_bytes(b"published\n")
    return tmp_path / "runs"


def test_run_drops_the_host_s_banner_and_stops_when_ssh_fails(monkeypatch):
    sent = []

    def ssh(args, input, capture_output, timeout, check):
        sent.append(args)
        out = b"Welcome to the host!\n" + host.MARK.encode() + b"\nup\n"
        return subprocess.CompletedProcess(args, 0 if "tmux" in args[-1] else 255, stdout=out, stderr=b"lost")

    monkeypatch.setattr(subprocess, "run", ssh)
    assert host.run(HOST, "tmux ls") == b"up\n"
    options = ["BatchMode=yes", "ConnectTimeout=30", "StrictHostKeyChecking=accept-new", "ServerAliveInterval=30"]
    assert sent[0][:-1] == ["ssh", "-p", "18588", *(x for o in options for x in ("-o", o)), "root@203.0.113.7"]
    with pytest.raises(SystemExit, match="failed on root@203.0.113.7:18588: lost"):
        host.run(HOST, "ls")


def test_an_idle_host_gets_the_bundle_and_the_run_and_its_outputs_extend_runs(runs, monkeypatch, caplog):
    fake = Fake(up=[False, True, False], warning=b"WARNING: /etc/secrets/hf not found\n")
    monkeypatch.setattr(host, "run", fake)
    assert host.main(HOST, "qwen3-1.7b-arena-hard") == [REPLIES]
    assert (runs / REPLIES).read_bytes() == b"published\nnew\n"
    assert b"bundle" in fake.stdin and any("run_and_stop_vast.sh qwen3-1.7b-arena-hard >" in x for x in fake.sent)
    assert (runs / "gpu_backup" / "qwen3-1.7b-arena-hard_root_203.0.113.7_18588.tar").exists()  # one per host
    assert "WARNING: /etc/secrets/hf not found" in caplog.text  # setup's warnings are shown, not only logged there


def test_a_running_host_is_waited_for_and_neither_sent_the_bundle_nor_started(runs, monkeypatch):
    fake, backups = Fake(up=[True, True, False]), []
    monkeypatch.setattr(host, "run", fake)
    host.main(HOST, "qwen3-1.7b-arena-hard", on_backup=backups.append)
    assert not any("cat >" in x or "nohup" in x for x in fake.sent)
    assert backups == [runs / host.BACKUPS / "qwen3-1.7b-arena-hard_root_203.0.113.7_18588.tar"] * 2


def test_each_backup_is_written_whole_and_a_dashboard_failure_is_logged_and_the_wait_goes_on(runs, monkeypatch, caplog):
    monkeypatch.setattr(host, "run", Fake(up=[True, True, False]))
    seen = []

    def on_backup(backup):
        seen.append(backup.read_bytes())
        raise ValueError("no store")

    host.wait(HOST, runs / "backup.tar", every=0, on_backup=on_backup)
    assert seen == [tar({f"out/{REPLIES}": b"published\nnew\n"})] * 3 and not (runs / "backup.tar.part").exists()
    assert caplog.text.count("the dashboards were not updated: ValueError: no store") == 3


def test_a_host_running_another_configuration_stops_before_any_wait(runs, monkeypatch):
    fake = Fake(up=[True])
    monkeypatch.setattr(host, "run", fake)
    with pytest.raises(SystemExit, match="runs `TRAIN_IN_TMUX=1 .*arena-hard`, not qwen3-0.6b confirmed_dpo"):
        host.main(HOST, "qwen3-0.6b", ("confirmed_dpo",))
    assert not any("find out" in x for x in fake.sent)


def test_a_run_that_did_not_exit_0_stops_before_any_file_is_copied(runs, monkeypatch):
    monkeypatch.setattr(host, "run", Fake(up=[True, False], code=1))
    with pytest.raises(SystemExit, match=r"ended with \['exited with code 1'\]"):
        host.main(HOST, "qwen3-1.7b-arena-hard")
    assert (runs / REPLIES).read_bytes() == b"published\n"


def test_a_host_lost_six_times_in_a_row_stops_the_wait(runs, monkeypatch):
    def lost(address, command, stdin=None):
        raise SystemExit("host: ssh failed")

    monkeypatch.setattr(host, "run", lost)
    with pytest.raises(SystemExit, match="unreachable 6 times"):
        host.wait(HOST, runs / "backup.tar", every=0)


@pytest.mark.parametrize(
    "files,why",
    [
        ({f"out/{REPLIES}": b"changed\n"}, "differ from runs/'s"),
        ({"out/run.log": b"log\n"}, "not a file under out/<model>/"),
        ({"out/qwen3-1.7b/../../x": b"x\n"}, "not a file under out/<model>/"),
    ],
)
def test_a_changed_file_or_one_outside_a_model_s_outputs_stops_and_none_is_copied(runs, files, why):
    with pytest.raises(SystemExit, match=why):
        host.collect(tar(files | {"out/qwen3-1.7b/sft/seed42/new.json": b"{}\n"}))
    assert (runs / REPLIES).read_bytes() == b"published\n" and not (runs / "qwen3-1.7b/sft/seed42/new.json").exists()


def test_a_training_host_s_new_runs_are_collected_and_their_checkpoints_pinned(runs, monkeypatch, confirmed_unpinned):
    run = "qwen3-0.6b/confirmed_dpo/seed42"
    summary = json.dumps({"arm": "confirmed_dpo", "revision": "f" * 40}).encode()
    outputs = {f"out/{run}/generations.jsonl": b"new\n", f"out/{run}/gen_summary.json": summary}
    fake = Fake(up=[False, True, False], args="qwen3-0.6b confirmed_dpo", outputs=outputs)
    monkeypatch.setattr(host, "run", fake)
    assert host.main(HOST, "qwen3-0.6b", ("confirmed_dpo",)) == [f"{run}/gen_summary.json", f"{run}/generations.jsonl"]
    assert pins.read().checkpoints["qwen3-0.6b"]["confirmed_dpo"] == "f" * 40
    assert any("test -s /etc/secrets/hf" in x for x in fake.sent)  # the token its checkpoints were published with


def test_a_training_run_stops_before_the_bundle_on_a_host_with_no_token(runs, monkeypatch):
    fake = Fake(up=[False], token=False)
    monkeypatch.setattr(host, "run", fake)
    with pytest.raises(SystemExit, match="has no /etc/secrets/hf to publish its checkpoints with"):
        host.main(HOST, "qwen3-0.6b", ("confirmed_dpo",))
    assert not any("cat >" in x or "nohup" in x for x in fake.sent)


def test_a_dpo_run_s_summary_with_no_published_checkpoint_stops_and_an_sft_run_s_is_not_pinned(runs):
    for arm, revision in (("sft", "a" * 40), ("confirmed_dpo", None)):
        (runs / "qwen3-0.6b" / arm / "seed42").mkdir(parents=True)
        (runs / "qwen3-0.6b" / arm / "seed42" / "gen_summary.json").write_text(json.dumps({"revision": revision}))
    assert host.checkpoints(["qwen3-0.6b/sft/seed42/gen_summary.json"]) == {}
    with pytest.raises(SystemExit, match="names no published checkpoint"):
        host.checkpoints(["qwen3-0.6b/confirmed_dpo/seed42/gen_summary.json"])


def test_a_run_that_trained_without_answering_is_pinned_by_its_upload_and_one_that_answered_by_its_replies(runs):
    def put(name, revision):
        (runs / name).parent.mkdir(parents=True, exist_ok=True)
        (runs / name).write_text(json.dumps({"repo": "r", "revision": revision}), encoding="utf-8")

    put("qwen3-8b/sft/seed42/published.json", "a" * 40)
    put("qwen3-8b/full_dpo/seed42/published.json", "b" * 40)
    put("qwen3-0.6b/confirmed_dpo/seed42/published.json", "c" * 40)  # uploaded again, with its replies
    put("qwen3-0.6b/confirmed_dpo/seed42/gen_summary.json", "d" * 40)
    put("qwen3-0.6b/selective_dpo/seed42/published.json", "e" * 40)  # collected apart from its replies' summary
    put("qwen3-0.6b/selective_dpo/seed42/gen_summary.json", "f" * 40)
    put("qwen3-8b/hardness_2fold/seed42/published.json", "0" * 40)  # no run of a method
    collected = [
        "qwen3-8b/hardness_2fold/seed42/published.json",
        "qwen3-8b/sft/seed42/published.json",
        "qwen3-8b/full_dpo/seed42/published.json",
        "qwen3-0.6b/confirmed_dpo/seed42/published.json",
        "qwen3-0.6b/confirmed_dpo/seed42/gen_summary.json",
        "qwen3-0.6b/selective_dpo/seed42/published.json",
    ]
    assert host.checkpoints(collected) == {
        "qwen3-8b": {"sft": "a" * 40, "full_dpo": "b" * 40},
        "qwen3-0.6b": {"confirmed_dpo": "d" * 40},
    }


def test_a_new_host_for_a_spot_configuration_is_given_the_newest_copy_a_lost_host_left(runs, monkeypatch, caplog):
    backups = runs / host.BACKUPS
    backups.mkdir()
    older, newer = backups / "qwen3-8b_root_198.51.100.1_22.tar", backups / "qwen3-8b_root_198.51.100.2_22.tar"
    older.write_bytes(b"older")
    newer.write_bytes(b"newer")
    os.utime(older, (1, 1))
    (backups / "qwen3-1.7b_root_198.51.100.3_22.tar").write_bytes(b"another configuration's")
    fake = Fake(up=[])
    monkeypatch.setattr(host, "run", fake)
    caplog.set_level(logging.INFO)
    host.restore(HOST, "qwen3-8b")
    assert fake.sent[-1] == "mkdir -p /root/training_bundle && tar -xf - -C /root/training_bundle"
    assert fake.stdin[-1] == b"newer" and newer.name in caplog.text

    def back(address, command, stdin=None):  # the lost host itself, back with its disk
        assert "test -d /root/training_bundle/out/qwen3-8b" in command
        return b"found\n"

    monkeypatch.setattr(host, "run", back)
    host.restore(HOST, "qwen3-8b")
    monkeypatch.setattr(host, "run", lambda address, command, stdin=None: pytest.fail(command))
    host.restore(HOST, "qwen3-1.7b")  # no spot configuration: a lost host's run begins again


def test_the_copies_leave_out_weights_and_checkpoints_and_log_each_run_s_last_one_copied_off(runs, monkeypatch, caplog):
    stored = json.dumps({"repo": "auditdpo/qwen3-8b-checkpoints", "step": 120, "copied_utc": "t"}).encode()
    torn = {"out/qwen3-8b/full_dpo/seed42/stored.json": b'{"repo": "auditdpo/qwen'}  # copied as the host wrote it
    fake = Fake(up=[True, True, False], outputs={"out/qwen3-8b/sft/seed42/stored.json": stored} | torn)
    monkeypatch.setattr(host, "run", fake)
    caplog.set_level(logging.INFO)
    host.wait(HOST, runs / "backup.tar")
    assert caplog.text.count("checkpoints copied off the host: qwen3-8b/sft/seed42 step 120") == 1
    finds = [command for command in fake.sent if "find out" in command]
    assert len(finds) == 3 and all("! -path '*/trainer_tmp/*' ! -path '*/model/*'" in c for c in finds)


def test_a_configuration_s_settings_are_read_as_the_host_reads_them_and_the_command_line_is_kept():
    argv = list(sys.argv)
    assert host.gpu_settings("qwen3-0.6b").DPO_GPU == "NVIDIA A100-SXM4-80GB"
    assert host.gpu_settings("qwen3-1.7b-arena-hard").GEN_BENCHMARKS == ("arena_hard",)
    with pytest.raises(SystemExit, match="name one configuration"):
        host.gpu_settings("qwen3-4b")
    assert sys.argv == argv
