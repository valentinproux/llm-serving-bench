import time

from bench import sysinfo

FAKE_SMI = """#!/bin/sh
case "$*" in
  *clocks_event_reasons*--loop*) echo "header"; while true; do echo "sample"; sleep 0.05; done ;;
  *clocks_throttle_reasons*) exit 2 ;;
  *) echo "ok" ;;
esac
"""


def test_gpu_log_samples_then_stops(tmp_path, monkeypatch):
    smi = tmp_path / "nvidia-smi"
    smi.write_text(FAKE_SMI)
    smi.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:/usr/bin:/bin")
    out = tmp_path / "logs" / "x.gpu.csv"
    with sysinfo.gpu_log(out) as active:
        assert active
        deadline = time.monotonic() + 5
        while out.read_text().count("sample") < 3 and time.monotonic() < deadline:
            time.sleep(0.02)
    lines = out.read_text().splitlines()
    assert lines[0] == "header" and lines.count("sample") >= 3
    time.sleep(0.2)
    assert out.read_text().splitlines() == lines  # the sampler is stopped


def test_gpu_log_without_nvidia_smi(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path))
    with sysinfo.gpu_log(tmp_path / "x.gpu.csv") as active:
        assert not active
    assert not (tmp_path / "x.gpu.csv").exists()
