"""Small measurement helpers: WER, machine info, peak memory."""

from __future__ import annotations

import os
import platform
import re
import sys
import threading
import time

_NUMBER_WORDS = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6",
    "seven": "7", "eight": "8", "nine": "9", "ten": "10",
}


def words(text: str) -> list[str]:
    """Lowercase, drop punctuation, map small number words to digits (LibriSpeech spells them out)."""
    out = []
    for w in re.sub(r"[^\w\s']", " ", text.lower()).replace("'", "").split():
        out.append(_NUMBER_WORDS.get(w, w))
    return out


def edit_counts(reference: str, hypothesis: str) -> tuple[int, int]:
    """(word edits, reference words) so WER can be pooled over many clips."""
    r, h = words(reference), words(hypothesis)
    if not r:
        return len(h), 0
    prev = list(range(len(h) + 1))
    for i, rw in enumerate(r, 1):
        cur = [i] + [0] * len(h)
        for j, hw in enumerate(h, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (rw != hw))
        prev = cur
    return prev[-1], len(r)


def wer(reference: str, hypothesis: str) -> float:
    edits, n = edit_counts(reference, hypothesis)
    return edits / n if n else (0.0 if edits == 0 else 1.0)


def cpu_name() -> str:
    name = platform.processor() or platform.machine()
    if sys.platform.startswith("linux"):
        try:
            with open("/proc/cpuinfo", encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("model name"):
                        return line.split(":", 1)[1].strip()
        except OSError:
            pass
    if sys.platform == "win32":
        try:
            import winreg

            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    return name


def add_cuda_dll_dirs() -> None:
    """On Windows, make CUDA libraries installed with pip (nvidia-cublas-cu12, nvidia-cudnn-cu12)
    visible to CTranslate2. A no-op elsewhere or when they aren't installed."""
    if sys.platform != "win32":
        return
    import site

    for base in [*site.getsitepackages(), site.getusersitepackages()]:
        nvidia = os.path.join(base, "nvidia")
        if not os.path.isdir(nvidia):
            continue
        for pkg in os.listdir(nvidia):
            bin_dir = os.path.join(nvidia, pkg, "bin")
            if os.path.isdir(bin_dir):
                os.add_dll_directory(bin_dir)
                os.environ["PATH"] = bin_dir + os.pathsep + os.environ.get("PATH", "")


def machine_info() -> dict:
    info = {
        "cpu": cpu_name(),
        "cores": os.cpu_count(),
        "os": f"{platform.system()} {platform.release()}",
        "python": platform.python_version(),
    }
    try:
        import psutil

        info["ram_gb"] = round(psutil.virtual_memory().total / 1e9, 1)
    except ImportError:
        pass
    for mod in ("faster_whisper", "ctranslate2", "fastembed", "llama_cpp"):
        try:
            info[f"{mod}_version"] = __import__(mod).__version__
        except Exception:  # noqa: BLE001
            info[f"{mod}_version"] = None
    try:
        import ctranslate2

        info["cuda_devices"] = ctranslate2.get_cuda_device_count()
    except Exception:  # noqa: BLE001
        info["cuda_devices"] = 0
    return info


class PeakMemory:
    """Samples this process's resident memory in a background thread; reports the peak in MB."""

    def __init__(self, interval: float = 0.05):
        self.interval = interval
        self.peak_mb = 0.0
        self.start_mb = 0.0
        self._stop = threading.Event()
        try:
            import psutil

            self._proc = psutil.Process()
        except ImportError:
            self._proc = None

    def _rss(self) -> float:
        return self._proc.memory_info().rss / 1e6 if self._proc else 0.0

    def __enter__(self) -> PeakMemory:  # noqa: PYI034
        self.start_mb = self.peak_mb = self._rss()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def _run(self) -> None:
        while not self._stop.is_set():
            self.peak_mb = max(self.peak_mb, self._rss())
            time.sleep(self.interval)

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        self._thread.join()
        self.peak_mb = max(self.peak_mb, self._rss())

    @property
    def available(self) -> bool:
        return self._proc is not None
