"""Окружение для обучения (Python + PyTorch + Piper) и сведения о видеокарте.

Ставится один раз в %LOCALAPPDATA%\\Uyret через uv: сама программа остаётся лёгкой.
"""
import io
import os
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

PIPER = "piper-tts[train]==1.9.0"
TORCH_CUDA = "https://download.pytorch.org/whl/cu126"
TORCH_CPU = "https://download.pytorch.org/whl/cpu"
UV_URL = "https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip"
WIN = sys.platform == "win32"
NO_WINDOW = 0x08000000 if WIN else 0  # не показывать чёрные окна консоли


def home() -> Path:
    base = os.environ.get("LOCALAPPDATA") if WIN else os.environ.get("XDG_DATA_HOME")
    path = Path(base or Path.home() / ".local" / "share") / "Uyret"
    path.mkdir(parents=True, exist_ok=True)
    return path


def env_dir() -> Path:
    return home() / "env"


def python() -> Path:
    return env_dir() / ("Scripts/python.exe" if WIN else "bin/python")


def installed() -> bool:
    return (env_dir() / "uyret_ok").exists() and python().exists()


@dataclass
class Gpu:
    name: str
    vram_mb: int

    def __str__(self):
        return f"{self.name} ({self.vram_mb / 1024:.0f} ГБ)"


def detect_gpu() -> Gpu | None:
    """Видеокарта NVIDIA через nvidia-smi (ставится вместе с драйвером)."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        out = subprocess.run([exe, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10, creationflags=NO_WINDOW).stdout
        name, mem = out.strip().splitlines()[0].rsplit(",", 1)
        return Gpu(name.strip(), int(float(mem)))
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


def uv() -> str:
    found = shutil.which("uv")
    if found:
        return found
    exe = home() / "uv" / "uv.exe"
    if not exe.exists():
        if not WIN:
            raise RuntimeError("Установите uv: https://docs.astral.sh/uv/")
        with urllib.request.urlopen(UV_URL, timeout=60) as r:
            data = r.read()
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            name = next(n for n in z.namelist() if n.endswith("uv.exe"))
            exe.parent.mkdir(exist_ok=True)
            exe.write_bytes(z.read(name))
    return str(exe)


def install_steps(gpu: Gpu | None) -> list[tuple[str, list[str]]]:
    """Шаги установки: (подпись, команда). uv скачивает и сам Python."""
    py, tool = str(python()), uv()
    index = TORCH_CUDA if gpu else TORCH_CPU
    return [
        ("Python 3.11", [tool, "venv", "--python", "3.11", "--allow-existing", str(env_dir())]),
        ("PyTorch" + (" с CUDA (~2,5 ГБ)" if gpu else " для процессора"),
         [tool, "pip", "install", "--python", py, "torch", "--index-url", index]),
        ("Piper и numba", [tool, "pip", "install", "--python", py, PIPER, "numba"]),
        ("Проверка", [py, "-c", "import torch, numba, piper_tts.train.vits.lightning; "
                                "print('CUDA:', torch.cuda.is_available())"]),
    ]


def mark_installed():
    (env_dir() / "uyret_ok").write_text("ok", encoding="utf-8")
