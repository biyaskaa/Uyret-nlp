"""Настройки обучения, команда для Piper и чтение прогресса из events.jsonl."""
import csv
import shutil
import json
import urllib.request
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import soundfile as sf

from . import env

HF = "https://huggingface.co/datasets/rhasspy/piper-checkpoints/resolve/main/"

# Готовые голоса Piper (качество medium) для дообучения. Турецкий ближе всего по звукам.
BASE_MODELS = [
    ("tr_dfki", "Турецкий, мужской (dfki)", "tr/tr_TR/dfki/medium/epoch=5679-step=1489110.ckpt"),
    ("ru_ruslan", "Русский, мужской (ruslan)", "ru/ru_RU/ruslan/medium/epoch=2436-step=1724372.ckpt"),
    ("ru_irina", "Русский, женский (irina)", "ru/ru_RU/irina/medium/epoch=4139-step=929464.ckpt"),
    ("ru_denis", "Русский, мужской (denis)", "ru/ru_RU/denis/medium/epoch=1999-step=92000.ckpt"),
    ("ru_dmitri", "Русский, мужской (dmitri)", "ru/ru_RU/dmitri/medium/epoch=1999-step=92000.ckpt"),
    ("en_lessac", "Английский, женский (lessac)", "en/en_US/lessac/medium/epoch=2164-step=1355540.ckpt"),
]
LANG = "krc"  # код ISO 639-3 карачаево-балкарского


@dataclass
class Settings:
    mode: str = "finetune"         # finetune | scratch
    base: str = "tr_dfki"
    epochs: int = 0                # 0 - подобрать по данным
    batch_size: int = 0            # 0 - подобрать по видеокарте
    learning_rate: float = 2e-4
    validation_split: float = 0.05
    test_examples: int = 3
    sample_every: int = 10
    length_bucketing: bool = True
    trim_silence: bool = True
    mos: bool = False
    device: str = "auto"           # auto | gpu | cpu

    @classmethod
    def from_json(cls, text: str) -> "Settings":
        try:
            data = json.loads(text or "{}")
        except json.JSONDecodeError:
            data = {}
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in names})

    def to_json(self) -> str:
        return json.dumps(asdict(self))


@dataclass
class DatasetInfo:
    path: Path
    count: int
    hours: float
    mean_sec: float
    speakers: list[str]


def read_dataset(path: Path) -> DatasetInfo:
    """Датасет, подготовленный на экране «Данные»: wav/ и metadata.csv."""
    rows = read_rows(path)
    if not rows:
        raise ValueError("В папке нет metadata.csv с записями. Подготовьте датасет на экране «Данные».")
    total = 0.0
    for row in rows:
        wav = path / "wav" / f"{row[0]}.wav"
        if not wav.exists():
            raise ValueError(f"Нет файла {wav.name}. Подготовьте датасет заново.")
        total += sf.info(str(wav)).duration
    speakers = sorted({row[3] if len(row) > 3 else "—" for row in rows})
    return DatasetInfo(path, len(rows), total / 3600, total / len(rows), speakers)


def read_rows(path: Path) -> list[list[str]]:
    meta = path / "metadata.csv"
    if not meta.exists():
        return []
    with meta.open(encoding="utf-8", newline="") as f:
        return [r for r in csv.reader(f, delimiter="|", quoting=csv.QUOTE_NONE, escapechar="\\") if len(r) >= 3]


def recommend_epochs(mode: str, hours: float, mean_sec: float) -> int:
    """По рекомендациям Piper: число проходов вокодера по записям -> эпохи."""
    per_pass = max(mean_sec, 0.5) / 0.37
    if mode == "finetune":
        return 2000 if hours < 5 else max(300, round(75 * per_pass, -1))
    return max(1000, round(150 * per_pass, -1))


def recommend_batch(gpu: env.Gpu | None) -> int:
    if gpu is None:
        return 4
    gb = gpu.vram_mb / 1024
    for limit, batch in ((4.5, 6), (6.5, 10), (8.5, 14), (12.5, 20), (16.5, 28)):
        if gb <= limit:
            return batch
    return 32


def resolved(s: Settings, data: DatasetInfo, gpu: env.Gpu | None) -> tuple[int, int]:
    epochs = s.epochs or recommend_epochs(s.mode, data.hours, data.mean_sec)
    batch = s.batch_size or recommend_batch(gpu if s.device != "cpu" else None)
    # в проверочную часть должно попасть хотя бы test_examples записей, а батч - не больше обучающей
    return epochs, max(1, min(batch, data.count - max(s.test_examples, round(data.count * s.validation_split))))


def base_ckpt_path(base: str) -> Path:
    return env.home() / "base" / f"{base}.ckpt"


def download_base(base: str, progress=None) -> Path:
    path = base_ckpt_path(base)
    if path.exists():
        return path
    url = HF + dict((k, p) for k, _, p in BASE_MODELS)[base]
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    with urllib.request.urlopen(url, timeout=60) as r, tmp.open("wb") as f:
        total, done = int(r.headers.get("Content-Length", 0)), 0
        while chunk := r.read(1 << 20):
            f.write(chunk)
            done += len(chunk)
            if progress and total:
                progress(done >> 20, total >> 20)
    tmp.replace(path)
    return path


def run_dir(data: DatasetInfo) -> Path:
    return data.path / "training"


def last_checkpoint(run: Path) -> Path | None:
    p = run / "checkpoints" / "last.ckpt"
    return p if p.exists() else None


def write_train_csv(data: DatasetInfo, run: Path) -> Path:
    """wav|фонемы, а для нескольких дикторов wav|диктор|фонемы (формат Piper)."""
    multi = len(data.speakers) > 1
    out = run / "train.csv"
    with out.open("w", encoding="utf-8", newline="") as f:
        for row in read_rows(data.path):
            speaker = row[3] if len(row) > 3 else "—"
            f.write("|".join([f"{row[0]}.wav", speaker, row[2]] if multi else [f"{row[0]}.wav", row[2]]) + "\n")
    return out


def runner_path() -> Path:
    """Копия runner.py вне папки exe: onefile-сборка распаковывается во временную папку."""
    dst = env.home() / "runner.py"
    shutil.copyfile(Path(__file__).with_name("runner.py"), dst)
    return dst


def command(s: Settings, data: DatasetInfo, gpu: env.Gpu | None, resume: Path | None) -> list[str]:
    run = run_dir(data)
    run.mkdir(parents=True, exist_ok=True)
    csv_path = write_train_csv(data, run)
    epochs, batch = resolved(s, data, gpu)
    voice = f"{LANG}_{data.speakers[0] if len(data.speakers) == 1 else 'multi'}"
    accel = {"auto": "auto", "gpu": "gpu", "cpu": "cpu"}[s.device]
    args = [
        str(env.python()), str(runner_path()), str(run),
        "--uyret.sample_every", str(s.sample_every),
        "--data.voice_name", voice,
        "--data.csv_path", str(csv_path),
        "--data.audio_dir", str(data.path / "wav"),
        "--data.cache_dir", str(run / "cache"),
        "--data.config_path", str(run / f"{voice}.onnx.json"),
        "--data.espeak_voice", LANG,
        "--data.phoneme_type", "text",
        "--data.batch_size", str(batch),
        "--data.validation_split", str(s.validation_split),
        "--data.num_test_examples", str(s.test_examples),
        "--data.length_bucketing", str(s.length_bucketing).lower(),
        "--data.trim_silence", str(s.trim_silence).lower(),
        "--model.sample_rate", "22050",
        "--model.learning_rate", str(s.learning_rate),
        "--model.mos_metric", "utmos" if s.mos else "none",
        "--trainer.max_epochs", str(epochs),
        "--trainer.accelerator", accel,
        "--trainer.devices", "1",
        "--trainer.default_root_dir", str(run),
    ]
    if len(data.speakers) > 1:
        args += ["--model.num_speakers", str(len(data.speakers))]
    if resume:
        args += ["--ckpt_path", str(resume)]
    elif s.mode == "finetune":
        args += ["--model.warmstart_ckpt", str(base_ckpt_path(s.base))]
    return args


class EventReader:
    """Читает новые строки events.jsonl с того места, где остановился."""

    def __init__(self, path: Path):
        self.path, self.pos = path, 0

    def skip_existing(self):
        self.pos = self.path.stat().st_size if self.path.exists() else 0

    def read(self) -> list[dict]:
        if not self.path.exists():
            return []
        with self.path.open("rb") as f:
            f.seek(self.pos)
            chunk = f.read()
        end = chunk.rfind(b"\n") + 1  # последняя строка может быть ещё недописана
        self.pos += end
        out = []
        for line in chunk[:end].decode("utf-8", "replace").splitlines():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
        return out
