"""Импорт записей из terk-rec, проверка и подготовка датасета."""
import csv
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr

from .g2p import phonemize, unknown_chars
from .text import normalize

AUDIO_EXT = {".wav", ".flac", ".ogg", ".mp3"}
NAME_RE = re.compile(r"^(?P<lang>[a-z]+)_(?P<speaker>.+)_(?P<gender>[mf])_(?P<age>young|mid|old)_\d+$")

MIN_SEC, MAX_SEC = 0.5, 20.0
CLIP_LEVEL, CLIP_RATIO = 0.999, 0.001
QUIET_PEAK = 0.05
MIN_SR = 16000

ERROR, WARNING = "error", "warning"


@dataclass
class Item:
    id: str
    text: str = ""
    audio: Path | None = None
    duration: float = 0.0
    sample_rate: int = 0
    issues: list[tuple[str, str]] = field(default_factory=list)

    @property
    def speaker(self) -> str:
        m = NAME_RE.match(self.id)
        return m.group("speaker") if m else "—"

    @property
    def ok(self) -> bool:
        return not any(level == ERROR for level, _ in self.issues)


def load_texts(text_dir: Path) -> dict[str, str]:
    """Тексты из metadata_*.csv (формат LJSpeech) и отдельных .txt; csv важнее."""
    texts = {}
    for txt in sorted(text_dir.glob("*.txt")):
        texts[txt.stem] = txt.read_text(encoding="utf-8-sig").strip()
    for meta in sorted(text_dir.glob("metadata*.csv")):
        with meta.open(encoding="utf-8-sig", newline="") as f:
            for row in csv.reader(f, delimiter="|", quoting=csv.QUOTE_NONE):
                if len(row) >= 2 and row[0].strip():
                    texts[row[0].strip()] = row[1].strip()
    return texts


def scan(sources: list[tuple[str, str]]) -> list[Item]:
    """sources: пары (папка аудио, папка текстов)."""
    items: dict[str, Item] = {}
    for audio_dir, text_dir in sources:
        texts = load_texts(Path(text_dir))
        audios = {p.stem: p for p in Path(audio_dir).iterdir() if p.suffix.lower() in AUDIO_EXT}
        for key in sorted(texts.keys() | audios.keys()):
            item = Item(key, texts.get(key, ""), audios.get(key))
            if key in items:
                item.issues.append((ERROR, "повторяющееся имя файла в разных папках"))
                key = f"{key}#{len(items)}"
            items[key] = item
    return list(items.values())


def read_mono(path: Path) -> tuple[np.ndarray, int]:
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return data.mean(axis=1), sr


def analyze(item: Item) -> Item:
    if item.audio is None:
        item.issues.append((ERROR, "нет аудио"))
    if not item.text.strip():
        item.issues.append((ERROR, "нет текста"))
    elif not phonemize(item.text):
        item.issues.append((ERROR, "в тексте нет читаемых букв"))
    else:
        bad = unknown_chars(item.text)
        if bad:
            item.issues.append((WARNING, "непонятные символы будут пропущены: " + " ".join(sorted(bad))))
    if item.audio is None:
        return item
    try:
        x, sr = read_mono(item.audio)
    except Exception as e:  # битый или неподдерживаемый файл
        item.issues.append((ERROR, f"не читается: {e}"))
        return item
    item.sample_rate, item.duration = sr, len(x) / sr if sr else 0.0
    peak = float(np.abs(x).max()) if len(x) else 0.0
    if item.duration < MIN_SEC:
        item.issues.append((ERROR, f"слишком короткая ({item.duration:.1f} с)"))
    elif item.duration > MAX_SEC:
        item.issues.append((WARNING, f"длинная ({item.duration:.0f} с), лучше до {MAX_SEC:.0f} с"))
    if sr < MIN_SR:
        item.issues.append((ERROR, f"низкая частота {sr} Гц"))
    if peak < QUIET_PEAK:
        item.issues.append((WARNING, "очень тихая запись"))
    elif len(x) and np.mean(np.abs(x) >= CLIP_LEVEL) > CLIP_RATIO:
        item.issues.append((WARNING, "перегруз (клиппинг)"))
    return item


def analyze_all(items: list[Item], progress=None) -> list[Item]:
    with ThreadPoolExecutor(4) as pool:
        for i, _ in enumerate(pool.map(analyze, items), 1):
            if progress:
                progress(i, len(items))
    seen = Counter(normalize(it.text) for it in items if it.text)
    for it in items:
        if it.text and seen[normalize(it.text)] > 1:
            it.issues.append((WARNING, "такой текст уже есть в другой записи"))
    return items


def summarize(items: list[Item]) -> dict:
    good = [it for it in items if it.ok]
    hours = sum(it.duration for it in good) / 3600
    if hours < 0.25:
        hint = "Мало данных: для дообучения нужно хотя бы 15–30 минут, лучше час."
    elif hours < 5:
        hint = "Хватит для дообучения готовой модели. Для обучения с нуля нужно 5+ часов."
    else:
        hint = "Хватит и для дообучения, и для обучения с нуля."
    return {
        "total": len(items),
        "good": len(good),
        "hours": hours,
        "speakers": sorted({it.speaker for it in good}),
        "errors": sum(not it.ok for it in items),
        "warnings": sum(it.ok and bool(it.issues) for it in items),
        "hint": hint,
    }


def prepare(items: list[Item], out_dir: Path, sample_rate: int = 22050, progress=None) -> int:
    """Пишет wav/<id>.wav (моно, 16 бит) и metadata.csv: id|текст|фонемы."""
    good = [it for it in items if it.ok]
    wav_dir = out_dir / "wav"
    wav_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, it in enumerate(good, 1):
        x, sr = read_mono(it.audio)
        if sr != sample_rate:
            x = soxr.resample(x, sr, sample_rate)
        sf.write(str(wav_dir / f"{it.id}.wav"), np.clip(x, -1, 1), sample_rate, subtype="PCM_16")
        rows.append((it.id, normalize(it.text), phonemize(it.text), it.speaker))
        if progress:
            progress(i, len(good))
    with (out_dir / "metadata.csv").open("w", encoding="utf-8", newline="") as f:
        csv.writer(f, delimiter="|", quoting=csv.QUOTE_NONE, escapechar="\\").writerows(rows)
    return len(rows)
