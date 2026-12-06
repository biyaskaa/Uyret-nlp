"""Нормализация карачаево-балкарского текста перед обучением."""
import re

ONES = ["", "бир", "эки", "юч", "тёрт", "беш", "алты", "джети", "сегиз", "тогъуз"]
TENS = ["", "он", "джыйырма", "отуз", "къыркъ", "элли", "алтмыш", "джетмиш", "сексен", "токъсан"]
BIG = ((10**9, "миллиард"), (10**6, "миллион"), (1000, "минг"))

REPLACE = {
    "«": '"', "»": '"', "„": '"', "“": '"', "”": '"', "’": "'", "‘": "'",
    "–": "-", "—": "-", "…": ".", " ": " ", "%": " процент ",
}


def num2words(n: int) -> str:
    if n == 0:
        return "ноль"
    parts = []
    for value, name in BIG:
        if n >= value:
            q, n = divmod(n, value)
            parts.append(name if q == 1 and value == 1000 else f"{num2words(q)} {name}")
    if n >= 100:
        q, n = divmod(n, 100)
        parts.append("джюз" if q == 1 else f"{ONES[q]} джюз")
    if n >= 10:
        parts.append(TENS[n // 10])
        n %= 10
    if n:
        parts.append(ONES[n])
    return " ".join(parts)


def normalize(text: str) -> str:
    text = text.lower()
    for a, b in REPLACE.items():
        text = text.replace(a, b)
    text = re.sub(r"(?<=\d)[  ](?=\d{3}\b)", "", text)  # 1 000 -> 1000
    text = re.sub(r"\d+", lambda m: f" {num2words(int(m.group()))} ", text)
    text = re.sub(r"\s+([.,!?;:])", r"\1", text)
    return re.sub(r"\s+", " ", text).strip()
