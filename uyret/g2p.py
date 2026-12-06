"""Карачаево-балкарская кириллица -> фонемы IPA.

Символы совпадают с алфавитом фонем Piper (espeak), поэтому готовые
чекпойнты Piper можно дообучать без смены таблицы фонем.
"""
import re

from .text import normalize

DIGRAPHS = {"гъ": "ʁ", "къ": "q", "нг": "ŋ", "дж": "dʒ"}
SIMPLE = {
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e", "ё": "ø", "ж": "ʒ",
    "з": "z", "и": "i", "й": "j", "к": "k", "л": "l", "м": "m", "н": "n", "о": "o",
    "п": "p", "р": "r", "с": "s", "т": "t", "у": "u", "ў": "w", "ф": "f", "х": "χ",
    "ц": "ts", "ч": "tʃ", "ш": "ʃ", "щ": "ɕː", "ы": "ɯ", "э": "e", "ю": "y", "я": "a",
    "ъ": "", "ь": "",
}
# После гласной, ъ и ь эти буквы читаются с й: аю -> aju
IOTATED = {"е": "je", "ё": "jø", "ю": "ju", "я": "ja"}
# В начале слова: юч -> ytʃ, ёз -> øz, но ер -> jer, яш -> jaʃ
INITIAL = {"е": "je", "я": "ja"}
CYR_VOWELS = "аеёиоуыэюя"
IPA_VOWELS = set("aeioøuyɯ")
PUNCT = set('.,!?;:-"\'()')
OUT_PUNCT = set(".,!?;:-'")  # кавычек и скобок нет в таблице фонем Piper
STRESS = "ˈ"
LETTERS = set(SIMPLE)


def word_to_ipa(word: str) -> str:
    out, i, prev = [], 0, ""
    while i < len(word):
        pair = word[i:i + 2]
        if pair in DIGRAPHS:
            out.append(DIGRAPHS[pair])
            prev, i = pair[1], i + 2
            continue
        ch = word[i]
        if ch in IOTATED and prev and prev in CYR_VOWELS + "ъь":
            out.append(IOTATED[ch])
        elif ch in INITIAL and not prev:
            out.append(INITIAL[ch])
        else:
            out.append(SIMPLE.get(ch, ""))
        prev, i = ch, i + 1
    return add_stress("".join(out))


def add_stress(ipa: str) -> str:
    """Ударение на последний слог - основное правило для карачаево-балкарского."""
    vowels = [i for i, c in enumerate(ipa) if c in IPA_VOWELS]
    if not vowels:
        return ipa
    pos = vowels[-1]
    if pos > 0 and ipa[pos - 1] not in IPA_VOWELS and ipa[pos - 1] != "ː":
        pos -= 1
        if ipa[pos] == "ʒ" and pos > 0 and ipa[pos - 1] == "d":  # dʒ
            pos -= 1
        elif ipa[pos] == "ʃ" and pos > 0 and ipa[pos - 1] == "t":  # tʃ
            pos -= 1
        elif ipa[pos] == "s" and pos > 0 and ipa[pos - 1] == "t":  # ts
            pos -= 1
        if pos > 0 and ipa[pos - 1] == "j" and ipa[pos] in IPA_VOWELS:
            pos -= 1
    return ipa[:pos] + STRESS + ipa[pos:]


def phonemize(text: str) -> str:
    """Нормализует текст и возвращает строку фонем; пунктуация сохраняется."""
    tokens = re.findall(r"[^\W\d_]+|[^\w\s]", normalize(text))
    out = []
    for tok in tokens:
        if tok in PUNCT:
            if out and tok in OUT_PUNCT:
                out[-1] += tok
        else:
            ipa = word_to_ipa(tok)
            if ipa:
                out.append(ipa)
    return " ".join(out)


def unknown_chars(text: str) -> set[str]:
    """Символы, которые фонемизатор не умеет читать (латиница, редкие знаки)."""
    return {c for c in normalize(text) if c not in LETTERS and c not in PUNCT and not c.isspace()}
