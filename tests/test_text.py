from uyret.g2p import phonemize, unknown_chars, word_to_ipa
from uyret.text import normalize, num2words


def test_numbers():
    assert num2words(0) == "ноль"
    assert num2words(7) == "джети"
    assert num2words(42) == "къыркъ эки"
    assert num2words(100) == "джюз"
    assert num2words(1999) == "минг тогъуз джюз токъсан тогъуз"
    assert num2words(2000000) == "эки миллион"


def test_normalize():
    assert normalize("Мен  5 китап алдым !") == "мен беш китап алдым!"
    assert normalize("1 000 «сом»") == 'минг "сом"'


def test_digraphs_and_vowels():
    assert word_to_ipa("къыз") == "ˈqɯz"
    assert word_to_ipa("тагъ") == "ˈtaʁ"
    assert word_to_ipa("минг") == "ˈmiŋ"
    assert word_to_ipa("джол") == "ˈdʒol"
    assert word_to_ipa("юч") == "ˈytʃ"
    assert word_to_ipa("кёз") == "ˈkøz"
    assert word_to_ipa("кюн") == "ˈkyn"


def test_iotation_and_stress():
    assert word_to_ipa("аю") == "aˈju"
    assert word_to_ipa("ер") == "ˈjer"
    assert word_to_ipa("сабийле") == "sabijˈle"
    assert word_to_ipa("ачыкъ") == "aˈtʃɯq"


def test_phonemize():
    assert phonemize("Салам, дуния!") == "saˈlam, duniˈja!"
    assert unknown_chars("салам ok") == {"o", "k"}
    assert phonemize("123") == "ˈdʒyz dʒɯjɯrˈma ˈytʃ"
