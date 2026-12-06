import numpy as np
import soundfile as sf

from uyret import dataset


def make(tmp_path):
    audio, text = tmp_path / "audio", tmp_path / "text"
    audio.mkdir(), text.mkdir()
    t = np.linspace(0, 2, 88200, endpoint=False)
    tone = (0.5 * np.sin(2 * np.pi * 220 * t)).astype("float32")
    sf.write(audio / "blk_aslan_m_mid_00001.wav", tone, 44100)
    sf.write(audio / "blk_aslan_m_mid_00002.wav", tone[:4410], 44100)  # 0.1 с
    sf.write(audio / "blk_aslan_m_mid_00003.wav", np.clip(tone * 4, -1, 1), 44100)
    sf.write(audio / "blk_aslan_m_mid_00004.wav", tone * 0.01, 44100)
    (audio / "broken.wav").write_bytes(b"nope")
    (text / "metadata_blk_aslan_m_mid.csv").write_text(
        "blk_aslan_m_mid_00001|Салам!|Салам!\n"
        "blk_aslan_m_mid_00002|Кюн|Кюн\n"
        "blk_aslan_m_mid_00003|Салам!|Салам!\n"
        "blk_aslan_m_mid_00004|Тау|Тау\n"
        "blk_aslan_m_mid_00005|Нет аудио|Нет аудио\n", encoding="utf-8")
    return [(str(audio), str(text))]


def test_scan_and_analyze(tmp_path):
    items = {it.id: it for it in dataset.analyze_all(dataset.scan(make(tmp_path)))}
    msgs = {k: " ".join(m for _, m in it.issues) for k, it in items.items()}
    assert items["blk_aslan_m_mid_00001"].ok and items["blk_aslan_m_mid_00001"].speaker == "aslan"
    assert "такой текст" in msgs["blk_aslan_m_mid_00001"]
    assert "короткая" in msgs["blk_aslan_m_mid_00002"] and not items["blk_aslan_m_mid_00002"].ok
    assert "клиппинг" in msgs["blk_aslan_m_mid_00003"]
    assert "тихая" in msgs["blk_aslan_m_mid_00004"]
    assert "нет аудио" in msgs["blk_aslan_m_mid_00005"]
    assert "не читается" in msgs["broken"] and "нет текста" in msgs["broken"]
    s = dataset.summarize(list(items.values()))
    assert s["good"] == 3 and s["errors"] == 3 and s["speakers"] == ["aslan"]


def test_prepare(tmp_path):
    items = dataset.analyze_all(dataset.scan(make(tmp_path)))
    out = tmp_path / "out"
    assert dataset.prepare(items, out) == 3
    data, sr = sf.read(out / "wav" / "blk_aslan_m_mid_00001.wav")
    assert sr == 22050 and abs(len(data) - 44100) < 10
    first = (out / "metadata.csv").read_text(encoding="utf-8").splitlines()[0]
    assert first == "blk_aslan_m_mid_00001|салам!|saˈlam!|aslan"
