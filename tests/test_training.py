import json

from test_dataset import make

from uyret import dataset, env, training


def prepared(tmp_path):
    items = dataset.analyze_all(dataset.scan(make(tmp_path)))
    out = tmp_path / "ds"
    dataset.prepare(items, out)
    return training.read_dataset(out)


def test_read_dataset_and_csv(tmp_path):
    d = prepared(tmp_path)
    assert d.count == 3 and d.speakers == ["aslan"] and abs(d.mean_sec - 2.0) < 0.01
    run = tmp_path / "run"
    run.mkdir()
    lines = training.write_train_csv(d, run).read_text(encoding="utf-8").splitlines()
    assert lines[0] == "blk_aslan_m_mid_00001.wav|saˈlam!"


def test_recommendations():
    assert training.recommend_epochs("finetune", 1, 3) == 2000
    assert training.recommend_epochs("finetune", 10, 3.7) == 750
    assert training.recommend_epochs("scratch", 20, 3.7) == 1500
    assert training.recommend_batch(None) == 4
    assert training.recommend_batch(env.Gpu("GTX 1650", 4096)) == 6
    assert training.recommend_batch(env.Gpu("GTX 1660", 6144)) == 10
    assert training.recommend_batch(env.Gpu("RTX 4090", 24564)) == 32


def test_command(tmp_path):
    d = prepared(tmp_path)
    s = training.Settings()
    cmd = training.command(s, d, env.Gpu("GTX 1660", 6144), None)
    args = dict(zip(cmd[3::2], cmd[4::2]))
    assert args["--data.phoneme_type"] == "text"
    assert args["--trainer.max_epochs"] == "2000"
    assert args["--data.batch_size"] == "1"  # 3 записи: 2 уходят на проверку
    assert args["--model.warmstart_ckpt"].endswith("tr_dfki.ckpt")
    assert "--model.num_speakers" not in args
    resume = tmp_path / "last.ckpt"
    cmd = training.command(s, d, None, resume)
    assert "--ckpt_path" in cmd and "--model.warmstart_ckpt" not in cmd


def test_settings_json():
    s = training.Settings(mode="scratch", epochs=500)
    assert training.Settings.from_json(s.to_json()) == s
    assert training.Settings.from_json('{"unknown": 1, "batch_size": 8}').batch_size == 8
    assert training.Settings.from_json("broken") == training.Settings()


def test_event_reader(tmp_path):
    p = tmp_path / "events.jsonl"
    r = training.EventReader(p)
    assert r.read() == []
    p.write_text(json.dumps({"type": "a"}) + "\n" + '{"type": "b"', encoding="utf-8")
    assert [e["type"] for e in r.read()] == ["a"]
    with p.open("a", encoding="utf-8") as f:
        f.write("}\n")
    assert [e["type"] for e in r.read()] == ["b"]
