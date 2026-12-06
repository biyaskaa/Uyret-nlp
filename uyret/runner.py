"""Запуск обучения Piper. Работает в отдельном окружении с PyTorch, не в окне программы.

python runner.py <папка обучения> <аргументы piper_tts.train fit...>

События (прогресс, метрики, примеры голоса, ошибки) пишутся построчно в events.jsonl,
окно программы читает их оттуда. Файл stop в папке обучения - просьба остановиться:
сохраняется last.ckpt, и обучение можно продолжить с того же места.
"""
import json
import sys
import time
import traceback
import types
import wave
from pathlib import Path


def install_monotonic_align():
    """В колесе piper-tts нет собранного Cython-модуля; numba заменяет его без компилятора."""
    try:
        import piper_tts.train.vits.monotonic_align.monotonic_align.core  # noqa: F401
        return
    except ImportError:
        pass
    import numba
    import numpy as np

    @numba.njit(nogil=True, cache=True)
    def path_each(path, value, t_y, t_x):
        max_neg = np.float32(-1e9)
        for y in range(t_y):
            for x in range(max(0, t_x + y - t_y), min(t_x, y + 1)):
                v_cur = max_neg if x == y else value[y - 1, x]
                if x == 0:
                    v_prev = np.float32(0.0) if y == 0 else max_neg
                else:
                    v_prev = value[y - 1, x - 1]
                value[y, x] += max(v_prev, v_cur)
        index = t_x - 1
        for y in range(t_y - 1, -1, -1):
            path[y, index] = 1
            if index != 0 and (index == y or value[y - 1, index] < value[y - 1, index - 1]):
                index -= 1

    @numba.njit(nogil=True, cache=True)
    def maximum_path_c(paths, values, t_ys, t_xs):
        for i in range(paths.shape[0]):
            path_each(paths[i], values[i], t_ys[i], t_xs[i])

    name = "piper_tts.train.vits.monotonic_align.monotonic_align"
    pkg, core = types.ModuleType(name), types.ModuleType(name + ".core")
    pkg.__path__ = []
    core.maximum_path_c = maximum_path_c
    pkg.core = core
    sys.modules[name], sys.modules[name + ".core"] = pkg, core


class Events:
    def __init__(self, path: Path):
        self.f = path.open("a", encoding="utf-8")

    def write(self, type: str, **data):
        data.update(type=type, t=time.time())
        self.f.write(json.dumps(data, ensure_ascii=False) + "\n")
        self.f.flush()


def build(run_dir: Path, events: Events, sample_every: int):
    import numpy as np
    from lightning.pytorch.callbacks import Callback, ModelCheckpoint
    from lightning.pytorch.loggers import Logger

    ckpt_dir = run_dir / "checkpoints"
    samples_dir = run_dir / "samples"

    class Experiment:
        """Вместо TensorBoard: примеры голоса сохраняются в wav каждые sample_every эпох."""
        epoch = 0
        texts: dict = {}

        def add_audio(self, tag, audio, global_step=0, sample_rate=22050, **_):
            epoch = self.epoch + 1
            if epoch != 1 and epoch % sample_every:
                return
            x = audio.detach().float().cpu().numpy().reshape(-1)
            pcm = (np.clip(x, -1, 1) * 32767).astype("<i2")
            out = samples_dir / f"epoch_{epoch:05d}"
            out.mkdir(parents=True, exist_ok=True)
            path = out / (tag.split("/")[-1] + ".wav")
            with wave.open(str(path), "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(sample_rate)
                w.writeframes(pcm.tobytes())
            events.write("sample", epoch=epoch, path=str(path), text=self.texts.get(tag, ""))

        def add_text(self, tag, text, global_step=0, **_):
            self.texts[tag] = text

    class UyretLogger(Logger):
        def __init__(self):
            super().__init__()
            self._experiment = Experiment()

        name = property(lambda self: "uyret")
        version = property(lambda self: "")
        save_dir = property(lambda self: str(run_dir))
        experiment = property(lambda self: self._experiment)

        def log_metrics(self, metrics, step=None):
            events.write("metrics", step=step, **{k: float(v) for k, v in metrics.items()})

        def log_hyperparams(self, params, *args, **kwargs):
            pass

    class Monitor(Callback):
        last = 0.0

        def on_train_start(self, trainer, pl_module):
            events.write("start", epoch=trainer.current_epoch, max_epochs=trainer.max_epochs,
                         batches=trainer.num_training_batches)

        def on_train_epoch_start(self, trainer, pl_module):
            logger.experiment.epoch = trainer.current_epoch

        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            now = time.time()
            if now - self.last > 2:
                self.last = now
                events.write("progress", epoch=trainer.current_epoch + 1, batch=batch_idx + 1,
                             batches=trainer.num_training_batches)
            stop = run_dir / "stop"
            if stop.exists():
                trainer.save_checkpoint(str(ckpt_dir / "last.ckpt"))
                stop.unlink(missing_ok=True)
                events.write("stopped", epoch=trainer.current_epoch + 1)
                trainer.should_stop = True

        def on_train_epoch_end(self, trainer, pl_module):
            events.write("epoch", epoch=trainer.current_epoch + 1, max_epochs=trainer.max_epochs)

    logger = UyretLogger()
    callbacks = [
        ModelCheckpoint(dirpath=ckpt_dir, monitor="val_mel", mode="min", save_top_k=1,
                        filename="best", enable_version_counter=False),
        ModelCheckpoint(dirpath=ckpt_dir, monitor=None, save_top_k=1, every_n_epochs=1,
                        filename="last", enable_version_counter=False),
        Monitor(),
    ]
    return logger, callbacks


def main():
    run_dir, args = Path(sys.argv[1]), sys.argv[2:]
    sample_every = 10
    if "--uyret.sample_every" in args:
        i = args.index("--uyret.sample_every")
        sample_every = int(args[i + 1])
        del args[i:i + 2]
    (run_dir / "stop").unlink(missing_ok=True)
    events = Events(run_dir / "events.jsonl")
    events.write("launch")
    try:
        install_monotonic_align()
        import logging

        import torch
        from piper_tts.train.__main__ import VitsLightningCLI, allow_checkpoint_paths
        from piper_tts.train.vits.dataset import VitsDataModule
        from piper_tts.train.vits.lightning import VitsModel

        logging.basicConfig(level=logging.INFO)
        allow_checkpoint_paths()
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        events.write("device", cuda=torch.cuda.is_available(),
                     name=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
        logger, callbacks = build(run_dir, events, sample_every)
        class CLI(VitsLightningCLI):
            def _instantiate_trainer(self, config, callbacks):
                config["logger"] = logger  # экземпляр нельзя передать через trainer_defaults
                return super()._instantiate_trainer(config, callbacks)

        sys.argv = ["piper_tts.train", "fit", *args]
        CLI(VitsModel, VitsDataModule, trainer_defaults={"max_epochs": -1, "callbacks": callbacks})
        events.write("finished")
    except BaseException as e:
        text = traceback.format_exc()
        kind = "oom" if "out of memory" in text.lower() else "error"
        if isinstance(e, KeyboardInterrupt):
            kind = "interrupted"
        events.write("error", kind=kind, message=str(e) or e.__class__.__name__, trace=text[-4000:])
        print(text, file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
