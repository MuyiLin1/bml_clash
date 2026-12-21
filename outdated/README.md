# Outdated & Reference Snapshots

These folders are upstream snapshots kept for reference. They are **not** used directly for active training or CV.

| Folder | Original Author / Source | What it provides | Why it's here (Status) |
|---|---|---|---|
| [ClashAI/](./ClashAI/) | [vegetableleaf/ClashAI](https://github.com/vegetableleaf/ClashAI) | X-Bow RL/imitation pipeline + `IL_Replay` tools | **Reference only** — missing deck `config.yaml` files and starting checkpoints, so it cannot train standalone. Contains our `-hero` card fix in `tools/hf_to_crawl.py` and `pipeline/decks/hog26.yaml`. Superseded by [training/hog26/](../training/hog26/). |
| [KataCR/](./KataCR/) | [vegetableleaf/KataCR](https://github.com/vegetableleaf/KataCR) | JAX + PaddleOCR computer-vision detection & offline policy | **Outdated** — superseded by [clashvision/](../clashvision/) (PyTorch + YOLOv8). |
| [cr-memory-reader/](./cr-memory-reader/) | [vegetableleaf/cr-memory-reader](https://github.com/vegetableleaf/cr-memory-reader) | Emulator memory reader (Frida hooks omitted) | **Reference only** — do not use on real accounts (anti-cheat ban risk). |
