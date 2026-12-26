# BML Clash (BruinML Clash Royale Bot)

Workspace for the BruinML Clash Royale bot project.

**New to the team? [Start with one Hog Rider decision](docs/learn-clash.md).** Learn what an MDP is, how the bot chooses a move and how we check whether training helped. Each chapter links to the code.

[Interactive policy demo](docs/clash.html) (download and open in a browser) · [Run the GPU comparison](training/hog26/strategy_search/continuation/GPU.md)

## Repository Layout

| Folder | What it provides | Created by / Source | Status & How we use it |
|---|---|---|---|
| [training/](./training/) | Self-play RL training pipeline (v2/v3) and CV-to-policy live-play bridge | Muyi (built on `royalegym` / `royalesim` / `royalelearn` / `royaleimitate`) | **Active** — automated multi-deck self-play, lookahead, and `ctl.sh` cluster controls in [training/hog26/](./training/hog26/) |
| [clashvision/](./clashvision/) | PyTorch + YOLOv8 computer-vision stack (phone screen → structured `GameState`) | BruinML CV track (modelled on KataCR) | **Active** — detects units, hand, elixir, tower HP, and timer for live play and video scraping |
| [clash-bot/](./clash-bot/) | Python 20 Hz simulator (`clashsim`), browser replay viewer, and `IL_Replay` verification pipeline | William Chang | **Active / Research** — simulator accuracy research and replay coverage checks |
| [docs/](./docs/) | Theory notes, meeting transcripts, pipeline doc, and project plan | BruinML team | **Docs** — background, math notes (KL anchoring), and planning |
| [outdated/](./outdated/) | Older upstream snapshots (`ClashAI`, `KataCR`, `cr-memory-reader`) | `vegetableleaf` (GitHub) | **Outdated / Reference** — kept for reference; superseded by `training/` and `clashvision/` |

## Quick Start (Self-Play Training)

See [training/hog26/README.md](./training/hog26/README.md) for the full pipeline, `ctl.sh` commands (`start`, `pause`, `resume`, `share`, `progress`, `usage`), and results.
