# Hog 2.6 bot: copy the pros, then self-play

Uses RoyaleGym's own toolkit (pip: `royalegym[all]` = RoyaleSim engine + RoyaleLearn trainer + RoyaleImitate
copying + RoyaleViser viewer). Workflow from https://royalegym.github.io/RoyaleGym/clash-royale/cloning-a-bot/

1. `python step1_clone.py 20` (quick check), then `python step1_clone.py 1000`: replay pro Hog 2.6 matches, train a copy.
2. `python step2_test.py runs/clone_1000`: the copy against RoyaleGym's scripted bots.
3. `python step3_selfplay.py runs/clone_1000`: self-play from the copy on the GPU.

Run from this folder with its own venv (`.venv`, Python 3.12). Outputs go to `runs/` (not in git).
