# The pipeline we are building (updated 2026-11-22)

Assignment: an RL self-play pipeline whose policy reads a VECTOR built from game frames.

    Screen frame -> CV (KataCR) -> vector -> policy network (trained by self-play) -> move

- In training, the vector comes straight from the simulator (RoyaleSim). In the real game it comes from CV.
  Both must build the vector the same way.
- ClashAI already has this: `ClashAI/pipeline/obs_contract.py`
  - `BoardState`: the shared state. `from_engine(...)` fills it from the simulator, `from_live(detections, ...)` from CV.
  - `to_tokens(...)`: network input = up to 64 units x 14 numbers (`UNIT_FEATURES`) + 70 scalar numbers (`SCALAR_FEATURES`).
  - `degrade(...)`: adds measured CV mistakes during training (recall 0.855, precision 0.886, ~0.45 tile position noise).
  - Only what a player can see goes in; opponent hand and elixir are never given to the model.

## Tasks, in order
1. Code on `bruinml` (rsync from Mac; GitHub later).
2. ClashAI installed on `bruinml` (Python 3.12 venv); RoyaleSim imports; data-free tests pass.
3. Write down every number in the vector and whether CV can read it.
4. Imitation model from IL_Replay pro X-Bow matches (ClashAI ships no trained models, and
   `pipeline/rl_royale.yaml` needs `init: icebow/data/pipeline/s1_icebow_v6aug_s1.pt`, which we must create).
5. Self-play RL from that model on the GPU (`pipeline/rl_royale.py`).
6. CV: KataCR detections on recorded video -> `from_live` -> compare with simulator vectors.
7. Demo: video in, suggested move out.

Set aside for now: crforge, William's clashsim and the clash-bot replay-check scripts (research use).

## Other files in docs/
- `meeting_2026-11-15_transcript.vtt`: William's kickoff meeting.
- `overleaf_theory_notes.txt`: the team's theory notes from Overleaf.
- `gemini_chat_project_plan.pdf`: earlier planning chat (some claims in it were wrong; see CLAUDE.md for checked facts).
