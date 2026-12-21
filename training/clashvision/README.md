### Export recorded footage with ClashVision

Use the bundled ClashVision checkout. From the repository root, install its
vision dependencies and import the two checkpoints from the training machine.
Replace the example paths and balance version with your own values.

```powershell
python -m pip install "./clashvision[ml]"
Push-Location clashvision
python -m clashcv download-weights --from-dir "C:\path\to\checkpoints"
Pop-Location
python training/clashvision/export_clashvision.py match.mp4 vision/match-01.jsonl --clashvision ./clashvision --match-id match-01 --balance-version YOUR_PATCH --config screen.yaml --weights ./clashvision/weights/best.pt --cards ./clashvision/weights/cards.pt
```

Use an upright recording of one match with the observed player at the bottom,
and calibrate the screen regions on a frame from that recording. Add `--ocr`
if the OCR dependencies are installed and you want detected clock readings.

The export contains frame observations and separate card-play events. Delayed
events refer back to the frame where ClashVision detected the hand change and
the preceding frame for review. Original detection tiles use screen coordinates.
`arena_xy` converts a detected cell center into simulator coordinates. The
export keeps unresolved placements, including pending actions at the end.
Video timestamps are estimated from frame index and the reported FPS.

Review the observations before converting them to the trainer's input below.
ClashVision can miss actions, so a frame without a detected play is insufficient
evidence for a wait label. The trainer also needs verified crowns and legal
placements plus unit and tower health features that the raw exporter cannot
fill reliably. Use the raw export to align and review those annotations.
