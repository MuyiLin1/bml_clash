"""Export offline ClashVision detections for review before imitation training."""

import argparse
import json
import math
import sys
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile

SCHEMA = "clashvision-observation-v1"


def export_records(frames, perceiver, output, *, match_id, balance_version, fps, stride):
    """Write sampled states and delayed action events without inventing wait labels."""
    if not math.isfinite(fps) or fps <= 0 or stride < 1:
        raise ValueError("Video FPS and frame stride must be positive.")
    perceiver.reset()
    counts = {"frames": 0, "located_actions": 0, "unresolved_actions": 0}

    def write(kind, **payload):
        record = {"schema": SCHEMA, "kind": kind, "match_id": match_id, **payload}
        output.write(json.dumps(record, allow_nan=False) + "\n")

    def write_action(action, resolved_at, end_of_video=False):
        x_y = None
        if action.tile is not None:
            column, row = action.tile
            if 0 <= column < 18 and 0 <= row < 32:
                x_y = [column + 0.5, 32 - (row + 0.5)]
        counts["located_actions" if x_y else "unresolved_actions"] += 1
        write(
            "action", card=action.card, hand_slot=action.slot,
            detected_frame=action.frame_idx, previous_frame=(
                action.frame_idx - 1 if action.frame_idx > 0 else None
            ),
            resolved_frame=resolved_at, source_tile=action.tile, arena_xy=x_y,
            status="detected_tile" if x_y else "unresolved_tile", end_of_video=end_of_video,
        )

    write("metadata", balance_version=balance_version, video_fps=fps, stride=stride,
          arena_frame="x right, y up, observed player at bottom")
    for index, frame in enumerate(frames):
        state, actions, reward = perceiver.step(frame)
        if state.frame_idx != index:
            raise ValueError(f"ClashVision returned frame {state.frame_idx}, expected {index}")
        observation = asdict(state)
        for unit in observation.get("units", []):
            # Ultralytics boxes and projected tiles can contain NumPy scalars.
            unit["xyxy"] = [float(value) for value in unit["xyxy"]]
            unit["tile"] = [float(value) for value in unit["tile"]]
        write("frame", frame=index, video_frame=index * stride,
              video_seconds=index * stride / fps, state=observation, detector_reward=reward)
        counts["frames"] += 1
        for action in actions:
            write_action(action, index)
    if not counts["frames"]:
        raise ValueError("Video contained no readable frames.")
    for action, _ in perceiver.actions.pending:
        write_action(action, None, end_of_video=True)
    write("summary", **counts)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--clashvision", required=True, type=Path, help="Path to the ClashVision checkout")
    parser.add_argument("--match-id", required=True)
    parser.add_argument("--balance-version", required=True)
    parser.add_argument("--config", type=Path, help="ClashVision camera calibration YAML")
    parser.add_argument("--weights", nargs="+", type=Path, help="YOLO detector checkpoints")
    parser.add_argument("--cards", type=Path, help="Card classifier checkpoint or template folder")
    parser.add_argument("--ocr", action="store_true")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--stride", type=int, default=1)
    args = parser.parse_args()
    if not args.video.is_file() or not (args.clashvision / "clashcv" / "cli.py").is_file():
        parser.error("expected an existing video file and a ClashVision checkout")
    if args.video.resolve() == args.output.resolve():
        parser.error("the output path must differ from the input video")
    if args.stride < 1:
        parser.error("--stride must be positive")
    sys.path.insert(0, str(args.clashvision.resolve()))
    import cv2
    from clashcv.capture import VideoSource
    from clashcv.cli import _perceiver
    from clashcv.config import ScreenConfig

    capture = cv2.VideoCapture(str(args.video))
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
    finally:
        capture.release()
    cfg = ScreenConfig.load(args.config)
    if tuple(cfg.grid_size) != (18, 32):
        parser.error("the training integration requires an 18-by-32 ClashVision grid")
    perceiver = _perceiver(args, cfg)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile("w", encoding="utf-8", dir=args.output.parent, delete=False) as out:
            temporary = Path(out.name)
            counts = export_records(
                VideoSource(str(args.video), args.stride), perceiver, out,
                match_id=args.match_id, balance_version=args.balance_version, fps=fps, stride=args.stride,
            )
        temporary.replace(args.output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    print(f"Wrote {counts['frames']} frames, {counts['located_actions']} located actions, "
          f"and {counts['unresolved_actions']} unresolved actions to {args.output}")


if __name__ == "__main__":
    main()
