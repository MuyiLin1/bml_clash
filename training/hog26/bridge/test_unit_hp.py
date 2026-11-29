"""Test unit_hp.py on drawn images: units with health bars at known fill levels.

Checks that each bar is matched to the right unit (closest one below it, same side), that the fill is
measured correctly for our blue and their red bars, that a level badge is skipped, and that units with
no bar are left out. It does not prove the colours match the real game: that needs real screenshots.

usage: python test_unit_hp.py [--save]   (--save writes the drawn image to test_unit_hp.png)
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace as U

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from unit_hp import unit_hp  # noqa: E402

BLUE, RED, EMPTY, GRASS, BODY, BADGE = (230, 120, 30), (40, 40, 220), (35, 35, 35), (60, 150, 70), (140, 140, 140), (60, 60, 200)


def draw_unit(img, x, y, w=50, h=60):
    cv2.rectangle(img, (x, y), (x + w, y + h), BODY, -1)
    return (x, y, x + w, y + h)


def draw_bar(img, x, y, fill, colour, w=60, h=8, badge=False):
    x0 = x
    if badge:                                               # level badge, red-ish like an enemy's
        cv2.rectangle(img, (x, y), (x + h, y + h), BADGE, -1)
        x0 = x + h
    cv2.rectangle(img, (x0, y), (x + w, y + h), EMPTY, -1)
    cv2.rectangle(img, (x0, y), (x0 + int(round((x + w - x0) * fill)) - 1, y + h), colour, -1)
    return (x, y, x + w, y + h)


def main():
    img = np.full((800, 600, 3), GRASS, np.uint8)
    units = [
        U(cls="knight", side=0, track_id=1, xyxy=draw_unit(img, 100, 500)),
        U(cls="hog-rider", side=1, track_id=2, xyxy=draw_unit(img, 300, 200)),
        U(cls="musketeer", side=1, track_id=3, xyxy=draw_unit(img, 450, 200)),
        U(cls="valkyrie", side=0, track_id=4, xyxy=draw_unit(img, 100, 300)),       # no bar: full health
        U(cls="skeleton", side=0, track_id=5, xyxy=draw_unit(img, 260, 520, 30, 35)),
        U(cls="mini-pekka", side=1, track_id=6, xyxy=draw_unit(img, 230, 600)),     # near our skeleton's bar
    ]
    units += [
        U(cls="bar", side=0, track_id=-1, xyxy=draw_bar(img, 95, 488, 0.60, BLUE)),
        U(cls="bar", side=1, track_id=-1, xyxy=draw_bar(img, 295, 188, 0.25, RED)),
        U(cls="bar-level", side=1, track_id=-1, xyxy=draw_bar(img, 440, 188, 0.80, RED, w=70, badge=True)),
        U(cls="bar", side=0, track_id=-1, xyxy=draw_bar(img, 245, 510, 0.40, BLUE, w=60)),
    ]
    got = unit_hp(img, units)
    want = {1: 0.60, 2: 0.25, 3: 0.80, 5: 0.40}
    ok = set(got) == set(want) and all(abs(got[k] - v) <= 0.05 for k, v in want.items())
    for tid in sorted(set(got) | set(want)):
        print(f"  unit {tid}: expected {want.get(tid)}, read {None if tid not in got else round(got[tid], 3)}")
    print("PASS" if ok else "FAIL")
    if "--save" in sys.argv:                                # look at the drawn test image
        cv2.imwrite("test_unit_hp.png", img)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
