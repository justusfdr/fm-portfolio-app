"""The onboarding tour: its files exist and every step points at a part of the page that has that key."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_tour_files_exist_and_hold_no_closing_script_tag():
    for name in ("tour.js", "tour.css"):
        text = (ROOT / "tour" / name).read_text(encoding="utf-8")
        assert text.strip()
        assert "</script" not in text.lower()          # the engine is inlined into a script element


def test_every_tour_step_targets_a_keyed_part_of_the_page():
    source = (ROOT / "app.py").read_text(encoding="utf-8")
    targets = re.findall(r'"target": "\.st-key-([\w-]+)"', source)
    assert len(targets) >= 6
    for key in targets:
        assert f'key="{key}"' in source or f'"{key}"' in source.split("TOUR_STEPS")[0], key
