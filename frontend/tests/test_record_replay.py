"""Checks the replays recorded from the real WarehouseEnv (#15).

Run from the repository root: python -m pytest frontend/tests
"""

import json
import sys
from pathlib import Path

import pytest

FRONTEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FRONTEND / "tools"))

from record_replay import record_default, record_demo  # noqa: E402
from validate_frames import validate_replay  # noqa: E402


def load(name):
    return json.loads((FRONTEND / "fixtures" / name).read_text())


@pytest.mark.parametrize("record, fixture", [
    (record_demo, "replay_env_demo.json"),
    (lambda: record_default(robots=4), "replay_env_default.json"),
])
def test_bundled_env_replay_is_reproducible(record, fixture):
    frames = record()
    assert validate_replay(frames) == []
    assert record() == frames
    assert load(fixture) == frames, f"{fixture} is stale; run record_replay.py again"


@pytest.mark.parametrize("max_steps, fixture", [(40, "replay_demo.json"), (8, "replay_truncated.json")])
def test_env_matches_the_mock_frame_by_frame(max_steps, fixture):
    assert record_demo(max_steps=max_steps) == load(fixture)


@pytest.mark.parametrize("robots", [3, 4, 5])
def test_default_layout_ends_with_every_robot_at_its_goal(robots):
    frames = record_default(robots=robots)
    assert validate_replay(frames) == []
    assert frames[-1]["episode_status"] == "terminated"
