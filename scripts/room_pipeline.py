"""Pipeline status for the full-scene refinement run."""

from pipeline_state import PIPELINE, update, write_status

ROOM = PIPELINE / "room"
STAGES = ("frames", "cameras", "depth", "refine", "export")


def start():
    write_status({"stages": {key: {"state": "pending"} for key in STAGES}}, ROOM)


def publish(stage, state, detail, **kwargs):
    update(stage, state, detail, directory=ROOM, stages=STAGES, **kwargs)
