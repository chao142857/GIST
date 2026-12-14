"""Task constants and local paths. No simulator assets are downloaded."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FACTORY = Path(os.environ.get("FACTORY_DIR", ROOT / "assets/Factory")).expanduser()
SLIM_ASSETS = ROOT / "assets/collision"
TRAIN_SIZE = 4_000_000
TIERS = ("Engaged", "Near-Mouth", "Free-Space")
EPISODE_STEPS = 250
PHYSICS_DT = .005
CONTROL_DECIMATION = 8
HOLDOUT_SIZE = 3456
TRAIN_SEED = 20261127
HOLDOUT_SEED = 20269997
SUBPOOL_SEED = 20265551
POSITION_ITERATIONS = 64
SLIM_CAPS = {
    "gpu_max_rigid_contact_count": 2**22,
    "gpu_max_rigid_patch_count": 2**22,
    "gpu_collision_stack_size": 15 * 256 * 1024 * 1024,
}
