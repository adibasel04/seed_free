
"""
Project configuration.

Seed-Free Graph De-anonymization
"""

from pathlib import Path


# ============================================================
# PROJECT DIRECTORIES
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent

DATA_DIR = PROJECT_DIR

TRAIN_DIR = DATA_DIR / "train"
VAL_DIR = DATA_DIR / "val"
TEST_DIR = DATA_DIR / "test"

OUTPUT_DIR = PROJECT_DIR / "results"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# DATASET CONFIGURATION
# ============================================================

# Available dataset splits
DATA_SPLITS = ("train", "val", "test")

# Graph families
GRAPH_FAMILIES = (
    "erdos_renyi",
    "preferential_attachment",
    "stochastic_block",
)

# Graph difficulty levels
DIFFICULTIES = (
    "easy",
    "medium",
    "hard",
)


# ============================================================
# GRAPH FILES
# ============================================================

EDGES_A_FILE = "edges_a.csv"
EDGES_B_FILE = "edges_b.csv"

NODES_A_FILE = "nodes_a.csv"
NODES_B_FILE = "nodes_b.csv"

GROUND_TRUTH_FILE = "ground_truth.csv"
METADATA_FILE = "metadata.json"


# ============================================================
# SEED CONFIGURATION
# ============================================================

SEED_TYPES = ("random", "degree")

SEED_LEVELS = ("01", "05", "10")

def seed_filename(seed_type, seed_level):
    """Return the filename for a seed configuration."""

    if seed_type not in SEED_TYPES:
        raise ValueError(f"Unknown seed type: {seed_type}")

    if seed_level not in SEED_LEVELS:
        raise ValueError(f"Unknown seed level: {seed_level}")

    return f"seeds_{seed_type}_{seed_level}.csv"


# ============================================================
# EXPERIMENT CONFIGURATION
# ============================================================

RANDOM_SEED = 42

DEFAULT_JOBS = 1

# Output configuration
SAVE_PREDICTIONS = True
SAVE_METRICS = True

# Evaluation metrics
EVALUATION_METRICS = (
    "accuracy",
    "precision",
    "recall",
    "f1",
)


# ============================================================
# VALIDATION
# ============================================================

def get_split_dir(split):
    """Get the directory for a dataset split."""

    split_dirs = {
        "train": TRAIN_DIR,
        "val": VAL_DIR,
        "test": TEST_DIR,
    }

    if split not in split_dirs:
        raise ValueError(f"Unknown dataset split: {split}")

    path = split_dirs[split]

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset directory does not exist: {path}"
        )

    return path


def get_output_dir(experiment_name):
    """Create and return an experiment output directory."""

    path = OUTPUT_DIR / experiment_name
    path.mkdir(parents=True, exist_ok=True)

    return path
