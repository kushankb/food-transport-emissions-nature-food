"""
Central path configuration — edit this file once, before running anything.

Every script in this repository resolves its inputs and outputs through the
constants below. No other file contains an absolute path.

Three of the input datasets are not redistributable and must be obtained from
their custodians (see data/README.md). The repository ships the DERIVED
results in `data/processed/`, which is sufficient to regenerate every figure in
the paper without those raw inputs.
"""
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

# --- derived results shipped with this repository; figures read from here ---
PROCESSED_DIR = REPO_ROOT / 'data' / 'processed'
FIGURE_DIR = REPO_ROOT / 'figures' / 'output'
OUTPUT_DIR = REPO_ROOT / 'outputs'

# --- raw inputs: required ONLY to re-run the pipeline from scratch ---
KASTNER_DIR = Path(os.environ.get('KASTNER_DIR', REPO_ROOT / 'data' / 'Kastner_2010_2020'))
KASTNER_RDS = KASTNER_DIR / 'production_consumption_data_2010-2024.rds'
KASTNER_METADATA = KASTNER_DIR / 'metadata_level1_tracing.xlsx'
TRANSPORT_COST_DIR = Path(os.environ.get(
    'TRANSPORT_COST_DIR', REPO_ROOT / 'data' / 'raw' / 'Hinterland_transport' / 'Transport_cost'))
SUPPLY_DIR = Path(os.environ.get('SUPPLY_DIR', REPO_ROOT / 'data' / 'raw' / 'Supply_allocated'))
BACI_DIR = Path(os.environ.get('BACI_DIR', REPO_ROOT / 'data' / 'raw' / 'Modal_split_bilateral'))

ITEM_CLASSIFICATION = REPO_ROOT / 'data' / 'kastner_item_classification.csv'
TRADE_TRANSPORT_LOOKUP = REPO_ROOT / 'data' / 'trade_to_transport_lookup.csv'


def require(path, what):
    """Fail with an actionable message rather than a bare FileNotFoundError."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(
            f'{what} not found at {p}\n'
            f'  Not redistributable; obtain from its custodian (data/README.md),\n'
            f'  then set its location in scripts/config.py.\n'
            f'  To reproduce the FIGURES only you do not need this file.')
    return p
