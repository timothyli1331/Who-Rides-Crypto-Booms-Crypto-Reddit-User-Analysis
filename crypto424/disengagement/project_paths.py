"""Drive-compatible paths for optional raw-data workflows.

Set CRYPTO424_DISENGAGEMENT_ROOT before importing these modules. This workspace
uses the old data/{departure,causal,price_checks} layout, but no Mac symlinks.
Saved presentation artifacts are bundled separately and need no raw workspace.
"""
from pathlib import Path
import os
PACKAGE_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = Path(os.environ.get('CRYPTO424_DISENGAGEMENT_ROOT',
                                  str(PACKAGE_ROOT/'disengagement_workspace'))).expanduser()
DATA_DIR = PROJECT_ROOT/'data'
DEPARTURE_DATA = DATA_DIR/'departure'
CAUSAL_DATA = DATA_DIR/'causal'
REPORTS_DIR = PROJECT_ROOT/'reports'
LEGACY_DIR = Path(os.environ.get('CRYPTO_FEAS_DIR',
                                os.environ.get('CRYPTO424_OUT', '/content/drive/MyDrive/crypto_feas'))).expanduser()
SOCIAL_DIMENSIONS_DIR = Path(os.environ.get('SOCIAL_DIMENSIONS_DIR',
                               os.environ.get('CRYPTO424_SOCIAL_DIM', '/content/drive/MyDrive/social-dimensions/data'))).expanduser()
