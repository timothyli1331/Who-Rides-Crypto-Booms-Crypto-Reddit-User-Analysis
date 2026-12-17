"""Shared support for the original aggregate/cohort analyses."""
import os,glob,pickle
from pathlib import Path
import numpy as np
import pandas as pd
from .project_paths import LEGACY_DIR,SOCIAL_DIMENSIONS_DIR,REPORTS_DIR
from .project_constants import SUBS,SUBS_ALL,BOTS,REPO
from .subreddit_selection import study_cache_root
LEGACY_DIR=study_cache_root(LEGACY_DIR)

def require_files(paths):
    missing=[str(p) for p in paths if not Path(p).exists()]
    if missing:
        raise FileNotFoundError('Missing legacy inputs: '+', '.join(missing)+'. Set CRYPTO_FEAS_DIR to the existing crypto_feas folder or copy the saved inputs into data/legacy_crypto_feas. See README.txt.')

def load_first_months():
    p=LEGACY_DIR/'first_month_2015_2018.parquet';require_files([p])
    f=pd.read_parquet(p)
    return f['first_month']

def load_activity():
    paths=[p for p in sorted((LEGACY_DIR/'authors').glob('*.parquet')) if p.stem[:7]<='2019-12']
    if not paths:require_files([LEGACY_DIR/'authors/2017-12.parquet'])
    return pd.concat(pd.read_parquet(p,columns=['author']).assign(month=p.stem[:7]) for p in paths).drop_duplicates()

def make_hf_connection(memory='2GB',threads=2):
    import duckdb
    from huggingface_hub import HfFileSystem
    c=duckdb.connect();c.execute("SET memory_limit='"+memory+"'");c.execute(f'SET threads={int(threads)}')
    c.register_filesystem(HfFileSystem(token=os.environ.get('HF_TOKEN') or None))
    return c

# Reuse the group's figure settings and helpers instead of a parallel copy.
from .. import plots as group_plots
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
FIG=REPORTS_DIR/'legacy'
COL,INK,MUTED,GRID=group_plots.COL,group_plots.INK,group_plots.MUTED,group_plots.GRID
LAB,ORDER,DIMS,DLAB=group_plots.LAB,group_plots.ORDER,group_plots.DIMS,group_plots.DLAB
PEAK,CALM=group_plots.PEAK,group_plots.CALM

def shade_windows(ax,label=True):
    return group_plots.shade_windows(ax,label=label)

def save(fig,name):
    return group_plots.save(fig,name,fig_dir=FIG)

def configure_figures(directory):
    global FIG
    FIG=Path(directory)
    group_plots.setup(fig_dir=FIG)
    names=['COL','INK','MUTED','GRID','LAB','ORDER','DIMS','DLAB','PEAK','CALM','shade_windows','save','plt','mdates']
    return {name:globals()[name] for name in names}
