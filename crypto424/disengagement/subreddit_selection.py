"""Keep results for different tracked-community definitions in separate caches."""
from pathlib import Path
import hashlib
import json
from .project_constants import SUBS, TRACKED_SELECTION


def study_cache_root(base):
    base=Path(base)
    if TRACKED_SELECTION is None:return base
    key=hashlib.sha256(json.dumps({'subs':sorted(SUBS),
        'start':TRACKED_SELECTION['start_inclusive'],
        'stop':TRACKED_SELECTION['stop_exclusive'],
        'metric':TRACKED_SELECTION['metric']},sort_keys=True).encode()).hexdigest()[:12]
    name='historical_top10_'+key
    if base.name==name:return base
    return base/'universes'/name
