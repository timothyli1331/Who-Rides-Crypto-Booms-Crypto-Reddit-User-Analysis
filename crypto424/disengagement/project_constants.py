"""Shared group settings for active analyses; historical rankings are provenance.

The frozen numeric bundle retains its original definitions. Newly generated group
features use crypto424.config rather than silently selecting another tracked ten.
"""
from .. import config as C
SUBS = list(C.SUBS)
SUBS_ALL = list(C.SUBS_ALL)
BOTS = list(C.BOTS)
REPO = C.REPO
LEGACY_TRACKED_SUBS = list(C.SUBS)
REFERENCE_CRYPTO_SUBS = list(C.SUBS_ALL)
# None tells legacy group-cache helpers to use the group's existing OUT directly.
TRACKED_SELECTION = None
