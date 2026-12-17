"""Settings for Part IV. Group settings stay in ``crypto424/config.py`` (unchanged); shared
definitions are imported from there so Part IV labels people the same way as Parts I and III."""
from ..config import (AUTH, BOTS, CALM16, DIMS, EXIST_GAP, EXIST17_BEFORE, FIRST_MONTH,  # noqa: F401
                      LAST_MONTH, MIN_SCORED_COMMENTS, OUT, PEAK17, PRIOR, REPO, SEED,
                      SOCIAL_DIM_DIR, STEP5_WINDOWS, SUBS, SUBS_ALL, TEST_WINDOWS, WINDOW_LEN)
from ..interests.settings import CLUSTERS_FILE, CRYPTO_CLUSTER, MAX_MONTHLY  # noqa: F401

# --- Labels (group definitions; see DEFINITION_ALIGNMENT.md) ----------------------------
# Each active author in month t is one of:
#   newcomer       first month in the tracked subreddits is t                     (Activity.newcomers)
#   recent joiner  first month is 1 to EXIST_GAP (12) months before t             (neither group in Part I)
#   stayer         existing user (first month more than 12 months before t) who commented in
#                  any of the PRIOR (6) months before t                           (placebo.split_existing)
#   returner       existing user with no comments in those 6 months               (placebo.split_existing)
# Pre-2015 authors (seen.pkl) without an exact first month get 2014-12, as in cohorts.first_month_all.
STATUSES = ["newcomer", "recent joiner", "returner", "stayer"]
SERIES_START = "2016-01"     # from here every pre-2015 author is unambiguously an existing user

# --- Peak windows (WINDOW_LEN = 3 months, as in Part I's placebo tests) -------------------
WINDOWS = {"2017 peak (Nov 17–Jan 18)": "2017-11",
           "2021 run-up peak (Feb–Apr 21)": "2021-02",
           "2021 peak (Sep–Nov 21)": "2021-09"}
FOLLOW_MONTHS = 18           # calendar months followed after each window

# --- Entry point ------------------------------------------------------------------------
ENTRY_START = "2015-07"      # newcomers from here on (pre-2015 authors are never newcomers)
ENTRY_HORIZONS = [1, 3, 6, 12]
ENTRY_REF = "bitcoin"        # reference entry subreddit
ENTRY_MIN_N = 200            # entry subreddits with fewer newcomers are left out of the regressions
ERAS = {"calm 2016 (Jun–Aug)": ("2016-06", "2016-08"),
        "peak 2017 (Nov–Jan)": ("2017-11", "2018-01"),
        "run-up 2021 (Jan–May)": ("2021-01", "2021-05")}

# --- Step 5 split (as in Part III) ------------------------------------------------------
STEP5_ANCHOR = "2017-12"     # Step 5 existing users were sampled among people active in Dec 2017

# --- Origins and destinations (Step 5 sample) -------------------------------------------
ORIGIN_WINDOWS = {"peak_new": ("2017-08", "2017-10"), "existing": ("2017-08", "2017-10"),
                  "calm_new": ("2016-03", "2016-05")}
DEST_PRE, DEST_POST = ("2016-03", "2016-05"), ("2017-08", "2017-10")
OLD_SHARE = 0.5              # a leaver "went back" if this share of later comments is in pre-entry subs
MIN_USERS_CLUSTER, MIN_USERS_SUB = 40, 60

# --- Decomposition ----------------------------------------------------------------------
PERIODS = {"2017 run-up\nApr 17–Jan 18": ("2017-04", "2018-01"),
           "2018 crash\nFeb–Dec 18": ("2018-02", "2018-12"),
           "2021 run-up\nOct 20–May 21": ("2020-10", "2021-05"),
           "Late 2021\nJun–Nov 21": ("2021-06", "2021-11"),
           "2022 crash\nDec 21–Aug 22": ("2021-12", "2022-08")}

# --- Optional Reddit-wide scan (Part IV-B) ----------------------------------------------
BASE_MOD = 200               # baseline = md5_number(author) % 200 == 0, the same people every month
SCAN_DIR = f"{OUT}/bubbles_scan/reddit_hist"         # one file per month: author, sub, n, base
SUMS_DIR = f"{OUT}/bubbles_scan/profile_sums"        # per-author monthly score sums
UNIVERSE_FILE = f"{OUT}/bubbles_scan/crypto_universe.parquet"
SCAN_MONTHS = ("2016-01", "2022-08")
PROFILE_WINDOW = 3           # months of non-crypto activity behind each monthly profile
MEME = ("wallstreetbets", "superstonk", "gme", "amcstock", "stocks", "options", "pennystocks",
        "gme_meltdown", "investing")
SAVE_DIR = f"{OUT}/bubbles"  # recomputed tables are written here (never into the package)
