"""Settings for Part III. Group settings stay in ``crypto424/config.py`` (unchanged)."""
from ..config import CALM16, OUT, PEAK17, PRIOR, SEED, STEP5_WINDOWS, SUBS_ALL  # noqa: F401

# --- Inputs on Drive (crypto_feas) ------------------------------------------------------
# Topic clusters: 60 clusters of the Waller & Anderson map of 10,006 subreddits
# (Eric's clustering). The "Other crypto" cluster is treated as crypto, not as an interest.
CLUSTERS_FILE = f"{OUT}/community_clusters.parquet"
CRYPTO_CLUSTER = "Other crypto"
SEG_OUT = f"{OUT}/heidi_segments"                 # recomputed segment tables go here
PANEL_DIR = f"{OUT}/heidi_scan/extracts_b50"      # panel months: YYYY-MM_base.parquet
JOIN_OUT = f"{OUT}/heidi_scan/join_results_b50"   # recomputed joining tables go here

# --- Who stays --------------------------------------------------------------------------
ANCHOR_EXIST = "2017-12"        # existing users are anchored on Dec 2017 (inside the peak)
RETAIN_WIN = (4, 6)             # retained = active at least once in months 4-6 after the anchor
MAX_MONTHLY = 3000              # more comments than this in one month = bot
MIN_CLUSTERED = 5               # comments in clustered subreddits needed for an interest profile
K_RANGE = range(3, 10)          # numbers of segments scored for stability
K_PICK = (4, 8)                 # choose the most stable k in this range
K_BOOT = 20                     # bootstrap refits per k
BOOT = 1000                     # bootstrap resamples for confidence intervals
DIFFUSE = 0.15                  # top cluster below this share -> broad segment name
BROAD_NAME = "Broad hobbies & gaming"
NAME_MAP = {"Personal finance & investing": "Personal finance", "US sports": "US sports",
            "Competitive shooters & streaming": "Competitive shooters",
            "AskReddit & Q&A": "Front page & AskReddit", "US news & politics": "News & politics",
            "Drugs & cannabis": "Drugs & cannabis"}
ROLES = ["Peak newcomers", "Calm newcomers", "Stayers", "Returners"]
LIGHT, NO_COMMENTS = "Light history (1–4)", "No Reddit comments"

# --- Who joins --------------------------------------------------------------------------
PANEL_MOD = 50                  # panel = md5_number(author) % 50 == 0: the same 1 in 50 commenters each month
COHORTS = {   # interests from the profile months; joined = first tracked-sub comment in the outcome window
    "2016 calm":   {"profile": ["2016-03", "2016-04", "2016-05"], "outcome": ("2016-06", "2017-02"), "peak": None},
    "2017 run-up": {"profile": ["2017-03", "2017-04", "2017-05"], "outcome": ("2017-06", "2018-02"),
                    "peak": ("2017-11", "2018-01")},
    "2019 calm":   {"profile": ["2019-06", "2019-07", "2019-08"], "outcome": ("2019-09", "2020-05"), "peak": None},
    "2021 run-up": {"profile": ["2020-08", "2020-09", "2020-10"], "outcome": ("2020-11", "2021-07"),
                    "peak": ("2021-02", "2021-05")},
}
TRAIN = "2017 run-up"           # joining models are fit here and applied unchanged to the other periods
PAIRS = {"2017 run-up vs 2016 calm": ("2017 run-up", "2016 calm"),
         "2021 run-up vs 2019 calm": ("2021 run-up", "2019 calm")}
LIGHT_JOIN = "Light history (<5)"
JOIN_BOOT = 500                 # bootstrap resamples for AUC intervals
GAIN_MAX_NEG = 25000            # non-joiners kept per period in the gain test (AUC is unchanged by thinning)
