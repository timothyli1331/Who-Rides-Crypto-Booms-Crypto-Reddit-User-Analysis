"""Project-wide settings. Edit here, not in the notebook.

OUT defaults to the shared Drive folder; override with the CRYPTO424_OUT environment variable
(e.g. on Adroit) before importing anything else.
"""
import os

# --- Paths ----------------------------------------------------------------------------
OUT = os.environ.get("CRYPTO424_OUT", "/content/drive/MyDrive/crypto_feas")
AUTH = f"{OUT}/authors"                     # per-month (author, sub, n) files, 2015-01 onward
STEP5 = f"{OUT}/step5"                      # per-month histories of the sampled users
FIG = f"{OUT}/figures"
SOCIAL_DIM_DIR = os.environ.get("CRYPTO424_SOCIAL_DIM",
                                "/content/drive/MyDrive/social-dimensions/data")
DUCK_TMP = "/content/duck_tmp"

# --- Source data ----------------------------------------------------------------------
REPO = "open-index/arctic"                  # Arctic Shift mirror; confirm on the dataset card; mirrors move
FIRST_MONTH, LAST_MONTH = "2015-01", "2022-08"
BOTS = ["[deleted]", "AutoModerator"]

# --- Subreddits -----------------------------------------------------------------------
# 10 major crypto subreddits
# 10 tracked subreddits (define newcomers)
SUBS = ["cryptocurrency", "bitcoin", "ethereum", "btc", "ethtrader", "dogecoin",
        "cryptomarkets", "cryptomoonshots", "satoshistreetbets", "altcoin"]

# List of 122 bitcoin subreddits, used when excluding subreddits + later sentiment analysis
# from Papadamou et al. (2023), plus two tracked subs not on the paper
# 122 subreddits from Papadamou et al. (2023) + the two tracked subs not on their list
SUBS_ALL = sorted({s.lower() for s in """
CryptoCurrency Bitcoin dogecoin ethtrader NFTsMarketplace btc SafeMoon SHIBArmy opensea BitcoinMarkets
ethereum Buttcoin cardano Crypto_com NFT ethfinance SatoshiStreetBets CoinBase EtherMining loopringorg
Monero binance CryptoMarkets litecoin Ripple NFTgiveaway Vechain CryptoMars BitcoinBeginners NiceHash
AllCryptoBets banano NFTExchange Shibainucoin CryptoCurrencies HeliumNetwork ledgerwallet gpumining
LitecoinMarkets Stellar XRP algorand BitcoinCA kucoin CryptoMoon solana BSCMoonShots chia coinmarketbag
CelsiusNetwork AMPToken Tronix SaitamaInu_Official shib dogelon nanotrade BitcoinMining terraluna tezos
AlgorandOfficial defi harmony_one AxieInfinity pancakeswap CryptoToFuture Ravencoin Bitcoincash hoge
MoneroMining cosmosnetwork Nexo 0xPolygon BSCcryptoListings Metamask cryptocurrencymemes xmrtrader TREZOR
ethdev cro bitcoincashSV evergrowcoin BABYDOGEARMY JasmyToken HEXcrypto cryptomining decentraland
Invest_Voyager SHIBADULTS Hedera CryptoTechnology hashgraph FantomFoundation WallStreetBetsCrypto UniSwap
ExodusWallet bsv SafeMoonInvesting yieldly OsmosisLab Avax MMFinance polygonnetwork DogeBONK VVSFinance
CoinMarketCap Pulsechain NervosNetwork catgirlcoin BobcatMiner300 lightningnetwork dogecoindev hut8
monerosupport CosmosAirdrops Verasity QuantNetwork Shibnobi strongblock olympusdao KumaInu Sologenic
CardanoTrading cryptomoonshots altcoin
""".split()})
assert len(SUBS_ALL) == 124
SUBS_OTHER = sorted(set(SUBS_ALL) - set(SUBS))     # 114 crypto subs outside the tracked 10
SKEPTIC = {"buttcoin"}                              # mocks crypto; not "joining"

# --- Social dimensions ----------------------------------------------------------------
DIMS = ["age", "gender", "partisan", "affluence", "edginess"]
MIN_SCORED_COMMENTS = 5

# --- 2017 cohorts (first analysis) ----------------------------------------------------
PEAK17 = ["2017-11", "2017-12", "2018-01"]
CALM16 = ["2016-06", "2016-07", "2016-08"]
EXIST17_BEFORE = "2016-12"                  # existing users: first comment before this month
STEP5_N = 5000                              # users sampled per group
STEP5_MONTHS = ["2016/03", "2016/04", "2016/05", "2017/08", "2017/09", "2017/10"]
STEP5_WINDOWS = {"calm_new": ["2016/03", "2016/04", "2016/05"],   # each group's pre-entry window
                 "peak_new": ["2017/08", "2017/09", "2017/10"],
                 "existing": ["2017/08", "2017/09", "2017/10"]}

# --- 2021 bubble ----------------------------------------------------------------------
BUBBLE21 = [f"2020-{m}" for m in ("11", "12")] + [f"2021-{m:02d}" for m in range(1, 12)]
CALM19 = ["2019-09", "2019-10", "2019-11"]
HORIZONS21 = [1, 3, 6, 9]

# --- Placebo windows / general --------------------------------------------------------
HORIZONS = [1, 3, 6, 12]                    # same scales as the 2017 retention analysis
WINDOW_LEN = 3
EXIST_GAP = 12                              # months between first comment and window start
PRIOR = 6                                   # months before the window used to tell stayers from returners
MIN_COHORT = 200                            # windows need at least this many newcomers and existing users
TEST_WINDOWS = {"2017 peak (Nov 17–Jan 18)": "2017-11",     # window start month
                "2021 peak (Sep–Nov 21)":    "2021-09"}
# Months treated as bubble periods: placebo windows must not touch them
BUBBLE_PERIODS = [("2017-06", "2018-02"), ("2020-11", "2021-11")]

# --- Causal models --------------------------------------------------------------------
H_LIST = [3, 6]
SAMPLE_PER_MONTH = 3000
SEED = 0
COVARS = "log_comments + n_subs + C(entry_sub) + bs(t, df=4) + C(cal_month)"
COVARS_PRE = "bs(t, df=4) + C(cal_month)"   # pre-treatment only
