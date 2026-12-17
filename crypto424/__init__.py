"""COS 424: Who Rode the Reddit Crypto Boom? Analysis package.

Modules
-------
config     paths, subreddit lists, windows and analysis settings
timeutil   month helpers (shift, months)
fetch      Hugging Face / DuckDB downloads (author files, sample histories, subreddit counts)
cohorts    first month per author and the monthly activity index
retention  raw and calendar-matched retention
placebo    placebo-window tests (newcomers, stayers, returners)
social     Waller & Anderson social-dimension scoring of users
causal     newcomer table, logistic models M0-M2, g-computation
plots      figure style and all figures (incl. the DAG)
prices     Step 6 price-data feasibility check (Yahoo, CoinGecko, Binance)
"""
