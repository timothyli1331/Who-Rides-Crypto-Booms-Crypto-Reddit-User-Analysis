"""Reuse the group's Step 6 implementation rather than maintain a second copy.

Use ``configure(network=False, ...)`` for cached inputs and ``run()`` to explicitly
execute the screen. Nothing is configured, downloaded or calculated on import.
The original notebook-global S6_* interface is preserved in source_archive.zip;
active code uses the group's configure/run interface.
"""
from ..prices import (S, COINS, Unavailable, configure, run, fetch_bytes, as_table,
                      mentions, clean_prices, from_yahoo, from_coingecko,
                      daily_check, list_archives, archive_period, first_candle,
                      binance_check, feasibility)

# Function aliases for historical callers that do not depend on notebook globals.
S6Unavailable = Unavailable
s6_bytes = fetch_bytes
s6_table = as_table
s6_mentions = mentions
s6_clean_prices = clean_prices
s6_yahoo = from_yahoo
s6_gecko = from_coingecko
s6_daily_check = daily_check
s6_list_archives = list_archives
s6_archive_period = archive_period
s6_first_candle = first_candle
s6_binance_check = binance_check


def s6_feasibility(*args, **kwargs):
    """Legacy global-state calculation now requires the group's explicit inputs."""
    if not args and not kwargs:
        raise ValueError('Use crypto424.prices.configure(...) and prices.run(), or pass '
                         'the six explicit inputs to prices.feasibility(...). '
                         'Historical S6_* notebook globals are not recomputed on import.')
    return feasibility(*args, **kwargs)
