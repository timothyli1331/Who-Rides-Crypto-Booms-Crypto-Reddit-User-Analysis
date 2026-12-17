"""Month helpers. Months are 'YYYY-MM' strings throughout."""
import pandas as pd

from .config import BUBBLE_PERIODS


def shift(month, k):
    """Month k months after `month` (k may be negative)."""
    return (pd.Period(month, "M") + k).strftime("%Y-%m")


def months(a, b):
    """All months from a to b inclusive."""
    return pd.period_range(a, b, freq="M").strftime("%Y-%m").tolist()


def bubble_months(periods=BUBBLE_PERIODS):
    return {m for a, b in periods for m in months(a, b)}


BUBBLE_MONTHS = bubble_months()


def slash(m):
    """'2017-08' -> '2017/08' (the Hugging Face folder format)."""
    return m.replace("-", "/")


def dash(m):
    return m.replace("/", "-")
