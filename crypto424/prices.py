"""Step 6: can coin prices and coin mentions be lined up? A feasibility check across
Yahoo Finance (yfinance), CoinGecko and Binance's public kline archives.

Usage
-----
    from crypto424 import prices
    prices.configure(output=f"{OUT}/step6_price_check", mentions=coin_mentions_daily)
    out = prices.run()          # dict of all tables + the decision

Settings live in the module-level `S` dict; `configure(**kw)` updates them and recomputes
the study calendar. API keys are read from the COINGECKO_API_KEY environment variable and
are never written to disk.
"""
import hashlib
import io
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import warnings
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import yfinance as yf
except ImportError:
    yf = None  # CoinGecko and cached prices remain available.

COINS = pd.DataFrame([
    ('BTC', 'BTC-USD', 'bitcoin', 'BTCUSDT', r'bitcoin|\$?btc'),
    ('ETH', 'ETH-USD', 'ethereum', 'ETHUSDT', r'ethereum|ether|\$?eth'),
    ('LTC', 'LTC-USD', 'litecoin', 'LTCUSDT', r'litecoin|\$?ltc'),
    ('XRP', 'XRP-USD', 'ripple', 'XRPUSDT', r'ripple|\$?xrp'),
    ('DOGE', 'DOGE-USD', 'dogecoin', 'DOGEUSDT', r'dogecoin|\$?doge'),
    ('ADA', None, 'cardano', 'ADAUSDT', r'cardano|\$ada'),
    ('SOL', None, 'solana', 'SOLUSDT', r'solana|\$sol'),
    ('DOT', None, 'polkadot', 'DOTUSDT', r'polkadot|\$dot'),
    ('LINK', None, 'chainlink', 'LINKUSDT', r'chainlink|\$link'),
    ('BNB', None, 'binancecoin', 'BNBUSDT', r'binance\s+coin|\$?bnb'),
], columns=['coin', 'yahoo', 'coingecko', 'binance', 'mention_pattern'])

# Run ONLY the Step 6 cells together; earlier Colab/download/model cells are unnecessary.
# Optional installation in a separate cell: %pip install -q pandas numpy yfinance
S = dict(
    network=True,             # False = cached data only; no automatic installs.
    refresh=False,            # True bypasses cache; cache otherwise expires after 24 h.
    output=Path('step6_price_check'),
    timeout=20, retries=2, cache_hours=24,
    cg_plan='demo',           # 'demo' or 'pro'; actual entitlement still governs history.
    cg_key=os.environ.get('COINGECKO_API_KEY', ''),  # Never print/store a key.
    intervals=('1m', '5m'),
    max_list_pages=50,
    sample_first_archive=True,  # Read earliest ZIP to get actual first candle, not just month.
    min_price_coverage=0.90, min_price_days=180,
    min_mentions=100, min_mention_days=30,
    min_panel_coins=3, min_common_days=180,
    # Defaults are a pilot window within the active section's data through August 2022.
    # Dates are inclusive UTC days. Set explicitly to your intended estimation window.
    start='2017-01-01', end='2022-08-31',
    coins=COINS,
    # Preferred: dated counts, one or more rows per coin/day: coin, date, mentions.
    # A path to .csv/.parquet is also accepted. Counts must be nonnegative integers.
    mentions=None,
    # Alternative: timestamped, already filtered crypto comments. Never auto-use generic df.
    comments=None,            # e.g. your_crypto_comments[['created_utc', 'body']]
    comment_date='created_utc', comment_text='body',
    comment_date_unit='s',    # None for ISO datetime strings; 'ms' for epoch milliseconds.
    # Confirm input covers the full window and absent coin-days mean zero, not missing data.
    mentions_complete=False,
    # Optional validated local daily data: {('BTC', 'yfinance'): DataFrame(date, price)}.
    # Useful offline; these are evaluated exactly like fetched prices.
    local_prices={},
)
START = END = CALENDAR = CACHE = None


class Unavailable(Exception):
    pass


def configure(**kw):
    """Update settings and recompute the calendar and cache folder."""
    global START, END, CALENDAR, CACHE
    S.update(kw)
    S['output'] = Path(S['output'])
    CACHE = S['output'] / 'cache'
    START = pd.Timestamp(S['start'], tz='UTC').normalize()
    END = pd.Timestamp(S['end'], tz='UTC').normalize()
    if START > END or END >= pd.Timestamp.now(tz='UTC').normalize():
        raise ValueError('Choose an ordered window ending before today (completed UTC days only).')
    CALENDAR = pd.date_range(START, END, freq='D')
    if S['coins'].coin.duplicated().any():
        raise ValueError('Coin symbols must be unique; verify IDs and pairs when adding coins.')
    for p in (S['output'], CACHE):
        try:
            p.mkdir(parents=True, exist_ok=True)
        except OSError:
            warnings.warn('Output/cache directory unavailable; computation will continue in memory.')


# --- HTTP with cache -------------------------------------------------------------------
def fetch_bytes(url, params=None, headers=None):
    query = urllib.parse.urlencode(params or {})
    full = url + ('?' + query if query else '')
    # Headers contain credentials and are deliberately excluded from disk and diagnostics.
    cache = CACHE / (hashlib.sha256((S['cg_plan'] + full).encode()).hexdigest() + '.bin')
    if not S['refresh'] and cache.exists() and time.time() - cache.stat().st_mtime <= S['cache_hours'] * 3600:
        return cache.read_bytes()
    if not S['network']:
        raise Unavailable('offline_cache_miss')
    request = urllib.request.Request(full, headers={'User-Agent': 'ResearchPriceCoverage/1.0', **(headers or {})})
    for attempt in range(S['retries'] + 1):
        try:
            with urllib.request.urlopen(request, timeout=S['timeout']) as response:
                payload = response.read()
            try:
                cache.write_bytes(payload)
            except OSError:
                pass
            return payload
        except urllib.error.HTTPError as exc:
            if exc.code in (429, 500, 502, 503, 504) and attempt < S['retries']:
                time.sleep(min(2 ** attempt, 4))
                continue
            raise Unavailable(f'http_{exc.code}') from None
        except (urllib.error.URLError, TimeoutError, OSError):
            if attempt < S['retries']:
                time.sleep(min(2 ** attempt, 4))
                continue
            raise Unavailable('network_error') from None


def as_table(value):
    if isinstance(value, (str, Path)):
        p = Path(value)
        return pd.read_parquet(p) if p.suffix.lower() in ('.parquet', '.pq') else pd.read_csv(p)
    return value.copy()


# --- Mentions --------------------------------------------------------------------------
def mentions():
    """Daily mentions per coin from S['mentions'] or S['comments']. Returns (table, status)."""
    coins = S['coins']
    if S['mentions'] is not None:
        table = as_table(S['mentions'])
        if not {'coin', 'date', 'mentions'} <= set(table):
            raise ValueError('Mention input requires coin, date, mentions columns.')
        table = table[['coin', 'date', 'mentions']].copy()
        table['coin'] = table.coin.astype(str).str.strip().str.upper()
        table['date'] = pd.to_datetime(table.date, utc=True, errors='coerce').dt.normalize()
        table['mentions'] = pd.to_numeric(table.mentions, errors='coerce')
        if table.date.isna().any() or table.mentions.isna().any() or (~np.isfinite(table.mentions)).any():
            raise ValueError('Invalid dates/counts in mention input; fix rather than silently discard.')
        if (table.mentions < 0).any() or (table.mentions % 1 != 0).any():
            raise ValueError('Mention counts must be nonnegative integers.')
    elif S['comments'] is not None:
        comments = as_table(S['comments'])
        if not {S['comment_date'], S['comment_text']} <= set(comments):
            raise ValueError('Configured date/text columns missing from comment input.')
        dates = pd.to_datetime(comments[S['comment_date']], unit=S['comment_date_unit'],
                               utc=True, errors='coerce').dt.normalize()
        if dates.isna().any():
            raise ValueError('Unparseable comment dates; check comment_date_unit.')
        text = comments[S['comment_text']].fillna('').astype(str)
        pieces = []
        for coin in coins.itertuples(index=False):
            pattern = r'(?<!\w)(?:' + coin.mention_pattern + r')(?!\w)'
            # One mention per comment per coin; repeated words do not inflate counts.
            counts = dates[text.str.contains(pattern, case=False, regex=True)].value_counts()
            pieces.append(pd.DataFrame({'coin': coin.coin, 'date': counts.index, 'mentions': counts.values}))
        table = pd.concat(pieces, ignore_index=True)
    else:
        return pd.DataFrame(columns=['coin', 'date', 'mentions']), 'missing'
    table = table.loc[table.date.between(START, END) & table.coin.isin(coins.coin)]
    return (table.groupby(['coin', 'date'], as_index=False).mentions.sum(),
            'complete' if S['mentions_complete'] else 'coverage_unconfirmed')


# --- Daily prices ----------------------------------------------------------------------
def clean_prices(frame):
    frame = frame[['date', 'price']].copy()
    frame['date'] = pd.to_datetime(frame.date, utc=True, errors='coerce')
    frame['price'] = pd.to_numeric(frame.price, errors='coerce')
    frame = frame.loc[frame.date.notna()].sort_values('date')
    frame['date'] = frame.date.dt.normalize()
    frame.loc[~np.isfinite(frame.price) | (frame.price <= 0), 'price'] = np.nan
    # CoinGecko daily values are UTC snapshots; Yahoo supplies daily closes.
    # Never splice these two definitions into a single coin series.
    frame = frame.drop_duplicates('date', keep='last')
    return frame.loc[frame.date.between(START, END)].set_index('date').price.reindex(CALENDAR)


def from_yahoo(coin):
    if not coin.yahoo:
        raise Unavailable('not_configured')
    if yf is None:
        raise Unavailable('yfinance_not_installed')
    if not S['network']:
        raise Unavailable('offline_cache_miss')
    frame = yf.download(coin.yahoo, start=START.date().isoformat(),
                        end=(END + pd.Timedelta(days=1)).date().isoformat(),
                        interval='1d', auto_adjust=False, progress=False, threads=False, timeout=S['timeout'])
    if frame is None or frame.empty:
        raise Unavailable('empty_response_or_provider_error')
    close = frame['Close']
    if isinstance(close, pd.DataFrame):
        close = close[coin.yahoo] if coin.yahoo in close else close.iloc[:, 0]
    return pd.DataFrame({'date': close.index, 'price': close.to_numpy()})


def from_coingecko(coin):
    if not coin.coingecko:
        raise Unavailable('not_configured')
    if S['cg_plan'] not in ('demo', 'pro'):
        raise ValueError("cg_plan must be 'demo' or 'pro'.")
    if S['network']:
        time.sleep(2)  # modest pacing; 429 retries remain bounded.
    pro = S['cg_plan'] == 'pro'
    base = 'https://pro-api.coingecko.com/api/v3' if pro else 'https://api.coingecko.com/api/v3'
    key_header = 'x-cg-pro-api-key' if pro else 'x-cg-demo-api-key'
    data = json.loads(fetch_bytes(base + f'/coins/{coin.coingecko}/market_chart/range',
        {'vs_currency': 'usd', 'from': int(START.timestamp()),
         'to': int((END + pd.Timedelta(days=1)).timestamp()), 'interval': 'daily'},
        {key_header: S['cg_key']} if S['cg_key'] else {}))
    if 'prices' not in data or not data['prices']:
        raise Unavailable('empty_or_api_error')
    frame = pd.DataFrame(data['prices'], columns=['date', 'price'])
    frame['date'] = pd.to_datetime(frame.date, unit='ms', utc=True, errors='coerce')
    return frame


def daily_check():
    """Try Yahoo then CoinGecko per coin. Returns (audit, chosen source per coin, price panel)."""
    audit, series = [], {}
    for coin in S['coins'].itertuples(index=False):
        for provider, fetch in [('yfinance', from_yahoo), ('coingecko', from_coingecko)]:
            row = {'coin': coin.coin, 'provider': provider, 'status': 'unknown', 'detail': '',
                   'valid_days': 0, 'coverage': np.nan, 'max_missing_run': None,
                   'first_valid': None, 'last_valid': None, 'usable': False}
            cache = CACHE / f"{coin.coin}_{provider}_{S['start']}_{S['end']}.csv"
            try:
                if (coin.coin, provider) in S['local_prices']:
                    frame = as_table(S['local_prices'][coin.coin, provider])
                    row['detail'] = 'local_input'
                elif (not S['refresh'] and cache.exists()
                      and time.time() - cache.stat().st_mtime <= S['cache_hours'] * 3600):
                    frame = pd.read_csv(cache)
                    row['detail'] = 'cache'
                else:
                    frame = fetch(coin)
                    try:
                        frame.to_csv(cache, index=False)
                    except OSError:
                        pass
                prices = clean_prices(frame)
                series[coin.coin, provider] = prices
                valid = prices.notna()
                gaps = (~valid).astype(int).groupby(valid.cumsum()).sum()
                row.update(status='ok' if valid.any() else 'no_valid_prices', valid_days=int(valid.sum()),
                           coverage=float(valid.mean()), max_missing_run=int(gaps.max()),
                           first_valid=prices.first_valid_index(), last_valid=prices.last_valid_index(),
                           usable=bool(valid.sum() >= S['min_price_days'] and valid.mean() >= S['min_price_coverage']))
            except Exception as exc:
                row['detail'] = str(exc) if isinstance(exc, Unavailable) else type(exc).__name__
            audit.append(row)
            # Prefer a sufficient Yahoo series for majors. CG supplies wider coins and fallbacks.
            if row['usable']:
                break
    report = pd.DataFrame(audit)
    chosen, selected = {}, []
    for coin, rows in report.groupby('coin', sort=False):
        good = rows.loc[rows.status.isin(['ok', 'no_valid_prices'])]
        best = (good.sort_values(['usable', 'coverage'], ascending=False, kind='stable').iloc[0]
                if len(good) else rows.iloc[0])
        selected.append(best)
        chosen[coin] = series.get((coin, best.provider), pd.Series(np.nan, index=CALENDAR))
    return report, pd.DataFrame(selected).reset_index(drop=True), pd.DataFrame(chosen)


# --- Binance intraday archives ---------------------------------------------------------
BUCKET = 'https://s3-ap-northeast-1.amazonaws.com/data.binance.vision'
ARCHIVE = 'https://data.binance.vision/'


def list_archives(pair, interval, frequency):
    prefix = f'data/spot/{frequency}/klines/{pair}/{interval}/'
    keys, marker = [], None
    for _ in range(S['max_list_pages']):
        params = {'prefix': prefix, 'max-keys': 1000}
        if marker:
            params['marker'] = marker
        root = ET.fromstring(fetch_bytes(BUCKET, params))
        # S3 ListObjects v1: lexical order; do not assume the first page is the whole history.
        values = [e.text for e in root.iter() if e.tag.split('}')[-1] == 'Key']
        keys.extend(k for k in values if k and k.startswith(prefix) and k.endswith('.zip'))
        truncated = next((e.text for e in root.iter() if e.tag.split('}')[-1] == 'IsTruncated'), 'false')
        if truncated.lower() == 'false':
            return sorted(set(keys))
        marker = (next((e.text for e in root.iter() if e.tag.split('}')[-1] == 'NextMarker'), None)
                  or (values[-1] if values else None))
        if not marker:
            raise Unavailable('invalid_listing_pagination')
    raise Unavailable('listing_page_limit_incomplete')


def archive_period(key):
    match = re.search(r'-(\d{4}-\d{2}(?:-\d{2})?)\.zip$', key)
    if not match:
        raise ValueError('Unexpected archive filename')
    return pd.Timestamp(match.group(1), tz='UTC')


def first_candle(key):
    with zipfile.ZipFile(io.BytesIO(fetch_bytes(ARCHIVE + key))) as archive:
        names = [n for n in archive.namelist() if n.endswith('.csv')]
        if len(names) != 1:
            raise ValueError('Expected one candle CSV per archive.')
        with archive.open(names[0]) as handle:
            # Handles optional header, ms before 2025 and microseconds since 2025.
            rows = pd.read_csv(handle, header=None, usecols=[0], nrows=10)
    values = pd.to_numeric(rows.iloc[:, 0], errors='coerce').dropna()
    if values.empty:
        raise ValueError('No timestamp in first archive rows.')
    stamp = int(values.iloc[0])
    return pd.to_datetime(stamp, unit='us' if stamp >= 10**14 else 'ms', utc=True)


def binance_check():
    """Archive coverage per coin and interval, plus a manifest of archive URLs."""
    rows, manifest = [], []
    for coin in S['coins'].itertuples(index=False):
        for interval in S['intervals']:
            row = {'coin': coin.coin, 'pair': coin.binance, 'interval': interval, 'status': 'unknown',
                   'detail': '', 'first_archive_period': None, 'first_candle_utc': None,
                   'last_archive_period': None, 'archive_days': 0, 'archive_coverage': np.nan,
                   'archive_candidate': False}
            if not coin.binance:
                row['detail'] = 'not_configured'
                rows.append(row)
                continue
            try:
                monthly = list_archives(coin.binance, interval, 'monthly')
                daily = list_archives(coin.binance, interval, 'daily')
                dated = sorted([(archive_period(k), k) for k in monthly + daily])
                covered = set()
                for date, key in dated:
                    stop = date + pd.offsets.MonthEnd(0) if key in monthly else date
                    days = pd.date_range(max(date, START), min(stop, END), freq='D')
                    covered.update(days)
                    if len(days):
                        manifest.append({'coin': coin.coin, 'interval': interval, 'url': ARCHIVE + key,
                                         'period_start': date, 'period_end': stop})
                row.update(status='available' if dated else 'no_archives',
                           archive_days=len(covered), archive_coverage=len(covered) / len(CALENDAR),
                           first_archive_period=dated[0][0] if dated else None,
                           last_archive_period=dated[-1][0] if dated else None,
                           archive_candidate=bool(len(covered) >= S['min_price_days'] and
                                                  len(covered) / len(CALENDAR) >= S['min_price_coverage']))
                if dated and S['sample_first_archive']:
                    try:
                        row['first_candle_utc'] = first_candle(dated[0][1])
                    except Exception as exc:
                        row['detail'] = 'first_candle_unverified:' + (
                            str(exc) if isinstance(exc, Unavailable) else type(exc).__name__)
            except Exception as exc:
                row['detail'] = str(exc) if isinstance(exc, Unavailable) else type(exc).__name__
            rows.append(row)
    return pd.DataFrame(rows), pd.DataFrame(manifest, columns=['coin', 'interval', 'url', 'period_start', 'period_end'])


# --- Decision --------------------------------------------------------------------------
def feasibility(daily_summary, daily_audit, price_panel, mention_daily, mention_status, intraday_summary):
    coins = S['coins'].coin
    summary = daily_summary.rename(columns={'usable': 'daily_usable'}).copy()
    mention_rows, support = [], pd.DataFrame(False, index=CALENDAR, columns=coins)
    for coin in coins:
        table = mention_daily.loc[mention_daily.coin.eq(coin)]
        counts = table.set_index('date').mentions.reindex(CALENDAR)
        if mention_status == 'complete':
            counts = counts.fillna(0)
        valid = price_panel[coin].notna()
        aligned = counts.where(valid)
        sufficient = aligned.sum() >= S['min_mentions'] and aligned.gt(0).sum() >= S['min_mention_days']
        mention_rows.append({'coin': coin, 'mentions_total_observed': counts.sum(min_count=1),
                             'mentions_on_price_days': aligned.sum(min_count=1),
                             'mention_days_on_price_days': int(aligned.gt(0).sum()),
                             'mentions_status': mention_status,
                             'enough_mentions': bool(sufficient) if mention_status == 'complete' else pd.NA})
        # Complete input permits zero mentions as an observed daily value.
        support[coin] = valid & counts.notna()
    summary = summary.merge(pd.DataFrame(mention_rows), on='coin', validate='one_to_one')
    summary['panel_eligible'] = summary['daily_usable'] & summary['enough_mentions'].astype('boolean').fillna(False)
    eligible = summary.loc[summary.panel_eligible, 'coin'].tolist()
    common_days = int((support[eligible].sum(axis=1) >= S['min_panel_coins']).sum()) if eligible else 0
    btc_eth_ok = {'BTC', 'ETH'} <= set(eligible)
    btc_eth_days = int(support[['BTC', 'ETH']].all(axis=1).sum()) if {'BTC', 'ETH'} <= set(support) else 0
    # If any alternative lacks a complete successful source check, do not claim it is impossible.
    unresolved = []
    for coin in coins:
        source_rows = daily_audit.loc[daily_audit.coin.eq(coin)]
        uncertain_price = (not bool(summary.loc[summary.coin.eq(coin), 'daily_usable'].iloc[0])
                           and source_rows.status.eq('unknown').any())
        if uncertain_price or mention_status != 'complete':
            unresolved.append(coin)
    if len(eligible) >= S['min_panel_coins'] and common_days >= S['min_common_days']:
        decision = 'Cross-coin daily panel passes the configured feasibility screen (unbalanced panel).'
    elif btc_eth_ok and btc_eth_days >= S['min_common_days']:
        decision = ('BTC/ETH daily design passes; broader panel remains unresolved.' if unresolved else
                    'BTC/ETH daily design passes; broader panel fails the configured screen.')
    elif unresolved:
        decision = 'Inconclusive: resolve missing mentions, dependencies, API access or price coverage.'
    else:
        decision = 'Insufficient aligned data for either configured design; revise the window/universe or thresholds.'
    flags = intraday_summary.pivot(index='coin', columns='interval', values='archive_candidate')
    for interval in S['intervals']:
        summary[f'archive_candidate_{interval}'] = summary.coin.map(flags[interval]).fillna(False)
        summary[f'rv_candidate_{interval}'] = summary.panel_eligible & summary[f'archive_candidate_{interval}']
    result = {'decision': decision, 'daily_eligible_coins': eligible, 'daily_eligible_count': len(eligible),
              'days_with_min_panel_coins': common_days, 'btc_eth_shared_days': btc_eth_days,
              'unresolved_coins': unresolved, 'mention_status': mention_status,
              'rv_conclusion': 'Preliminary archive candidates only; no verified realized-volatility panel yet.'}
    return summary, result, support


def run(binance=True):
    """Whole Step 6 pipeline. Call configure(...) first."""
    if CALENDAR is None:
        configure()
    mention_daily, status = mentions()
    print('Mention input:', status)
    if status != 'complete':
        print('Confirm the dated input covers the full study window before interpreting feasibility.')
    audit, chosen, panel = daily_check()
    if binance:
        intraday, manifest = binance_check()
        print('Archive coverage describes file periods, not complete candles. '
              'RV usability needs candle-level validation.')
    else:
        intraday = pd.DataFrame({'coin': np.repeat(S['coins'].coin.values, len(S['intervals'])),
                                 'interval': list(S['intervals']) * len(S['coins']), 'archive_candidate': False})
        manifest = pd.DataFrame()
    summary, decision, support = feasibility(chosen, audit, panel, mention_daily, status, intraday)
    return {'mentions': mention_daily, 'mention_status': status, 'daily_audit': audit,
            'daily_summary': chosen, 'prices': panel, 'intraday_summary': intraday,
            'archive_manifest': manifest, 'panel_summary': summary, 'decision': decision,
            'panel_support': support}
