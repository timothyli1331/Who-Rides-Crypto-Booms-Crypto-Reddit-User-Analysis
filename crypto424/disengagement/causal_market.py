from .project_paths import PROJECT_ROOT, DEPARTURE_DATA, CAUSAL_DATA, REPORTS_DIR
"""Timestamp-aligned Binance BTC/USDT reference prices and post-entry drawdowns."""
from pathlib import Path
import argparse
import hashlib
import json
import tempfile
import time
import urllib.request
import zipfile
import numpy as np
import pandas as pd
BASE=Path(__file__).resolve().parent
ROOT='https://data.binance.vision/'
DAY_MS=86400000


def retrieve(url,path):
    request=urllib.request.Request(url,headers={'User-Agent':'RedditDepartureResearch/1.0'})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(request,timeout=90) as response,open(path,'wb') as f:
                while True:
                    chunk=response.read(1024*1024)
                    if not chunk:break
                    f.write(chunk)
            return
        except Exception:
            if attempt==2:raise
            time.sleep(2**attempt)


def verified_zip(key,temp):
    path=Path(temp)/'source.zip';checksum=Path(temp)/'checksum.txt'
    retrieve(ROOT+key,path);retrieve(ROOT+key+'.CHECKSUM',checksum)
    expected=checksum.read_text().split()[0]
    digest=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):digest.update(chunk)
    if digest.hexdigest()!=expected:raise ValueError('Binance archive checksum mismatch.')
    return path


def timestamp_ms(values):
    values=pd.to_numeric(values,errors='coerce')
    if len(values.dropna()) and values.dropna().median()>=10**14:values=values/1000
    return values


def fill_verified_trade_gaps(combined,out,audit):
    grid=pd.Index(np.arange(combined.open_ms.min(),combined.open_ms.max()+60000,60000,dtype=np.int64))
    missing=grid.difference(combined.open_ms)
    for date in pd.to_datetime(missing,unit='ms',utc=True).normalize().unique():
        stamp=str(date.date());path=out/'minute_candles'/('trade_repair_'+stamp+'.parquet')
        key=f'data/spot/daily/trades/BTCUSDT/BTCUSDT-trades-{stamp}.zip'
        try:
            if path.exists():repair=pd.read_parquet(path)
            else:
                print('Verifying remaining candle gaps against daily trades:',stamp,flush=True)
                parts=[]
                with tempfile.TemporaryDirectory(dir=out) as temp:
                    zpath=verified_zip(key,temp)
                    with zipfile.ZipFile(zpath) as archive:
                        csv=next(n for n in archive.namelist() if n.endswith('.csv'))
                        with archive.open(csv) as handle:
                            for f in pd.read_csv(handle,header=None,usecols=[1,4],names=['price','ts'],chunksize=100000):
                                f['ts']=timestamp_ms(f.ts);f['price']=pd.to_numeric(f.price,errors='coerce')
                                f=f.dropna().sort_values('ts');f['open_ms']=(f.ts.astype('int64')//60000)*60000
                                parts.append(f.groupby('open_ms').agg(open=('price','first'),high=('price','max'),low=('price','min'),close=('price','last')))
                if not parts:raise ValueError('Empty trade archive cannot verify gaps.')
                traded=pd.concat(parts).groupby(level=0,sort=True).agg({'open':'first','high':'max','low':'min','close':'last'})
                day_ms=int(date.timestamp())*1000
                daygrid=np.arange(day_ms,day_ms+DAY_MS,60000,dtype=np.int64)
                repair=traded.reindex(daygrid)
                no_trade=repair.close.isna()
                previous=combined.loc[combined.open_ms.lt(day_ms)].sort_values('open_ms').tail(1)
                last=repair.close.copy()
                if len(previous) and pd.isna(last.iloc[0]):last.iloc[0]=previous.iloc[0]['close']
                last=last.ffill()
                # A verified day archive with no trade in a minute adds no new
                # executed price. Explicitly retain the last executed price,
                # rather than fabricating a price change during an outage.
                for col in ['open','high','low','close']:repair.loc[no_trade,col]=last.loc[no_trade]
                repair['verified_no_trade_minute']=no_trade
                repair.index.name='open_ms';repair=repair.reset_index().dropna()
                temp=path.with_suffix('.tmp');repair.to_parquet(temp,index=False);temp.replace(path)
            addition=repair.loc[~repair.open_ms.isin(combined.open_ms)]
            combined=pd.concat([combined,addition],ignore_index=True)
            audit.append({'month':stamp,'rows':len(addition),'source':ROOT+key,'trade_verified_gap_repair':True,
                'no_trade_minutes_last_executed_price':int(addition.verified_no_trade_minute.sum())})
        except Exception as exc:
            audit.append({'month':stamp,'rows':0,'source':ROOT+key,'trade_verified_gap_repair':True,'error_type':type(exc).__name__})
    return combined


def load_minutes(users,out):
    times=pd.to_datetime(users.entry_utc,unit='s',utc=True)
    lo=times.min().normalize()-pd.Timedelta(days=31)
    hi=(times.max()+pd.Timedelta(days=30)).ceil('min')
    frames=[];audit=[];cache=out/'minute_candles';cache.mkdir(parents=True,exist_ok=True)
    for period in pd.period_range(lo.date(),hi.date(),freq='M'):
        path=cache/(str(period)+'.parquet');key=f'data/spot/monthly/klines/BTCUSDT/1m/BTCUSDT-1m-{period}.zip'
        if path.exists():
            f=pd.read_parquet(path)
        else:
            print('Minute candles:',period,flush=True)
            with tempfile.TemporaryDirectory(dir=out) as temp:
                zpath=verified_zip(key,temp)
                with zipfile.ZipFile(zpath) as archive:
                    csv=next(n for n in archive.namelist() if n.endswith('.csv'))
                    with archive.open(csv) as handle:f=pd.read_csv(handle,header=None,usecols=[0,1,2,3,4],names=['open_ms','open','high','low','close'])
            f['open_ms']=timestamp_ms(f.open_ms)
            for c in ['open','high','low','close']:f[c]=pd.to_numeric(f[c],errors='coerce')
            f=f.dropna().sort_values('open_ms')
            if f.open_ms.duplicated().any() or f[['open','high','low','close']].le(0).any().any():raise ValueError('Invalid minute candles.')
            f['open_ms']=f.open_ms.astype('int64')
            temp=path.with_suffix('.tmp');f.to_parquet(temp,index=False);temp.replace(path)
        rejected=int(f.open_ms.mod(60000).ne(0).sum())
        if rejected: print('Rejecting off-grid monthly candle timestamps:',period,rejected,flush=True)
        f=f.loc[f.open_ms.mod(60000).eq(0)].copy()
        frames.append(f);audit.append({'month':str(period),'rows':len(f),'source':ROOT+key,'rejected_off_grid_rows':rejected})
    combined=pd.concat(frames,ignore_index=True).drop_duplicates('open_ms').sort_values('open_ms')
    # Older monthly archives can omit days present in the daily archives.
    # Fetch only dates with actual minute gaps; never forward-fill unknown prices.
    grid=pd.Index(np.arange(combined.open_ms.min(),combined.open_ms.max()+60000,60000,dtype=np.int64))
    missing=grid.difference(combined.open_ms)
    dates=pd.to_datetime(missing,unit='ms',utc=True).normalize().unique()
    for date in dates:
        stamp=str(date.date());path=cache/('daily_'+stamp+'.parquet')
        key=f'data/spot/daily/klines/BTCUSDT/1m/BTCUSDT-1m-{stamp}.zip'
        try:
            if path.exists():f=pd.read_parquet(path)
            else:
                print('Supplementing monthly minute gaps from daily archive:',stamp,flush=True)
                with tempfile.TemporaryDirectory(dir=out) as temp:
                    zpath=verified_zip(key,temp)
                    with zipfile.ZipFile(zpath) as archive:
                        csv=next(n for n in archive.namelist() if n.endswith('.csv'))
                        with archive.open(csv) as handle:f=pd.read_csv(handle,header=None,usecols=[0,1,2,3,4],names=['open_ms','open','high','low','close'])
                f['open_ms']=timestamp_ms(f.open_ms)
                for col in ['open','high','low','close']:f[col]=pd.to_numeric(f[col],errors='coerce')
                f=f.dropna();f['open_ms']=f.open_ms.astype('int64')
                if f.open_ms.duplicated().any() or f[['open','high','low','close']].le(0).any().any():raise ValueError('Invalid daily candles.')
                temp=path.with_suffix('.tmp');f.to_parquet(temp,index=False);temp.replace(path)
            rejected=int(f.open_ms.mod(60000).ne(0).sum())
            f=f.loc[f.open_ms.mod(60000).eq(0)].copy()
            combined=pd.concat([combined,f.loc[~f.open_ms.isin(combined.open_ms)]],ignore_index=True)
            audit.append({'month':stamp,'rows':len(f),'source':ROOT+key,'supplemental_daily':True,'rejected_off_grid_rows':rejected})
        except Exception as exc:
            audit.append({'month':stamp,'rows':0,'source':ROOT+key,'supplemental_daily':True,'error_type':type(exc).__name__})
    combined=fill_verified_trade_gaps(combined,out,audit)
    pd.DataFrame(audit).to_csv(out/'minute_archive_audit.csv',index=False)
    return combined.sort_values('open_ms')


def trade_day(date,queries,out):
    """Stream one trade archive; keep only reference trades and boundary-minute minima."""
    stamp=str(date.date());identity=hashlib.sha256(json.dumps(queries,sort_keys=True).encode()).hexdigest()[:16]
    cache=out/'trade_boundaries';cache.mkdir(parents=True,exist_ok=True)
    path=cache/f'{stamp}_{identity}.json'
    if path.exists():return json.loads(path.read_text())
    key=f'data/spot/daily/trades/BTCUSDT/BTCUSDT-trades-{stamp}.zip'
    results={q['key']:{'reference_price':None,'reference_trade_ms':None,'first_partial_low':None,'last_partial_low':None,'archive_complete':False} for q in queries}
    print('Trade timestamp/boundary extraction:',stamp,flush=True)
    with tempfile.TemporaryDirectory(dir=out) as temp:
        zpath=verified_zip(key,temp)
        with zipfile.ZipFile(zpath) as archive:
            csv=next(n for n in archive.namelist() if n.endswith('.csv'))
            with archive.open(csv) as handle:
                for f in pd.read_csv(handle,header=None,usecols=[1,4],names=['price','ts'],chunksize=100000):
                    f['ts']=timestamp_ms(f.ts);f['price']=pd.to_numeric(f.price,errors='coerce');f=f.dropna().sort_values('ts')
                    ts=f.ts.to_numpy(dtype=np.int64);price=f.price.to_numpy(float)
                    if not len(ts):continue
                    for q in queries:
                        r=results[q['key']];t=q['entry_ms'];end=t+30*DAY_MS
                        i=np.searchsorted(ts,t,side='right')-1
                        if i>=0 and (r['reference_trade_ms'] is None or int(ts[i])>r['reference_trade_ms']):
                            r['reference_trade_ms']=int(ts[i]);r['reference_price']=float(price[i])
                        for name,a,b in [('first_partial_low',t,((t+59999)//60000)*60000),('last_partial_low',(end//60000)*60000,end)]:
                            if b<=a:continue
                            left=np.searchsorted(ts,a,side='left');right=np.searchsorted(ts,b,side='left')
                            if right>left:
                                low=float(price[left:right].min());r[name]=low if r[name] is None else min(r[name],low)
    for r in results.values():r['archive_complete']=True
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(results));temp.replace(path)
    return results


def summarize_user(entry_ms,reference,minutes,first_partial=None,last_partial=None,first_complete=True,last_complete=True):
    end=entry_ms+30*DAY_MS
    a=((entry_ms+59999)//60000)*60000;b=(end//60000)*60000
    block=minutes.loc[minutes.open_ms.ge(a)&minutes.open_ms.lt(b)]
    expected=(b-a)//60000
    complete=len(block)==expected and not block.open_ms.duplicated().any()
    if len(block)>1:complete=complete and bool(np.diff(block.open_ms).min()==60000 and np.diff(block.open_ms).max()==60000)
    if entry_ms%60000:complete=complete and first_complete and last_complete
    lows=[reference] if reference is not None and np.isfinite(reference) else []
    lows+=block.low.tolist()
    lows += [x for x in [first_partial,last_partial] if x is not None and np.isfinite(x)]
    worst=min(lows)/reference-1 if lows and reference is not None and reference>0 else np.nan
    hit=bool(worst<=-.10) if pd.notna(worst) else False
    label=True if hit else False if complete and pd.notna(worst) else pd.NA
    return {'first30d_minute_coverage_complete':bool(complete),'first30d_expected_full_minutes':int(expected),
       'first30d_observed_full_minutes':len(block),'first30d_worst_return_below_entry':worst,
       'market_drop10_first30d':label}


def prepare(data_dir,out,reference_method='last_trade'):
    out.mkdir(parents=True,exist_ok=True)
    users=pd.read_parquet(data_dir/'user_features.parquet')
    minutes=load_minutes(users,out)
    day=minutes.copy();day['date']=pd.to_datetime(day.open_ms,unit='ms',utc=True).dt.normalize()
    candles=day.groupby('date').agg(entry_day_open=('open','first'),entry_day_high=('high','max'),entry_day_low=('low','min'),entry_day_close=('close','last'),entry_day_observed_minutes=('open_ms','size'))
    by_date={}
    for u in users.itertuples(index=False):
        t=int(u.entry_utc)*1000
        for when in [t,t+30*DAY_MS]:
            date=pd.to_datetime(when,unit='ms',utc=True).normalize()
            by_date.setdefault(date,[]).append({'key':u.user_id,'entry_ms':t})
    boundary={};failures=[]
    for date,queries in (sorted(by_date.items()) if reference_method=='last_trade' else []):
        # Boundary trades avoid counting a pre-entry candle low or a post-window low.
        try:boundary[date]=trade_day(date,queries,out)
        except Exception as exc:
            failures.append({'date':str(date),'error_type':type(exc).__name__});print('Trade day unavailable:',date.date(),type(exc).__name__,flush=True)
            boundary[date]={}
    rows=[]
    indexed=minutes.set_index('open_ms')
    for u in users.itertuples(index=False):
        t=int(u.entry_utc)*1000;date=pd.to_datetime(t,unit='ms',utc=True).normalize();lastdate=pd.to_datetime(t+30*DAY_MS,unit='ms',utc=True).normalize()
        first=boundary.get(date,{}).get(u.user_id,{});last=boundary.get(lastdate,{}).get(u.user_id,{})
        reference=first.get('reference_price');ref_ms=first.get('reference_trade_ms')
        if reference_method=='last_trade' and reference is None:
            try:
                prev=trade_day(date-pd.Timedelta(days=1),[{'key':u.user_id,'entry_ms':t}],out)[u.user_id]
                reference=prev['reference_price'];ref_ms=prev['reference_trade_ms']
            except Exception:pass
        if reference_method=='minute_open':
            key=(t//60000)*60000;reference=float(indexed.loc[key,'open']) if key in indexed.index else None;ref_ms=key
        elif reference_method=='prior_minute_close':
            key=(t//60000)*60000-60000;reference=float(indexed.loc[key,'close']) if key in indexed.index else None;ref_ms=key+59999
        row={'user_id':u.user_id,'entry_utc':int(u.entry_utc),'reference_method':reference_method,'entry_reference_price_usdt':reference,
            'reference_trade_or_candle_ms':ref_ms,'reference_staleness_seconds':(t-ref_ms)/1000 if ref_ms is not None else np.nan,
            'exchange':'Binance','pair':'BTCUSDT','timestamp_precision':'Reddit timestamp is recorded to seconds; this is not the user actual purchase time or price.'}
        if reference_method=='last_trade':
            row.update(summarize_user(t,reference,minutes,first.get('first_partial_low'),last.get('last_partial_low'),first.get('archive_complete',False),last.get('archive_complete',False)))
            row['boundary_method']='Exact trade-derived partial-minute minima'
        else:
            # With an approximate minute-open reference, use conservative candle
            # bounds: a boundary-only possible crossing remains unknown. Never
            # count a pre-entry low or a post-window low as an observed loss.
            threshold=.9*reference if reference is not None else np.nan
            start_key=(t//60000)*60000;end_key=((t+30*DAY_MS)//60000)*60000
            first_safe=bool(start_key in indexed.index and reference is not None and indexed.loc[start_key,'low']>threshold)
            last_safe=bool(end_key in indexed.index and reference is not None and indexed.loc[end_key,'low']>threshold)
            result=summarize_user(t,reference,minutes,None,None,first_safe,last_safe)
            row.update(result)
            row['boundary_method']='Conservative one-minute bounds; boundary-only possible threshold crossings are unknown'
            row['first30d_worst_return_precision']='Minimum over fully post-entry minutes plus reference; boundary minima not inferred'
            row['first30d_threshold_assessment_complete']=pd.notna(result['market_drop10_first30d'])
        if date in candles.index:row.update(candles.loc[date].to_dict())
        rows.append(row)
    result=pd.DataFrame(rows);path=out/f'market_exposure_{reference_method}.parquet';temp=path.with_suffix('.tmp');result.to_parquet(temp,index=False);temp.replace(path)
    result.to_csv(path.with_suffix('.csv'),index=False)
    (out/'market_archive_failures.json').write_text(json.dumps(failures,indent=2)+'\n')
    (out/'market_reference_status.json').write_text(json.dumps({'reference_method':reference_method,'users':len(result),
       'observed_reference_prices':int(result.entry_reference_price_usdt.notna().sum()),'complete_minute_windows':int(result.first30d_minute_coverage_complete.sum()),
       'archive_failures':len(failures),'status':'complete' if not failures and result.entry_reference_price_usdt.notna().all() and result.first30d_minute_coverage_complete.all() else 'partial'},indent=2)+'\n')
    print('Saved:',path,flush=True)
    return result


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir',type=Path,default=DEPARTURE_DATA);p.add_argument('--output',type=Path,default=CAUSAL_DATA)
    p.add_argument('--reference',choices=['last_trade','minute_open','prior_minute_close'],default='last_trade')
    a=p.parse_args(argv);prepare(a.data_dir,a.output,a.reference)


if __name__=='__main__':main()
