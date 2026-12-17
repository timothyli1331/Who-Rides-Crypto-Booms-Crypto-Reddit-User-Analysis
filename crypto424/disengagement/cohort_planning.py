"""Price-only cohort screening retained from the original causal section."""
from pathlib import Path
import pandas as pd

def candidate_months(price_csv,output_csv=None):
    prices=pd.read_csv(price_csv,parse_dates=['date']).set_index('date').price
    prior=prices.shift(1)/prices.shift(31)-1
    days=pd.DataFrame({'prior30_return':prior,'rally':prior.ge(.30),'calm':prior.between(-.10,.10)})
    table=days.groupby(days.index.strftime('%Y-%m')).agg(observed_days=('prior30_return','count'),rally_day_share=('rally','mean'),calm_day_share=('calm','mean'),median_prior30_return=('prior30_return','median'))
    if output_csv is not None:table.to_csv(output_csv)
    return table
