"""
Data fetcher module for S&P 500, CDI, USD/BRL, US Treasuries, and Ibovespa data
"""

import pandas as pd
import numpy as np
import yfinance as yf
import requests
from datetime import datetime
import os

DATA_CACHE_FILE = 'financial_data_cache.pkl'

def fetch_bcb_series_chunked(series_code, start_year=1995):
    """Fetch BCB time series in 10-year chunks"""
    all_data = []
    current_year = datetime.now().year

    year = start_year
    while year <= current_year:
        end_year = min(year + 9, current_year)
        start_date = f"01/01/{year}"
        end_date = f"31/12/{end_year}"

        url = f"https://api.bcb.gov.br/dados/serie/bcdata.sgs.{series_code}/dados?formato=json&dataInicial={start_date}&dataFinal={end_date}"

        try:
            response = requests.get(url, timeout=60)
            if response.status_code == 200:
                data = response.json()
                if data:
                    all_data.extend(data)
        except Exception as e:
            print(f"  Warning: Error fetching {year}-{end_year}: {e}")

        year = end_year + 1

    return all_data


def fetch_sp500_data(start_date='1995-01-01'):
    """Fetch S&P 500 historical data from Yahoo Finance"""
    print("Fetching S&P 500 data...")
    sp500 = yf.download('^GSPC', start=start_date, end=datetime.now().strftime('%Y-%m-%d'), progress=False)
    if isinstance(sp500.columns, pd.MultiIndex):
        sp500.columns = sp500.columns.get_level_values(0)
    sp500 = sp500[['Close']].rename(columns={'Close': 'SP500'})
    sp500.index = pd.to_datetime(sp500.index).tz_localize(None)
    sp500.index.name = 'Date'
    return sp500


def fetch_ibovespa_data(start_date='1995-01-01'):
    """Fetch Ibovespa historical data from Yahoo Finance"""
    print("Fetching Ibovespa data...")
    ibov = yf.download('^BVSP', start=start_date, end=datetime.now().strftime('%Y-%m-%d'), progress=False)
    if isinstance(ibov.columns, pd.MultiIndex):
        ibov.columns = ibov.columns.get_level_values(0)
    ibov = ibov[['Close']].rename(columns={'Close': 'IBOV'})
    ibov.index = pd.to_datetime(ibov.index).tz_localize(None)
    ibov.index.name = 'Date'
    return ibov


def fetch_us_treasury_data(start_date='1995-01-01'):
    """
    Fetch US Treasury total return proxy using TLT (20+ Year Treasury Bond ETF)
    For earlier data, we'll use 10-Year Treasury yield and approximate returns
    """
    print("Fetching US Treasury data...")

    # Try TLT first (iShares 20+ Year Treasury Bond ETF) - available from 2002
    tlt = yf.download('TLT', start=start_date, end=datetime.now().strftime('%Y-%m-%d'), progress=False)

    if isinstance(tlt.columns, pd.MultiIndex):
        tlt.columns = tlt.columns.get_level_values(0)

    if len(tlt) > 0:
        tlt = tlt[['Close']].rename(columns={'Close': 'UST'})
        tlt.index = pd.to_datetime(tlt.index).tz_localize(None)
        tlt.index.name = 'Date'
        print(f"  US Treasury data: {len(tlt)} records from {tlt.index.min().strftime('%Y-%m-%d')}")
        return tlt

    return None


def fetch_fed_funds_rate():
    """
    Fetch Federal Funds Rate from FRED as a proxy for short-term US rates
    Using ^IRX (13-week Treasury Bill) from Yahoo Finance
    """
    print("Fetching US T-Bill rate...")
    tbill = yf.download('^IRX', start='1995-01-01', end=datetime.now().strftime('%Y-%m-%d'), progress=False)

    if isinstance(tbill.columns, pd.MultiIndex):
        tbill.columns = tbill.columns.get_level_values(0)

    if len(tbill) > 0:
        tbill = tbill[['Close']].rename(columns={'Close': 'TBILL_rate'})
        tbill.index = pd.to_datetime(tbill.index).tz_localize(None)
        tbill.index.name = 'Date'
        # Rate is in percentage, convert to daily factor
        # Assuming 252 trading days
        tbill['TBILL_factor'] = 1 + (tbill['TBILL_rate'] / 100) / 252
        return tbill

    return None


def fetch_agg_data(start_date='1995-01-01'):
    """
    Fetch AGG (iShares Core US Aggregate Bond ETF) data
    This is a broad US bond market index including treasuries, corporates, and MBS
    Available from 2003
    """
    print("Fetching AGG (US Aggregate Bond) data...")
    agg = yf.download('AGG', start=start_date, end=datetime.now().strftime('%Y-%m-%d'), progress=False)

    if isinstance(agg.columns, pd.MultiIndex):
        agg.columns = agg.columns.get_level_values(0)

    if len(agg) > 0:
        agg = agg[['Close']].rename(columns={'Close': 'AGG'})
        agg.index = pd.to_datetime(agg.index).tz_localize(None)
        agg.index.name = 'Date'
        print(f"  AGG data: {len(agg)} records from {agg.index.min().strftime('%Y-%m-%d')}")
        return agg

    return None


def fetch_cdi_data():
    """Fetch CDI historical data from BCB in chunks"""
    print("Fetching CDI data from BCB...")
    data = fetch_bcb_series_chunked(12, 1995)

    if not data:
        print("  Failed to fetch CDI data")
        return None

    df = pd.DataFrame(data)
    df['data'] = pd.to_datetime(df['data'], format='%d/%m/%Y')
    df['valor'] = pd.to_numeric(df['valor'], errors='coerce')
    df = df.dropna()
    df = df.set_index('data')
    df.index.name = 'Date'
    df = df.rename(columns={'valor': 'CDI_daily_rate'})
    # CDI is given as daily rate in %
    df['CDI_factor'] = 1 + (df['CDI_daily_rate'] / 100)
    return df


def fetch_usdbrl_data():
    """Fetch USD/BRL exchange rate from BCB (PTAX)"""
    print("Fetching USD/BRL (PTAX) from BCB...")
    data = fetch_bcb_series_chunked(1, 1995)

    if not data:
        print("  Falling back to Yahoo Finance...")
        fx = yf.download('BRL=X', start='1995-01-01', progress=False)
        if isinstance(fx.columns, pd.MultiIndex):
            fx.columns = fx.columns.get_level_values(0)
        fx = fx[['Close']].rename(columns={'Close': 'USDBRL'})
        fx.index = pd.to_datetime(fx.index).tz_localize(None)
        fx.index.name = 'Date'
        return fx

    df = pd.DataFrame(data)
    df['data'] = pd.to_datetime(df['data'], format='%d/%m/%Y')
    df['valor'] = pd.to_numeric(df['valor'], errors='coerce')
    df = df.dropna()
    df = df.set_index('data')
    df.index.name = 'Date'
    df = df.rename(columns={'valor': 'USDBRL'})
    return df


def fetch_all_data(use_cache=True):
    """Fetch all data and merge into a single DataFrame"""

    if use_cache and os.path.exists(DATA_CACHE_FILE):
        print(f"Loading cached data from {DATA_CACHE_FILE}...")
        df = pd.read_pickle(DATA_CACHE_FILE)
        print(f"Loaded {len(df)} records from cache")
        return df

    sp500 = fetch_sp500_data()
    ibov = fetch_ibovespa_data()
    cdi = fetch_cdi_data()
    usdbrl = fetch_usdbrl_data()
    ust = fetch_us_treasury_data()
    tbill = fetch_fed_funds_rate()
    agg = fetch_agg_data()

    if cdi is None:
        raise Exception("Failed to fetch CDI data")

    # Calculate cumulative CDI
    cdi['CDI_cumulative'] = cdi['CDI_factor'].cumprod()
    cdi['CDI_index'] = 100 * cdi['CDI_cumulative'] / cdi['CDI_cumulative'].iloc[0]

    # Calculate cumulative T-Bill returns if available
    if tbill is not None:
        tbill['TBILL_cumulative'] = tbill['TBILL_factor'].cumprod()
        tbill['TBILL_index'] = 100 * tbill['TBILL_cumulative'] / tbill['TBILL_cumulative'].iloc[0]

    # Find common date range for core data (SP500, CDI, USDBRL)
    start_date = max(sp500.index.min(), cdi.index.min(), usdbrl.index.min())
    end_date = min(sp500.index.max(), cdi.index.max(), usdbrl.index.max())

    # Also include Ibovespa in common range
    if ibov is not None and len(ibov) > 0:
        start_date = max(start_date, ibov.index.min())
        end_date = min(end_date, ibov.index.max())

    print(f"\nCommon data range: {start_date.strftime('%Y-%m-%d')} to {end_date.strftime('%Y-%m-%d')}")

    # Filter to common range
    sp500 = sp500[start_date:end_date]
    cdi = cdi[start_date:end_date]
    usdbrl = usdbrl[start_date:end_date]

    # Build merged dataframe
    merged = pd.concat([
        sp500[['SP500']],
        cdi[['CDI_daily_rate', 'CDI_factor', 'CDI_index']],
        usdbrl[['USDBRL']]
    ], axis=1)

    # Add Ibovespa if available
    if ibov is not None and len(ibov) > 0:
        ibov_filtered = ibov[start_date:end_date]
        merged = pd.concat([merged, ibov_filtered[['IBOV']]], axis=1)

    # Add US Treasury/T-Bill data if available
    if ust is not None and len(ust) > 0:
        ust_filtered = ust[start_date:end_date]
        if len(ust_filtered) > 0:
            merged = pd.concat([merged, ust_filtered[['UST']]], axis=1)

    if tbill is not None and len(tbill) > 0:
        tbill_filtered = tbill[start_date:end_date]
        if len(tbill_filtered) > 0:
            merged = pd.concat([merged, tbill_filtered[['TBILL_rate', 'TBILL_index']]], axis=1)

    # Add AGG (US Aggregate Bond) if available
    if agg is not None and len(agg) > 0:
        agg_filtered = agg[start_date:end_date]
        if len(agg_filtered) > 0:
            merged = pd.concat([merged, agg_filtered[['AGG']]], axis=1)

    # Forward fill missing values (weekends/holidays differ between markets)
    merged = merged.ffill()

    # Normalize indices to start at 100
    first_valid_idx = merged.dropna(subset=['SP500', 'CDI_index', 'USDBRL']).index[0]
    first_row = merged.loc[first_valid_idx]

    merged['SP500_index'] = 100 * merged['SP500'] / first_row['SP500']

    if 'IBOV' in merged.columns:
        first_ibov = merged['IBOV'].dropna().iloc[0]
        merged['IBOV_index'] = 100 * merged['IBOV'] / first_ibov

    if 'UST' in merged.columns:
        first_ust = merged['UST'].dropna().iloc[0]
        merged['UST_index'] = 100 * merged['UST'] / first_ust

    initial_fx = first_row['USDBRL']

    # Calculate cross-currency indices
    # CDI in USD terms
    merged['CDI_USD_index'] = merged['CDI_index'] * (initial_fx / merged['USDBRL'])

    # SP500 in BRL terms
    merged['SP500_BRL_index'] = merged['SP500_index'] * (merged['USDBRL'] / initial_fx)

    # Ibovespa in USD terms
    if 'IBOV_index' in merged.columns:
        merged['IBOV_USD_index'] = merged['IBOV_index'] * (initial_fx / merged['USDBRL'])

    # US Treasury in BRL terms
    if 'UST_index' in merged.columns:
        merged['UST_BRL_index'] = merged['UST_index'] * (merged['USDBRL'] / initial_fx)

    if 'TBILL_index' in merged.columns:
        merged['TBILL_BRL_index'] = merged['TBILL_index'] * (merged['USDBRL'] / initial_fx)

    # AGG index and BRL conversion
    if 'AGG' in merged.columns:
        first_agg = merged['AGG'].dropna().iloc[0]
        merged['AGG_index'] = 100 * merged['AGG'] / first_agg
        merged['AGG_BRL_index'] = merged['AGG_index'] * (merged['USDBRL'] / initial_fx)

    # Save to cache
    merged.to_pickle(DATA_CACHE_FILE)
    print(f"\nData cached to {DATA_CACHE_FILE}")
    print(f"Columns available: {merged.columns.tolist()}")

    return merged


def get_daily_data_sample(df, n=20):
    """Get a sample of daily data for display"""
    return df.head(n)


if __name__ == "__main__":
    # Force refresh cache
    if os.path.exists(DATA_CACHE_FILE):
        os.remove(DATA_CACHE_FILE)

    df = fetch_all_data(use_cache=False)
    print("\nData columns:", df.columns.tolist())
    print("\nFirst 10 rows:")
    print(df.head(10))
    print("\nLast 10 rows:")
    print(df.tail(10))
