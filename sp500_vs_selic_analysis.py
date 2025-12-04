"""
Financial Analysis: S&P 500 vs Brazilian SELIC/CDI (Dollarized)
Comparing rolling 3, 5, and 15-year returns
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import yfinance as yf
import requests
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Set style for plots
plt.style.use('seaborn-v0_8-whitegrid')

def fetch_sp500_data(start_date='1995-01-01'):
    """Fetch S&P 500 historical data from Yahoo Finance"""
    print("Fetching S&P 500 data...")
    sp500 = yf.download('^GSPC', start=start_date, end=datetime.now().strftime('%Y-%m-%d'), progress=False)
    # Handle MultiIndex columns from newer yfinance
    if isinstance(sp500.columns, pd.MultiIndex):
        sp500.columns = sp500.columns.get_level_values(0)
    sp500 = sp500[['Close']].rename(columns={'Close': 'SP500'})
    sp500.index = pd.to_datetime(sp500.index).tz_localize(None)
    return sp500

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

def fetch_cdi_data():
    """Fetch CDI historical data from BCB in chunks"""
    print("Fetching CDI data from BCB (in chunks)...")
    # Series 12 is daily CDI rate
    data = fetch_bcb_series_chunked(12, 1995)

    if not data:
        print("  Failed to fetch CDI data")
        return None

    df = pd.DataFrame(data)
    df['data'] = pd.to_datetime(df['data'], format='%d/%m/%Y')
    df['valor'] = pd.to_numeric(df['valor'], errors='coerce')
    df = df.dropna()
    df = df.set_index('data')
    df = df.rename(columns={'valor': 'CDI_daily'})
    # CDI is given as daily rate in %
    df['CDI_factor'] = 1 + (df['CDI_daily'] / 100)
    print(f"  CDI data: {len(df)} records from {df.index.min().strftime('%Y-%m-%d')} to {df.index.max().strftime('%Y-%m-%d')}")
    return df

def fetch_usdbrl_data():
    """Fetch USD/BRL exchange rate from BCB (PTAX) in chunks"""
    print("Fetching USD/BRL (PTAX) from BCB (in chunks)...")
    # Series 1 is PTAX sell rate
    data = fetch_bcb_series_chunked(1, 1995)

    if not data:
        print("  Falling back to Yahoo Finance...")
        fx = yf.download('BRL=X', start='1995-01-01', progress=False)
        if isinstance(fx.columns, pd.MultiIndex):
            fx.columns = fx.columns.get_level_values(0)
        fx = fx[['Close']].rename(columns={'Close': 'USDBRL'})
        fx.index = pd.to_datetime(fx.index).tz_localize(None)
        return fx

    df = pd.DataFrame(data)
    df['data'] = pd.to_datetime(df['data'], format='%d/%m/%Y')
    df['valor'] = pd.to_numeric(df['valor'], errors='coerce')
    df = df.dropna()
    df = df.set_index('data')
    df = df.rename(columns={'valor': 'USDBRL'})
    print(f"  USD/BRL data: {len(df)} records from {df.index.min().strftime('%Y-%m-%d')} to {df.index.max().strftime('%Y-%m-%d')}")
    return df

def calculate_cumulative_cdi(cdi_df):
    """Calculate cumulative CDI returns"""
    cdi_df = cdi_df.copy()
    cdi_df['CDI_cumulative'] = cdi_df['CDI_factor'].cumprod()
    # Normalize to start at 100
    cdi_df['CDI_index'] = 100 * cdi_df['CDI_cumulative'] / cdi_df['CDI_cumulative'].iloc[0]
    return cdi_df

def resample_to_monthly(df, column, method='last'):
    """Resample daily data to monthly"""
    if method == 'last':
        return df[[column]].resample('M').last()
    elif method == 'mean':
        return df[[column]].resample('M').mean()

def main():
    print("=" * 60)
    print("S&P 500 vs SELIC/CDI (Dollarized) Analysis")
    print("=" * 60)
    print()

    # Fetch all data
    sp500 = fetch_sp500_data('1995-01-01')
    cdi = fetch_cdi_data()
    usdbrl = fetch_usdbrl_data()

    if cdi is None:
        print("Failed to fetch CDI data. Exiting.")
        return

    # Calculate cumulative CDI
    cdi = calculate_cumulative_cdi(cdi)

    # Find common date range
    start_date = max(sp500.index.min(), cdi.index.min(), usdbrl.index.min())
    end_date = min(sp500.index.max(), cdi.index.max(), usdbrl.index.max())

    print(f"\nCommon data range: {start_date.strftime('%Y-%m-%d')} to {end_date.strftime('%Y-%m-%d')}")

    # Filter to common range
    sp500 = sp500[start_date:end_date]
    cdi = cdi[start_date:end_date]
    usdbrl = usdbrl[start_date:end_date]

    # Resample to monthly
    sp500_monthly = resample_to_monthly(sp500, 'SP500')
    cdi_monthly = resample_to_monthly(cdi, 'CDI_index')
    usdbrl_monthly = resample_to_monthly(usdbrl, 'USDBRL')

    # Merge all data
    merged = pd.concat([sp500_monthly, cdi_monthly, usdbrl_monthly], axis=1).dropna()

    # Normalize S&P 500 to start at 100
    merged['SP500_index'] = 100 * merged['SP500'] / merged['SP500'].iloc[0]

    # Convert CDI to USD terms (dollarized)
    # CDI grows in BRL, but we need to adjust for BRL depreciation against USD
    # CDI_USD = CDI_BRL * (initial_USDBRL / current_USDBRL)
    initial_fx = merged['USDBRL'].iloc[0]
    merged['CDI_USD_index'] = merged['CDI_index'] * (initial_fx / merged['USDBRL'])

    print(f"\nInitial USD/BRL rate: {initial_fx:.4f}")
    print(f"Final USD/BRL rate: {merged['USDBRL'].iloc[-1]:.4f}")
    print(f"BRL depreciation: {((merged['USDBRL'].iloc[-1] / initial_fx) - 1) * 100:.1f}%")

    # Calculate rolling returns
    merged['SP500_3y'] = (merged['SP500_index'] / merged['SP500_index'].shift(36) - 1) * 100
    merged['SP500_5y'] = (merged['SP500_index'] / merged['SP500_index'].shift(60) - 1) * 100
    merged['SP500_15y'] = (merged['SP500_index'] / merged['SP500_index'].shift(180) - 1) * 100

    merged['CDI_USD_3y'] = (merged['CDI_USD_index'] / merged['CDI_USD_index'].shift(36) - 1) * 100
    merged['CDI_USD_5y'] = (merged['CDI_USD_index'] / merged['CDI_USD_index'].shift(60) - 1) * 100
    merged['CDI_USD_15y'] = (merged['CDI_USD_index'] / merged['CDI_USD_index'].shift(180) - 1) * 100

    # Print summary statistics
    print("\n" + "=" * 60)
    print("SUMMARY STATISTICS - Rolling Period Returns (%)")
    print("=" * 60)

    for years in [3, 5, 15]:
        sp_col = f'SP500_{years}y'
        cdi_col = f'CDI_USD_{years}y'

        sp_data = merged[sp_col].dropna()
        cdi_data = merged[cdi_col].dropna()

        if len(sp_data) > 0 and len(cdi_data) > 0:
            print(f"\n{years}-Year Rolling Returns:")
            print("-" * 50)
            print(f"{'Metric':<20} {'S&P 500':>15} {'CDI (USD)':>15}")
            print("-" * 50)
            print(f"{'Mean':.<20} {sp_data.mean():>14.1f}% {cdi_data.mean():>14.1f}%")
            print(f"{'Median':.<20} {sp_data.median():>14.1f}% {cdi_data.median():>14.1f}%")
            print(f"{'Std Dev':.<20} {sp_data.std():>14.1f}% {cdi_data.std():>14.1f}%")
            print(f"{'Min':.<20} {sp_data.min():>14.1f}% {cdi_data.min():>14.1f}%")
            print(f"{'Max':.<20} {sp_data.max():>14.1f}% {cdi_data.max():>14.1f}%")

            # Calculate win rate
            valid_comparison = merged[[sp_col, cdi_col]].dropna()
            sp_wins = (valid_comparison[sp_col] > valid_comparison[cdi_col]).sum()
            total = len(valid_comparison)
            if total > 0:
                print(f"\n{'S&P 500 Win Rate':.<20} {sp_wins/total*100:>14.1f}%")
                print(f"{'CDI (USD) Win Rate':.<20} {(1-sp_wins/total)*100:>14.1f}%")

    # Create visualizations
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Plot 1: Cumulative performance (normalized)
    ax1 = axes[0, 0]
    ax1.plot(merged.index, merged['SP500_index'], label='S&P 500', linewidth=1.5, color='blue')
    ax1.plot(merged.index, merged['CDI_USD_index'], label='CDI (Dollarized)', linewidth=1.5, color='green')
    ax1.set_title('Cumulative Performance (Normalized to 100)', fontsize=12, fontweight='bold')
    ax1.set_xlabel('Date')
    ax1.set_ylabel('Index Value')
    ax1.legend()
    ax1.set_yscale('log')

    # Plot 2: 3-Year Rolling Returns
    ax2 = axes[0, 1]
    valid_3y = merged[['SP500_3y', 'CDI_USD_3y']].dropna()
    if len(valid_3y) > 0:
        ax2.plot(valid_3y.index, valid_3y['SP500_3y'], label='S&P 500', linewidth=1, alpha=0.8, color='blue')
        ax2.plot(valid_3y.index, valid_3y['CDI_USD_3y'], label='CDI (Dollarized)', linewidth=1, alpha=0.8, color='green')
        ax2.axhline(y=0, color='red', linestyle='--', alpha=0.5)
    ax2.set_title('3-Year Rolling Returns (%)', fontsize=12, fontweight='bold')
    ax2.set_xlabel('Date')
    ax2.set_ylabel('Return (%)')
    ax2.legend()

    # Plot 3: 5-Year Rolling Returns
    ax3 = axes[1, 0]
    valid_5y = merged[['SP500_5y', 'CDI_USD_5y']].dropna()
    if len(valid_5y) > 0:
        ax3.plot(valid_5y.index, valid_5y['SP500_5y'], label='S&P 500', linewidth=1, alpha=0.8, color='blue')
        ax3.plot(valid_5y.index, valid_5y['CDI_USD_5y'], label='CDI (Dollarized)', linewidth=1, alpha=0.8, color='green')
        ax3.axhline(y=0, color='red', linestyle='--', alpha=0.5)
    ax3.set_title('5-Year Rolling Returns (%)', fontsize=12, fontweight='bold')
    ax3.set_xlabel('Date')
    ax3.set_ylabel('Return (%)')
    ax3.legend()

    # Plot 4: 15-Year Rolling Returns
    ax4 = axes[1, 1]
    valid_15y = merged[['SP500_15y', 'CDI_USD_15y']].dropna()
    if len(valid_15y) > 0:
        ax4.plot(valid_15y.index, valid_15y['SP500_15y'], label='S&P 500', linewidth=1, alpha=0.8, color='blue')
        ax4.plot(valid_15y.index, valid_15y['CDI_USD_15y'], label='CDI (Dollarized)', linewidth=1, alpha=0.8, color='green')
        ax4.axhline(y=0, color='red', linestyle='--', alpha=0.5)
    else:
        ax4.text(0.5, 0.5, 'Insufficient data for 15-year analysis',
                ha='center', va='center', transform=ax4.transAxes)
    ax4.set_title('15-Year Rolling Returns (%)', fontsize=12, fontweight='bold')
    ax4.set_xlabel('Date')
    ax4.set_ylabel('Return (%)')
    ax4.legend()

    plt.tight_layout()
    plt.savefig('sp500_vs_cdi_rolling_returns.png', dpi=150, bbox_inches='tight')
    print("\n\nChart saved as 'sp500_vs_cdi_rolling_returns.png'")

    # Create comparison distribution plot
    fig2, axes2 = plt.subplots(1, 3, figsize=(15, 5))

    for idx, years in enumerate([3, 5, 15]):
        ax = axes2[idx]
        sp_col = f'SP500_{years}y'
        cdi_col = f'CDI_USD_{years}y'

        valid_data = merged[[sp_col, cdi_col]].dropna()

        if len(valid_data) > 10:
            ax.hist(valid_data[sp_col], bins=30, alpha=0.6, label='S&P 500', color='blue')
            ax.hist(valid_data[cdi_col], bins=30, alpha=0.6, label='CDI (USD)', color='green')
            ax.axvline(valid_data[sp_col].mean(), color='blue', linestyle='--', linewidth=2, label=f'S&P Mean: {valid_data[sp_col].mean():.1f}%')
            ax.axvline(valid_data[cdi_col].mean(), color='green', linestyle='--', linewidth=2, label=f'CDI Mean: {valid_data[cdi_col].mean():.1f}%')
            ax.set_title(f'{years}-Year Returns Distribution', fontsize=12, fontweight='bold')
            ax.set_xlabel('Return (%)')
            ax.set_ylabel('Frequency')
            ax.legend(fontsize=8)
        else:
            ax.text(0.5, 0.5, f'Insufficient data for {years}-year',
                   ha='center', va='center', transform=ax.transAxes)
            ax.set_title(f'{years}-Year Returns Distribution', fontsize=12, fontweight='bold')

    plt.tight_layout()
    plt.savefig('sp500_vs_cdi_distributions.png', dpi=150, bbox_inches='tight')
    print("Distribution chart saved as 'sp500_vs_cdi_distributions.png'")

    # Create scatter plot comparison
    fig3, ax = plt.subplots(figsize=(12, 6))

    valid = merged[['SP500_5y', 'CDI_USD_5y']].dropna()
    if len(valid) > 0:
        colors = ['green' if x > y else 'blue' for x, y in zip(valid['CDI_USD_5y'], valid['SP500_5y'])]
        ax.scatter(valid['SP500_5y'], valid['CDI_USD_5y'], c=colors, alpha=0.5, s=20)

        # Add diagonal line
        min_val = min(valid['SP500_5y'].min(), valid['CDI_USD_5y'].min())
        max_val = max(valid['SP500_5y'].max(), valid['CDI_USD_5y'].max())
        ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Equal Returns')

        ax.set_xlabel('S&P 500 5-Year Return (%)', fontsize=11)
        ax.set_ylabel('CDI (Dollarized) 5-Year Return (%)', fontsize=11)
        ax.set_title('5-Year Rolling Returns: S&P 500 vs CDI (Dollarized)\nBlue = S&P 500 wins, Green = CDI wins', fontsize=12, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('sp500_vs_cdi_scatter.png', dpi=150, bbox_inches='tight')
    print("Scatter plot saved as 'sp500_vs_cdi_scatter.png'")

    # Save data to CSV
    output_cols = ['SP500', 'SP500_index', 'CDI_index', 'USDBRL', 'CDI_USD_index',
                   'SP500_3y', 'CDI_USD_3y', 'SP500_5y', 'CDI_USD_5y', 'SP500_15y', 'CDI_USD_15y']
    merged[output_cols].to_csv('sp500_vs_cdi_data.csv')
    print("Data saved as 'sp500_vs_cdi_data.csv'")

    # Final summary
    print("\n" + "=" * 60)
    print("FINAL ANALYSIS SUMMARY")
    print("=" * 60)

    # Total period return
    total_sp500 = (merged['SP500_index'].iloc[-1] / merged['SP500_index'].iloc[0] - 1) * 100
    total_cdi_usd = (merged['CDI_USD_index'].iloc[-1] / merged['CDI_USD_index'].iloc[0] - 1) * 100

    years_total = (merged.index[-1] - merged.index[0]).days / 365.25

    sp500_cagr = ((merged['SP500_index'].iloc[-1] / merged['SP500_index'].iloc[0]) ** (1/years_total) - 1) * 100
    cdi_usd_cagr = ((merged['CDI_USD_index'].iloc[-1] / merged['CDI_USD_index'].iloc[0]) ** (1/years_total) - 1) * 100

    print(f"\nTotal Period: {years_total:.1f} years ({merged.index[0].strftime('%Y-%m')} to {merged.index[-1].strftime('%Y-%m')})")
    print(f"\n{'Metric':<25} {'S&P 500':>15} {'CDI (USD)':>15}")
    print("-" * 55)
    print(f"{'Total Return':.<25} {total_sp500:>14.1f}% {total_cdi_usd:>14.1f}%")
    print(f"{'CAGR':.<25} {sp500_cagr:>14.2f}% {cdi_usd_cagr:>14.2f}%")

    print("\n" + "=" * 60)
    print("Analysis complete!")
    print("=" * 60)

if __name__ == "__main__":
    main()
