"""
Interactive Financial Analysis Dashboard
S&P 500 vs CDI vs Ibovespa vs US Treasuries
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
from data_fetcher import fetch_all_data
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(
    page_title="Financial Analysis Dashboard",
    page_icon="📈",
    layout="wide"
)

# Asset configuration
ASSETS = {
    'SP500': {'name': 'S&P 500', 'color': 'blue', 'type': 'equity', 'country': 'US'},
    'CDI': {'name': 'CDI (100%)', 'color': 'green', 'type': 'fixed_income', 'country': 'BR'},
    'IBOV': {'name': 'Ibovespa', 'color': 'orange', 'type': 'equity', 'country': 'BR'},
    'TBILL': {'name': 'US T-Bill', 'color': 'purple', 'type': 'fixed_income', 'country': 'US'},
    'AGG': {'name': 'US Agg Bond', 'color': 'red', 'type': 'fixed_income', 'country': 'US'},
}


@st.cache_data(ttl=3600)
def load_data():
    """Load and cache the financial data"""
    return fetch_all_data(use_cache=True)


def calculate_return(start_value, end_value):
    """Calculate percentage return"""
    if start_value == 0 or pd.isna(start_value):
        return np.nan
    return ((end_value / start_value) - 1) * 100


def calculate_cagr(total_return_pct, years):
    """Calculate CAGR from total return percentage"""
    if years == 0:
        return np.nan
    return ((1 + total_return_pct / 100) ** (1 / years) - 1) * 100


def annualize_return(total_return_pct, years):
    """Convert total return to annualized return (CAGR)"""
    return calculate_cagr(total_return_pct, years)


def get_period_analysis(df, start_date, end_date):
    """Get analysis for a specific period with all 4 assets"""
    mask = (df.index >= start_date) & (df.index <= end_date)
    period_df = df[mask].copy()

    if len(period_df) < 2:
        return None

    result = {
        'start_date': period_df.index[0],
        'end_date': period_df.index[-1],
        'days': (period_df.index[-1] - period_df.index[0]).days,
        'years': (period_df.index[-1] - period_df.index[0]).days / 365.25,
    }

    # USD/BRL
    fx_start = period_df['USDBRL'].dropna().iloc[0]
    fx_end = period_df['USDBRL'].dropna().iloc[-1]
    result['usdbrl_start'] = fx_start
    result['usdbrl_end'] = fx_end
    result['brl_change'] = calculate_return(fx_start, fx_end)

    # S&P 500 (native: USD)
    sp_start = period_df['SP500'].dropna().iloc[0]
    sp_end = period_df['SP500'].dropna().iloc[-1]
    result['sp500_usd_return'] = calculate_return(sp_start, sp_end)
    result['sp500_usd_cagr'] = annualize_return(result['sp500_usd_return'], result['years'])
    result['sp500_brl_return'] = ((1 + result['sp500_usd_return']/100) * (1 + result['brl_change']/100) - 1) * 100
    result['sp500_brl_cagr'] = annualize_return(result['sp500_brl_return'], result['years'])

    # CDI (native: BRL)
    cdi_start = period_df['CDI_index'].dropna().iloc[0]
    cdi_end = period_df['CDI_index'].dropna().iloc[-1]
    result['cdi_brl_return'] = calculate_return(cdi_start, cdi_end)
    result['cdi_brl_cagr'] = annualize_return(result['cdi_brl_return'], result['years'])
    result['cdi_usd_return'] = ((1 + result['cdi_brl_return']/100) / (1 + result['brl_change']/100) - 1) * 100
    result['cdi_usd_cagr'] = annualize_return(result['cdi_usd_return'], result['years'])

    # Ibovespa (native: BRL)
    if 'IBOV' in period_df.columns:
        ibov_data = period_df['IBOV'].dropna()
        if len(ibov_data) > 1:
            ibov_start = ibov_data.iloc[0]
            ibov_end = ibov_data.iloc[-1]
            result['ibov_brl_return'] = calculate_return(ibov_start, ibov_end)
            result['ibov_brl_cagr'] = annualize_return(result['ibov_brl_return'], result['years'])
            result['ibov_usd_return'] = ((1 + result['ibov_brl_return']/100) / (1 + result['brl_change']/100) - 1) * 100
            result['ibov_usd_cagr'] = annualize_return(result['ibov_usd_return'], result['years'])

    # US T-Bill (native: USD)
    if 'TBILL_index' in period_df.columns:
        tbill_data = period_df['TBILL_index'].dropna()
        if len(tbill_data) > 1:
            tbill_start = tbill_data.iloc[0]
            tbill_end = tbill_data.iloc[-1]
            result['tbill_usd_return'] = calculate_return(tbill_start, tbill_end)
            result['tbill_usd_cagr'] = annualize_return(result['tbill_usd_return'], result['years'])
            result['tbill_brl_return'] = ((1 + result['tbill_usd_return']/100) * (1 + result['brl_change']/100) - 1) * 100
            result['tbill_brl_cagr'] = annualize_return(result['tbill_brl_return'], result['years'])

    # AGG - US Aggregate Bond (native: USD)
    if 'AGG_index' in period_df.columns:
        agg_data = period_df['AGG_index'].dropna()
        if len(agg_data) > 1:
            agg_start = agg_data.iloc[0]
            agg_end = agg_data.iloc[-1]
            result['agg_usd_return'] = calculate_return(agg_start, agg_end)
            result['agg_usd_cagr'] = annualize_return(result['agg_usd_return'], result['years'])
            result['agg_brl_return'] = ((1 + result['agg_usd_return']/100) * (1 + result['brl_change']/100) - 1) * 100
            result['agg_brl_cagr'] = annualize_return(result['agg_brl_return'], result['years'])

    # Create normalized series for plotting
    period_df = period_df.copy()
    period_df['SP500_norm'] = 100 * period_df['SP500'] / sp_start
    period_df['CDI_norm'] = 100 * period_df['CDI_index'] / cdi_start
    period_df['CDI_USD_norm'] = period_df['CDI_norm'] * (fx_start / period_df['USDBRL'])
    period_df['SP500_BRL_norm'] = period_df['SP500_norm'] * (period_df['USDBRL'] / fx_start)

    if 'IBOV' in period_df.columns and 'ibov_brl_return' in result:
        period_df['IBOV_norm'] = 100 * period_df['IBOV'] / ibov_start
        period_df['IBOV_USD_norm'] = period_df['IBOV_norm'] * (fx_start / period_df['USDBRL'])

    if 'TBILL_index' in period_df.columns and 'tbill_usd_return' in result:
        period_df['TBILL_norm'] = 100 * period_df['TBILL_index'] / tbill_start
        period_df['TBILL_BRL_norm'] = period_df['TBILL_norm'] * (period_df['USDBRL'] / fx_start)

    if 'AGG_index' in period_df.columns and 'agg_usd_return' in result:
        period_df['AGG_norm'] = 100 * period_df['AGG_index'] / agg_start
        period_df['AGG_BRL_norm'] = period_df['AGG_norm'] * (period_df['USDBRL'] / fx_start)

    result['df'] = period_df

    return result


def calculate_all_rolling_periods(df, period_years):
    """Calculate returns for all possible start dates for a given period"""
    results = []
    period_days = int(period_years * 365.25)

    # Get monthly start dates
    monthly_dates = df.resample('M').first().index

    for start_date in monthly_dates:
        end_date = start_date + timedelta(days=period_days)

        if end_date > df.index.max():
            break

        analysis = get_period_analysis(df, start_date, end_date)
        if analysis:
            row = {
                'start_date': start_date,
                'end_date': analysis['end_date'],
                'years': analysis['years'],
                'brl_change': analysis['brl_change'],

                # Total returns
                'sp500_usd_return': analysis['sp500_usd_return'],
                'sp500_brl_return': analysis['sp500_brl_return'],
                'cdi_usd_return': analysis['cdi_usd_return'],
                'cdi_brl_return': analysis['cdi_brl_return'],

                # Annualized returns (CAGR)
                'sp500_usd_cagr': analysis['sp500_usd_cagr'],
                'sp500_brl_cagr': analysis['sp500_brl_cagr'],
                'cdi_usd_cagr': analysis['cdi_usd_cagr'],
                'cdi_brl_cagr': analysis['cdi_brl_cagr'],
            }

            # Add Ibovespa if available
            if 'ibov_brl_return' in analysis:
                row['ibov_usd_return'] = analysis['ibov_usd_return']
                row['ibov_brl_return'] = analysis['ibov_brl_return']
                row['ibov_usd_cagr'] = analysis['ibov_usd_cagr']
                row['ibov_brl_cagr'] = analysis['ibov_brl_cagr']

            # Add T-Bill if available
            if 'tbill_usd_return' in analysis:
                row['tbill_usd_return'] = analysis['tbill_usd_return']
                row['tbill_brl_return'] = analysis['tbill_brl_return']
                row['tbill_usd_cagr'] = analysis['tbill_usd_cagr']
                row['tbill_brl_cagr'] = analysis['tbill_brl_cagr']

            # Add AGG if available
            if 'agg_usd_return' in analysis:
                row['agg_usd_return'] = analysis['agg_usd_return']
                row['agg_brl_return'] = analysis['agg_brl_return']
                row['agg_usd_cagr'] = analysis['agg_usd_cagr']
                row['agg_brl_cagr'] = analysis['agg_brl_cagr']

            results.append(row)

    return pd.DataFrame(results)


def main():
    st.title("📈 Financial Analysis Dashboard")
    st.markdown("**Compare S&P 500, CDI, Ibovespa, US T-Bills, and US Agg Bond in USD and BRL**")

    # Load data
    with st.spinner("Loading financial data..."):
        df = load_data()

    st.success(f"Data loaded: {df.index.min().strftime('%Y-%m-%d')} to {df.index.max().strftime('%Y-%m-%d')}")

    # Show available assets
    available_assets = ['S&P 500', 'CDI']
    if 'IBOV' in df.columns:
        available_assets.append('Ibovespa')
    if 'TBILL_index' in df.columns:
        available_assets.append('US T-Bill')
    if 'AGG_index' in df.columns:
        available_assets.append('US Agg Bond (AGG)')

    st.info(f"Available assets: {', '.join(available_assets)}")

    # Create tabs
    tab1, tab2, tab3, tab4 = st.tabs([
        "📊 Raw Data",
        "🔍 Custom Period Analysis",
        "📈 Rolling Period Analysis",
        "🏆 Win Rate Summary"
    ])

    # TAB 1: Raw Data
    with tab1:
        st.header("Daily Data")
        st.markdown("View the raw daily data for all assets")

        col1, col2 = st.columns(2)
        with col1:
            data_start = st.date_input(
                "From",
                value=df.index.max() - timedelta(days=30),
                min_value=df.index.min().date(),
                max_value=df.index.max().date(),
                key="data_start"
            )
        with col2:
            data_end = st.date_input(
                "To",
                value=df.index.max(),
                min_value=df.index.min().date(),
                max_value=df.index.max().date(),
                key="data_end"
            )

        # Select columns to display
        display_cols = ['SP500', 'CDI_daily_rate', 'CDI_index', 'USDBRL']
        col_names = ['S&P 500', 'CDI Rate (%/day)', 'CDI Index', 'USD/BRL']

        if 'IBOV' in df.columns:
            display_cols.append('IBOV')
            col_names.append('Ibovespa')

        if 'TBILL_rate' in df.columns:
            display_cols.extend(['TBILL_rate', 'TBILL_index'])
            col_names.extend(['T-Bill Rate (%)', 'T-Bill Index'])

        if 'AGG' in df.columns:
            display_cols.extend(['AGG', 'AGG_index'])
            col_names.extend(['AGG Price', 'AGG Index'])

        # Filter and display data
        mask = (df.index >= pd.Timestamp(data_start)) & (df.index <= pd.Timestamp(data_end))
        display_df = df[mask][display_cols].copy()
        display_df.columns = col_names

        st.dataframe(display_df, use_container_width=True, height=400)

        # Download button
        csv = display_df.to_csv()
        st.download_button(
            label="Download CSV",
            data=csv,
            file_name=f"financial_data_{data_start}_{data_end}.csv",
            mime="text/csv"
        )

    # TAB 2: Custom Period Analysis
    with tab2:
        st.header("Custom Period Comparison")

        col1, col2 = st.columns(2)
        with col1:
            start_date = st.date_input(
                "Start Date",
                value=datetime(2010, 1, 1),
                min_value=df.index.min().date(),
                max_value=df.index.max().date(),
                key="analysis_start"
            )
        with col2:
            end_date = st.date_input(
                "End Date",
                value=df.index.max(),
                min_value=df.index.min().date(),
                max_value=df.index.max().date(),
                key="analysis_end"
            )

        if start_date >= end_date:
            st.error("End date must be after start date")
        else:
            analysis = get_period_analysis(df, pd.Timestamp(start_date), pd.Timestamp(end_date))

            if analysis:
                st.subheader(f"Period: {analysis['start_date'].strftime('%Y-%m-%d')} to {analysis['end_date'].strftime('%Y-%m-%d')} ({analysis['years']:.1f} years)")

                # FX Summary
                st.markdown("### 💱 Exchange Rate")
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("USD/BRL Start", f"{analysis['usdbrl_start']:.4f}")
                with col2:
                    st.metric("USD/BRL End", f"{analysis['usdbrl_end']:.4f}")
                with col3:
                    delta_color = "inverse" if analysis['brl_change'] > 0 else "normal"
                    st.metric("BRL Change", f"{analysis['brl_change']:.1f}%", delta_color=delta_color)

                # Results tables
                st.markdown("---")

                col1, col2 = st.columns(2)

                with col1:
                    st.markdown("### 🇺🇸 USD Base")

                    usd_data = {
                        'Asset': [],
                        'Total Return': [],
                        'Annualized (CAGR)': []
                    }

                    usd_data['Asset'].append('S&P 500')
                    usd_data['Total Return'].append(f"{analysis['sp500_usd_return']:.1f}%")
                    usd_data['Annualized (CAGR)'].append(f"{analysis['sp500_usd_cagr']:.2f}%")

                    usd_data['Asset'].append('CDI (dollarized)')
                    usd_data['Total Return'].append(f"{analysis['cdi_usd_return']:.1f}%")
                    usd_data['Annualized (CAGR)'].append(f"{analysis['cdi_usd_cagr']:.2f}%")

                    if 'ibov_usd_return' in analysis:
                        usd_data['Asset'].append('Ibovespa (dollarized)')
                        usd_data['Total Return'].append(f"{analysis['ibov_usd_return']:.1f}%")
                        usd_data['Annualized (CAGR)'].append(f"{analysis['ibov_usd_cagr']:.2f}%")

                    if 'tbill_usd_return' in analysis:
                        usd_data['Asset'].append('US T-Bill')
                        usd_data['Total Return'].append(f"{analysis['tbill_usd_return']:.1f}%")
                        usd_data['Annualized (CAGR)'].append(f"{analysis['tbill_usd_cagr']:.2f}%")

                    if 'agg_usd_return' in analysis:
                        usd_data['Asset'].append('US Agg Bond (AGG)')
                        usd_data['Total Return'].append(f"{analysis['agg_usd_return']:.1f}%")
                        usd_data['Annualized (CAGR)'].append(f"{analysis['agg_usd_cagr']:.2f}%")

                    st.dataframe(pd.DataFrame(usd_data), use_container_width=True, hide_index=True)

                with col2:
                    st.markdown("### 🇧🇷 BRL Base")

                    brl_data = {
                        'Asset': [],
                        'Total Return': [],
                        'Annualized (CAGR)': []
                    }

                    brl_data['Asset'].append('S&P 500 (BRL)')
                    brl_data['Total Return'].append(f"{analysis['sp500_brl_return']:.1f}%")
                    brl_data['Annualized (CAGR)'].append(f"{analysis['sp500_brl_cagr']:.2f}%")

                    brl_data['Asset'].append('CDI')
                    brl_data['Total Return'].append(f"{analysis['cdi_brl_return']:.1f}%")
                    brl_data['Annualized (CAGR)'].append(f"{analysis['cdi_brl_cagr']:.2f}%")

                    if 'ibov_brl_return' in analysis:
                        brl_data['Asset'].append('Ibovespa')
                        brl_data['Total Return'].append(f"{analysis['ibov_brl_return']:.1f}%")
                        brl_data['Annualized (CAGR)'].append(f"{analysis['ibov_brl_cagr']:.2f}%")

                    if 'tbill_brl_return' in analysis:
                        brl_data['Asset'].append('US T-Bill (BRL)')
                        brl_data['Total Return'].append(f"{analysis['tbill_brl_return']:.1f}%")
                        brl_data['Annualized (CAGR)'].append(f"{analysis['tbill_brl_cagr']:.2f}%")

                    if 'agg_brl_return' in analysis:
                        brl_data['Asset'].append('US Agg Bond (BRL)')
                        brl_data['Total Return'].append(f"{analysis['agg_brl_return']:.1f}%")
                        brl_data['Annualized (CAGR)'].append(f"{analysis['agg_brl_cagr']:.2f}%")

                    st.dataframe(pd.DataFrame(brl_data), use_container_width=True, hide_index=True)

                # Charts
                st.markdown("---")
                st.subheader("Performance Charts")

                chart_type = st.radio("Base Currency", ["USD Base", "BRL Base"], horizontal=True)

                period_df = analysis['df']

                fig = go.Figure()

                if chart_type == "USD Base":
                    fig.add_trace(go.Scatter(
                        x=period_df.index, y=period_df['SP500_norm'],
                        name='S&P 500', line=dict(color='blue', width=2)
                    ))
                    fig.add_trace(go.Scatter(
                        x=period_df.index, y=period_df['CDI_USD_norm'],
                        name='CDI (dollarized)', line=dict(color='green', width=2)
                    ))
                    if 'IBOV_USD_norm' in period_df.columns:
                        fig.add_trace(go.Scatter(
                            x=period_df.index, y=period_df['IBOV_USD_norm'],
                            name='Ibovespa (dollarized)', line=dict(color='orange', width=2)
                        ))
                    if 'TBILL_norm' in period_df.columns:
                        fig.add_trace(go.Scatter(
                            x=period_df.index, y=period_df['TBILL_norm'],
                            name='US T-Bill', line=dict(color='purple', width=2)
                        ))
                    if 'AGG_norm' in period_df.columns:
                        fig.add_trace(go.Scatter(
                            x=period_df.index, y=period_df['AGG_norm'],
                            name='US Agg Bond', line=dict(color='red', width=2)
                        ))
                    title = 'Performance in USD (Normalized to 100)'
                else:
                    fig.add_trace(go.Scatter(
                        x=period_df.index, y=period_df['SP500_BRL_norm'],
                        name='S&P 500 (BRL)', line=dict(color='blue', width=2)
                    ))
                    fig.add_trace(go.Scatter(
                        x=period_df.index, y=period_df['CDI_norm'],
                        name='CDI', line=dict(color='green', width=2)
                    ))
                    if 'IBOV_norm' in period_df.columns:
                        fig.add_trace(go.Scatter(
                            x=period_df.index, y=period_df['IBOV_norm'],
                            name='Ibovespa', line=dict(color='orange', width=2)
                        ))
                    if 'TBILL_BRL_norm' in period_df.columns:
                        fig.add_trace(go.Scatter(
                            x=period_df.index, y=period_df['TBILL_BRL_norm'],
                            name='US T-Bill (BRL)', line=dict(color='purple', width=2)
                        ))
                    if 'AGG_BRL_norm' in period_df.columns:
                        fig.add_trace(go.Scatter(
                            x=period_df.index, y=period_df['AGG_BRL_norm'],
                            name='US Agg Bond (BRL)', line=dict(color='red', width=2)
                        ))
                    title = 'Performance in BRL (Normalized to 100)'

                fig.update_layout(
                    title=title,
                    yaxis_title='Index Value',
                    hovermode='x unified',
                    yaxis_type='log'
                )
                st.plotly_chart(fig, use_container_width=True)

    # TAB 3: Rolling Period Analysis
    with tab3:
        st.header("Rolling Period Analysis (Annualized Returns)")
        st.markdown("See **annualized returns (CAGR)** for all possible start dates")

        period_years = st.selectbox(
            "Select Period Length",
            options=[3, 5, 10, 15, 20],
            index=1,
            format_func=lambda x: f"{x} Years"
        )

        with st.spinner(f"Calculating all {period_years}-year periods..."):
            rolling_df = calculate_all_rolling_periods(df, period_years)

        if len(rolling_df) > 0:
            st.subheader(f"All {period_years}-Year Periods ({len(rolling_df)} periods)")

            base_currency = st.radio("Base Currency", ["USD", "BRL"], horizontal=True, key="rolling_base")

            # Statistics
            st.markdown("### Statistics (Annualized Returns - CAGR)")

            if base_currency == "USD":
                stats_cols = ['sp500_usd_cagr', 'cdi_usd_cagr']
                stats_names = ['S&P 500', 'CDI (USD)']
                if 'ibov_usd_cagr' in rolling_df.columns:
                    stats_cols.append('ibov_usd_cagr')
                    stats_names.append('Ibovespa (USD)')
                if 'tbill_usd_cagr' in rolling_df.columns:
                    stats_cols.append('tbill_usd_cagr')
                    stats_names.append('T-Bill')
                if 'agg_usd_cagr' in rolling_df.columns:
                    stats_cols.append('agg_usd_cagr')
                    stats_names.append('Agg Bond')
            else:
                stats_cols = ['sp500_brl_cagr', 'cdi_brl_cagr']
                stats_names = ['S&P 500 (BRL)', 'CDI']
                if 'ibov_brl_cagr' in rolling_df.columns:
                    stats_cols.append('ibov_brl_cagr')
                    stats_names.append('Ibovespa')
                if 'tbill_brl_cagr' in rolling_df.columns:
                    stats_cols.append('tbill_brl_cagr')
                    stats_names.append('T-Bill (BRL)')
                if 'agg_brl_cagr' in rolling_df.columns:
                    stats_cols.append('agg_brl_cagr')
                    stats_names.append('Agg Bond (BRL)')

            stats_data = {}
            for col, name in zip(stats_cols, stats_names):
                data = rolling_df[col].dropna()
                stats_data[name] = {
                    'Mean': f"{data.mean():.2f}%",
                    'Median': f"{data.median():.2f}%",
                    'Std Dev': f"{data.std():.2f}%",
                    'Min': f"{data.min():.2f}%",
                    'Max': f"{data.max():.2f}%",
                }

            stats_df = pd.DataFrame(stats_data)
            st.dataframe(stats_df, use_container_width=True)

            # Win rates (comparing equity vs fixed income in each country)
            st.markdown("### Win Rates")

            col1, col2 = st.columns(2)

            with col1:
                st.markdown("**US Equity vs BR Fixed Income**")
                if base_currency == "USD":
                    sp_wins = (rolling_df['sp500_usd_cagr'] > rolling_df['cdi_usd_cagr']).sum()
                else:
                    sp_wins = (rolling_df['sp500_brl_cagr'] > rolling_df['cdi_brl_cagr']).sum()
                total = len(rolling_df)
                st.metric("S&P 500 wins", f"{sp_wins/total*100:.1f}%")
                st.metric("CDI wins", f"{(total-sp_wins)/total*100:.1f}%")

            with col2:
                if 'ibov_usd_cagr' in rolling_df.columns:
                    st.markdown("**BR Equity vs BR Fixed Income**")
                    if base_currency == "USD":
                        ibov_wins = (rolling_df['ibov_usd_cagr'] > rolling_df['cdi_usd_cagr']).sum()
                    else:
                        ibov_wins = (rolling_df['ibov_brl_cagr'] > rolling_df['cdi_brl_cagr']).sum()
                    st.metric("Ibovespa wins", f"{ibov_wins/total*100:.1f}%")
                    st.metric("CDI wins", f"{(total-ibov_wins)/total*100:.1f}%")

            # Time series chart
            st.markdown("### Rolling Annualized Returns Over Time")

            fig = go.Figure()

            for col, name, color in zip(
                stats_cols,
                stats_names,
                ['blue', 'green', 'orange', 'purple', 'red', 'brown'][:len(stats_cols)]
            ):
                fig.add_trace(go.Scatter(
                    x=rolling_df['start_date'],
                    y=rolling_df[col],
                    name=name,
                    line=dict(color=color, width=1.5)
                ))

            fig.add_hline(y=0, line_dash="dash", line_color="red", opacity=0.5)
            fig.update_layout(
                title=f'{period_years}-Year Rolling Annualized Returns ({base_currency} Base)',
                xaxis_title='Start Date',
                yaxis_title='Annualized Return (CAGR %)',
                hovermode='x unified'
            )
            st.plotly_chart(fig, use_container_width=True)

            # Full data table
            st.markdown("### All Periods Data")

            display_rolling = rolling_df.copy()
            display_rolling['start_date'] = display_rolling['start_date'].dt.strftime('%Y-%m-%d')
            display_rolling['end_date'] = display_rolling['end_date'].dt.strftime('%Y-%m-%d')

            # Select columns based on base currency
            if base_currency == "USD":
                show_cols = ['start_date', 'end_date', 'sp500_usd_cagr', 'cdi_usd_cagr']
                if 'ibov_usd_cagr' in display_rolling.columns:
                    show_cols.append('ibov_usd_cagr')
                if 'tbill_usd_cagr' in display_rolling.columns:
                    show_cols.append('tbill_usd_cagr')
                if 'agg_usd_cagr' in display_rolling.columns:
                    show_cols.append('agg_usd_cagr')
                show_cols.append('brl_change')
            else:
                show_cols = ['start_date', 'end_date', 'sp500_brl_cagr', 'cdi_brl_cagr']
                if 'ibov_brl_cagr' in display_rolling.columns:
                    show_cols.append('ibov_brl_cagr')
                if 'tbill_brl_cagr' in display_rolling.columns:
                    show_cols.append('tbill_brl_cagr')
                if 'agg_brl_cagr' in display_rolling.columns:
                    show_cols.append('agg_brl_cagr')
                show_cols.append('brl_change')

            st.dataframe(display_rolling[show_cols], use_container_width=True, height=400)

    # TAB 4: Win Rate Summary
    with tab4:
        st.header("Win Rate Summary Across All Periods")

        periods = [3, 5, 10, 15, 20]

        base_currency = st.radio("Base Currency", ["USD", "BRL"], horizontal=True, key="summary_base")

        summary_data = []

        with st.spinner("Calculating all periods..."):
            for p in periods:
                rolling = calculate_all_rolling_periods(df, p)
                if len(rolling) > 0:
                    total = len(rolling)

                    row = {'Period': f'{p} Years', 'Total Periods': total}

                    if base_currency == "USD":
                        sp_wins = (rolling['sp500_usd_cagr'] > rolling['cdi_usd_cagr']).sum()
                        row['S&P vs CDI'] = f"S&P: {sp_wins/total*100:.0f}% / CDI: {(total-sp_wins)/total*100:.0f}%"
                        row['Avg S&P 500 CAGR'] = f"{rolling['sp500_usd_cagr'].mean():.2f}%"
                        row['Avg CDI CAGR'] = f"{rolling['cdi_usd_cagr'].mean():.2f}%"

                        if 'ibov_usd_cagr' in rolling.columns:
                            ibov_wins = (rolling['ibov_usd_cagr'] > rolling['cdi_usd_cagr']).sum()
                            row['Ibov vs CDI'] = f"Ibov: {ibov_wins/total*100:.0f}% / CDI: {(total-ibov_wins)/total*100:.0f}%"
                            row['Avg Ibovespa CAGR'] = f"{rolling['ibov_usd_cagr'].mean():.2f}%"

                        if 'tbill_usd_cagr' in rolling.columns:
                            row['Avg T-Bill CAGR'] = f"{rolling['tbill_usd_cagr'].mean():.2f}%"

                        if 'agg_usd_cagr' in rolling.columns:
                            row['Avg Agg Bond CAGR'] = f"{rolling['agg_usd_cagr'].mean():.2f}%"
                    else:
                        sp_wins = (rolling['sp500_brl_cagr'] > rolling['cdi_brl_cagr']).sum()
                        row['S&P vs CDI'] = f"S&P: {sp_wins/total*100:.0f}% / CDI: {(total-sp_wins)/total*100:.0f}%"
                        row['Avg S&P 500 CAGR'] = f"{rolling['sp500_brl_cagr'].mean():.2f}%"
                        row['Avg CDI CAGR'] = f"{rolling['cdi_brl_cagr'].mean():.2f}%"

                        if 'ibov_brl_cagr' in rolling.columns:
                            ibov_wins = (rolling['ibov_brl_cagr'] > rolling['cdi_brl_cagr']).sum()
                            row['Ibov vs CDI'] = f"Ibov: {ibov_wins/total*100:.0f}% / CDI: {(total-ibov_wins)/total*100:.0f}%"
                            row['Avg Ibovespa CAGR'] = f"{rolling['ibov_brl_cagr'].mean():.2f}%"

                        if 'tbill_brl_cagr' in rolling.columns:
                            row['Avg T-Bill CAGR'] = f"{rolling['tbill_brl_cagr'].mean():.2f}%"

                        if 'agg_brl_cagr' in rolling.columns:
                            row['Avg Agg Bond CAGR'] = f"{rolling['agg_brl_cagr'].mean():.2f}%"

                    summary_data.append(row)

        summary_df = pd.DataFrame(summary_data)
        st.dataframe(summary_df, use_container_width=True, hide_index=True)

        # Bar chart
        st.subheader("S&P 500 vs CDI Win Rate by Period")

        win_data = []
        for p in periods:
            rolling = calculate_all_rolling_periods(df, p)
            if len(rolling) > 0:
                if base_currency == "USD":
                    sp_rate = (rolling['sp500_usd_cagr'] > rolling['cdi_usd_cagr']).sum() / len(rolling) * 100
                else:
                    sp_rate = (rolling['sp500_brl_cagr'] > rolling['cdi_brl_cagr']).sum() / len(rolling) * 100
                win_data.append({'Period': f'{p}Y', 'S&P 500': sp_rate, 'CDI': 100 - sp_rate})

        win_df = pd.DataFrame(win_data)
        fig = go.Figure()
        fig.add_trace(go.Bar(name='S&P 500', x=win_df['Period'], y=win_df['S&P 500'], marker_color='blue'))
        fig.add_trace(go.Bar(name='CDI', x=win_df['Period'], y=win_df['CDI'], marker_color='green'))
        fig.update_layout(barmode='group', yaxis_title='Win Rate (%)', title=f'Win Rate by Period ({base_currency} Base)')
        fig.add_hline(y=50, line_dash="dash", line_color="red", opacity=0.5)
        st.plotly_chart(fig, use_container_width=True)


if __name__ == "__main__":
    main()
