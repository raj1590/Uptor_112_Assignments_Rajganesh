"""
Electricity_analysis_Time_series.py

Robust time series analysis for electricity data with duplicate-datetime handling:
- Loads CSV (chunked for large files)
- Infers datetime and value columns (or accepts --datecol/--valuecol)
- Detects trend and seasonality (classical + STL + periodogram + ACF/PACF)
- Fits ARIMA/SARIMAX using pmdarima auto_arima (if installed)
- Saves diagnostic plots and forecast

Usage:
  python Electricity_analysis_Time_series.py --file electricityConsumptionAndProductioction.csv --forecast 60 --agg monthly
"""

import argparse
import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from statsmodels.tsa.seasonal import seasonal_decompose, STL
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.statespace.sarimax import SARIMAX

try:
    import pmdarima as pm
except Exception:
    pm = None

from scipy.signal import periodogram

sns.set(style="whitegrid")


# -------------------------
# Helpers
# -------------------------
def infer_datetime_and_value(df):
    dt_candidates = [c for c in df.columns if 'date' in c.lower() or 'time' in c.lower() or 'timestamp' in c.lower()]
    if len(dt_candidates) == 0:
        for c in df.columns:
            try:
                pd.to_datetime(df[c].iloc[:10])
                dt_candidates = [c]
                break
            except Exception:
                continue
    datecol = dt_candidates[0] if dt_candidates else None

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if len(numeric_cols) == 0:
        for c in df.columns:
            try:
                pd.to_numeric(df[c].iloc[:10])
                numeric_cols.append(c)
            except Exception:
                continue
    valuecol = numeric_cols[0] if numeric_cols else None
    return datecol, valuecol


def load_csv_smart(path, datecol=None, valuecol=None, chunksize=10**6):
    """
    Load CSV robustly. If file is large, read in chunks and aggregate to daily means.
    Ensures duplicate datetime labels are aggregated (mean) to avoid reindex errors.
    Returns DataFrame with DatetimeIndex and single column 'y'.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}")

    filesize = os.path.getsize(path)
    large = filesize > 50 * 1024 * 1024  # 50 MB threshold

    if not large:
        df = pd.read_csv(path)
        if datecol is None or valuecol is None:
            dcol, vcol = infer_datetime_and_value(df)
            datecol = datecol or dcol
            valuecol = valuecol or vcol
        if datecol is None or valuecol is None:
            raise ValueError("Could not infer date or value column. Provide --datecol and --valuecol.")
        df[datecol] = pd.to_datetime(df[datecol], errors='coerce')
        df = df[[datecol, valuecol]].dropna()
        df = df.rename(columns={datecol: 'ds', valuecol: 'y'})
        df = df.set_index('ds').sort_index()
        # Aggregate duplicates by index (mean) to avoid "cannot reindex on an axis with duplicate labels"
        df = df.groupby(level=0).mean()
        return df
    else:
        it = pd.read_csv(path, chunksize=chunksize)
        parts = []
        inferred = False
        for chunk in it:
            if not inferred:
                if datecol is None or valuecol is None:
                    dcol, vcol = infer_datetime_and_value(chunk)
                    datecol = datecol or dcol
                    valuecol = valuecol or vcol
                inferred = True
            if datecol is None or valuecol is None:
                raise ValueError("Could not infer date or value column from the large CSV. Provide --datecol and --valuecol.")
            chunk[datecol] = pd.to_datetime(chunk[datecol], errors='coerce')
            chunk = chunk[[datecol, valuecol]].dropna()
            chunk = chunk.rename(columns={datecol: 'ds', valuecol: 'y'})
            chunk = chunk.set_index('ds').sort_index()
            # aggregate chunk to daily to reduce memory and collapse duplicates within chunk
            daily = chunk.resample('D').mean()
            parts.append(daily)
        if len(parts) == 0:
            raise ValueError("No data read from file.")
        df = pd.concat(parts)
        # Aggregate duplicates across concatenated parts
        df = df.groupby(level=0).mean().sort_index()
        return df


def ensure_regular_index(df, target_freq=None):
    """
    Ensure a regular DatetimeIndex. Collapse duplicate labels first.
    Returns (df, freq_string).
    """
    # Collapse duplicates (safety)
    if not df.index.is_unique:
        df = df.groupby(df.index).mean()

    if target_freq is None or target_freq == 'auto':
        try:
            freq = pd.infer_freq(df.index[:50])
        except Exception:
            freq = None
        if freq is None:
            # choose daily as safe default
            freq = 'D'
    else:
        freq = target_freq
    # Convert to frequency-aware index; first sort and then reindex to full range
    df = df.sort_index()
    try:
        df = df.asfreq(freq)
    except Exception:
        # fallback: reindex using a generated date_range to avoid duplicate-label issues
        start = df.index.min()
        end = df.index.max()
        full_idx = pd.date_range(start=start, end=end, freq=freq)
        # aggregate duplicates again then reindex
        df = df.groupby(df.index).mean()
        df = df.reindex(full_idx)
        df.index.name = 'ds'
    return df, freq


def plot_and_save(fig, fname):
    fig.tight_layout()
    fig.savefig(fname, dpi=150)
    plt.close(fig)


# -------------------------
# Seasonality & Trend methods
# -------------------------
def classical_decompose(series, period, model='additive', out_prefix='decomp'):
    res = seasonal_decompose(series, model=model, period=period, extrapolate_trend='freq')
    fig = res.plot()
    plot_and_save(fig, f"{out_prefix}_classical.png")
    return res


def stl_decompose(series, period, robust=True, out_prefix='decomp'):
    stl = STL(series, period=period, robust=robust)
    res = stl.fit()
    fig = res.plot()
    plot_and_save(fig, f"{out_prefix}_stl.png")
    return res


def find_dominant_period(series, fs=1.0):
    series_clean = series.dropna().astype(float)
    if len(series_clean) < 10:
        return None, None
    f, Pxx = periodogram(series_clean, fs=fs)
    if len(f) == 0:
        return None, None
    idx = np.argmax(Pxx[1:]) + 1
    freq = f[idx]
    if freq == 0:
        return None, None
    period = int(round(1.0 / freq))
    return period, (f, Pxx)


def seasonal_strength(series, period):
    try:
        res = seasonal_decompose(series.dropna(), period=period, model='additive', extrapolate_trend='freq')
        resid_var = np.nanvar(res.resid)
        seasonal_var = np.nanvar(res.seasonal)
        if seasonal_var + resid_var == 0:
            return 0.0
        S = max(0.0, 1.0 - resid_var / (resid_var + seasonal_var))
        return S
    except Exception:
        return np.nan


# -------------------------
# ARIMA modeling
# -------------------------
def auto_arima_and_fit(series, seasonal_period, m=None, max_p=5, max_q=5, out_prefix='arima'):
    if pm is None:
        raise ImportError("pmdarima is required for auto_arima. Install with `pip install pmdarima`.")
    m = m or seasonal_period
    stepwise_model = pm.auto_arima(series.dropna(),
                                   start_p=0, start_q=0,
                                   max_p=max_p, max_q=max_q,
                                   seasonal=(m is not None and m > 1),
                                   m=m if (m is not None and m > 1) else 1,
                                   start_P=0, start_Q=0, max_P=2, max_Q=2,
                                   d=None, D=None,
                                   trace=True, error_action='ignore', suppress_warnings=True,
                                   stepwise=True, n_jobs=1)
    print("Auto-ARIMA summary:")
    print(stepwise_model.summary())
    order = stepwise_model.order
    seasonal_order = stepwise_model.seasonal_order if hasattr(stepwise_model, 'seasonal_order') else (0, 0, 0, 0)
    model = SARIMAX(series, order=order, seasonal_order=seasonal_order, enforce_stationarity=False, enforce_invertibility=False)
    res = model.fit(disp=False)
    print(res.summary())
    fig = res.plot_diagnostics(figsize=(12, 8))
    plot_and_save(fig, f"{out_prefix}_diagnostics.png")
    return stepwise_model, res


# -------------------------
# Main pipeline
# -------------------------
def main(args):
    df = load_csv_smart(args.file, datecol=args.datecol, valuecol=args.valuecol)
    print(f"Loaded data with {len(df)} rows. Date range: {df.index.min()} to {df.index.max()}")

    df = df.sort_index()
    # collapse duplicates again (defensive)
    if not df.index.is_unique:
        df = df.groupby(df.index).mean()

    df['y'] = df['y'].astype(float)
    df['y'] = df['y'].interpolate(limit=7)

    df, freq = ensure_regular_index(df, target_freq=args.freq if args.freq != 'auto' else 'auto')
    print(f"Inferred frequency: {freq}")

    # Choose aggregation
    if args.agg == 'monthly':
        series = df['y'].resample('M').mean()
        used_period = 12
    elif args.agg == 'daily':
        series = df['y'].resample('D').mean()
        used_period = 7
    else:
        if freq and str(freq).startswith('H'):
            series = df['y'].resample('D').sum()
            used_period = 7
        elif freq and str(freq).startswith('D'):
            series = df['y'].resample('D').mean()
            used_period = 7
        elif freq and str(freq).startswith('M'):
            series = df['y'].resample('M').mean()
            used_period = 12
        else:
            series = df['y']
            used_period = 7

    # Ensure no duplicate labels in series index
    if not series.index.is_unique:
        series = series.groupby(series.index).mean()

    # Plot raw series
    fig, ax = plt.subplots(figsize=(12, 4))
    series.plot(ax=ax, title='Time series (resampled)')
    ax.set_ylabel('y')
    plot_and_save(fig, 'series_resampled.png')

    # Periodogram / FFT to find dominant period
    period, spec = find_dominant_period(series, fs=1.0)
    if period is not None:
        print(f"Dominant period (samples): {period}")
        used_period = period
    else:
        print("Could not determine dominant period via periodogram; using default:", used_period)

    # Classical decomposition
    try:
        _ = classical_decompose(series, period=used_period, model='additive', out_prefix='decomp')
    except Exception as e:
        print("Classical decomposition failed:", e)

    # STL decomposition
    try:
        _ = stl_decompose(series, period=used_period, robust=True, out_prefix='decomp')
    except Exception as e:
        print("STL decomposition failed:", e)

    # ACF/PACF
    try:
        lags = min(max(10, used_period * 5), max(10, len(series.dropna()) - 1))
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        plot_acf(series.dropna(), lags=lags, ax=axes[0])
        plot_pacf(series.dropna(), lags=lags, ax=axes[1], method='ywm')
        plot_and_save(fig, 'acf_pacf.png')
    except Exception as e:
        print("ACF/PACF plotting failed:", e)

    # Seasonal strength
    s_strength = seasonal_strength(series, period=used_period)
    print(f"Estimated seasonal strength (0-1): {s_strength:.3f}")

    # Seasonal subseries plot
    try:
        df_ss = series.dropna().to_frame('y')
        if used_period >= 28:
            df_ss['month'] = df_ss.index.month
            fig, ax = plt.subplots(figsize=(10, 4))
            sns.boxplot(x='month', y='y', data=df_ss.reset_index(), ax=ax)
            ax.set_title('Monthly subseries boxplot')
            plot_and_save(fig, 'seasonal_subseries.png')
        else:
            df_ss['dow'] = df_ss.index.dayofweek
            fig, ax = plt.subplots(figsize=(10, 4))
            sns.boxplot(x='dow', y='y', data=df_ss.reset_index(), ax=ax)
            ax.set_title('Day-of-week subseries boxplot')
            plot_and_save(fig, 'seasonal_subseries.png')
    except Exception as e:
        print("Seasonal subseries plot failed:", e)

    # ARIMA modeling
    try:
        if pm is None:
            print("pmdarima not installed. Install with: pip install pmdarima")
        else:
            auto_model, sarimax_res = auto_arima_and_fit(series, seasonal_period=used_period, m=used_period, out_prefix='arima')
            n_forecast = args.forecast
            pred = sarimax_res.get_forecast(steps=n_forecast)
            pred_ci = pred.conf_int()
            fig, ax = plt.subplots(figsize=(12, 5))
            series.plot(ax=ax, label='observed')
            pred.predicted_mean.plot(ax=ax, label='forecast')
            ax.fill_between(pred_ci.index, pred_ci.iloc[:, 0], pred_ci.iloc[:, 1], color='k', alpha=0.2)
            ax.legend()
            plot_and_save(fig, 'forecast.png')
            print("Forecast saved to forecast.png")
    except Exception as e:
        print("ARIMA modeling failed:", e)

    print("Done. Check generated PNG files in the working directory.")


# -------------------------
# CLI
# -------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Electricity time series analysis (duplicate-datetime safe)")
    parser.add_argument('--file', required=False, default='electricityConsumptionAndProductioction.csv', help='Path to CSV file (default: electricityConsumptionAndProductioction.csv)')
    parser.add_argument('--datecol', default=None, help='Datetime column name (optional)')
    parser.add_argument('--valuecol', default=None, help='Value column name (optional)')
    parser.add_argument('--freq', default='auto', help='Target frequency (auto, H, D, M, etc.)')
    parser.add_argument('--agg', default='auto', choices=['auto', 'daily', 'monthly'], help='Aggregation level for large files')
    parser.add_argument('--forecast', type=int, default=30, help='Number of steps to forecast')
    args = parser.parse_args()

    if not args.file:
        parser.print_help()
        raise SystemExit("\nPlease provide --file path to the CSV file.")

    if not os.path.exists(args.file):
        parser.print_help()
        raise SystemExit(f"\nFile not found: {args.file}\nMake sure the path is correct or pass --file <path>.")

    main(args)
