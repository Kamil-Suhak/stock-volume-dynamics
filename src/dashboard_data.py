import datetime
import sqlite3
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.db import DB_PATH
from src.features import build_features, load_data

POLISH_DAYS = {
    "Monday": "Poniedziałek",
    "Tuesday": "Wtorek",
    "Wednesday": "Środa",
    "Thursday": "Czwartek",
    "Friday": "Piątek",
}

DAY_ORDER_PL = ["Poniedziałek", "Wtorek", "Środa", "Czwartek", "Piątek"]


def format_shares(val):
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "—"
    if abs(val) >= 1_000_000_000:
        return f"{val / 1_000_000_000:.2f} mld"
    if abs(val) >= 1_000_000:
        return f"{val / 1_000_000:.2f} mln"
    if abs(val) >= 1_000:
        return f"{val / 1_000:.1f} tys."
    return f"{val:,.0f}"


def load_symbols():
    if not DB_PATH.exists():
        return pd.DataFrame(columns=["id", "ticker"])
    con = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query("SELECT id, ticker FROM symbols ORDER BY ticker ASC;", con)
    con.close()
    return df


def load_ticker_bars(ticker):
    if not DB_PATH.exists():
        return pd.DataFrame()
    con = sqlite3.connect(DB_PATH)
    query = """
        SELECT
            b.id AS bar_id,
            s.ticker,
            b.timestamp,
            b.open,
            b.high,
            b.low,
            b.close,
            b.volume
        FROM hourly_bars b
        JOIN symbols s ON s.id = b.symbol_id
        WHERE s.ticker = ?
        ORDER BY b.timestamp ASC;
    """
    df = pd.read_sql_query(query, con, params=(ticker,))
    con.close()
    if df.empty:
        return df
    df["timestamp_utc"] = pd.to_datetime(df["timestamp"], utc=True)
    df["timestamp_et"] = df["timestamp_utc"].dt.tz_convert("America/New_York")
    df["date"] = df["timestamp_et"].dt.date
    df["hour"] = df["timestamp_et"].dt.hour
    df["day_name"] = df["timestamp_et"].dt.day_name().map(POLISH_DAYS)
    return df


def load_ticker_predictions(ticker):
    if not DB_PATH.exists():
        return pd.DataFrame(columns=["bar_id", "model_name", "pred_log_vol"])
    con = sqlite3.connect(DB_PATH)
    query = """
        SELECT p.bar_id, p.model_name, p.pred_log_vol
        FROM predictions p
        JOIN hourly_bars b ON b.id = p.bar_id
        JOIN symbols s ON s.id = b.symbol_id
        WHERE s.ticker = ?;
    """
    try:
        df = pd.read_sql_query(query, con, params=(ticker,))
    except Exception:
        df = pd.DataFrame(columns=["bar_id", "model_name", "pred_log_vol"])
    con.close()
    return df


def next_trading_date(last_date):
    candidate = last_date + datetime.timedelta(days=1)
    while candidate.weekday() >= 5:
        candidate += datetime.timedelta(days=1)
    return candidate


def forecast_next_session(ticker):
    """Fit forward Ridge and HistGradBoost on the ticker's history and project the next RTH session."""
    raw_df = load_data(tickers=[ticker], rth_only=True)
    if raw_df.empty or len(raw_df) < 100:
        return pd.DataFrame()

    X_fwd, y_dev, df_clean = build_features(raw_df, mode="forward")
    if X_fwd.empty:
        return pd.DataFrame()

    ridge = Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=20.0))])
    hgb = HistGradientBoostingRegressor(
        max_iter=120,
        loss="absolute_error",
        min_samples_leaf=30,
        l2_regularization=1.0,
        random_state=42,
    )
    ridge.fit(X_fwd, y_dev)
    hgb.fit(X_fwd, y_dev)

    df_clean = df_clean.sort_values("timestamp_et")
    rth_hours = [9, 10, 11, 12, 13, 14, 15]
    last_date = df_clean["timestamp_et"].dt.date.max()
    target_date = next_trading_date(last_date)

    last_vol = df_clean["volume"].iloc[-1]
    shares = df_clean["shares_outstanding"].iloc[0]
    shares = shares if pd.notnull(shares) and shares > 0 else 1e9

    rows = []
    prev_dev = float(df_clean["target_dev"].iloc[-1])
    prev_dev_2 = float(df_clean["target_dev"].iloc[-2]) if len(df_clean) > 1 else prev_dev

    for h in rth_hours:
        h_slice = df_clean[df_clean["hour"] == h]
        if h_slice.empty:
            continue
        base_15 = float(h_slice["target_log_vol"].tail(15).median())
        base_5 = float(h_slice["target_log_vol"].tail(5).median())
        same_hour_dev = float(h_slice["target_dev"].iloc[-1])
        last_spread = float(h_slice["spread"].iloc[-1])
        last_ret = float(h_slice["abs_return"].iloc[-1])

        feat = {col: 0.0 for col in X_fwd.columns}
        feat["regime_ratio"] = base_5 - base_15
        feat["lag_rvol_1h"] = prev_dev
        feat["lag_rvol_2h"] = prev_dev_2
        feat["lag_rvol_same_hour"] = same_hour_dev
        feat["lag_spread"] = last_spread
        feat["lag_abs_return"] = last_ret
        feat["overnight_gap"] = 0.0
        feat["lag_turnover"] = float(np.log(max(last_vol, 1.0) / shares))
        hour_col = f"hour_{h}"
        if hour_col in feat:
            feat[hour_col] = 1.0

        X_row = pd.DataFrame([feat], columns=X_fwd.columns)
        dev_ridge = float(ridge.predict(X_row)[0])
        dev_hgb = float(hgb.predict(X_row)[0])

        vol_base = float(np.exp(base_15))
        vol_ridge = float(np.exp(base_15 + dev_ridge))
        vol_hgb = float(np.exp(base_15 + dev_hgb))

        prev_dev_2 = prev_dev
        prev_dev = dev_hgb
        last_vol = vol_hgb

        rows.append(
            {
                "date": target_date,
                "hour": h,
                "base_vol": vol_base,
                "pred_ridge": vol_ridge,
                "pred_hgb": vol_hgb,
            }
        )

    return pd.DataFrame(rows)
