import datetime
import numpy as np
import pandas as pd
import streamlit as st

from src.dashboard_charts import (
    build_explanatory_decomposition_chart,
    build_intraday_u_curve,
    build_next_session_chart,
    build_order_impact_chart,
    build_price_volume_chart,
    build_weekday_heatmap,
)
from src.dashboard_data import (
    format_shares,
    forecast_next_session,
    load_symbols,
    load_ticker_bars,
    load_ticker_predictions,
)

st.set_page_config(
    page_title="Dynamika Obrotu Giełdowego",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .block-container {
            padding: 32px 24px 40px 24px;
            max-width: 1360px;
        }
        [data-testid="stMetric"] {
            background-color: rgba(255, 255, 255, 0.02);
            border: 1px solid rgba(255, 255, 255, 0.06);
            border-radius: 8px;
            padding: 16px;
        }
        [data-testid="stMetricLabel"] {
            font-size: 0.85rem;
            color: #94a3b8;
        }
        div[data-testid="stTabs"] button {
            font-size: 0.95rem;
            padding: 8px 16px;
        }
        .section-title {
            font-size: 1.125rem;
            font-weight: 600;
            margin: 24px 0 12px 0;
            color: #f8fafc;
        }
        .section-spacer {
            height: 24px;
        }
        .legend-box {
            background-color: rgba(255, 255, 255, 0.02);
            padding: 12px 16px;
            border-radius: 6px;
            font-size: 0.975rem;
            color: #cbd5e1;
            line-height: 1.55;
            margin-top: 8px;
        }
        .legend-box strong {
            color: #f8fafc;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(ttl=120)
def cached_symbols():
    return load_symbols()


@st.cache_data(ttl=120)
def cached_bars(ticker):
    return load_ticker_bars(ticker)


@st.cache_data(ttl=120)
def cached_predictions(ticker):
    return load_ticker_predictions(ticker)


@st.cache_data(ttl=300)
def cached_next_session(ticker):
    return forecast_next_session(ticker)


symbols_df = cached_symbols()
if symbols_df.empty:
    st.error("Brak bazy danych `data/market.db`. Uruchom najpierw `python src/main.py`.")
    st.stop()

# ---------------------------------------------------------------------------
# Sidebar: wyłącznie filtry globalne wspólne dla wszystkich zakładek
# ---------------------------------------------------------------------------
st.sidebar.header("Ustawienia")

tickers = symbols_df["ticker"].tolist()
selected_ticker = st.sidebar.selectbox("Spółka", tickers, index=0)

ticker_bars = cached_bars(selected_ticker)
rth_bars = ticker_bars[(ticker_bars["hour"] >= 9) & (ticker_bars["hour"] <= 15)].copy()

if rth_bars.empty:
    st.warning(f"Brak danych sesyjnych dla spółki {selected_ticker}.")
    st.stop()

min_date = rth_bars["date"].min()
max_date = rth_bars["date"].max()
default_start = max(min_date, max_date - datetime.timedelta(days=60))

date_range = st.sidebar.date_input(
    "Zakres dat",
    value=(default_start, max_date),
    min_value=min_date,
    max_value=max_date,
)
if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
    start_date, end_date = date_range
elif isinstance(date_range, (tuple, list)) and len(date_range) == 1:
    start_date, end_date = date_range[0], date_range[0]
else:
    start_date, end_date = min_date, max_date

filtered_bars = rth_bars[
    (rth_bars["date"] >= start_date) & (rth_bars["date"] <= end_date)
].copy()
if filtered_bars.empty:
    filtered_bars = rth_bars.copy()

dates_in_range = sorted(filtered_bars["date"].unique(), reverse=True)

if st.sidebar.button("Odśwież dane", width="stretch"):
    st.cache_data.clear()
    st.rerun()

# ---------------------------------------------------------------------------
# Dane współdzielone
# ---------------------------------------------------------------------------
preds_df = cached_predictions(selected_ticker)
next_session_df = cached_next_session(selected_ticker)

daily_vols = filtered_bars.groupby("date")["volume"].sum()
median_daily_vol = float(daily_vols.median()) if not daily_vols.empty else 0.0

latest_date = dates_in_range[0]
latest_day_bars = filtered_bars[filtered_bars["date"] == latest_date].sort_values("hour")
latest_vol = float(latest_day_bars["volume"].sum())
latest_close = float(latest_day_bars["close"].iloc[-1])
latest_open = float(latest_day_bars["open"].iloc[0])
latest_chg = ((latest_close - latest_open) / latest_open) * 100.0 if latest_open > 0 else 0.0
activity_ratio = latest_vol / median_daily_vol if median_daily_vol > 0 else 1.0


def _get_day_df(target_date):
    df = filtered_bars[filtered_bars["date"] == target_date].sort_values("hour").copy()
    for col_name, m_key in [
        ("pred_fwd", "Forward_HistGradBoost"),
        ("pred_exp", "Explanatory_HistGradBoost"),
    ]:
        m_slice = preds_df[preds_df["model_name"] == m_key][["bar_id", "pred_log_vol"]]
        df = df.merge(m_slice, on="bar_id", how="left")
        df[col_name] = np.exp(df["pred_log_vol"])
        df = df.drop(columns=["pred_log_vol"])
    return df


# ---------------------------------------------------------------------------
# Nagłówek główny (neutralny względem trybu w 1. zakładce)
# ---------------------------------------------------------------------------
st.title(selected_ticker)

tab_overview, tab_rhythm, tab_exec = st.tabs(
    [
        "Prognoza i historia",
        "Rytm dnia",
        "Planowanie zlecenia",
    ]
)

# ===========================================================================
# Zakładka 1: Prognoza i historia (tutaj żyje przełącznik 2 trybów)
# ===========================================================================
with tab_overview:
    analysis_mode = st.segmented_control(
        "Tryb widoku",
        ["Prognoza przyszła", "Analiza historyczna"],
        default="Prognoza przyszła",
        label_visibility="collapsed",
    ) or "Prognoza przyszła"

    st.markdown('<div class="section-spacer"></div>', unsafe_allow_html=True)

    if analysis_mode == "Prognoza przyszła":
        next_vol_total = (
            float(next_session_df["pred_hgb"].sum()) if not next_session_df.empty else np.nan
        )
        next_date_lbl = (
            str(next_session_df["date"].iloc[0]) if not next_session_df.empty else "—"
        )
        next_ratio = (
            next_vol_total / median_daily_vol
            if pd.notnull(next_vol_total) and median_daily_vol > 0
            else 1.0
        )

        k1, k2, k3 = st.columns(3)
        k1.metric(
            f"Prognoza na sesję {next_date_lbl}",
            format_shares(next_vol_total) + " akcji",
            delta=f"{(next_ratio - 1) * 100:+.1f}% względem normy",
        )
        k2.metric(
            f"Ostatnia sesja ({latest_date})",
            format_shares(latest_vol) + " akcji",
            delta=f"{activity_ratio:.2f}× typowego dnia",
            delta_color="normal" if activity_ratio >= 1.0 else "inverse",
        )
        k3.metric(
            "Typowy obrót dzienny",
            format_shares(median_daily_vol) + " akcji",
            delta=f"Zmiana ceny ({latest_date}): {latest_chg:+.2f}%",
            delta_color="off",
        )

        st.markdown(
            f'<div class="section-title">Prognoza na kolejną sesję ({next_date_lbl})</div>',
            unsafe_allow_html=True,
        )
        if not next_session_df.empty:
            st.plotly_chart(
                build_next_session_chart(next_session_df), width="stretch"
            )
            st.markdown(
                """
                <div class="legend-box">
                    • <strong>Prognoza główna</strong> (HistGradientBoosting, tryb Forward) — dokładniejszy szacunek na kolejną sesję, który wychwytuje nieliniowe zależności i nagłe zmiany aktywności.<br>
                    • <strong>Trend bazowy</strong> (Ridge, tryb Forward) — spokojniejszy punkt odniesienia oparty na liniowym trendzie z poprzednich sesji.<br>
                    • <strong>Typowy poziom</strong> (baza 15-dniowa) — zwykły obrót o tej godzinie z ostatnich 15 dni.
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.info("Za mało danych historycznych do wyznaczenia prognozy.")
    else:
        d_col1, d_col2 = st.columns([3, 1])
        with d_col1:
            st.markdown(
                '<div class="section-title">Co napędzało obrót w wybranym dniu</div>',
                unsafe_allow_html=True,
            )
        with d_col2:
            inspect_date = st.selectbox(
                "Dzień do analizy",
                dates_in_range,
                index=0,
                key="overview_exp_day",
            )

        day_df = _get_day_df(inspect_date)
        day_actual_sum = float(day_df["volume"].sum()) if not day_df.empty else 0.0
        day_open_p = float(day_df["open"].iloc[0]) if not day_df.empty else 0.0
        day_close_p = float(day_df["close"].iloc[-1]) if not day_df.empty else 0.0
        day_chg = ((day_close_p - day_open_p) / day_open_p) * 100.0 if day_open_p > 0 else 0.0

        day_fwd_sum = (
            float(day_df["pred_fwd"].sum())
            if not day_df.empty and day_df["pred_fwd"].notnull().any()
            else np.nan
        )
        day_exp_sum = (
            float(day_df["pred_exp"].sum())
            if not day_df.empty and day_df["pred_exp"].notnull().any()
            else np.nan
        )
        price_effect = (
            day_exp_sum - day_fwd_sum
            if pd.notnull(day_exp_sum) and pd.notnull(day_fwd_sum)
            else np.nan
        )
        surprise_effect = (
            day_actual_sum - day_exp_sum if pd.notnull(day_exp_sum) else np.nan
        )

        k1, k2, k3 = st.columns(3)
        k1.metric(
            f"Faktyczny obrót ({inspect_date})",
            format_shares(day_actual_sum) + " akcji",
            delta=f"Zmiana ceny: {day_chg:+.2f}%",
        )
        k2.metric(
            "Wpływ zmian ceny",
            format_shares(price_effect) + " akcji" if pd.notnull(price_effect) else "—",
            delta="Ile ruchu wywołały wahania kursu",
            delta_color="off",
        )
        k3.metric(
            "Dodatkowy ruch (poza ceną)",
            format_shares(surprise_effect) + " akcji" if pd.notnull(surprise_effect) else "—",
            delta="Więcej niż tłumaczy cena" if pd.notnull(surprise_effect) and surprise_effect >= 0 else "Mniej niż tłumaczy cena",
            delta_color="normal" if pd.notnull(surprise_effect) and surprise_effect >= 0 else "inverse",
        )

        if not day_df.empty:
            st.plotly_chart(
                build_explanatory_decomposition_chart(day_df),
                width="stretch",
            )
            st.markdown(
                """
                <div class="legend-box">
                    • <strong>Faktyczny obrót</strong> (dane rzeczywiste) — liczba akcji, które zmieniły właściciela w danej godzinie.<br>
                    • <strong>Prognoza przed sesją</strong> (HistGradientBoosting, tryb Forward) — ile obrotu spodziewano się wcześniej na podstawie poprzednich dni, zanim było wiadomo, jak zachowa się kurs.<br>
                    • <strong>Wpływ zmian ceny</strong> (HistGradientBoosting, tryb Explanatory) — jaki obrót byłby typowy przy tak dużych wahaniach ceny w tej godzinie. Różnica między słupkiem a tą linią to ruch wywołany innymi czynnikami (np. wiadomościami ze spółki).
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown('<div class="section-spacer"></div>', unsafe_allow_html=True)
    h_col1, h_col2 = st.columns([3, 1])
    with h_col1:
        st.markdown(
            f'<div class="section-title">Historia ceny i obrotu ({start_date} – {end_date})</div>',
            unsafe_allow_html=True,
        )
    with h_col2:
        num_days = (end_date - start_date).days if hasattr(end_date, "__sub__") else 30
        resolution = st.segmented_control(
            "Skala wykresu",
            ["Dzienna", "Godzinowa"],
            default="Dzienna" if num_days > 7 else "Godzinowa",
            label_visibility="collapsed",
        ) or "Dzienna"

    active_model_key = (
        "Forward_HistGradBoost"
        if analysis_mode == "Prognoza przyszła"
        else "Explanatory_HistGradBoost"
    )
    active_preds = preds_df[preds_df["model_name"] == active_model_key][
        ["bar_id", "pred_log_vol"]
    ].copy()
    merged_df = filtered_bars.merge(active_preds, on="bar_id", how="left")
    merged_df["pred_vol"] = np.exp(merged_df["pred_log_vol"])

    model_lbl = (
        "Prognoza przed sesją"
        if analysis_mode == "Prognoza przyszła"
        else "Wpływ zmian ceny"
    )
    st.plotly_chart(
        build_price_volume_chart(merged_df, resolution, model_lbl),
        width="stretch",
    )

# ===========================================================================
# Zakładka 2: Rytm dnia (niezależna od trybu w zakładce 1)
# ===========================================================================
with tab_rhythm:
    st.markdown(
        f'<div class="section-title">Typowy rozkład aktywności ({start_date} – {end_date})</div>',
        unsafe_allow_html=True,
    )
    r_col1, r_col2 = st.columns(2)
    with r_col1:
        st.plotly_chart(build_intraday_u_curve(filtered_bars), width="stretch")
    with r_col2:
        st.plotly_chart(build_weekday_heatmap(filtered_bars), width="stretch")

# ===========================================================================
# Zakładka 3: Planowanie zlecenia (niezależna od trybu w zakładce 1)
# ===========================================================================
with tab_exec:
    st.markdown(
        '<div class="section-title">Planowanie dużego zlecenia</div>',
        unsafe_allow_html=True,
    )

    e1, e2, e3 = st.columns([1.4, 1.3, 1.3])
    with e1:
        baseline_choice = st.selectbox(
            "Punkt odniesienia",
            [
                "Prognoza na kolejną sesję",
                "Typowy dzień w okresie",
                "Wybrany dzień z przeszłości",
            ],
            index=0,
        )
    with e2:
        order_size = st.number_input(
            "Wielkość zlecenia (akcje)",
            min_value=1_000,
            max_value=10_000_000,
            value=100_000,
            step=10_000,
        )
    with e3:
        participation_cap = st.slider(
            "Maks. udział w obrocie (%)",
            min_value=1.0,
            max_value=25.0,
            value=10.0,
            step=0.5,
        )

    if baseline_choice == "Prognoza na kolejną sesję" and not next_session_df.empty:
        exec_df = next_session_df[["hour"]].copy()
        exec_df["base_vol"] = next_session_df["pred_hgb"]
    elif baseline_choice == "Typowy dzień w okresie":
        exec_df = filtered_bars.groupby("hour")["volume"].median().reset_index()
        exec_df["base_vol"] = exec_df["volume"]
    else:
        exec_day = st.selectbox("Dzień z przeszłości", dates_in_range, index=0, key="exec_day")
        day_exec_df = _get_day_df(exec_day)
        has_pred = day_exec_df["pred_fwd"].notnull().all()
        exec_df = day_exec_df[["hour", "volume", "pred_fwd"]].copy()
        exec_df["base_vol"] = exec_df["pred_fwd"] if has_pred else exec_df["volume"]

    if not exec_df.empty:
        exec_df["impact_pct"] = (
            order_size / exec_df["base_vol"].replace(0, np.nan)
        ) * 100.0

        total_capacity = float(exec_df["base_vol"].sum())
        max_safe_day = total_capacity * (participation_cap / 100.0)
        exec_df["share_weight"] = exec_df["base_vol"] / total_capacity
        exec_df["suggested_shares"] = (exec_df["share_weight"] * order_size).round(0)
        exec_df["suggested_pct"] = (
            exec_df["suggested_shares"] / exec_df["base_vol"].replace(0, np.nan)
        ) * 100.0

        days_needed = order_size / max_safe_day if max_safe_day > 0 else 1.0
        fits_one_day = order_size <= max_safe_day

        m_left, m_right = st.columns(2)
        m_left.metric(
            "Maks. bezpiecznie w 1 sesję",
            format_shares(max_safe_day) + " akcji",
            delta=f"Przy limicie {participation_cap:.1f}% obrotu",
            delta_color="off",
        )
        m_right.metric(
            "Szacowany czas realizacji",
            "1 sesja" if fits_one_day else f"ok. {days_needed:.1f} dni",
            delta="Mieści się w limicie" if fits_one_day else "Przekracza dzienny limit",
            delta_color="normal" if fits_one_day else "inverse",
        )

        st.markdown('<div class="section-spacer"></div>', unsafe_allow_html=True)
        c_chart, c_plan = st.columns([3, 2])
        with c_chart:
            st.plotly_chart(
                build_order_impact_chart(exec_df, participation_cap),
                width="stretch",
            )
        with c_plan:
            st.markdown(
                '<div class="section-title">Sugerowany podział zlecenia</div>',
                unsafe_allow_html=True,
            )
            plan_tbl = pd.DataFrame(
                {
                    "Godzina": [f"{int(h):02d}:00" for h in exec_df["hour"]],
                    "Liczba akcji": exec_df["suggested_shares"].apply(
                        lambda x: f"{x:,.0f}"
                    ),
                    "Udział w obrocie": exec_df["suggested_pct"].apply(
                        lambda x: f"{x:.2f}%"
                    ),
                }
            )
            st.dataframe(plan_tbl, width="stretch", hide_index=True)
