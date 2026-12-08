import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.dashboard_data import DAY_ORDER_PL

ACCENT = "#38bdf8"
AMBER = "#f59e0b"
GREEN = "#22c55e"
RED = "#ef4444"
SLATE_MUTED = "#94a3b8"
GRID_COLOR = "#1e293b"


def _base_layout(fig, height=None):
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#e2e8f0", size=12),
        margin=dict(l=16, r=16, t=24, b=16),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    if height:
        fig.update_layout(height=height)
    return fig


def build_price_volume_chart(df, resolution, model_label):
    if resolution == "Dzienna":
        chart_df = (
            df.groupby("date")
            .agg(
                open=("open", "first"),
                high=("high", "max"),
                low=("low", "min"),
                close=("close", "last"),
                volume=("volume", "sum"),
                pred_vol=("pred_vol", lambda s: s.sum() if s.notnull().any() else np.nan),
            )
            .reset_index()
        )
        chart_df["x_time"] = pd.to_datetime(chart_df["date"])
        rangebreaks = [dict(bounds=["sat", "mon"])]
    else:
        chart_df = df.copy()
        chart_df["x_time"] = chart_df["timestamp_et"].dt.tz_localize(None)
        rangebreaks = [
            dict(bounds=["sat", "mon"]),
            dict(bounds=[16, 9], pattern="hour"),
        ]

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.05,
        row_heights=[0.6, 0.4],
    )

    fig.add_trace(
        go.Candlestick(
            x=chart_df["x_time"],
            open=chart_df["open"],
            high=chart_df["high"],
            low=chart_df["low"],
            close=chart_df["close"],
            name="Cena ($)",
            increasing_line_color=GREEN,
            decreasing_line_color=RED,
        ),
        row=1,
        col=1,
    )

    bar_colors = [
        GREEN if c >= o else RED for c, o in zip(chart_df["close"], chart_df["open"])
    ]
    fig.add_trace(
        go.Bar(
            x=chart_df["x_time"],
            y=chart_df["volume"],
            name="Obrót (akcje)",
            marker_color=bar_colors,
            opacity=0.85,
        ),
        row=2,
        col=1,
    )

    preds = chart_df.dropna(subset=["pred_vol"])
    if not preds.empty:
        fig.add_trace(
            go.Scatter(
                x=preds["x_time"],
                y=preds["pred_vol"],
                name=model_label,
                mode="lines",
                line=dict(color=AMBER, width=1.8, dash="dash"),
            ),
            row=2,
            col=1,
        )

    _base_layout(fig, height=420)
    fig.update_layout(xaxis_rangeslider_visible=False, hovermode="x unified")
    fig.update_yaxes(title_text="Cena ($)", row=1, col=1, gridcolor=GRID_COLOR)
    fig.update_yaxes(title_text="Liczba akcji", row=2, col=1, gridcolor=GRID_COLOR)
    fig.update_xaxes(gridcolor=GRID_COLOR, rangebreaks=rangebreaks, row=1, col=1)
    fig.update_xaxes(gridcolor=GRID_COLOR, rangebreaks=rangebreaks, row=2, col=1)
    return fig


def build_next_session_chart(forecast_df):
    hours = [f"{int(h):02d}:00" for h in forecast_df["hour"]]
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=hours,
            y=forecast_df["base_vol"],
            mode="lines",
            name="Typowy poziom",
            line=dict(color=SLATE_MUTED, width=1.5, dash="dot"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=hours,
            y=forecast_df["pred_ridge"],
            mode="lines+markers",
            name="Trend bazowy",
            line=dict(color=AMBER, width=2, dash="dash"),
            marker=dict(size=6),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=hours,
            y=forecast_df["pred_hgb"],
            mode="lines+markers",
            name="Prognoza główna",
            line=dict(color=ACCENT, width=2.8),
            marker=dict(size=8),
        )
    )

    _base_layout(fig, height=340)
    fig.update_xaxes(title="Godzina sesji (czas nowojorski)", gridcolor=GRID_COLOR)
    fig.update_yaxes(title="Liczba akcji", gridcolor=GRID_COLOR)
    return fig


def build_explanatory_decomposition_chart(session_df):
    hours = [f"{int(h):02d}:00" for h in session_df["hour"]]
    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            x=hours,
            y=session_df["volume"],
            name="Faktyczny obrót",
            marker_color=ACCENT,
            opacity=0.85,
        )
    )
    if "pred_fwd" in session_df and session_df["pred_fwd"].notnull().any():
        fig.add_trace(
            go.Scatter(
                x=hours,
                y=session_df["pred_fwd"],
                mode="lines+markers",
                name="Prognoza przed sesją",
                line=dict(color=SLATE_MUTED, width=2, dash="dot"),
                marker=dict(size=6),
            )
        )
    if "pred_exp" in session_df and session_df["pred_exp"].notnull().any():
        fig.add_trace(
            go.Scatter(
                x=hours,
                y=session_df["pred_exp"],
                mode="lines+markers",
                name="Wpływ zmian ceny",
                line=dict(color=AMBER, width=2.5),
                marker=dict(size=7),
            )
        )

    _base_layout(fig, height=340)
    fig.update_xaxes(title="Godzina sesji (czas nowojorski)", gridcolor=GRID_COLOR)
    fig.update_yaxes(title="Liczba akcji", gridcolor=GRID_COLOR)
    return fig


def build_intraday_u_curve(rth_bars):
    hourly = (
        rth_bars.groupby("hour")["volume"]
        .agg(
            p25=lambda s: np.percentile(s, 25),
            median="median",
            p75=lambda s: np.percentile(s, 75),
        )
        .reset_index()
    )
    hours = [f"{int(h):02d}:00" for h in hourly["hour"]]
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=hours + hours[::-1],
            y=hourly["p75"].tolist() + hourly["p25"].tolist()[::-1],
            fill="toself",
            fillcolor="rgba(56, 189, 248, 0.14)",
            line=dict(color="rgba(255,255,255,0)"),
            name="Typowy zakres wahań",
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=hours,
            y=hourly["median"],
            mode="lines+markers",
            name="Typowy obrót",
            line=dict(color=ACCENT, width=2.5),
            marker=dict(size=7),
        )
    )
    _base_layout(fig, height=340)
    fig.update_xaxes(title="Godzina (czas nowojorski)", gridcolor=GRID_COLOR)
    fig.update_yaxes(title="Liczba akcji", gridcolor=GRID_COLOR)
    return fig


def build_weekday_heatmap(rth_bars):
    heatmap_data = rth_bars.groupby(["day_name", "hour"])["volume"].median().reset_index()
    pivot = heatmap_data.pivot(index="day_name", columns="hour", values="volume")
    pivot = pivot.reindex([d for d in DAY_ORDER_PL if d in pivot.index])

    fig = px.imshow(
        pivot,
        labels=dict(x="Godzina", y="Dzień tygodnia", color="Typowy obrót"),
        x=[f"{int(h):02d}:00" for h in pivot.columns],
        y=pivot.index,
        color_continuous_scale="Blues",
        aspect="auto",
    )
    _base_layout(fig, height=340)
    return fig


def build_order_impact_chart(exec_df, participation_cap):
    colors = [
        GREEN if imp <= participation_cap else RED for imp in exec_df["impact_pct"]
    ]
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=[f"{int(h):02d}:00" for h in exec_df["hour"]],
            y=exec_df["impact_pct"],
            name="Udział zlecenia",
            marker_color=colors,
            customdata=exec_df["base_vol"],
            hovertemplate=(
                "Godzina: %{x}<br>"
                "Udział w obrocie: %{y:.1f}%<br>"
                "Oczekiwany obrót: %{customdata:,.0f} akcji<extra></extra>"
            ),
        )
    )
    fig.add_hline(
        y=participation_cap,
        line_dash="dash",
        line_color=AMBER,
        annotation_text=f"Bezpieczny limit ({participation_cap:.1f}%)",
    )
    _base_layout(fig, height=340)
    fig.update_xaxes(title="Godzina sesji", gridcolor=GRID_COLOR)
    fig.update_yaxes(title="Udział zlecenia w obrocie (%)", gridcolor=GRID_COLOR)
    return fig
