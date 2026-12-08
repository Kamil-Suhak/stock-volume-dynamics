import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.db import init_db, get_connection
from src.ingest import ingest_hourly_bars, ingest_ticker_fundamentals
from src.train import run_training

# Mag 7 + 3 AI Leaders
TICKERS = [
    "AAPL",
    "MSFT",
    "GOOGL",
    "AMZN",
    "META",
    "NVDA",
    "TSLA",
    "AVGO",
    "AMD",
    "PLTR"
]


def print_summary():
    """Print a short summary table of data files on disk and tickers in market.db."""
    data_dir = BASE_DIR / "data"
    files = sorted(p for p in data_dir.iterdir() if p.is_file()) if data_dir.exists() else []
    print("\nFiles on disk (data/):")
    if files:
        print(f"  {'File':<24} {'Size (MB)':>10}")
        print(f"  {'-' * 24} {'-' * 10}")
        for f in files:
            size_mb = f.stat().st_size / (1024 * 1024)
            print(f"  {f.name:<24} {size_mb:>10.2f}")
    else:
        print("  (none)")

    con = get_connection()
    rows = con.execute("""
        SELECT s.ticker, COUNT(*) AS bars, MIN(DATE(h.timestamp)) AS start_date, MAX(DATE(h.timestamp)) AS end_date
        FROM hourly_bars h
        JOIN symbols s ON s.id = h.symbol_id
        GROUP BY s.ticker
        ORDER BY s.ticker;
    """).fetchall()
    con.close()

    print("\nTickers in database:")
    if rows:
        print(f"  {'Ticker':<8} {'Bars':>8} {'Start':>12} {'End':>12}")
        print(f"  {'-' * 8} {'-' * 8} {'-' * 12} {'-' * 12}")
        for ticker, bars, start_d, end_d in rows:
            print(f"  {ticker:<8} {bars:>8} {str(start_d):>12} {str(end_d):>12}")
    else:
        print("  (none)")


def main():
    print(f"Target tickers: {', '.join(TICKERS)}\n")
    init_db()

    print("Fetching market bars and fundamentals...")
    for idx, ticker in enumerate(TICKERS, 1):
        print(f"\n[{idx}/{len(TICKERS)}] Processing {ticker}...")
        try:
            ingest_hourly_bars(ticker)
            ingest_ticker_fundamentals(ticker)
        except Exception as e:
            print(f"Error processing {ticker}: {e}")

    print("\nTraining models and evaluating...")
    run_training(tickers=TICKERS, n_splits=5)

    print_summary()
    print("\nDone! Start dashboard with: streamlit run app.py\n")


if __name__ == "__main__":
    main()
