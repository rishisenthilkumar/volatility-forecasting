"""The stocks used in the study: three large caps from each of the 11 GICS sectors.

Picked for long, liquid price histories (all listed well before 2010) so every
stock covers the full sample. SPY and the VIX are pulled as market-wide context.
"""

SECTORS: dict[str, list[str]] = {
    "Information Technology": ["AAPL", "MSFT", "NVDA"],
    "Health Care": ["JNJ", "UNH", "PFE"],
    "Financials": ["JPM", "BAC", "GS"],
    "Consumer Discretionary": ["AMZN", "HD", "MCD"],
    "Communication Services": ["GOOGL", "VZ", "DIS"],
    "Industrials": ["CAT", "HON", "UNP"],
    "Consumer Staples": ["PG", "KO", "WMT"],
    "Energy": ["XOM", "CVX", "COP"],
    "Utilities": ["NEE", "DUK", "SO"],
    "Real Estate": ["PLD", "AMT", "SPG"],
    "Materials": ["LIN", "SHW", "NEM"],
}

MARKET_TICKERS = ["SPY", "^VIX"]

TICKER_TO_SECTOR = {t: s for s, ts in SECTORS.items() for t in ts}
STOCKS = list(TICKER_TO_SECTOR)
