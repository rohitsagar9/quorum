"""Data downloading, caching, NSE split patching, and validation."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
import yfinance as yf
from curl_cffi import requests as cf_requests


NSE_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "*/*",
    "Referer": "https://www.nseindia.com/",
}


def load_config(config_path: str | Path = "config.yaml") -> dict[str, Any]:
    """Load YAML configuration."""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _normalize_yf_df(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] for c in df.columns]
    df = df.copy()
    df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
    df.index.name = "date"
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df.columns = [str(c).lower().replace(" ", "_") for c in df.columns]
    return df


def download_yfinance_series(
    ticker: str, start: str, end: str | None = None
) -> pd.DataFrame:
    """Download daily OHLCV from Yahoo Finance with auto_adjust=False."""
    df = yf.download(
        ticker,
        start=start,
        end=end,
        progress=False,
        auto_adjust=False,
        actions=False,
    )
    if df is None or df.empty:
        raise RuntimeError(f"Failed to download {ticker} from Yahoo Finance.")
    return _normalize_yf_df(df)


def _fetch_nse_bhavcopy_row(
    date: pd.Timestamp, bhav_urls: list[str], session: cf_requests.Session
) -> dict[str, float] | None:
    ddmmmyyyy = date.strftime("%d%b%Y").upper()
    year = date.strftime("%Y")
    month = date.strftime("%b").upper()
    ddmmyyyy = date.strftime("%d%m%Y")
    yyyymmdd = date.strftime("%Y%m%d")

    candidates: list[tuple[str, str]] = []
    for tmpl in bhav_urls:
        candidates.append(
            ("legacy", tmpl.format(year=year, month=month, ddmmmyyyy=ddmmmyyyy))
        )
    candidates.extend(
        [
            ("udiff", f"https://nsearchives.nseindia.com/content/cm/BhavCopy_NSE_CM_0_0_0_{yyyymmdd}_F_0000.csv.zip"),
            ("sec_full", f"https://nsearchives.nseindia.com/products/content/sec_bhavdata_full_{ddmmyyyy}.csv"),
        ]
    )

    for kind, url in candidates:
        try:
            resp = session.get(url, timeout=15)
            if resp.status_code != 200:
                continue
            if url.endswith(".zip"):
                with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
                    csv_name = zf.namelist()[0]
                    bdf = pd.read_csv(zf.open(csv_name))
            else:
                bdf = pd.read_csv(io.StringIO(resp.text))
            bdf.columns = [str(c).strip() for c in bdf.columns]
            if kind == "legacy":
                row = bdf[bdf["SYMBOL"].astype(str).str.strip() == "NIFTYBEES"]
                if row.empty:
                    continue
                rec = row.iloc[0]
                return {
                    "open": float(rec["OPEN"]),
                    "high": float(rec["HIGH"]),
                    "low": float(rec["LOW"]),
                    "close": float(rec["CLOSE"]),
                    "adj_close": float(rec["CLOSE"]),
                    "volume": float(rec["TOTTRDQTY"]),
                }
            if kind == "udiff":
                row = bdf[bdf["TckrSymb"].astype(str).str.strip() == "NIFTYBEES"]
                if row.empty:
                    continue
                rec = row.iloc[0]
                return {
                    "open": float(rec["OpnPric"]),
                    "high": float(rec["HghPric"]),
                    "low": float(rec["LwPric"]),
                    "close": float(rec["ClsPric"]),
                    "adj_close": float(rec["ClsPric"]),
                    "volume": float(rec["TtlTradgVol"]),
                }
            if kind == "sec_full":
                row = bdf[
                    (bdf["SYMBOL"].astype(str).str.strip() == "NIFTYBEES")
                    & (bdf["SERIES"].astype(str).str.strip() == "EQ")
                ]
                if row.empty:
                    continue
                rec = row.iloc[0]
                return {
                    "open": float(rec["OPEN_PRICE"]),
                    "high": float(rec["HIGH_PRICE"]),
                    "low": float(rec["LOW_PRICE"]),
                    "close": float(rec["CLOSE_PRICE"]),
                    "adj_close": float(rec["CLOSE_PRICE"]),
                    "volume": float(rec["TTL_TRD_QNTY"]),
                }
        except Exception:
            continue
    return None


def patch_niftybees_split_anomalies(
    df: pd.DataFrame, bhav_urls: list[str]
) -> tuple[pd.DataFrame, list[str]]:
    """Verify and patch >15% Yahoo split-glitch bars using official NSE Bhavcopy.

    Yahoo Finance double-divided NIFTYBEES.NS by 10 on 2019-12-19 and 2019-12-20
    around the 10:1 split. We detect >15% jumps, verify against NSE Bhavcopy,
    and replace a bar only when NSE Bhavcopy agrees with surrounding split-adjusted
    bars much closer than Yahoo does.
    """
    df = df.copy()
    patched_dates: list[str] = []
    ret = df["close"].pct_change().abs()
    anomaly_dates = list(df.index[ret > 0.15])
    if not anomaly_dates:
        return df, patched_dates

    candidate_dates: set[pd.Timestamp] = set()
    for dt in anomaly_dates:
        loc = df.index.get_loc(dt)
        for offset in (0, 1):
            idx = loc + offset
            if 0 <= idx < len(df.index):
                candidate_dates.add(df.index[idx])

    with cf_requests.Session(impersonate="chrome") as session:
        session.headers.update(NSE_HEADERS)
        for dt in sorted(candidate_dates):
            loc = df.index.get_loc(dt)
            ref_idx = max(0, loc - 3)
            ref_close = float(df["close"].iloc[ref_idx])
            nse_bar = _fetch_nse_bhavcopy_row(dt, bhav_urls, session)
            if nse_bar is None:
                continue
            yf_close = float(df.loc[dt, "close"])
            if yf_close <= 0 or ref_close <= 0:
                continue
            yf_err = abs(yf_close / ref_close - 1.0)
            nse_err = abs(nse_bar["close"] / ref_close - 1.0)
            if abs(nse_bar["close"] / yf_close - 1.0) > 0.5 and nse_err < yf_err:
                for col, val in nse_bar.items():
                    if col in df.columns:
                        df.loc[dt, col] = val
                patched_dates.append(dt.strftime("%Y-%m-%d"))

    return df, patched_dates


def patch_niftybees_flat_and_zero_volume(
    df: pd.DataFrame, bhav_urls: list[str], split_date: str = "2019-12-19"
) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Replace flat OHLC or zero-volume NIFTYBEES bars using official NSE Bhavcopy.

    Pre-split bars (< 2019-12-19) are adjusted for the 10:1 split (prices / 10, volume * 10).
    Bars that cannot be verified from NSE Bhavcopy are left unchanged and reported.
    """
    df = df.copy()
    flat = (df["open"] == df["high"]) & (df["high"] == df["low"]) & (df["low"] == df["close"])
    vol0 = df["volume"] <= 0
    bad_dates = list(df.index[flat | vol0])
    patched: list[str] = []
    unverified: list[str] = []

    if not bad_dates:
        return df, patched, unverified

    split_ts = pd.Timestamp(split_date)
    with cf_requests.Session(impersonate="chrome") as session:
        session.headers.update(NSE_HEADERS)
        for dt in bad_dates:
            nse_bar = _fetch_nse_bhavcopy_row(dt, bhav_urls, session)
            if nse_bar is None:
                unverified.append(dt.strftime("%Y-%m-%d"))
                continue
            price_scale = 0.1 if dt < split_ts else 1.0
            vol_scale = 10.0 if dt < split_ts else 1.0
            for col in ("open", "high", "low", "close", "adj_close"):
                if col in df.columns and col in nse_bar:
                    df.loc[dt, col] = nse_bar[col] * price_scale
            if "volume" in df.columns:
                df.loc[dt, "volume"] = nse_bar["volume"] * vol_scale
            patched.append(dt.strftime("%Y-%m-%d"))

    return df, patched, unverified


def validate_dataset(df: pd.DataFrame, check_flat_zero_vol: bool = True) -> None:
    """Validate merged dataset integrity and causality invariants."""
    if df.index.has_duplicates:
        raise ValueError("Dataset contains duplicate dates.")
    if not df.index.is_monotonic_increasing:
        raise ValueError("Dataset dates are not strictly increasing.")
    for col in ("open", "high", "low", "close", "vix_close", "sp500_ret"):
        if df[col].isna().any():
            n_na = int(df[col].isna().sum())
            raise ValueError(f"Column {col} contains {n_na} NaN values.")
    if (df[["open", "high", "low", "close"]] <= 0).any().any():
        raise ValueError("OHLC prices must be strictly positive.")

    if check_flat_zero_vol:
        if "volume" in df.columns and (df["volume"] <= 0).any():
            bad = [d.strftime("%Y-%m-%d") for d in df.index[df["volume"] <= 0][:5]]
            raise ValueError(f"Zero or negative volume bars found (sample: {bad})")

        flat = (df["open"] == df["high"]) & (df["high"] == df["low"]) & (df["low"] == df["close"])
        if flat.any():
            bad = [d.strftime("%Y-%m-%d") for d in df.index[flat][:5]]
            raise ValueError(f"Flat OHLC bars (open == high == low == close) found (sample: {bad})")

    daily_move = df["close"].pct_change().abs()
    extreme = df.index[daily_move > 0.15]
    if len(extreme) > 0:
        bad = [d.strftime("%Y-%m-%d") for d in extreme]
        raise ValueError(f"Unexplained daily moves > 15% found on: {bad}")


def build_dataset(
    config_path: str | Path = "config.yaml",
    force_refresh: bool = False,
    etf_ticker: str | None = None,
    cache_prefix: str | None = None,
    patch_flat_zero_vol: bool = True,
    validate_flat_zero_vol: bool = True,
) -> pd.DataFrame:
    """Download, cache, align, and validate the complete daily dataset."""
    cfg = load_config(config_path)
    data_cfg = cfg["data"]
    cache_dir = Path(data_cfg["cache_dir"])
    cache_dir.mkdir(parents=True, exist_ok=True)

    ticker = etf_ticker or data_cfg["etf_ticker"]
    if cache_prefix:
        nb_path = cache_dir / f"{cache_prefix}.csv"
        merged_path = cache_dir / f"market_dataset_{cache_prefix}.csv"
    else:
        nb_path = cache_dir / "niftybees.csv"
        merged_path = cache_dir / "market_dataset.csv"
    vix_path = cache_dir / "indiavix.csv"
    sp_path = cache_dir / "sp500.csv"

    start = data_cfg["price_start_date"]
    end = data_cfg.get("end_date")

    if force_refresh or not nb_path.exists():
        nb_df = download_yfinance_series(ticker, start, end)
        if ticker == "NIFTYBEES.NS":
            nb_df, patched = patch_niftybees_split_anomalies(
                nb_df, data_cfg["nse_bhavcopy_urls"]
            )
            if patched:
                print(f"Patched NIFTYBEES split anomaly dates from NSE Bhavcopy: {patched}")
            if patch_flat_zero_vol:
                nb_df, flat_patched, flat_unverified = patch_niftybees_flat_and_zero_volume(
                    nb_df, data_cfg["nse_bhavcopy_urls"]
                )
                if flat_patched:
                    print(f"Patched {len(flat_patched)} NIFTYBEES flat/zero-volume bars from NSE Bhavcopy.")
                if flat_unverified:
                    raise RuntimeError(
                        f"Could not verify {len(flat_unverified)} NIFTYBEES bars in NSE Bhavcopy: {flat_unverified[:10]}"
                    )
        nb_df.to_csv(nb_path)
    else:
        nb_df = pd.read_csv(nb_path, parse_dates=["date"]).set_index("date")
        if end:
            nb_df = nb_df[nb_df.index < pd.Timestamp(end)]

    if force_refresh or not vix_path.exists():
        vix_df = download_yfinance_series(data_cfg["vix_ticker"], start, end)
        vix_df.to_csv(vix_path)
    else:
        vix_df = pd.read_csv(vix_path, parse_dates=["date"]).set_index("date")
        if end:
            vix_df = vix_df[vix_df.index < pd.Timestamp(end)]

    if force_refresh or not sp_path.exists():
        sp_df = download_yfinance_series(data_cfg["global_ticker"], start, end)
        sp_df.to_csv(sp_path)
    else:
        sp_df = pd.read_csv(sp_path, parse_dates=["date"]).set_index("date")
        if end:
            sp_df = sp_df[sp_df.index < pd.Timestamp(end)]

    merged = nb_df[["open", "high", "low", "close", "volume"]].copy()

    # Causal forward-fill for rare India VIX gaps (e.g., Muhurat/Budget Saturdays)
    merged["vix_close"] = vix_df["close"].reindex(merged.index).ffill()

    # S&P 500 daily return on US calendar; exact date match (same-date US session closes ~01:30-02:30 IST
    # overnight before NSE t+1 open). Limitation: US sessions on Indian market holidays are skipped by reindex,
    # and NSE sessions when US markets were closed receive 0.0 (no new US session cue).
    sp_ret = sp_df["close"].pct_change()
    merged["sp500_close"] = sp_df["close"].reindex(merged.index).ffill()
    merged["sp500_ret"] = sp_ret.reindex(merged.index).fillna(0.0)

    validate_dataset(merged, check_flat_zero_vol=validate_flat_zero_vol)
    merged.to_csv(merged_path)
    return merged


def load_cached_dataset(config_path: str | Path = "config.yaml") -> pd.DataFrame:
    """Load validated dataset from cache, building it if missing."""
    cfg = load_config(config_path)
    merged_path = Path(cfg["data"]["cache_dir"]) / "market_dataset.csv"
    if not merged_path.exists():
        return build_dataset(config_path, force_refresh=False)
    df = pd.read_csv(merged_path, parse_dates=["date"]).set_index("date")
    validate_dataset(df)
    return df


if __name__ == "__main__":
    df = build_dataset("config.yaml", force_refresh=False)
    print(f"Dataset ready: {len(df)} rows, {df.index.min().date()} to {df.index.max().date()}")
