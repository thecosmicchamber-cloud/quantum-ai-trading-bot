import asyncio
import os
import traceback
from datetime import datetime
from typing import Any, Dict

import numpy as np
import pandas as pd
import pytz
import requests
import yfinance as yf
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import RobustScaler

app = FastAPI(title="Quantum AI Trading Bot")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "").strip()

ASSETS = {
    "BTCUSD": {"ticker": "BTC-USD", "label": "BTC/USD", "point_mult": 1.0, "decimals": 2},
    "USTEC": {"ticker": "NQ=F", "label": "USTEC (NASDAQ 100)", "point_mult": 1.0, "decimals": 2},
}

LAST_ALERT_KEY: Dict[str, str] = {}


def fetch_clean_ohlcv(ticker: str, interval: str = "15m", period: str = "45d") -> pd.DataFrame:
    df = yf.download(ticker, interval=interval, period=period, progress=False, auto_adjust=False)
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.dropna(subset=["Open", "High", "Low", "Close"]).copy()
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC").tz_convert("GMT")
    else:
        df.index = df.index.tz_convert("GMT")
    return df


def build_features(df: pd.DataFrame, dxy_df: pd.DataFrame, tnx_df: pd.DataFrame) -> pd.DataFrame:
    feat = pd.DataFrame(index=df.index)
    close = df["Close"].astype(float)
    high = df["High"].astype(float)
    low = df["Low"].astype(float)
    open_p = df["Open"].astype(float)
    vol = df["Volume"].astype(float).replace(0, np.nan).ffill().fillna(1.0)

    # 1. Multi-horizon returns
    for lag in (1, 2, 4, 8, 16):
        feat[f"ret_{lag}"] = close.pct_change(lag)

    # 2. Candle geometry
    rng = (high - low).replace(0, np.nan)
    feat["body_ratio"] = (close - open_p) / rng
    feat["upper_wick"] = (high - np.maximum(open_p, close)) / rng
    feat["lower_wick"] = (np.minimum(open_p, close) - low) / rng

    # 3. ATR & Volatility Regime
    tr = pd.concat(
        [(high - low), (high - close.shift(1)).abs(), (low - close.shift(1)).abs()],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14).mean()
    feat["atr_pct"] = atr14 / close
    feat["vol_ratio"] = atr14 / atr14.rolling(50).mean()

    # 4. EMA Slopes & Distances
    ema9 = close.ewm(span=9, adjust=False).mean()
    ema21 = close.ewm(span=21, adjust=False).mean()
    ema50 = close.ewm(span=50, adjust=False).mean()
    feat["dist_ema9"] = (close - ema9) / atr14
    feat["dist_ema21"] = (close - ema21) / atr14
    feat["dist_ema50"] = (close - ema50) / atr14
    feat["ema_cross"] = (ema9 - ema21) / atr14

    # 5. RSI (14)
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean().replace(0, np.nan)
    rs = gain / loss
    feat["rsi14"] = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0) / 100.0

    # 6. MACD Histogram normalized by ATR
    macd = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
    macd_sig = macd.ewm(span=9, adjust=False).mean()
    feat["macd_hist"] = (macd - macd_sig) / atr14

    # 7. Bollinger Z-Score & Relative Volume
    bb_mid = close.rolling(20).mean()
    bb_std = close.rolling(20).std().replace(0, np.nan)
    feat["bb_z"] = (close - bb_mid) / bb_std
    feat["rel_vol"] = vol / vol.rolling(20).mean()

    # 8. Macro Intermarket Features (DXY & US10Y)
    if not dxy_df.empty:
        dxy_aligned = dxy_df["Close"].reindex(df.index, method="ffill")
        feat["dxy_ret4"] = dxy_aligned.pct_change(4).fillna(0.0)
    else:
        feat["dxy_ret4"] = 0.0

    if not tnx_df.empty:
        tnx_aligned = tnx_df["Close"].reindex(df.index, method="ffill")
        feat["tnx_ret4"] = tnx_aligned.pct_change(4).fillna(0.0)
    else:
        feat["tnx_ret4"] = 0.0

    # 9. Cyclical GMT Time Encoding
    hours = df.index.hour + df.index.minute / 60.0
    feat["hour_sin"] = np.sin(2 * np.pi * hours / 24.0)
    feat["hour_cos"] = np.cos(2 * np.pi * hours / 24.0)

    feat["_atr"] = atr14
    feat["_close"] = close
    feat["_high"] = high
    feat["_low"] = low
    return feat.replace([np.inf, -np.inf], np.nan).dropna()


def create_triple_barrier_labels(feat: pd.DataFrame, horizon: int = 10) -> pd.Series:
    closes = feat["_close"].values
    highs = feat["_high"].values
    lows = feat["_low"].values
    atrs = feat["_atr"].values
    n = len(feat)
    labels = np.full(n, np.nan)

    for i in range(n - horizon):
        entry = closes[i]
        sl_dist = 1.5 * atrs[i]
        tp_dist = 3.0 * atrs[i]
        if sl_dist <= 0:
            continue
        outcome = np.nan
        for j in range(i + 1, i + horizon + 1):
            hit_up_tp = highs[j] >= entry + tp_dist
            hit_up_sl = lows[j] <= entry - sl_dist
            hit_dn_tp = lows[j] <= entry - tp_dist
            hit_dn_sl = highs[j] >= entry + sl_dist

            if hit_up_tp and not hit_up_sl:
                outcome = 1.0  # BUY won 2R
                break
            if hit_dn_tp and not hit_dn_sl:
                outcome = 0.0  # SELL won 2R
                break
        labels[i] = outcome
    return pd.Series(labels, index=feat.index)


def run_ensemble_inference(symbol: str = "BTCUSD", timeframe: str = "15m") -> Dict[str, Any]:
    cfg = ASSETS.get(symbol, ASSETS["BTCUSD"])
    period = "45d" if timeframe == "15m" else "180d"

    df = fetch_clean_ohlcv(cfg["ticker"], interval=timeframe, period=period)
    dxy_df = fetch_clean_ohlcv("DX-Y.NYB", interval=timeframe, period=period)
    tnx_df = fetch_clean_ohlcv("^TNX", interval=timeframe, period=period)

    if len(df) < 150:
        raise ValueError("Insufficient historical candles returned from market feed.")

    feat = build_features(df, dxy_df, tnx_df)
    feature_cols = [c for c in feat.columns if not c.startswith("_")]

    live_row = feat.iloc[[-1]]
    live_X_raw = live_row[feature_cols]
    current_price = float(live_row["_close"].iloc[0])
    current_atr = float(live_row["_atr"].iloc[0])

    labels = create_triple_barrier_labels(feat.iloc[:-1], horizon=10)
    valid_mask = labels.notna()
    X_all = feat.iloc[:-1].loc[valid_mask, feature_cols]
    y_all = labels.loc[valid_mask].astype(int)

    if len(X_all) < 80 or y_all.nunique() < 2:
        raise ValueError("Not enough balanced triple-barrier samples for training.")

    split_idx = int(len(X_all) * 0.8)
    X_train, X_test = X_all.iloc[:split_idx], X_all.iloc[split_idx:]
    y_train, y_test = y_all.iloc[:split_idx], y_all.iloc[split_idx:]

    scaler = RobustScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)
    live_X_s = scaler.transform(live_X_raw)

    rf = RandomForestClassifier(n_estimators=120, max_depth=6, random_state=42, n_jobs=-1)
    gb = GradientBoostingClassifier(n_estimators=100, max_depth=3, learning_rate=0.05, random_state=42)
    et = ExtraTreesClassifier(n_estimators=120, max_depth=6, random_state=42, n_jobs=-1)

    rf.fit(X_train_s, y_train)
    gb.fit(X_train_s, y_train)
    et.fit(X_train_s, y_train)

    test_probs = (
        rf.predict_proba(X_test_s)[:, 1]
        + gb.predict_proba(X_test_s)[:, 1]
        + et.predict_proba(X_test_s)[:, 1]
    ) / 3.0
    oos_acc = round(float(accuracy_score(y_test, (test_probs >= 0.5).astype(int))) * 100.0, 1)

    p_rf = float(rf.predict_proba(live_X_s)[0, 1]) * 100.0
    p_gb = float(gb.predict_proba(live_X_s)[0, 1]) * 100.0
    p_et = float(et.predict_proba(live_X_s)[0, 1]) * 100.0
    bull_prob = round((p_rf + p_gb + p_et) / 3.0, 1)
    bear_prob = round(100.0 - bull_prob, 1)

    sl_dist = round(1.5 * current_atr, 2)
    tp_dist = round(3.0 * current_atr, 2)

    if bull_prob >= 60.0 and min(p_rf, p_gb, p_et) >= 54.0:
        signal = "BUY"
        confidence = bull_prob
        sl_price = round(current_price - sl_dist, 2)
        tp_price = round(current_price + tp_dist, 2)
    elif bear_prob >= 60.0 and max(p_rf, p_gb, p_et) <= 46.0:
        signal = "SELL"
        confidence = bear_prob
        sl_price = round(current_price + sl_dist, 2)
        tp_price = round(current_price - tp_dist, 2)
    else:
        signal = "WAIT"
        confidence = max(bull_prob, bear_prob)
        sl_price = round(current_price - sl_dist, 2)
        tp_price = round(current_price + tp_dist, 2)

    gmt_now = datetime.now(pytz.timezone("GMT")).strftime("%H:%M GMT")
    rsi_val = round(float(live_row["rsi14"].iloc[0]) * 100.0, 1)
    dxy_val = round(float(live_row["dxy_ret4"].iloc[0]) * 100.0, 3)
    tnx_val = round(float(live_row["tnx_ret4"].iloc[0]) * 100.0, 3)

    return {
        "symbol": symbol,
        "label": cfg["label"],
        "timeframe": timeframe,
        "signal": signal,
        "confidence": confidence,
        "bull_prob": bull_prob,
        "bear_prob": bear_prob,
        "models": {
            "random_forest": round(p_rf, 1),
            "gradient_boosting": round(p_gb, 1),
            "extra_trees": round(p_et, 1),
        },
        "oos_accuracy": oos_acc,
        "samples_trained": len(X_all),
        "price": round(current_price, 2),
        "atr": round(current_atr, 2),
        "sl_distance": sl_dist,
        "tp_distance": tp_dist,
        "sl_price": sl_price,
        "tp_price": tp_price,
        "audit": [
            f"Walk-Forward Test Accuracy: {oos_acc}% ({len(X_test)} unseen bars)",
            f"RSI(14): {rsi_val} | ATR(14): {round(current_atr, 2)} pts",
            f"Macro 1H Shift: DXY {dxy_val:+}% | US10Y {tnx_val:+}%",
            f"Updated {gmt_now} (1:2 Risk/Reward Triple-Barrier)",
        ],
    }


def send_telegram_alert(text: str):
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        return
    try:
        requests.post(
            f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage",
            json={"chat_id": TELEGRAM_CHAT_ID, "text": text, "parse_mode": "Markdown"},
            timeout=8,
        )
    except Exception as exc:
        print("Telegram send error:", exc)


async def background_scanner():
    while True:
        try:
            now_gmt = datetime.now(pytz.timezone("GMT"))
            if now_gmt.weekday() < 5 and 8 <= now_gmt.hour <= 21:
                for sym in ("BTCUSD", "USTEC"):
                    res = await asyncio.to_thread(run_ensemble_inference, sym, "15m")
                    if res["signal"] in ("BUY", "SELL"):
                        alert_key = f"{sym}_{res['signal']}_{now_gmt.strftime('%Y%m%d_%H')}"
                        if LAST_ALERT_KEY.get(sym) != alert_key:
                            LAST_ALERT_KEY[sym] = alert_key
                                                                               if LAST_ALERT_KEY.get(sym) != alert_key:
                            LAST_ALERT_KEY[sym] = alert_key
                            msg = (
                                f"🤖 *QUANTUM AI ALERT — {res['label']}*\n"
                                f"• Signal: *{res['signal']}* ({res['confidence']}% Ensemble)\n"
                                f"• Ref Price: `{res['price']}` | ATR: `{res['atr']}`\n"
                                f"• SL Dist: `{res['sl_distance']} pts` | TP Dist: `{res['tp_distance']} pts`\n"
                                f"• Walk-Forward Acc: `{res['oos_accuracy']}%`"
                            )
                            send_telegram_alert(msg)

        except Exception:
            print("Background scan error:", traceback.format_exc())
        await asyncio.sleep(300)


@app.on_event("startup")
async def startup_event():
    asyncio.create_task(background_scanner())


@app.get("/")
def read_index():
    return FileResponse("index.html")


@app.get("/api/predict")
def predict_endpoint(symbol: str = "BTCUSD", timeframe: str = "15m"):
    try:
        return run_ensemble_inference(symbol=symbol.upper(), timeframe=timeframe)
    except Exception as e:
        print("Prediction error:", traceback.format_exc())
        return {
            "symbol": symbol.upper(),
            "label": ASSETS.get(symbol.upper(), ASSETS["BTCUSD"])["label"],
            "timeframe": timeframe,
            "signal": "WAIT",
            "confidence": 50.0,
            "bull_prob": 50.0,
            "bear_prob": 50.0,
            "models": {"random_forest": 50.0, "gradient_boosting": 50.0, "extra_trees": 50.0},
            "oos_accuracy": 0.0,
            "samples_trained": 0,
            "price": 0.0,
            "atr": 0.0,
            "sl_distance": 0.0,
            "tp_distance": 0.0,
            "sl_price": 0.0,
            "tp_price": 0.0,
            "audit": [f"Safe Fallback — {type(e).__name__}: {str(e)}"],
        }
