import asyncio
import os
import time
import urllib.parse
import urllib.request
from datetime import datetime

import numpy as np
import pandas as pd
import pytz
import yfinance as yf
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.preprocessing import StandardScaler

app = FastAPI(title="Quantum AI Ensemble Bot (BTC/USD & USTEC)")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")
LAST_ALERT_KEYS = {}
MODEL_CACHE = {}
CACHE_TTL_SECONDS = 3600 * 4  # Retrain AI every 4 hours

ASSETS = {
    "BTCUSD": {
        "name": "BTC/USD (Bitcoin)",
        "ticker": "BTC-USD",
        "decimals": 2,
        "atr_sl_mult": 1.5,
        "atr_tp_mult": 3.0,
        "min_prob": 0.60,
        "killzone_hours": (8, 21),  # 08:00 - 21:00 GMT high liquidity
        "lot_multiplier": 1.0,      # Exness 1.00 lot = $1 per $1 BTC move
    },
    "USTEC": {
        "name": "USTEC (NASDAQ 100)",
        "ticker": "NQ=F",
        "decimals": 2,
        "atr_sl_mult": 1.5,
        "atr_tp_mult": 3.0,
        "min_prob": 0.60,
        "killzone_hours": (13, 21), # 13:30 - 20:30 GMT US session
        "lot_multiplier": 1.0,      # Exness 1.00 lot = $1 per 1.0 point move
    },
}


def send_telegram_message(text: str):
    if not BOT_TOKEN or not CHAT_ID:
        return False, "Missing TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID"
    try:
        url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"
        payload = urllib.parse.urlencode({
            "chat_id": CHAT_ID,
            "text": text,
            "parse_mode": "HTML",
        }).encode("utf-8")
        req = urllib.request.Request(url, data=payload, method="POST")
        with urllib.request.urlopen(req, timeout=10) as resp:
            return True, resp.read().decode("utf-8")
    except Exception as exc:
        return False, str(exc)


@app.get("/")
def serve_home():
    return FileResponse("index.html")


@app.get("/api/test-alert")
def test_alert():
    gmt = pytz.timezone("GMT")
    now_str = datetime.now(gmt).strftime("%H:%M GMT")
    msg = (
        f"🧠 <b>Quantum AI Ensemble BOT — Active!</b>\n"
        f"🕒 Time: <b>{now_str}</b> (Ghana Time)\n"
        f"📊 Models: <b>RandomForest + GradientBoosting + ExtraTrees</b>\n"
        f"🎯 Monitoring <b>BTC/USD</b> & <b>USTEC (NASDAQ)</b> for ≥60% AI consensus."
    )
    ok, detail = send_telegram_message(msg)
    return {"sent": ok, "detail": detail}


def get_session_status(pair_key: str):
    gmt = pytz.timezone("GMT")
    now = datetime.now(gmt)
    weekday = now.weekday()
    hour = now.hour
    total_mins = hour * 60 + now.minute

    if pair_key == "USTEC":
        if weekday == 5 or (weekday == 4 and hour >= 21) or (weekday == 6 and hour < 22):
            return {"is_open": False, "is_prime": False, "label": "Weekend Closed", "time_gmt": now.strftime("%H:%M GMT")}
        if 810 <= total_mins <= 1230:
            return {"is_open": True, "is_prime": True, "label": "US Tech Prime Window (13:30–20:30 GMT)", "time_gmt": now.strftime("%H:%M GMT")}
        if 480 <= total_mins < 810:
            return {"is_open": True, "is_prime": False, "label": "London Pre-Market (Lower Index Vol)", "time_gmt": now.strftime("%H:%M GMT")}
        return {"is_open": True, "is_prime": False, "label": "Off-Peak Futures Session", "time_gmt": now.strftime("%H:%M GMT")}
    else:
        # BTC/USD trades 24/7; filter thin weekend hours
        if weekday == 5 or (weekday == 6 and hour < 18):
            return {"is_open": True, "is_prime": False, "label": "Weekend Low-Liquidity Caution", "time_gmt": now.strftime("%H:%M GMT")}
        if 480 <= total_mins <= 1260:
            return {"is_open": True, "is_prime": True, "label": "London/US High-Liquidity Window (08:00–21:00 GMT)", "time_gmt": now.strftime("%H:%M GMT")}
        return {"is_open": True, "is_prime": False, "label": "Overnight Asian Crypto Session", "time_gmt": now.strftime("%H:%M GMT")}


df.dropna(subset=["Open", "High", "Low", "Close"]).copy()
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC").tz_convert("GMT")
    else:
        df.index = ddef download_clean(ticker: str, interval: str = "15m", period: str = "45d") -> pd.DataFrame:
    df = yf.download(ticker, interval=interval, period=period, progress=False, auto_adjust=False)
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = f.index.tz_convert("GMT")
    return df


def build_feature_matrix(asset_df: pd.DataFrame, dxy_df: pd.DataFrame, yield_df: pd.DataFrame):
    df = asset_df.copy()

    # 1. Price Action & Momentum Features
    df["ret_1"] = df["Close"].pct_change(1)
    df["ret_3"] = df["Close"].pct_change(3)
    df["ret_6"] = df["Close"].pct_change(6)
    df["ret_12"] = df["Close"].pct_change(12)

    body = df["Close"] - df["Open"]
    full_range = (df["High"] - df["Low"]).replace(0, np.nan)
    df["body_ratio"] = (body / full_range).fillna(0.0)
    df["upper_wick"] = ((df["High"] - df[["Open", "Close"]].max(axis=1)) / full_range).fillna(0.0)
    df["lower_wick"] = ((df[["Open", "Close"]].min(axis=1) - df["Low"]) / full_range).fillna(0.0)

    # 2. Moving Average Distances & Trend Regime
    ema9 = df["Close"].ewm(span=9, adjust=False).mean()
    ema21 = df["Close"].ewm(span=21, adjust=False).mean()
    ema50 = df["Close"].ewm(span=50, adjust=False).mean()
    df["dist_ema9"] = (df["Close"] - ema9) / ema9
    df["dist_ema21"] = (df["Close"] - ema21) / ema21
    df["dist_ema50"] = (df["Close"] - ema50) / ema50
    df["ema_slope"] = ema9.pct_change(3)

    # 3. RSI (14) & MACD Histogram
    delta = df["Close"].diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean().replace(0, 1e-9)
    rs = gain / loss
    df["rsi_14"] = (100.0 - (100.0 / (1.0 + rs))) / 100.0

    macd = df["Close"].ewm(span=12, adjust=False).mean() - df["Close"].ewm(span=26, adjust=False).mean()
    macd_sig = macd.ewm(span=9, adjust=False).mean()
    df["macd_hist"] = (macd - macd_sig) / df["Close"]

    # 4. Volatility (ATR & Bollinger Squeeze)
    tr1 = df["High"] - df["Low"]
    tr2 = (df["High"] - df["Close"].shift(1)).abs()
    tr3 = (df["Low"] - df["Close"].shift(1)).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    df["ATR"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
    df["atr_pct"] = df["ATR"] / df["Close"]

    bb_mid = df["Close"].rolling(20).mean()
    bb_std = df["Close"].rolling(20).std().replace(0, 1e-9)
    df["bb_zscore"] = (df["Close"] - bb_mid) / bb_std

    # 5. Session VWAP & Relative Volume
    df["Date"] = df.index.date
    vol = df["Volume"] if "Volume" in df.columns else pd.Series(1.0, index=df.index)
    vol = vol.replace(0, np.nan).ffill().fillna(1.0)
    tp = (df["High"] + df["Low"] + df["Close"]) / 3.0
    vwap = (tp * vol).groupby(df["Date"]).cumsum() / vol.groupby(df["Date"]).cumsum().replace(0, 1.0)
    df["dist_vwap"] = (df["Close"] - vwap) / vwap
    df["rvol"] = (vol / vol.rolling(20).mean().replace(0, 1.0)).clip(0, 5.0)

    # 6. Macro Cross-Asset Features (DXY & US10Y Yields aligned by timestamp)
    if not dxy_df.empty:
        dxy_ret = dxy_df["Close"].pct_change(3).reindex(df.index, method="ffill").fillna(0.0)
        df["dxy_mom"] = dxy_ret
    else:
        df["dxy_mom"] = 0.0

    if not yield_df.empty:
        y_ret = yield_df["Close"].pct_change(3).reindex(df.index, method="ffill").fillna(0.0)
        df["yield_mom"] = y_ret
    else:
        df["yield_mom"] = 0.0

    # 7. Cyclical Time Encodings (GMT Hour)
    hour_float = df.index.hour + df.index.minute / 60.0
    df["hour_sin"] = np.sin(2 * np.pi * hour_float / 24.0)
    df["hour_cos"] = np.cos(2 * np.pi * hour_float / 24.0)

    feature_cols = [
        "ret_1", "ret_3", "ret_6", "ret_12",
        "body_ratio", "upper_wick", "lower_wick",
        "dist_ema9", "dist_ema21", "dist_ema50", "ema_slope",
        "rsi_14", "macd_hist", "atr_pct", "bb_zscore",
        "dist_vwap", "rvol", "dxy_mom", "yield_mom",
        "hour_sin", "hour_cos",
    ]
    return df, feature_cols


def create_triple_barrier_labels(df: pd.DataFrame, sl_mult: float = 1.5, tp_mult: float = 3.0, horizon: int = 10):
    """
    Labels each historical candle objectively:
    1 = Bullish setup hit +2R Take-Profit BEFORE -1R Stop-Loss within next 10 bars.
    0 = Bearish / Failed setup.
    """
    closes = df["Close"].values
    highs = df["High"].values
    lows = df["Low"].values
    atrs = df["ATR"].values
    n = len(df)
    labels = np.full(n, np.nan)

    for i in range(n - horizon):
        entry = closes[i]
        atr = atrs[i]
        if np.isnan(atr) or atr <= 0:
            continue
        long_tp = entry + tp_mult * atr
        long_sl = entry - sl_mult * atr
        short_tp = entry - tp_mult * atr
        short_sl = entry + sl_mult * atr

        long_win = False
        short_win = False
        for j in range(i + 1, i + horizon + 1):
            if lows[j] <= long_sl:
                break
            if highs[j] >= long_tp:
                long_win = True
                break

        for j in range(i + 1, i + horizon + 1):
            if highs[j] >= short_sl:
                break
            if lows[j] <= short_tp:
                short_win = True
                break

        if long_win and not short_win:
            labels[i] = 1
        elif short_win and not long_win:
            labels[i] = 0

    df["target"] = labels
    return df


def train_or_get_ensemble(pair_key: str):
    now_ts = time.time()
    cached = MODEL_CACHE.get(pair_key)
    if cached and (now_ts - cached["trained_at"] < CACHE_TTL_SECONDS):
        return cached

    cfg = ASSETS[pair_key]
    asset_df = download_clean(cfg["ticker"], interval="15m", period="45d")
    dxy_df = download_clean("DX-Y.NYB", interval="15m", period="45d")
    yield_df = download_clean("^TNX", interval="15m", period="45d")

    if asset_df.empty or len(asset_df) < 150:
        return None

    feat_df, feature_cols = build_feature_matrix(asset_df, dxy_df, yield_df)
    labeled_df = create_triple_barrier_labels(
        feat_df.copy(),
        sl_mult=cfg["atr_sl_mult"],
        tp_mult=cfg["atr_tp_mult"],
        horizon=10,
    )

    train_ready = labeled_df.dropna(subset=feature_cols + ["target"]).copy()
    if len(train_ready) < 80:
        return None

    X = train_ready[feature_cols].values
    y = train_ready["target"].astype(int).values

    # Strict chronological split (80% past train, 20% unseen walk-forward test)
    split_idx = int(len(X) * 0.80)
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    rf = RandomForestClassifier(n_estimators=120, max_depth=6, min_samples_leaf=8, random_state=42, n_jobs=1)
    gb = GradientBoostingClassifier(n_estimators=100, max_depth=3, learning_rate=0.05, random_state=42)
    et = ExtraTreesClassifier(n_estimators=120, max_depth=6, min_samples_leaf=8, random_state=42, n_jobs=1)

    rf.fit(X_train_s, y_train)
    gb.fit(X_train_s, y_train)
    et.fit(X_train_s, y_train)

    # Walk-forward out-of-sample accuracy on unseen data
    p_rf = rf.predict_proba(X_test_s)[:, 1]
    p_gb = gb.predict_proba(X_test_s)[:, 1]
    p_et = et.predict_proba(X_test_s)[:, 1]
    p_ens = (p_rf + p_gb + p_et) / 3.0

    # Evaluate accuracy specifically on high-confidence predictions (>= 0.58 or <= 0.42)
    confident_mask = (p_ens >= 0.58) | (p_ens <= 0.42)
    if confident_mask.sum() >= 5:
        preds = (p_ens[confident_mask] >= 0.5).astype(int)
        oos_acc = float((preds == y_test[confident_mask]).mean() * 100.0)
    else:
        preds = (p_ens >= 0.5).astype(int)
        oos_acc = float((preds == y_test).mean() * 100.0)

    # Refit on 100% of available historical candles for live inference
    X_all_s = scaler.fit_transform(X)
    rf.fit(X_all_s, y)
    gb.fit(X_all_s, y)
    et.fit(X_all_s, y)

    bundle = {
        "trained_at": now_ts,
        "scaler": scaler,
        "models": {"rf": rf, "gb": gb, "et": et},
        "feature_cols": feature_cols,
        "oos_accuracy": round(oos_acc, 1),
        "sample_count": int(len(X)),
    }
    MODEL_CACHE[pair_key] = bundle
    return bundle


@app.get("/api/predict")
def predict_signal(pair: str = "BTCUSD", timeframe: str = "15m"):
    pair_key = pair.upper()
    if pair_key not in ASSETS:
        pair_key = "BTCUSD"

    cfg = ASSETS[pair_key]
    session = get_session_status(pair_key)

    try:
        bundle = train_or_get_ensemble(pair_key)
        live_asset = download_clean(cfg["ticker"], interval=timeframe, period="5d")
        live_dxy = download_clean("DX-Y.NYB", interval=timeframe, period="5d")
        live_yield = download_clean("^TNX", interval=timeframe, period="5d")

        if bundle is None or live_asset.empty or len(live_asset) < 55:
            return {
                "pair": pair_key,
                "name": cfg["name"],
                "timeframe": timeframe,
                "signal": "WAIT",
                "confidence": 0,
                "oos_accuracy": 0.0,
                "session": session,
                "levels": {"entry": 0.0, "stop_loss": None, "take_profit": None, "atr": 0.0},
                "models": {"RandomForest": 50.0, "GradientBoost": 50.0, "ExtraTrees": 50.0},
                "factors": [{"label": "Data Feed", "status": "Awaiting live candles", "ok": False}],
            }

        feat_df, feature_cols = build_feature_matrix(live_asset, live_dxy, live_yield)
        latest_row = feat_df.dropna(subset=feature_cols).iloc[-1]

        X_live = latest_row[feature_cols].values.reshape(1, -1)
        X_live_s = bundle["scaler"].transform(X_live)

        prob_rf = float(bundle["models"]["rf"].predict_proba(X_live_s)[0][1])
        prob_gb = float(bundle["models"]["gb"].predict_proba(X_live_s)[0][1])
        prob_et = float(bundle["models"]["et"].predict_proba(X_live_s)[0][1])

        bull_prob = (prob_rf + prob_gb + prob_et) / 3.0
        bear_prob = 1.0 - bull_prob

        entry = round(float(latest_row["Close"]), cfg["decimals"])
        atr = round(float(latest_row["ATR"]), cfg["decimals"])

        all_bull = prob_rf >= 0.56 and prob_gb >= 0.56 and prob_et >= 0.56
        all_bear = prob_rf <= 0.44 and prob_gb <= 0.44 and prob_et <= 0.44

        signal = "WAIT"
        confidence = int(max(bull_prob, bear_prob) * 100)
        sl = None
        tp = None

        if session["is_open"] and session["is_prime"]:
            if all_bull and bull_prob >= cfg["min_prob"]:
                signal = "BUY"
                sl = round(entry - (cfg["atr_sl_mult"] * atr), cfg["decimals"])
                tp = round(entry + (cfg["atr_tp_mult"] * atr), cfg["decimals"])
            elif all_bear and bear_prob >= cfg["min_prob"]:
                signal = "SELL"
                sl = round(entry + (cfg["atr_sl_mult"] * atr), cfg["decimals"])
                tp = round(entry - (cfg["atr_tp_mult"] * atr), cfg["decimals"])

        rsi_val = round(float(latest_row["rsi_14"]) * 100, 1)
        vwap_diff = round(float(latest_row["dist_vwap"]) * 100, 2)
        dxy_val = round(float(latest_row["dxy_mom"]) * 100, 2)
        y_val = round(float(latest_row["yield_mom"]) * 100, 2)

        factors = [
            {"label": "AI Model Consensus", "status": f"{signal} ({confidence}% Ensemble Prob)", "ok": signal != "WAIT"},
            {"label": "Walk-Forward Backtest", "status": f"{bundle['oos_accuracy']}% OOS Win Rate ({bundle['sample_count']} setups)", "ok": bundle["oos_accuracy"] >= 50.0},
            {"label": "Liquidity Window", "status": session["label"], "ok": session["is_prime"]},
            {"label": "Session VWAP Offset", "status": f"{vwap_diff:+.2f}% vs Institutional VWAP", "ok": abs(vwap_diff) < 1.5},
            {"label": "Momentum RSI (14)", "status": f"RSI {rsi_val} ({'Balanced' if 30 <= rsi_val <= 70 else 'Extended'})", "ok": 30 <= rsi_val <= 70},
            {"label": "Macro DXY & US10Y", "status": f"DXY {dxy_val:+.2f}% | 10Y Yield {y_val:+.2f}%", "ok": True},
        ]

        return {
            "pair": pair_key,
            "name": cfg["name"],
            "timeframe": timeframe,
            "signal": signal,
            "confidence": confidence,
            "oos_accuracy": bundle["oos_accuracy"],
            "session": session,
            "levels": {"entry": entry, "stop_loss": sl, "take_profit": tp, "atr": atr},
            "models": {
                "RandomForest": round(prob_rf * 100, 1),
                "GradientBoost": round(prob_gb * 100, 1),
                "ExtraTrees": round(prob_et * 100, 1),
            },
            "factors": factors,
        }
    except Exception as exc:
        return {
            "pair": pair_key,
            "name": cfg["name"],
            "timeframe": timeframe,
            "signal": "WAIT",
            "confidence": 0,
            "oos_accuracy": 0.0,
            "session": session,
            "levels": {"entry": 0.0, "stop_loss": None, "take_profit": None, "atr": 0.0},
            "models": {"RandomForest": 50.0, "GradientBoost": 50.0, "ExtraTrees": 50.0},
            "factors": [{"label": "Safe Fallback", "status": f"Error: {type(exc).__name__}", "ok": False}],
        }


async def ai_killzone_worker():
    while True:
        try:
            gmt = pytz.timezone("GMT")
            now = datetime.now(gmt)
            if now.minute in (0, 15, 30, 45) and now.second < 15:
                for pair_key in ("BTCUSD", "USTEC"):
                    res = predict_signal(pair_key, "15m")
                    sig = res.get("signal")
                    if sig in ("BUY", "SELL"):
                        key = f"{pair_key}_{now.strftime('%Y-%m-%d %H:%M')}_{sig}"
                        if LAST_ALERT_KEYS.get(pair_key) != key:
                            LAST_ALERT_KEYS[pair_key] = key
                            lvl = res["levels"]
                            emoji = "🟢" if sig == "BUY" else "🔴"
                            msg = (
                                f"{emoji} <b>AI ENSEMBLE {sig}: {res['name']}</b>\n"
                                f"🧠 <b>AI Confidence:</b> {res['confidence']}% (OOS Acc: {res['oos_accuracy']}%)\n"
                                f"🕒 <b>{res['session']['label']}</b> ({res['session']['time_gmt']})\n\n"
                                f"🎯 <b>Entry:</b> {lvl['entry']}\n"
                                f"🛑 <b>ATR Stop-Loss:</b> {lvl['stop_loss']}\n"
                                f"✅ <b>2R Take-Profit:</b> {lvl['take_profit']}\n\n"
                                f"<i>Verify spot price offset & calculate Exness lot size in Mini App.</i>"
                            )
                            send_telegram_message(msg)
                await asyncio.sleep(20)
        except Exception:
            pass
        await asyncio.sleep(10)


@app.on_event("startup")
async def on_startup():
    asyncio.create_task(ai_killzone_worker())
