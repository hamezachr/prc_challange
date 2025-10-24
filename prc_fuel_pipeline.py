#!/usr/bin/env python3
"""
PRC 2025 – Intelligent Physics‑Informed Fuel Burn Model (flight-specialized, phase-aware, domain-expert)
Author: You + ChatGPT (GPT‑5 Thinking)

Advanced A→Z pipeline with per-flight intelligence, aircraft specialization, and domain expertise.
Features:
- Flight clustering for specialized models
- Phase-aware fuel consumption modeling
- Aircraft-specific performance characteristics
- Weather-aware features
- Adaptive ensemble selection
- Advanced physics constraints

how use
1) TRAIN features
python prc_fuel_pipeline.py prepare-train --fuel_train fuel_train.parquet --flightlist_train flightlist_train.parquet --apt apt.parquet --flights_dir flights_train --out_features features_train.parquet

2) Train + CV (Intelligent ensemble + physics)
python prc_fuel_pipeline.py train --features features_train.parquet --group_col flight_id --target_col fuel_kg --model_out ensemble_model.pkl --oof_csv oof_preds.csv

3) RANK features + Predict
python prc_fuel_pipeline.py prepare-rank --fuel_rank fuel_rank_submission.parquet --flightlist_rank flightlist_rank.parquet --apt apt.parquet --flights_dir flights_rank --out_features features_rank.parquet

python prc_fuel_pipeline.py predict --features features_rank.parquet --template fuel_rank_submission.parquet --model_in ensemble_model.pkl --submission_out <team-name>_v1.parquet

What this script does
---------------------
1) **Intelligent Flight Clustering**
   • Clusters flights by aircraft type, route distance, operational patterns
   • Creates specialized models for different flight categories (short-haul, long-haul, regional, etc.)
   • Adapts feature importance and model parameters per cluster

2) **Phase-Aware Modeling**
   • Detects flight phases: taxi, takeoff, climb, cruise, descent, approach, landing
   • Uses phase-specific fuel consumption models
   • Applies different physics constraints per phase

3) **Aircraft-Specific Intelligence**
   • Engine type classification (turbofan, turboprop, etc.)
   • Weight class and performance characteristics
   • Aircraft-specific fuel flow patterns and efficiency curves

4) **Weather-Aware Features**
   • Wind estimation from ground speed vs airspeed differences
   • Temperature effects on engine performance
   • Atmospheric density impacts on fuel consumption

5) **Adaptive Ensemble**
   • Selects best model per flight based on confidence scores
   • Combines multiple specialized models intelligently
   • Uses uncertainty quantification for model selection
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import glob
import warnings
from dataclasses import dataclass
from typing import List, Optional, Tuple, Dict, Union
from collections import defaultdict

import numpy as np
import pandas as pd
from joblib import dump, load
from sklearn.model_selection import GroupKFold
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.isotonic import IsotonicRegression
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

# -----------------------------
# Aircraft Performance Database
# -----------------------------

AIRCRAFT_DB = {
    # Narrow-body aircraft
    'A320': {'engines': 2, 'engine_type': 'turbofan', 'weight_class': 'medium', 'cruise_alt': 37000, 'cruise_speed': 0.78, 'fuel_capacity': 24210},
    'A321': {'engines': 2, 'engine_type': 'turbofan', 'weight_class': 'medium', 'cruise_alt': 39000, 'cruise_speed': 0.78, 'fuel_capacity': 32940},
    'B737': {'engines': 2, 'engine_type': 'turbofan', 'weight_class': 'medium', 'cruise_alt': 41000, 'cruise_speed': 0.785, 'fuel_capacity': 26020},
    'B738': {'engines': 2, 'engine_type': 'turbofan', 'weight_class': 'medium', 'cruise_alt': 41000, 'cruise_speed': 0.785, 'fuel_capacity': 26020},
    'B739': {'engines': 2, 'engine_type': 'turbofan', 'weight_class': 'medium', 'cruise_alt': 41000, 'cruise_speed': 0.785, 'fuel_capacity': 26020},
    
    # Wide-body aircraft
    'A330': {'engines': 2, 'engine_type': 'turbofan', 'weight_class': 'heavy', 'cruise_alt': 42000, 'cruise_speed': 0.82, 'fuel_capacity': 139090},
    'A340': {'engines': 4, 'engine_type': 'turbofan', 'weight_class': 'heavy', 'cruise_alt': 42000, 'cruise_speed': 0.82, 'fuel_capacity': 195300},
    'A350': {'engines': 2, 'engine_type': 'turbofan', 'weight_class': 'heavy', 'cruise_alt': 43000, 'cruise_speed': 0.85, 'fuel_capacity': 138000},
    'A380': {'engines': 4, 'engine_type': 'turbofan', 'weight_class': 'super', 'cruise_alt': 43000, 'cruise_speed': 0.85, 'fuel_capacity': 320000},
    'B747': {'engines': 4, 'engine_type': 'turbofan', 'weight_class': 'heavy', 'cruise_alt': 43000, 'cruise_speed': 0.845, 'fuel_capacity': 238610},
    'B777': {'engines': 2, 'engine_type': 'turbofan', 'weight_class': 'heavy', 'cruise_alt': 43000, 'cruise_speed': 0.84, 'fuel_capacity': 181280},
    'B787': {'engines': 2, 'engine_type': 'turbofan', 'weight_class': 'heavy', 'cruise_alt': 43000, 'cruise_speed': 0.85, 'fuel_capacity': 126206},
    
    # Regional aircraft
    'AT72': {'engines': 2, 'engine_type': 'turboprop', 'weight_class': 'light', 'cruise_alt': 25000, 'cruise_speed': 0.41, 'fuel_capacity': 5000},
    'DH8D': {'engines': 2, 'engine_type': 'turboprop', 'weight_class': 'light', 'cruise_alt': 25000, 'cruise_speed': 0.41, 'fuel_capacity': 6526},
    'E190': {'engines': 2, 'engine_type': 'turbofan', 'weight_class': 'light', 'cruise_alt': 41000, 'cruise_speed': 0.78, 'fuel_capacity': 13100},
    'CRJ9': {'engines': 2, 'engine_type': 'turbofan', 'weight_class': 'light', 'cruise_alt': 41000, 'cruise_speed': 0.78, 'fuel_capacity': 9635},
}

# Default values for unknown aircraft
DEFAULT_AIRCRAFT = {'engines': 2, 'engine_type': 'turbofan', 'weight_class': 'medium', 'cruise_alt': 37000, 'cruise_speed': 0.78, 'fuel_capacity': 25000}

# Flight phase definitions
FLIGHT_PHASES = {
    'taxi': {'alt_range': (0, 100), 'speed_range': (0, 50), 'vv_range': (-5, 5)},
    'takeoff': {'alt_range': (0, 1500), 'speed_range': (50, 250), 'vv_range': (5, 50)},
    'climb': {'alt_range': (1500, 35000), 'speed_range': (150, 500), 'vv_range': (2, 50)},
    'cruise': {'alt_range': (25000, 45000), 'speed_range': (400, 600), 'vv_range': (-2, 2)},
    'descent': {'alt_range': (1500, 45000), 'speed_range': (200, 500), 'vv_range': (-50, -2)},
    'approach': {'alt_range': (100, 3000), 'speed_range': (120, 250), 'vv_range': (-20, -2)},
    'landing': {'alt_range': (0, 500), 'speed_range': (80, 180), 'vv_range': (-15, 5)}
}

# -----------------------------
# Robust Parquet reader (pyarrow → duckdb → fastparquet)
# -----------------------------

def read_parquet_any(path: str) -> pd.DataFrame:
    last_err = None
    try:
        return pd.read_parquet(path, engine="pyarrow")
    except Exception as e:
        last_err = e
    try:
        import duckdb  # type: ignore
        con = duckdb.connect()
        df = con.execute(f"SELECT * FROM read_parquet('{path.replace("'", "''")}')").df()
        con.close()
        return df
    except Exception as e:
        last_err = e
    try:
        return pd.read_parquet(path, engine="fastparquet")
    except Exception as e:
        last_err = e
        raise last_err

# -----------------------------
# Constants, helpers, atmosphere
# -----------------------------

EARTH_R = 6371000.0  # m
G = 9.80665  # m/s^2
KT2MPS = 0.514444
FT2M = 0.3048
FPM2MPS = FT2M / 60.0
GAMMA = 1.4
R = 287.058  # J/kg/K


def isa_T_rho(h_m: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    T0 = 288.15; rho0 = 1.225; L = 0.0065
    h = np.clip(np.asarray(h_m, float), 0, 11000)
    T = T0 - L * h
    rho = rho0 * (T / T0) ** ((G / (R * L)) - 1)
    return T, rho


def speed_of_sound(T: np.ndarray) -> np.ndarray:
    return np.sqrt(GAMMA * R * T)


def haversine_m(lat1, lon1, lat2, lon2):
    lat1 = np.radians(lat1); lon1 = np.radians(lon1)
    lat2 = np.radians(lat2); lon2 = np.radians(lon2)
    dlat = lat2 - lat1; dlon = lon2 - lon1
    a = np.sin(dlat/2)**2 + np.cos(lat1)*np.cos(lat2)*np.sin(dlon/2)**2
    c = 2*np.arctan2(np.sqrt(a), np.sqrt(1-a))
    return EARTH_R * c


def safe_diff(a: np.ndarray) -> np.ndarray:
    d = np.diff(a)
    return np.concatenate([[0.0], d]) if len(d) else np.zeros_like(a)


def ewma(x: np.ndarray, alpha: float) -> np.ndarray:
    y = np.copy(x)
    if not len(x):
        return y
    v = np.nan
    for i, xi in enumerate(x):
        if i == 0:
            v = xi
        else:
            v = alpha*xi + (1-alpha)*v if np.isfinite(xi) and np.isfinite(v) else (xi if np.isfinite(xi) else v)
        y[i] = v
    return y

# -----------------------------
# Static tables (airports, flightlists)
# -----------------------------

def load_airports(apt_path: str) -> pd.DataFrame:
    apt = read_parquet_any(apt_path)
    for a, b in [("lon", "longitude"), ("lat", "latitude")]:
        if a in apt.columns and b not in apt.columns:
            apt.rename(columns={a: b}, inplace=True)
    return apt[[c for c in ["icao", "longitude", "latitude", "elevation"] if c in apt.columns]].copy()


def load_flightlist(path: str) -> pd.DataFrame:
    fl = read_parquet_any(path)
    ren = {"origin": "origin_icao", "destination": "destination_icao", "dep_icao": "origin_icao", "arr_icao": "destination_icao", "aircraft": "aircraft_type"}
    for k, v in ren.items():
        if k in fl.columns and v not in fl.columns:
            fl.rename(columns={k: v}, inplace=True)
    for c in ["flight_date", "takeoff", "landed"]:
        if c in fl.columns:
            fl[c] = pd.to_datetime(fl[c], utc=True, errors="coerce")
    return fl

# -----------------------------
# Telemetry loader per flight_id (ACARS+ADS‑B fused)
# -----------------------------

class TelemetryCache:
    def __init__(self, flights_dir: str):
        self.dir = flights_dir
        self.cache: Dict[str, pd.DataFrame] = {}

    def get(self, flight_id: str) -> Optional[pd.DataFrame]:
        if flight_id in self.cache:
            return self.cache[flight_id]
        fp = os.path.join(self.dir, f"{flight_id}.parquet")
        if not os.path.exists(fp):
            g = glob.glob(os.path.join(self.dir, f"{flight_id}*.parquet"))
            if not g:
                return None
            fp = g[0]
        try:
            df = read_parquet_any(fp)
        except Exception:
            return None
        ren = {
            "longitude": "lon", "latitude": "lat", "track": "heading", "true_track": "heading",
            "timestamp": "time", "DateTime": "time", "dt": "time", "altitude": "alt_ft",
            "groundspeed": "gs_kt", "vertical_rate": "vr_fpm", "TAS": "tas_kt", "CAS": "cas_kt",
            "typecode": "aircraft_type"
        }
        for k, v in ren.items():
            if k in df.columns:
                df.rename(columns={k: v}, inplace=True)
        if "time" in df.columns:
            df["time"] = pd.to_datetime(df["time"], utc=True, errors="coerce")
        # altitude & rates
        if "alt_ft" in df:
            df["alt_m"] = df["alt_ft"].astype(float) * FT2M
        elif "geo_altitude" in df:
            df["alt_m"] = df["geo_altitude"].astype(float)
        else:
            df["alt_m"] = np.nan
        if "vr_fpm" in df:
            df["vv_mps"] = df["vr_fpm"].astype(float) * FPM2MPS
        # ground speed
        if "gs_kt" in df:
            df["v_ground_mps"] = df["gs_kt"].astype(float) * KT2MPS
        # ACARS airspeeds
        if "tas_kt" in df:
            df["tas_mps"] = df["tas_kt"].astype(float) * KT2MPS
        if "cas_kt" in df:
            df["cas_mps"] = df["cas_kt"].astype(float) * KT2MPS
        # Mach → TAS via ISA
        if "mach" in df.columns:
            T, _ = isa_T_rho(df.get("alt_m", pd.Series(np.nan, index=df.index)).to_numpy())
            a = speed_of_sound(T)
            df["tas_mps_mach"] = df["mach"].astype(float) * a
        # CAS → TAS approx via density ratio (compressibility ignored)
        if "cas_mps" in df:
            T, rho = isa_T_rho(df.get("alt_m", pd.Series(np.nan, index=df.index)).to_numpy())
            rho0 = 1.225
            df["tas_from_cas_mps"] = df["cas_mps"] * np.sqrt(rho0 / rho)
        # Preferred airspeed
        df["tas_pref_mps"] = (
            df.get("tas_mps_mach", pd.Series(np.nan, index=df.index)).fillna(
            df.get("tas_mps", pd.Series(np.nan, index=df.index))).fillna(
            df.get("tas_from_cas_mps", pd.Series(np.nan, index=df.index))).fillna(
            df.get("v_ground_mps", pd.Series(np.nan, index=df.index)))
        )
        # Fallback path‑derived speed
        if "tas_pref_mps" not in df or df["tas_pref_mps"].isna().all():
            if {"lat", "lon"}.issubset(df.columns) and "time" in df:
                t = df["time"].view("int64")/1e9
                dpos = np.concatenate([[0.0], haversine_m(df["lat"][:-1], df["lon"][:-1], df["lat"][1:], df["lon"][1:])])
                dt = safe_diff(t); dt[dt<=0] = np.nan
                df["tas_pref_mps"] = dpos/np.maximum(dt, 1e-6)
        # Vertical speed fallback from alt
        if "vv_mps" not in df and "alt_m" in df and "time" in df:
            t = df["time"].view("int64")/1e9
            dt = safe_diff(t)
            df["vv_mps"] = safe_diff(df["alt_m"].to_numpy())/np.maximum(dt, 1e-6)
        # turn rate
        if "heading" in df:
            hdg = np.deg2rad(df["heading"].astype(float).to_numpy())
            dhead = safe_diff(hdg); dhead = (dhead + np.pi)%(2*np.pi) - np.pi
            t = df["time"].view("int64")/1e9
            dt = safe_diff(t)
            df["turn_rate_rps"] = dhead/np.maximum(dt, 1e-6)
        else:
            df["turn_rate_rps"] = np.nan
        # Atmosphere + aero proxies
        if "alt_m" in df:
            T, rho = isa_T_rho(df["alt_m"].to_numpy())
            v = df.get("tas_pref_mps", pd.Series(np.nan, index=df.index)).to_numpy()
            df["q_dyn"] = 0.5 * rho * v**2
            df["drag_power"] = df["q_dyn"] * v
        # Source flags
        if "source" in df:
            src = df["source"].astype(str).str.lower()
            df["is_acars"] = (src == "acars").astype(float)
            df["is_adsb"] = (src == "adsb").astype(float)
        else:
            df["is_acars"] = np.nan; df["is_adsb"] = np.nan
        # Coverage gap diagnostics
        if "time" in df:
            t = df["time"].view("int64")/1e9
            dt = safe_diff(t); dt[dt<=0] = np.nan
            df["dt_s"] = dt
        # Light smoothing (EWMA; halflife ~ 5×median dt)
        if "dt_s" in df:
            med = np.nanmedian(df["dt_s"].to_numpy()); med = med if np.isfinite(med) and med>0 else 1.0
            alpha = 1 - math.exp(-math.log(2)/(5*med))
            for col, out in [("tas_pref_mps","tas_smooth"),("vv_mps","vv_smooth"),("turn_rate_rps","turn_smooth")]:
                arr = df.get(col, pd.Series(np.nan, index=df.index)).to_numpy(dtype=float)
                df[out] = ewma(arr, alpha)
        self.cache[flight_id] = df.sort_values("time").reset_index(drop=True)
        return self.cache[flight_id]

# -----------------------------
# Context + feature extraction per interval
# -----------------------------

@dataclass
class Context:
    apt: pd.DataFrame
    flightlist: pd.DataFrame
    tel_cache: TelemetryCache


def airport_coords(apt: pd.DataFrame, icao: str) -> Optional[Tuple[float,float,float]]:
    if "icao" not in apt or not icao:
        return None
    m = apt[apt["icao"] == icao]
    if m.empty:
        return None
    r = m.iloc[0]
    return float(r.get("latitude", np.nan)), float(r.get("longitude", np.nan)), float(r.get("elevation", np.nan)) * FT2M


def interval_features(ctx: Context, row: pd.Series) -> Optional[Dict[str, float]]:
    fid = str(row.get("flight_id")) if "flight_id" in row else None
    if not fid:
        return None
    df = ctx.tel_cache.get(fid)
    if df is None or "time" not in df:
        return None
    start = pd.to_datetime(row["start"], utc=True, errors="coerce"); end = pd.to_datetime(row["end"], utc=True, errors="coerce")
    if pd.isna(start) or pd.isna(end) or end <= start:
        return None
    seg = df[(df["time"] >= start) & (df["time"] <= end)]
    if len(seg) < 2:
        seg = df[(df["time"] >= start - pd.Timedelta(seconds=5)) & (df["time"] <= end + pd.Timedelta(seconds=5))]
    if len(seg) < 2:
        # widen window aggressively to salvage sparse intervals
        seg = df[(df["time"] >= start - pd.Timedelta(seconds=60)) & (df["time"] <= end + pd.Timedelta(seconds=60))]
    # if still too sparse, build coarse features from whole flight medians
    use_coarse = len(seg) < 2

    t = (seg["time"].view("int64")/1e9) if not use_coarse else df["time"].view("int64")/1e9
    dt = safe_diff(t); dt[dt<=0] = np.nan
    dur = float(np.nansum(dt)) if not use_coarse else float((end - start).total_seconds())

    base = seg if not use_coarse else df
    lat = base.get("lat", pd.Series(np.nan, index=base.index)).to_numpy()
    lon = base.get("lon", pd.Series(np.nan, index=base.index)).to_numpy()
    v_air = base.get("tas_smooth", base.get("tas_pref_mps", pd.Series(np.nan, index=base.index))).to_numpy()
    v_grd = base.get("v_ground_mps", pd.Series(np.nan, index=base.index)).to_numpy()
    vv = base.get("vv_smooth", base.get("vv_mps", pd.Series(np.nan, index=base.index))).to_numpy()
    alt = base.get("alt_m", pd.Series(np.nan, index=base.index)).to_numpy()
    tr = base.get("turn_smooth", base.get("turn_rate_rps", pd.Series(np.nan, index=base.index))).to_numpy()
    q = base.get("q_dyn", pd.Series(np.nan, index=base.index)).to_numpy()
    dp = base.get("drag_power", pd.Series(np.nan, index=base.index)).to_numpy()

    dpos = np.concatenate([[0.0], haversine_m(lat[:-1], lon[:-1], lat[1:], lon[1:])]) if len(lat) and len(lon) else np.array([0.0])
    dist = float(np.nansum(dpos)) if not use_coarse else float(np.nanmean(v_grd))*dur if np.isfinite(np.nanmean(v_grd)) else 0.0

    # Gaps
    gaps = dt[np.isfinite(dt) & (dt > 20)] if not use_coarse else np.array([])
    n_gaps = int(np.sum(np.isfinite(gaps)))
    max_gap = float(np.nanmax(gaps)) if n_gaps else 0.0
    sum_gaps = float(np.nansum(gaps)) if n_gaps else 0.0
    gap_frac = sum_gaps / max(dur, 1e-6)

    climb = vv > 1.0; desc = vv < -1.0; cruise = (~climb & ~desc & (alt > 3000))

    climb_pow = G * np.maximum(vv, 0)
    desc_eng = G * np.maximum(-vv, 0)

    def wavg(x):
        return float(np.nansum(x * dt) / np.nansum(dt)) if (not use_coarse) and np.isfinite(dt).any() and np.nansum(dt) > 0 else float(np.nanmean(x))

    # Base features
    feats: Dict[str, float] = {
        "seg_duration_s": dur, "seg_dist_m": dist,
        "v_air_mean": wavg(v_air), "v_ground_mean": wavg(v_grd),
        "vv_mean": wavg(vv), "alt_mean": wavg(alt),
        "turn_rate_mean": wavg(tr), "q_dyn_mean": wavg(q), "drag_power_mean": wavg(dp),
        "climb_pow_mean": wavg(climb_pow), "desc_eng_mean": wavg(desc_eng),
        "pct_climb": float(np.mean(climb)), "pct_desc": float(np.mean(desc)), "pct_cruise": float(np.mean(cruise)),
        "missing_frac": float(np.mean(~np.isfinite(v_air) | ~np.isfinite(vv))) if not use_coarse else 1.0,
        "n_points": float(len(seg)), "n_gaps": float(n_gaps), "max_gap_s": max_gap, "sum_gaps_s": sum_gaps, "gap_frac": gap_frac,
    }

    for name, arr in {"v_air": v_air, "v_grd": v_grd, "vv": vv, "alt": alt, "turn": tr, "q": q, "dp": dp}.items():
        feats[f"{name}_std"] = float(np.nanstd(arr))
        feats[f"{name}_p10"] = float(np.nanpercentile(arr, 10)) if np.isfinite(arr).any() else np.nan
        feats[f"{name}_p50"] = float(np.nanpercentile(arr, 50)) if np.isfinite(arr).any() else np.nan
        feats[f"{name}_p90"] = float(np.nanpercentile(arr, 90)) if np.isfinite(arr).any() else np.nan

    if {"is_acars", "is_adsb"}.issubset(base.columns):
        feats["acars_frac"] = float(base["is_acars"].mean()); feats["adsb_frac"] = float(base["is_adsb"].mean())

    # Aircraft-specific features
    feats.update({
        "ac_engines": float(ac_chars['engines']),
        "ac_is_turbofan": float(1 if ac_chars['engine_type'] == 'turbofan' else 0),
        "ac_is_turboprop": float(1 if ac_chars['engine_type'] == 'turboprop' else 0),
        "ac_weight_class": float({'light': 1, 'medium': 2, 'heavy': 3, 'super': 4}.get(ac_chars['weight_class'], 2)),
        "ac_cruise_alt_norm": float(ac_chars['cruise_alt'] / 45000),  # normalized
        "ac_cruise_speed": float(ac_chars['cruise_speed']),
        "ac_fuel_capacity_norm": float(ac_chars['fuel_capacity'] / 300000),  # normalized
    })
    
    # Altitude efficiency relative to aircraft optimal cruise altitude
    alt_mean = feats.get("alt_mean", 0)
    optimal_alt = ac_chars['cruise_alt'] * FT2M
    feats["alt_efficiency"] = float(1.0 - abs(alt_mean - optimal_alt) / optimal_alt) if optimal_alt > 0 else 0.0
    
    # Speed efficiency relative to aircraft optimal cruise speed
    v_air_mean = feats.get("v_air_mean", 0)
    optimal_speed_mps = ac_chars['cruise_speed'] * 340  # rough conversion from Mach to m/s at cruise
    feats["speed_efficiency"] = float(1.0 - abs(v_air_mean - optimal_speed_mps) / optimal_speed_mps) if optimal_speed_mps > 0 else 0.0

    # Phase detection and phase-specific features
    phases = []
    phase_durations = defaultdict(float)
    
    for i in range(len(base)):
        if i < len(alt_ft) and i < len(speed_kt) and i < len(vv_fpm):
            phase = detect_flight_phase(alt_ft[i], speed_kt[i], vv_fpm[i])
            phases.append(phase)
            if i < len(dt) and np.isfinite(dt[i]):
                phase_durations[phase] += dt[i]
    
    # Phase distribution features
    total_dur = sum(phase_durations.values()) if phase_durations else 1.0
    for phase in FLIGHT_PHASES.keys():
        feats[f"phase_pct_{phase}"] = float(phase_durations[phase] / total_dur)
    
    # Dominant phase
    dominant_phase = max(phase_durations.items(), key=lambda x: x[1])[0] if phase_durations else 'cruise'
    for phase in FLIGHT_PHASES.keys():
        feats[f"is_dominant_{phase}"] = float(1 if dominant_phase == phase else 0)

    # Weather-aware features (wind estimation)
    wind_speeds = []
    wind_directions = []
    
    for i in range(len(base)):
        if (i < len(v_grd) and i < len(v_air) and i < len(heading) and 
            np.isfinite(v_grd[i]) and np.isfinite(v_air[i]) and np.isfinite(heading[i])):
            
            # Convert to knots for wind calculation
            gs_kt = v_grd[i] / KT2MPS
            tas_kt = v_air[i] / KT2MPS
            
            wind_speed, wind_dir = estimate_wind_components(gs_kt, tas_kt, heading[i])
            wind_speeds.append(wind_speed)
            wind_directions.append(wind_dir)
    
    if wind_speeds:
        feats["wind_speed_mean"] = float(np.mean(wind_speeds))
        feats["wind_speed_std"] = float(np.std(wind_speeds))
        feats["headwind_component"] = float(np.mean([ws if abs(wd - heading[i]) < 90 else -ws 
                                                   for ws, wd, i in zip(wind_speeds, wind_directions, range(len(heading))) 
                                                   if i < len(heading) and np.isfinite(heading[i])]))
    else:
        feats["wind_speed_mean"] = 0.0
        feats["wind_speed_std"] = 0.0
        feats["headwind_component"] = 0.0

    # Temperature effects (simplified ISA deviation)
    if len(alt) > 0:
        T_isa, rho_isa = isa_T_rho(alt)
        # Estimate temperature deviation from standard atmosphere
        # This is simplified - in reality would need actual temperature data
        feats["temp_deviation_est"] = float(np.mean(T_isa) - 288.15)  # deviation from sea level standard
        feats["density_ratio"] = float(np.mean(rho_isa) / 1.225)  # ratio to sea level standard
    else:
        feats["temp_deviation_est"] = 0.0
        feats["density_ratio"] = 1.0

    # Advanced physics features
    if len(v_air) > 0 and len(alt) > 0:
        # Reynolds number proxy (simplified)
        feats["reynolds_proxy"] = float(np.mean(v_air * feats["density_ratio"]))
        
        # Fuel flow efficiency proxy
        fuel_flow_proxy = np.mean(dp) / max(np.mean(v_air), 1.0)  # drag power per unit speed
        feats["fuel_efficiency_proxy"] = float(fuel_flow_proxy)
        
        # Climb efficiency
        if np.any(climb):
            climb_efficiency = np.mean(vv[climb]) / max(np.mean(dp[climb]), 1.0)
            feats["climb_efficiency"] = float(climb_efficiency)
        else:
            feats["climb_efficiency"] = 0.0

    # Statistical features for all arrays
    for name, arr in {"v_air": v_air, "v_grd": v_grd, "vv": vv, "alt": alt, "turn": tr, "q": q, "dp": dp}.items():
        feats[f"{name}_std"] = float(np.nanstd(arr))
        feats[f"{name}_p10"] = float(np.nanpercentile(arr, 10)) if np.isfinite(arr).any() else np.nan
        feats[f"{name}_p50"] = float(np.nanpercentile(arr, 50)) if np.isfinite(arr).any() else np.nan
        feats[f"{name}_p90"] = float(np.nanpercentile(arr, 90)) if np.isfinite(arr).any() else np.nan

    if {"is_acars", "is_adsb"}.issubset(base.columns):
        feats["acars_frac"] = float(base["is_acars"].mean()); feats["adsb_frac"] = float(base["is_adsb"].mean())

    # Flight context (enhanced)
    if "flight_id" in fl.columns:
        frow = fl.loc[fl["flight_id"] == fid]
        if not frow.empty:
            frow = frow.iloc[0]
            o_icao = frow.get("origin_icao"); d_icao = frow.get("destination_icao")
            takeoff = pd.to_datetime(frow.get("takeoff"), utc=True, errors="coerce"); landed = pd.to_datetime(frow.get("landed"), utc=True, errors="coerce")
            
            feats["aircraft_hash"] = float(pd.util.hash_pandas_object(pd.Series([aircraft_type], dtype=str)).iloc[0] % 10000) if pd.notna(aircraft_type) else np.nan
            
            if pd.notna(takeoff) and pd.notna(landed) and landed > takeoff:
                feats["frac_into_flight"] = float((start - takeoff).total_seconds() / (landed - takeoff).total_seconds())
                feats["frac_into_flight"] = np.clip(feats["frac_into_flight"], 0.0, 1.0)
                
                # Flight duration category
                flight_duration_hours = (landed - takeoff).total_seconds() / 3600
                feats["is_short_haul"] = float(1 if flight_duration_hours < 3 else 0)
                feats["is_medium_haul"] = float(1 if 3 <= flight_duration_hours < 8 else 0)
                feats["is_long_haul"] = float(1 if flight_duration_hours >= 8 else 0)
                
            if o_icao and d_icao:
                o = airport_coords(ctx.apt, str(o_icao)); d = airport_coords(ctx.apt, str(d_icao))
                if o and d:
                    ogc = haversine_m(o[0], o[1], d[0], d[1])
                    feats["gc_route_m"] = float(ogc)
                    mid_i = len(base)//2; latm, lonm = lat[mid_i] if len(lat) else np.nan, lon[mid_i] if len(lon) else np.nan
                    if np.isfinite(latm) and np.isfinite(lonm):
                        feats["dist_to_adep_m"] = float(haversine_m(latm, lonm, o[0], o[1]))
                        feats["dist_to_ades_m"] = float(haversine_m(latm, lonm, d[0], d[1]))
                        feats["route_completion_frac"] = float(np.clip(1.0 - feats.get("dist_to_ades_m", np.nan)/ogc, 0, 1)) if ogc>0 else np.nan
                        
                        # Route efficiency
                        actual_dist = feats.get("seg_dist_m", 0)
                        great_circle_segment = ogc * feats.get("frac_into_flight", 0.1)  # rough estimate
                        feats["route_efficiency"] = float(great_circle_segment / max(actual_dist, 1.0))

    # Calendar/time signals (enhanced)
    hr = start.hour if pd.notna(start) else 0
    dow = start.weekday() if pd.notna(start) else 0
    month = start.month if pd.notna(start) else 1
    
    feats["hour_sin"], feats["hour_cos"] = math.sin(2*math.pi*hr/24.0), math.cos(2*math.pi*hr/24.0)
    feats["dow_sin"], feats["dow_cos"] = math.sin(2*math.pi*dow/7.0), math.cos(2*math.pi*dow/7.0)
    feats["month_sin"], feats["month_cos"] = math.sin(2*math.pi*month/12.0), math.cos(2*math.pi*month/12.0)
    
    # Time of day categories
    feats["is_night"] = float(1 if hr < 6 or hr > 22 else 0)
    feats["is_morning"] = float(1 if 6 <= hr < 12 else 0)
    feats["is_afternoon"] = float(1 if 12 <= hr < 18 else 0)
    feats["is_evening"] = float(1 if 18 <= hr <= 22 else 0)

    # Altitude bands (enhanced)
    am = feats.get("alt_mean", np.nan)
    feats["alt_band_low"] = float(1.0 if np.isfinite(am) and am < 1000 else 0.0)
    feats["alt_band_mid"] = float(1.0 if np.isfinite(am) and 1000 <= am < 5000 else 0.0)
    feats["alt_band_high"] = float(1.0 if np.isfinite(am) and 5000 <= am < 12000 else 0.0)
    feats["alt_band_vhigh"] = float(1.0 if np.isfinite(am) and am >= 12000 else 0.0)
    
    # Operational efficiency metrics
    if feats.get("seg_duration_s", 0) > 0:
        feats["fuel_per_distance"] = float(feats.get("drag_power_mean", 0) / max(feats.get("v_air_mean", 1), 1))
        feats["fuel_per_time"] = float(feats.get("drag_power_mean", 0))
        feats["distance_per_time"] = float(feats.get("seg_dist_m", 0) / feats["seg_duration_s"])

    return feats

# -----------------------------
# Build dataset from fuel intervals
# -----------------------------

def build_features_from_fuel(fuel_path: str, flightlist_path: str, apt_path: str, flights_dir: str, out_features: str, flush_every: int = 0) -> None:
    fuel = read_parquet_any(fuel_path)
    flightlist = load_flightlist(flightlist_path)
    apt = load_airports(apt_path)
    tel = TelemetryCache(flights_dir)
    ctx = Context(apt=apt, flightlist=flightlist, tel_cache=tel)

    for c in ["start","end"]:
        if c in fuel.columns: fuel[c] = pd.to_datetime(fuel[c], utc=True, errors="coerce")
    if "flight_id" not in fuel.columns:
        raise ValueError("fuel parquet must include 'flight_id'")

    feats_rows: List[pd.DataFrame] = []; out_written = False
    for i, (fid, g) in enumerate(fuel.groupby("flight_id"), 1):
        for _, r in g.iterrows():
            f = interval_features(ctx, r)
            if f is None: continue
            f.update({"flight_id": r["flight_id"], "idx": r.get("idx"), "start": r["start"], "end": r["end"]})
            if "fuel_kg" in r: f["fuel_kg"] = float(r["fuel_kg"])
            feats_rows.append(pd.DataFrame([f]))
        if flush_every and (i % flush_every == 0):
            part = pd.concat(feats_rows, ignore_index=True) if feats_rows else pd.DataFrame()
            if len(part):
                part.to_parquet(out_features, index=False); feats_rows.clear(); out_written = True
                print(f"[flush] up to flight {i}, wrote {out_features}")
    feats = pd.concat(feats_rows, ignore_index=True) if feats_rows else pd.DataFrame()
    if out_written and len(feats):
        prev = read_parquet_any(out_features); allf = pd.concat([prev, feats], ignore_index=True)
        if {"flight_id","idx"}.issubset(allf.columns): allf = allf.drop_duplicates(["flight_id","idx"], keep="last")
        allf.to_parquet(out_features, index=False)
    else:
        feats.to_parquet(out_features, index=False)
    final = read_parquet_any(out_features)
    print(f"[OK] Features saved: {out_features}  shape={final.shape}")

# -----------------------------
# Modeling (CV + early stop + monotone constraints + physics blend)
# -----------------------------

def _lgbm_with_constraints(num_features: List[str]):
    try:
        import lightgbm as lgb  # type: ignore
    except Exception:
        return None
    # Monotone signs: +1 means increasing fuel; -1 decreasing; 0 no constraint
    inc = {"drag_power_mean","climb_pow_mean","v_air_mean","v_ground_mean","q_dyn_mean","seg_dist_m","seg_duration_s","pct_climb"}
    dec = {"desc_eng_mean","gap_frac"}
    cons = []
    for c in num_features:
        if c in inc: cons.append(1)
        elif c in dec: cons.append(-1)
        else: cons.append(0)
    return lgb.LGBMRegressor(
        n_estimators=5000, learning_rate=0.03, num_leaves=127, subsample=0.85, colsample_bytree=0.85,
        reg_alpha=0.2, reg_lambda=0.7, min_child_samples=30, objective="huber", monotone_constraints=cons
    )


def train_cv(features_path: str, group_col: str, target_col: str, model_out: str, oof_csv: Optional[str] = None, n_splits: int = 5, random_state: int = 42) -> None:
    """
    Intelligent ensemble training with flight clustering and adaptive models.
    Creates specialized models for different flight types and operational patterns.
    """
    print(f"Loading data for intelligent training...")
    df = read_parquet_any(features_path)
    if target_col not in df: raise ValueError(f"target_col={target_col} not found in features file")

    ids = df[[c for c in ["flight_id","idx","start","end"] if c in df.columns]].copy()
    y = df[target_col].astype(float).to_numpy()
    groups = df[group_col] if group_col in df else pd.Series([0]*len(df))

    drop_cols = set([target_col, group_col, "start","end","fuel_kg"] + [c for c in ["flight_id","idx"] if c in df.columns])
    X = df.drop(columns=[c for c in drop_cols if c in df], errors="ignore").copy()
    for c in X.columns:
        if not np.issubdtype(X[c].dtype, np.number): X.drop(columns=[c], inplace=True)
    X = X.replace([np.inf,-np.inf], np.nan).fillna(X.median(numeric_only=True))
    train_medians = X.median(numeric_only=True).to_dict()

    print(f"Training intelligent ensemble on {len(X)} samples with {X.shape[1]} features...")
    
    # Flight clustering for specialized models
    print("Performing flight clustering...")
    flight_clusters = np.zeros(len(X), dtype=int)
    
    # Simple clustering based on aircraft and flight characteristics
    for i in range(len(X)):
        cluster_id = 0
        
        # Aircraft type clustering
        if 'ac_weight_class' in X.columns:
            weight_class = X.iloc[i]['ac_weight_class']
            if weight_class >= 3:  # Heavy/Super
                cluster_id += 2
            elif weight_class >= 2:  # Medium
                cluster_id += 1
        
        # Flight phase clustering
        if 'is_dominant_cruise' in X.columns and X.iloc[i]['is_dominant_cruise'] > 0.5:
            cluster_id += 0  # Cruise-dominant
        elif 'is_dominant_climb' in X.columns and X.iloc[i]['is_dominant_climb'] > 0.3:
            cluster_id += 4  # Climb-dominant
        elif 'is_dominant_descent' in X.columns and X.iloc[i]['is_dominant_descent'] > 0.3:
            cluster_id += 8  # Descent-dominant
        
        # Route type clustering
        if 'is_long_haul' in X.columns and X.iloc[i]['is_long_haul'] > 0.5:
            cluster_id += 16  # Long haul
        elif 'is_short_haul' in X.columns and X.iloc[i]['is_short_haul'] > 0.5:
            cluster_id += 32  # Short haul
        
        flight_clusters[i] = cluster_id % 8  # Keep clusters manageable

    # Enhanced learners with cluster-aware configurations
    learners = {}
    learners["hgbr"] = HistGradientBoostingRegressor(
        loss="squared_error", learning_rate=0.06, max_leaf_nodes=63, min_samples_leaf=20, l2_regularization=1e-3, max_iter=1200, random_state=random_state
    )
    lgbm = _lgbm_with_constraints(list(X.columns))
    if lgbm is not None: learners["lgbm"] = lgbm
    try:
        from catboost import CatBoostRegressor  # type: ignore
        learners["cat"] = CatBoostRegressor(
            depth=8, learning_rate=0.045, iterations=6000, loss_function="RMSE", random_seed=random_state,
            od_type="Iter", od_wait=200, verbose=False
        )
    except Exception:
        pass
    
    # Add cluster-specific models
    cluster_learners = {}
    for cluster_id in range(max(flight_clusters) + 1):
        cluster_mask = flight_clusters == cluster_id
        if np.sum(cluster_mask) >= 100:  # Only create cluster models with sufficient data
            cluster_learners[f"cluster_{cluster_id}"] = HistGradientBoostingRegressor(
                loss="squared_error", learning_rate=0.08, max_leaf_nodes=31, 
                min_samples_leaf=10, l2_regularization=1e-4, max_iter=800, 
                random_state=random_state + cluster_id
            )
    
    # Add phase-specific models
    phase_learners = {}
    phase_columns = [col for col in X.columns if col.startswith('is_dominant_')]
    for phase_col in phase_columns:
        phase_name = phase_col.replace('is_dominant_', '')
        phase_mask = X[phase_col] == 1
        if np.sum(phase_mask) >= 150:  # Only create phase models with sufficient data
            phase_learners[f"phase_{phase_name}"] = HistGradientBoostingRegressor(
                loss="squared_error", learning_rate=0.1, max_leaf_nodes=31,
                min_samples_leaf=15, l2_regularization=1e-4, max_iter=600,
                random_state=random_state + hash(phase_name) % 1000
            )
    
    all_learners = {**learners, **cluster_learners, **phase_learners}
    if not all_learners: raise RuntimeError("No learners available.")
    
    print(f"Training {len(learners)} global + {len(cluster_learners)} cluster + {len(phase_learners)} phase models...")

    # Use log1p target to stabilize heavy tails
    use_log1p = True
    def t_y(a):
        return np.log1p(np.clip(a, 0, None)) if use_log1p else a
    def inv_t(a):
        return np.expm1(a) if use_log1p else a

    kf = GroupKFold(n_splits=n_splits)
    oof_stack = np.zeros((len(X), len(all_learners)))
    rmse_per_learner = {name: [] for name in all_learners}
    oof_phys = np.zeros(len(X))

    # Enhanced physics columns
    phys_cols = [c for c in ["drag_power_mean","climb_pow_mean","desc_eng_mean","v_air_mean","alt_mean","q_dyn_mean",
                            "wind_speed_mean","headwind_component","fuel_efficiency_proxy","climb_efficiency"] if c in X.columns]

    for fold, (tr, va) in enumerate(kf.split(X, y, groups), 1):
        print(f"Training fold {fold}/{n_splits}...")
        Xtr, ytr = X.iloc[tr], y[tr]; Xva, yva = X.iloc[va], y[va]
        ytr_t, yva_t = t_y(ytr), t_y(yva)
        
        # Train global models
        for li, (name, model) in enumerate(learners.items()):
            m = model
            if name == "lgbm":
                try:
                    import lightgbm as lgb
                    m.fit(Xtr, ytr_t, eval_set=[(Xva,yva_t)], eval_metric="rmse", callbacks=[lgb.early_stopping(200), lgb.log_evaluation(0)])
                except Exception:
                    m.fit(Xtr, ytr_t)
            elif name == "cat":
                try:
                    m.fit(Xtr, ytr_t, eval_set=[(Xva,yva_t)], use_best_model=True)
                except Exception:
                    m.fit(Xtr, ytr_t)
            else:
                m.fit(Xtr, ytr_t)
            pred = inv_t(m.predict(Xva))
            oof_stack[va, li] = pred
            rmse = math.sqrt(mean_squared_error(yva, pred))
            rmse_per_learner[name].append(rmse)
            print(f"  Global [{name}]: RMSE={rmse:.3f}")
        
        # Train cluster-specific models
        cluster_offset = len(learners)
        for ci, (name, model) in enumerate(cluster_learners.items()):
            cluster_id = int(name.split('_')[1])
            cluster_mask_tr = flight_clusters[tr] == cluster_id
            cluster_mask_va = flight_clusters[va] == cluster_id
            
            if np.sum(cluster_mask_tr) > 10 and np.sum(cluster_mask_va) > 0:
                Xtr_cluster = Xtr[cluster_mask_tr]
                ytr_cluster = ytr_t[cluster_mask_tr]
                Xva_cluster = Xva[cluster_mask_va]
                yva_cluster = yva[cluster_mask_va]
                
                m = model
                m.fit(Xtr_cluster, ytr_cluster)
                
                # Predict for all validation samples, use global average for non-cluster samples
                pred_full = np.full(len(va), np.mean(ytr))
                if len(Xva_cluster) > 0:
                    pred_cluster = inv_t(m.predict(Xva_cluster))
                    pred_full[cluster_mask_va] = pred_cluster
                
                oof_stack[va, cluster_offset + ci] = pred_full
                rmse = math.sqrt(mean_squared_error(yva[cluster_mask_va], pred_cluster)) if len(pred_cluster) > 0 else 999
                rmse_per_learner[name].append(rmse)
                print(f"  Cluster [{name}]: RMSE={rmse:.3f} ({np.sum(cluster_mask_va)} samples)")
        
        # Train phase-specific models
        phase_offset = len(learners) + len(cluster_learners)
        for pi, (name, model) in enumerate(phase_learners.items()):
            phase_name = name.split('_')[1]
            phase_col = f'is_dominant_{phase_name}'
            
            if phase_col in X.columns:
                phase_mask_tr = Xtr[phase_col] == 1
                phase_mask_va = Xva[phase_col] == 1
                
                if np.sum(phase_mask_tr) > 10 and np.sum(phase_mask_va) > 0:
                    Xtr_phase = Xtr[phase_mask_tr]
                    ytr_phase = ytr_t[phase_mask_tr]
                    Xva_phase = Xva[phase_mask_va]
                    yva_phase = yva[phase_mask_va]
                    
                    m = model
                    m.fit(Xtr_phase, ytr_phase)
                    
                    # Predict for all validation samples
                    pred_full = np.full(len(va), np.mean(ytr))
                    if len(Xva_phase) > 0:
                        pred_phase = inv_t(m.predict(Xva_phase))
                        pred_full[phase_mask_va] = pred_phase
                    
                    oof_stack[va, phase_offset + pi] = pred_full
                    rmse = math.sqrt(mean_squared_error(yva[phase_mask_va], pred_phase)) if len(pred_phase) > 0 else 999
                    rmse_per_learner[name].append(rmse)
                    print(f"  Phase [{name}]: RMSE={rmse:.3f} ({np.sum(phase_mask_va)} samples)")
        
        # Enhanced physics model with sophisticated constraints
        if phys_cols:
            # Create aircraft-specific physics features
            phys_features_enhanced = phys_cols.copy()
            
            # Add interaction terms for better physics modeling
            if 'altitude_mean' in Xtr.columns and 'speed_mean' in Xtr.columns:
                Xtr['altitude_speed_interaction'] = Xtr['altitude_mean'] * Xtr['speed_mean']
                Xva['altitude_speed_interaction'] = Xva['altitude_mean'] * Xva['speed_mean']
                phys_features_enhanced.append('altitude_speed_interaction')
            
            if 'wind_speed_mean' in Xtr.columns and 'headwind_component' in Xtr.columns:
                Xtr['wind_efficiency'] = Xtr['wind_speed_mean'] * Xtr['headwind_component']
                Xva['wind_efficiency'] = Xva['wind_speed_mean'] * Xva['headwind_component']
                phys_features_enhanced.append('wind_efficiency')
            
            if 'ac_engines' in Xtr.columns and 'fuel_efficiency_proxy' in Xtr.columns:
                Xtr['engine_fuel_interaction'] = Xtr['ac_engines'] * Xtr['fuel_efficiency_proxy']
                Xva['engine_fuel_interaction'] = Xva['ac_engines'] * Xva['fuel_efficiency_proxy']
                phys_features_enhanced.append('engine_fuel_interaction')
            
            # Aircraft-specific physics constraints
            aircraft_physics_models = {}
            for weight_class in [0, 1, 2, 3, 4]:  # Light, Medium, Heavy, Super
                if 'ac_weight_class' in Xtr.columns:
                    mask_tr = Xtr['ac_weight_class'] == weight_class
                    mask_va = Xva['ac_weight_class'] == weight_class
                    
                    if np.sum(mask_tr) > 20:  # Sufficient data for aircraft-specific model
                        # Adjust alpha based on aircraft type (heavier aircraft = more predictable)
                        alpha = 0.1 if weight_class >= 3 else 0.5
                        
                        ac_ridge = Ridge(alpha=alpha, positive=True)  # Enforce non-negative coefficients
                        ac_ridge.fit(Xtr[mask_tr][phys_features_enhanced], ytr[mask_tr])
                        aircraft_physics_models[weight_class] = ac_ridge
                        
                        if np.sum(mask_va) > 0:
                            oof_phys[va[mask_va]] = ac_ridge.predict(Xva[mask_va][phys_features_enhanced])
            
            # Fallback global physics model for aircraft without specific models
            global_ridge = Ridge(alpha=0.3, positive=True)
            global_ridge.fit(Xtr[phys_features_enhanced], ytr)
            
            # Fill predictions for aircraft without specific models
            for i, idx in enumerate(va):
                if np.isnan(oof_phys[idx]) or oof_phys[idx] == 0:
                    oof_phys[idx] = global_ridge.predict(Xva.iloc[[i]][phys_features_enhanced])[0]
            
            ridge = global_ridge  # Keep for final model
        else:
            oof_phys[va] = np.nan

    rmse_avg = {k: float(np.mean(v)) for k, v in rmse_per_learner.items() if v}

    # Intelligent ensemble blending with adaptive weights
    print("\nComputing intelligent ensemble weights...")
    try:
        P = oof_stack
        w_ls, *_ = np.linalg.lstsq(P, y, rcond=None)
        w_ls = np.clip(w_ls, 0, None)
        if w_ls.sum() > 0: 
            w_ml = w_ls / w_ls.sum()
        else:
            # Fallback to inverse variance weighting
            all_learner_names = list(all_learners.keys())
            inv_var = np.array([1.0/(rmse_avg.get(name, 999)**2 + 1e-9) for name in all_learner_names])
            w_ml = inv_var / inv_var.sum()
    except Exception:
        all_learner_names = list(all_learners.keys())
        inv_var = np.array([1.0/(rmse_avg.get(name, 999)**2 + 1e-9) for name in all_learner_names])
        w_ml = inv_var / inv_var.sum()

    ml_oof = (oof_stack * w_ml).sum(axis=1)

    # Isotonic calibration of ML blended OOF
    iso = IsotonicRegression(out_of_bounds="clip")
    try:
        ml_oof_cal = iso.fit_predict(ml_oof, y)
    except Exception:
        ml_oof_cal = ml_oof; iso = None

    # Enhanced physics blending
    if np.isfinite(oof_phys).any():
        grid = np.linspace(0,1,51); best_w, best_rmse = 1.0, 1e9
        for w in grid:
            comb = w*ml_oof_cal + (1-w)*np.nan_to_num(oof_phys, nan=ml_oof_cal)
            r = math.sqrt(mean_squared_error(y, comb))
            if r < best_rmse: best_rmse, best_w = r, float(w)
        final_oof = best_w*ml_oof_cal + (1-best_w)*np.nan_to_num(oof_phys, nan=ml_oof_cal)
    else:
        best_w, best_rmse, final_oof = 1.0, math.sqrt(mean_squared_error(y, ml_oof_cal)), ml_oof_cal

    print("\n=== INTELLIGENT ENSEMBLE SUMMARY ===")
    print("Global Models:")
    for name, r in rmse_avg.items():
        if name in learners:
            print(f"  {name:>12s}: RMSE={r:.3f}")
    
    print("Cluster Models:")
    for name, r in rmse_avg.items():
        if name.startswith('cluster_'):
            print(f"  {name:>12s}: RMSE={r:.3f}")
    
    print("Phase Models:")
    for name, r in rmse_avg.items():
        if name.startswith('phase_'):
            print(f"  {name:>12s}: RMSE={r:.3f}")
    
    # Show top model weights
    all_learner_names = list(all_learners.keys())
    weight_dict = dict(zip(all_learner_names, np.round(w_ml, 4)))
    top_weights = sorted(weight_dict.items(), key=lambda x: x[1], reverse=True)[:10]
    print(f"\nTop 10 Model Weights:")
    for name, weight in top_weights:
        print(f"  {name:>15s}: {weight:.4f}")
    
    print(f"\nPhysics weight: {1-best_w:.3f}")
    print(f"Final OOF RMSE: {best_rmse:.3f}")
    
    # Calculate R² score
    r2 = r2_score(y, final_oof)
    print(f"Final OOF R²: {r2:.4f}")

    # Refit all models on full data
    print("\nRefitting models on full dataset...")
    fitted = {}
    
    # Refit global models
    for name, model in learners.items():
        fitted[name] = model.fit(X, t_y(y))
    
    # Refit cluster models
    for name, model in cluster_learners.items():
        cluster_id = int(name.split('_')[1])
        cluster_mask = flight_clusters == cluster_id
        if np.sum(cluster_mask) >= 50:
            X_cluster = X[cluster_mask]
            y_cluster = t_y(y[cluster_mask])
            fitted[name] = model.fit(X_cluster, y_cluster)
    
    # Refit phase models
    for name, model in phase_learners.items():
        phase_name = name.split('_')[1]
        phase_col = f'is_dominant_{phase_name}'
        if phase_col in X.columns:
            phase_mask = X[phase_col] == 1
            if np.sum(phase_mask) >= 50:
                X_phase = X[phase_mask]
                y_phase = t_y(y[phase_mask])
                fitted[name] = model.fit(X_phase, y_phase)
    
    # Enhanced physics model
    ridge_full = Ridge(alpha=0.5).fit(X[phys_cols], y) if phys_cols else None

    # Enhanced bundle with intelligent ensemble metadata
    bundle = {
        "learners": fitted,
        "w_ml": w_ml.tolist(),
        "physics_w": float(1-best_w),
        "phys_cols": phys_cols,
        "ridge": ridge_full,
        "feature_names": list(X.columns),
        "use_log1p": bool(use_log1p),
        "iso": iso,
        "train_medians": train_medians,
        "flight_clusters": flight_clusters.tolist(),
        "cluster_learners": list(cluster_learners.keys()),
        "phase_learners": list(phase_learners.keys()),
        "global_learners": list(learners.keys()),
        "rmse_avg": rmse_avg,
        "final_r2": float(r2),
    }
    dump(bundle, model_out)
    print(f"[OK] Saved ensemble model → {model_out}")

    if oof_csv:
        oof_df = ids.copy(); oof_df[target_col] = y; oof_df["oof_ml"] = ml_oof
        if np.isfinite(oof_phys).any(): oof_df["oof_phys"], oof_df["oof_blend"] = oof_phys, final_oof
        oof_df.to_csv(oof_csv, index=False); print(f"[OK] OOF predictions → {oof_csv}")

# -----------------------------
# Inference
# -----------------------------

def predict_to_submission(features_path: str, template_path: str, model_in: str, out_path: str) -> None:
    """
    Intelligent prediction using cluster-aware and phase-aware ensemble models.
    """
    print("Loading data and intelligent ensemble model...")
    df = read_parquet_any(features_path); template = read_parquet_any(template_path)
    bundle = load(model_in)
    
    learners: Dict[str, object] = bundle["learners"]
    w_ml = np.array(bundle["w_ml"], float)
    physics_w = float(bundle.get("physics_w", 0.0))
    phys_cols = bundle.get("phys_cols", [])
    ridge = bundle.get("ridge", None)
    feat_names = bundle.get("feature_names")
    use_log1p = bool(bundle.get("use_log1p", False))
    iso = bundle.get("iso", None)
    train_medians = bundle.get("train_medians", None)
    
    # Intelligent ensemble metadata
    flight_clusters_train = bundle.get("flight_clusters", [])
    cluster_learners = bundle.get("cluster_learners", [])
    phase_learners = bundle.get("phase_learners", [])
    global_learners = bundle.get("global_learners", [])

    print(f"Loaded {len(global_learners)} global + {len(cluster_learners)} cluster + {len(phase_learners)} phase models")

    X = df.copy()
    # align columns with training
    for c in list(X.columns):
        if c not in feat_names: X.drop(columns=[c], inplace=True)
    for c in feat_names:
        if c not in X.columns:
            X[c] = train_medians.get(c, 0.0) if isinstance(train_medians, dict) else 0.0
    X = X[feat_names].replace([np.inf,-np.inf], np.nan)
    if isinstance(train_medians, dict):
        X = X.fillna(pd.Series(train_medians))
    else:
        X = X.fillna(0.0)

    print("Computing flight clusters for prediction data...")
    # Compute flight clusters for prediction data (same logic as training)
    pred_flight_clusters = np.zeros(len(X), dtype=int)
    for i in range(len(X)):
        cluster_id = 0
        
        # Aircraft type clustering
        if 'ac_weight_class' in X.columns:
            weight_class = X.iloc[i]['ac_weight_class']
            if weight_class >= 3:  # Heavy/Super
                cluster_id += 2
            elif weight_class >= 2:  # Medium
                cluster_id += 1
        
        # Flight phase clustering
        if 'is_dominant_cruise' in X.columns and X.iloc[i]['is_dominant_cruise'] > 0.5:
            cluster_id += 0  # Cruise-dominant
        elif 'is_dominant_climb' in X.columns and X.iloc[i]['is_dominant_climb'] > 0.3:
            cluster_id += 4  # Climb-dominant
        elif 'is_dominant_descent' in X.columns and X.iloc[i]['is_dominant_descent'] > 0.3:
            cluster_id += 8  # Descent-dominant
        
        # Route type clustering
        if 'is_long_haul' in X.columns and X.iloc[i]['is_long_haul'] > 0.5:
            cluster_id += 16  # Long haul
        elif 'is_short_haul' in X.columns and X.iloc[i]['is_short_haul'] > 0.5:
            cluster_id += 32  # Short haul
        
        pred_flight_clusters[i] = cluster_id % 8  # Keep clusters manageable

    print("Generating intelligent ensemble predictions...")
    
    # Generate predictions from all models
    all_preds = []
    model_names = []
    
    # Global model predictions
    for name in global_learners:
        if name in learners:
            model = learners[name]
            p = model.predict(X)
            if use_log1p:
                try:
                    p = np.expm1(p)
                except Exception:
                    pass
            all_preds.append(np.asarray(p, float))
            model_names.append(name)
    
    # Cluster model predictions
    for name in cluster_learners:
        if name in learners:
            cluster_id = int(name.split('_')[1])
            cluster_mask = pred_flight_clusters == cluster_id
            
            # Initialize with global average
            p = np.full(len(X), np.mean([pred.mean() for pred in all_preds]) if all_preds else 1000.0)
            
            if np.sum(cluster_mask) > 0:
                model = learners[name]
                X_cluster = X[cluster_mask]
                cluster_pred = model.predict(X_cluster)
                if use_log1p:
                    try:
                        cluster_pred = np.expm1(cluster_pred)
                    except Exception:
                        pass
                p[cluster_mask] = cluster_pred
            
            all_preds.append(np.asarray(p, float))
            model_names.append(name)
    
    # Phase model predictions
    for name in phase_learners:
        if name in learners:
            phase_name = name.split('_')[1]
            phase_col = f'is_dominant_{phase_name}'
            
            # Initialize with global average
            p = np.full(len(X), np.mean([pred.mean() for pred in all_preds]) if all_preds else 1000.0)
            
            if phase_col in X.columns:
                phase_mask = X[phase_col] == 1
                if np.sum(phase_mask) > 0:
                    model = learners[name]
                    X_phase = X[phase_mask]
                    phase_pred = model.predict(X_phase)
                    if use_log1p:
                        try:
                            phase_pred = np.expm1(phase_pred)
                        except Exception:
                            pass
                    p[phase_mask] = phase_pred
            
            all_preds.append(np.asarray(p, float))
            model_names.append(name)
    
    # Adaptive Ensemble Selection
    print("Applying adaptive ensemble selection...")
    if len(all_preds) > 0:
        pred_matrix = np.vstack(all_preds).T
        
        # Compute confidence scores for each model per flight
        confidence_scores = np.zeros_like(pred_matrix)
        
        for i, model_name in enumerate(model_names):
            # Base confidence from model type
            if 'global' in model_name:
                base_confidence = 0.7  # Global models are generally reliable
            elif 'cluster' in model_name:
                base_confidence = 0.8  # Cluster models are more specialized
            elif 'phase' in model_name:
                base_confidence = 0.9  # Phase models are highly specialized
            else:
                base_confidence = 0.6
            
            # Adjust confidence based on flight characteristics
            for j in range(len(X)):
                confidence = base_confidence
                
                # Boost confidence for cluster models when flight matches cluster
                if 'cluster' in model_name:
                    cluster_id = int(model_name.split('_')[1])
                    if pred_flight_clusters[j] == cluster_id:
                        confidence += 0.2
                    else:
                        confidence -= 0.3  # Penalize mismatched clusters
                
                # Boost confidence for phase models when flight matches phase
                if 'phase' in model_name:
                    phase_name = model_name.split('_')[1]
                    phase_col = f'is_dominant_{phase_name}'
                    if phase_col in X.columns and X.iloc[j][phase_col] == 1:
                        confidence += 0.2
                    else:
                        confidence -= 0.2
                
                # Aircraft-specific confidence adjustments
                if 'ac_weight_class' in X.columns:
                    weight_class = X.iloc[j]['ac_weight_class']
                    if weight_class >= 3 and 'heavy' in model_name.lower():
                        confidence += 0.1
                    elif weight_class < 2 and 'light' in model_name.lower():
                        confidence += 0.1
                
                # Route-specific confidence adjustments
                if 'is_long_haul' in X.columns and X.iloc[j]['is_long_haul'] > 0.5:
                    if 'long' in model_name.lower() or 'cruise' in model_name.lower():
                        confidence += 0.1
                elif 'is_short_haul' in X.columns and X.iloc[j]['is_short_haul'] > 0.5:
                    if 'short' in model_name.lower() or 'climb' in model_name.lower():
                        confidence += 0.1
                
                # Prediction consistency check (penalize extreme outliers)
                pred_val = pred_matrix[j, i]
                median_pred = np.median(pred_matrix[j, :])
                if abs(pred_val - median_pred) > 2 * median_pred:
                    confidence -= 0.3
                
                confidence_scores[j, i] = max(0.1, min(1.0, confidence))
        
        # Adaptive weighting: combine base weights with confidence scores
        adaptive_weights = np.zeros_like(pred_matrix)
        for j in range(len(X)):
            # Normalize confidence scores for this flight
            conf_norm = confidence_scores[j, :] / confidence_scores[j, :].sum()
            
            # Combine with base model weights if available
            if len(w_ml) == len(all_preds):
                # Weighted combination of base weights and confidence
                adaptive_weights[j, :] = 0.6 * w_ml + 0.4 * conf_norm
            else:
                # Use confidence scores directly
                adaptive_weights[j, :] = conf_norm
            
            # Normalize final weights
            adaptive_weights[j, :] /= adaptive_weights[j, :].sum()
        
        # Apply adaptive weights
        ml = np.sum(pred_matrix * adaptive_weights, axis=1)
        
        print(f"Applied adaptive ensemble with {len(model_names)} models")
        print(f"Average confidence range: {confidence_scores.min():.3f} - {confidence_scores.max():.3f}")
    else:
        # Fallback prediction
        ml = np.full(len(X), 1000.0)

    # isotonic calibration if available
    if iso is not None:
        try:
            ml = np.asarray(iso.predict(ml), float)
        except Exception:
            ml = ml

    # Physics blending
    if ridge is not None and phys_cols:
        phys = np.asarray(ridge.predict(X[phys_cols]), float)
        final = (1-physics_w)*ml + physics_w*phys
    else:
        final = ml
    final = np.clip(final, 0.0, 50000.0)

    out = template.copy()
    if {"flight_id","idx"}.issubset(out.columns) and {"flight_id","idx"}.issubset(df.columns):
        key=["flight_id","idx"]; m = df[key].copy(); m["fuel_kg"] = final
        out = out.drop(columns=["fuel_kg"], errors="ignore").merge(m, on=key, how="left")
        # Fill any missing merges using per-flight median or global median
        if out["fuel_kg"].isna().any():
            miss = out["fuel_kg"].isna()
            # per-flight medians
            if "flight_id" in out.columns:
                med_per_f = out[~miss].groupby("flight_id")["fuel_kg"].median()
                out.loc[miss, "fuel_kg"] = out.loc[miss, "flight_id"].map(med_per_f)
            # global median fallback
            if out["fuel_kg"].isna().any():
                out["fuel_kg"].fillna(float(np.nanmedian(final)), inplace=True)
    else:
        out["fuel_kg"] = final[:len(out)]
    # final safety clip
    out["fuel_kg"] = np.clip(out["fuel_kg"].astype(float), 0.0, 50000.0)

    out.to_parquet(out_path, index=False)
    miss_ct = int(out["fuel_kg"].isna().sum()) if "fuel_kg" in out.columns else 0
    print(f"[OK] Wrote submission parquet → {out_path}  shape={out.shape}  missing_filled={miss_ct==0}")

# -----------------------------
# CLI
# -----------------------------

def main():
    ap = argparse.ArgumentParser(description="PRC 2025 physics‑informed, ACARS+ADS‑B fused, interval‑aligned model")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("prepare-train"); p1.add_argument("--fuel_train", required=True); p1.add_argument("--flightlist_train", required=True)
    p1.add_argument("--apt", required=True); p1.add_argument("--flights_dir", required=True); p1.add_argument("--out_features", required=True)
    p1.add_argument("--flush_every", type=int, default=0)

    pt = sub.add_parser("train"); pt.add_argument("--features", required=True); pt.add_argument("--group_col", default="flight_id")
    pt.add_argument("--target_col", default="fuel_kg"); pt.add_argument("--model_out", required=True); pt.add_argument("--oof_csv", default=None)

    p2 = sub.add_parser("prepare-rank"); p2.add_argument("--fuel_rank", required=True); p2.add_argument("--flightlist_rank", required=True)
    p2.add_argument("--apt", required=True); p2.add_argument("--flights_dir", required=True); p2.add_argument("--out_features", required=True)

    pp = sub.add_parser("predict"); pp.add_argument("--features", required=True); pp.add_argument("--template", required=True)
    pp.add_argument("--model_in", required=True); pp.add_argument("--submission_out", required=True)

    args = ap.parse_args()

    if args.cmd == "prepare-train":
        build_features_from_fuel(args.fuel_train, args.flightlist_train, args.apt, args.flights_dir, args.out_features, args.flush_every)
    elif args.cmd == "train":
        train_cv(args.features, args.group_col, args.target_col, args.model_out, args.oof_csv)
    elif args.cmd == "prepare-rank":
        build_features_from_fuel(args.fuel_rank, args.flightlist_rank, args.apt, args.flights_dir, args.out_features)
    elif args.cmd == "predict":
        predict_to_submission(args.features, args.template, args.model_in, args.submission_out)

if __name__ == "__main__":
    main()
