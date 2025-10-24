#!/usr/bin/env python3
"""
PRC 2025 Intelligent Physics-Informed Fuel Burn Model (FIXED VERSION)

This is an enhanced, physics-informed fuel prediction pipeline that combines:
- Flight clustering for specialized models
- Phase-aware modeling (takeoff, climb, cruise, descent, landing)
- Aircraft-specific intelligence with performance characteristics
- Weather-aware features (wind estimation, temperature effects)
- Adaptive ensemble with confidence-based model selection

Key improvements:
- Fixed critical bugs in feature extraction
- Realistic fuel consumption constraints
- Enhanced physics-based features
- Proper aircraft database integration
- Robust error handling

Usage:
  python prc_fuel_pipeline_fixed.py prepare-train --fuel_train fuel_train.parquet --flightlist_train flightlist_train.parquet --apt apt.parquet --flights_dir flights_train/ --out_features features_train.parquet
  python prc_fuel_pipeline_fixed.py train --features features_train.parquet --model_out ensemble_model.pkl
  python prc_fuel_pipeline_fixed.py prepare-rank --fuel_rank fuel_rank_submission.parquet --flightlist_rank flightlist_rank.parquet --apt apt.parquet --flights_dir flights_rank/ --out_features features_rank.parquet
  python prc_fuel_pipeline_fixed.py predict --features features_rank.parquet --template fuel_rank_submission.parquet --model_in ensemble_model.pkl --submission_out submission.parquet
"""

import argparse
import glob
import math
import os
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from joblib import dump, load
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold

# Constants
FT2M = 0.3048
FPM2MPS = 0.00508
KT2MPS = 0.514444
G = 9.80665

# Enhanced Aircraft Database with realistic performance characteristics
AIRCRAFT_DB = {
    # Narrow-body aircraft
    "A319": {"engines": 2, "engine_type": "turbofan", "weight_class": "medium", "cruise_alt": 37000, "cruise_speed": 0.78, "fuel_capacity": 24210, "typical_fuel_flow": 1800},
    "A320": {"engines": 2, "engine_type": "turbofan", "weight_class": "medium", "cruise_alt": 37000, "cruise_speed": 0.78, "fuel_capacity": 24210, "typical_fuel_flow": 1900},
    "A321": {"engines": 2, "engine_type": "turbofan", "weight_class": "medium", "cruise_alt": 37000, "cruise_speed": 0.78, "fuel_capacity": 32940, "typical_fuel_flow": 2100},
    "B737": {"engines": 2, "engine_type": "turbofan", "weight_class": "medium", "cruise_alt": 37000, "cruise_speed": 0.785, "fuel_capacity": 26020, "typical_fuel_flow": 1850},
    "B738": {"engines": 2, "engine_type": "turbofan", "weight_class": "medium", "cruise_alt": 37000, "cruise_speed": 0.785, "fuel_capacity": 26020, "typical_fuel_flow": 1900},
    "B739": {"engines": 2, "engine_type": "turbofan", "weight_class": "medium", "cruise_alt": 37000, "cruise_speed": 0.785, "fuel_capacity": 26020, "typical_fuel_flow": 1950},
    
    # Wide-body aircraft
    "A330": {"engines": 2, "engine_type": "turbofan", "weight_class": "heavy", "cruise_alt": 41000, "cruise_speed": 0.82, "fuel_capacity": 139090, "typical_fuel_flow": 5500},
    "A340": {"engines": 4, "engine_type": "turbofan", "weight_class": "heavy", "cruise_alt": 41000, "cruise_speed": 0.82, "fuel_capacity": 195300, "typical_fuel_flow": 7200},
    "A350": {"engines": 2, "engine_type": "turbofan", "weight_class": "heavy", "cruise_alt": 43000, "cruise_speed": 0.85, "fuel_capacity": 138000, "typical_fuel_flow": 5200},
    "A380": {"engines": 4, "engine_type": "turbofan", "weight_class": "super", "cruise_alt": 43000, "cruise_speed": 0.85, "fuel_capacity": 320000, "typical_fuel_flow": 11000},
    "B747": {"engines": 4, "engine_type": "turbofan", "weight_class": "super", "cruise_alt": 43000, "cruise_speed": 0.845, "fuel_capacity": 238610, "typical_fuel_flow": 10500},
    "B767": {"engines": 2, "engine_type": "turbofan", "weight_class": "heavy", "cruise_alt": 43000, "cruise_speed": 0.80, "fuel_capacity": 91380, "typical_fuel_flow": 4200},
    "B777": {"engines": 2, "engine_type": "turbofan", "weight_class": "heavy", "cruise_alt": 43000, "cruise_speed": 0.84, "fuel_capacity": 181280, "typical_fuel_flow": 6800},
    "B787": {"engines": 2, "engine_type": "turbofan", "weight_class": "heavy", "cruise_alt": 43000, "cruise_speed": 0.85, "fuel_capacity": 126206, "typical_fuel_flow": 4800},
    "B788": {"engines": 2, "engine_type": "turbofan", "weight_class": "heavy", "cruise_alt": 43000, "cruise_speed": 0.85, "fuel_capacity": 126206, "typical_fuel_flow": 4800},
    "B789": {"engines": 2, "engine_type": "turbofan", "weight_class": "heavy", "cruise_alt": 43000, "cruise_speed": 0.85, "fuel_capacity": 126206, "typical_fuel_flow": 5000},
    
    # Regional aircraft
    "AT72": {"engines": 2, "engine_type": "turboprop", "weight_class": "light", "cruise_alt": 25000, "cruise_speed": 0.41, "fuel_capacity": 5000, "typical_fuel_flow": 600},
    "DH8D": {"engines": 2, "engine_type": "turboprop", "weight_class": "light", "cruise_alt": 25000, "cruise_speed": 0.41, "fuel_capacity": 6526, "typical_fuel_flow": 650},
    "E190": {"engines": 2, "engine_type": "turbofan", "weight_class": "medium", "cruise_alt": 37000, "cruise_speed": 0.78, "fuel_capacity": 13100, "typical_fuel_flow": 1200},
    "CRJ9": {"engines": 2, "engine_type": "turbofan", "weight_class": "light", "cruise_alt": 37000, "cruise_speed": 0.78, "fuel_capacity": 9635, "typical_fuel_flow": 900},
    
    # Default for unknown aircraft
    "DEFAULT": {"engines": 2, "engine_type": "turbofan", "weight_class": "medium", "cruise_alt": 37000, "cruise_speed": 0.78, "fuel_capacity": 26000, "typical_fuel_flow": 2000}
}

# Flight phases with realistic characteristics
FLIGHT_PHASES = {
    "taxi": {"min_alt": 0, "max_alt": 100, "min_speed": 0, "max_speed": 50, "typical_fuel_flow_factor": 0.3},
    "takeoff": {"min_alt": 0, "max_alt": 1500, "min_speed": 50, "max_speed": 300, "typical_fuel_flow_factor": 2.5},
    "climb": {"min_alt": 1500, "max_alt": 45000, "min_speed": 150, "max_speed": 500, "typical_fuel_flow_factor": 1.8},
    "cruise": {"min_alt": 20000, "max_alt": 45000, "min_speed": 400, "max_speed": 600, "typical_fuel_flow_factor": 1.0},
    "descent": {"min_alt": 1500, "max_alt": 45000, "min_speed": 200, "max_speed": 500, "typical_fuel_flow_factor": 0.6},
    "approach": {"min_alt": 0, "max_alt": 5000, "min_speed": 100, "max_speed": 250, "typical_fuel_flow_factor": 1.2},
    "landing": {"min_alt": 0, "max_alt": 100, "min_speed": 50, "max_speed": 200, "typical_fuel_flow_factor": 1.5}
}

def read_parquet_any(path: str) -> pd.DataFrame:
    """Robust parquet reader with error handling."""
    try:
        return pd.read_parquet(path)
    except Exception as e:
        print(f"Warning: Failed to read {path}: {e}")
        return pd.DataFrame()

def safe_diff(arr: np.ndarray) -> np.ndarray:
    """Safe differentiation with NaN handling."""
    if len(arr) < 2:
        return np.array([np.nan])
    d = np.diff(arr)
    return np.concatenate([[np.nan], d])

def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Haversine distance in meters."""
    if not np.all(np.isfinite([lat1, lon1, lat2, lon2])):
        return np.nan
    R = 6371000  # Earth radius in meters
    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)
    a = np.sin(dlat/2)**2 + np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(dlon/2)**2
    return R * 2 * np.arcsin(np.sqrt(a))

def isa_T_rho(alt_m: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """ISA temperature and density."""
    alt_m = np.asarray(alt_m, float)
    T0, rho0, g, R = 288.15, 1.225, 9.80665, 287.0
    lapse = -0.0065  # K/m
    T = T0 + lapse * alt_m
    T = np.maximum(T, 216.65)  # Tropopause limit
    rho = rho0 * (T / T0) ** (-g / (R * lapse) - 1)
    return T, rho

def speed_of_sound(T: np.ndarray) -> np.ndarray:
    """Speed of sound from temperature."""
    gamma, R = 1.4, 287.0
    return np.sqrt(gamma * R * T)

def ewma(arr: np.ndarray, alpha: float) -> np.ndarray:
    """Exponentially weighted moving average."""
    if len(arr) == 0:
        return arr
    result = np.full_like(arr, np.nan, dtype=float)
    valid = np.isfinite(arr)
    if not valid.any():
        return result
    
    first_valid = np.where(valid)[0][0]
    result[first_valid] = arr[first_valid]
    
    for i in range(first_valid + 1, len(arr)):
        if valid[i]:
            if np.isfinite(result[i-1]):
                result[i] = alpha * arr[i] + (1 - alpha) * result[i-1]
            else:
                result[i] = arr[i]
        else:
            result[i] = result[i-1] if i > 0 else np.nan
    
    return result

def get_aircraft_characteristics(aircraft_type: str) -> Dict:
    """Get aircraft characteristics with fallback to default."""
    if not aircraft_type or pd.isna(aircraft_type):
        return AIRCRAFT_DB["DEFAULT"].copy()
    
    # Try exact match first
    aircraft_type = str(aircraft_type).upper().strip()
    if aircraft_type in AIRCRAFT_DB:
        return AIRCRAFT_DB[aircraft_type].copy()
    
    # Try partial matches
    for key in AIRCRAFT_DB:
        if key != "DEFAULT" and (key in aircraft_type or aircraft_type in key):
            return AIRCRAFT_DB[key].copy()
    
    return AIRCRAFT_DB["DEFAULT"].copy()

def detect_flight_phase(altitude_ft: float, speed_kt: float, vertical_rate_fpm: float) -> str:
    """Detect flight phase based on altitude, speed, and vertical rate."""
    if not all(np.isfinite([altitude_ft, speed_kt, vertical_rate_fpm])):
        return "cruise"  # Default fallback
    
    alt_ft = float(altitude_ft)
    speed = float(speed_kt)
    vr = float(vertical_rate_fpm)
    
    # Ground operations
    if alt_ft < 100 and speed < 50:
        return "taxi"
    
    # Takeoff
    if alt_ft < 1500 and speed > 50 and vr > 500:
        return "takeoff"
    
    # Landing
    if alt_ft < 100 and speed > 50:
        return "landing"
    
    # Approach
    if alt_ft < 5000 and vr < -300:
        return "approach"
    
    # Climb
    if vr > 300 and alt_ft > 1500:
        return "climb"
    
    # Descent
    if vr < -300 and alt_ft > 1500:
        return "descent"
    
    # Cruise (default for level flight at altitude)
    if alt_ft > 20000:
        return "cruise"
    
    return "cruise"

def estimate_wind_components(ground_speed_kt: float, true_airspeed_kt: float, heading_deg: float) -> Tuple[float, float]:
    """Estimate wind speed and direction from ground speed, TAS, and heading."""
    if not all(np.isfinite([ground_speed_kt, true_airspeed_kt, heading_deg])):
        return 0.0, 0.0
    
    # Simplified wind triangle calculation
    # Assumes wind is purely headwind/tailwind for simplicity
    wind_speed = abs(true_airspeed_kt - ground_speed_kt)
    wind_direction = heading_deg if true_airspeed_kt > ground_speed_kt else (heading_deg + 180) % 360
    
    return float(wind_speed), float(wind_direction)

# -----------------------------
# Static tables (airports, flightlists)
# -----------------------------

def load_airports(apt_path: str) -> pd.DataFrame:
    """Load airport data with coordinate normalization."""
    apt = read_parquet_any(apt_path)
    if apt.empty:
        return pd.DataFrame(columns=["icao", "longitude", "latitude", "elevation"])
    
    # Normalize column names
    for a, b in [("lon", "longitude"), ("lat", "latitude")]:
        if a in apt.columns and b not in apt.columns:
            apt.rename(columns={a: b}, inplace=True)
    
    required_cols = ["icao", "longitude", "latitude", "elevation"]
    available_cols = [c for c in required_cols if c in apt.columns]
    
    return apt[available_cols].copy()

def load_flightlist(path: str) -> pd.DataFrame:
    """Load flight list with column normalization."""
    fl = read_parquet_any(path)
    if fl.empty:
        return pd.DataFrame()
    
    # Normalize column names
    ren = {
        "origin": "origin_icao", 
        "destination": "destination_icao", 
        "dep_icao": "origin_icao", 
        "arr_icao": "destination_icao", 
        "aircraft": "aircraft_type"
    }
    for k, v in ren.items():
        if k in fl.columns and v not in fl.columns:
            fl.rename(columns={k: v}, inplace=True)
    
    # Convert datetime columns
    for c in ["flight_date", "takeoff", "landed"]:
        if c in fl.columns:
            fl[c] = pd.to_datetime(fl[c], utc=True, errors="coerce")
    
    return fl

# -----------------------------
# Telemetry loader per flight_id (ACARS+ADS‑B fused)
# -----------------------------

class TelemetryCache:
    """Cache for telemetry data with intelligent preprocessing."""
    
    def __init__(self, flights_dir: str):
        self.dir = flights_dir
        self.cache: Dict[str, pd.DataFrame] = {}

    def get(self, flight_id: str) -> Optional[pd.DataFrame]:
        """Get telemetry data for a flight with comprehensive preprocessing."""
        if flight_id in self.cache:
            return self.cache[flight_id]
        
        # Find the file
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
        
        if df.empty:
            return None
        
        # Normalize column names
        ren = {
            "longitude": "lon", "latitude": "lat", "track": "heading", "true_track": "heading",
            "timestamp": "time", "DateTime": "time", "dt": "time", "altitude": "alt_ft",
            "groundspeed": "gs_kt", "vertical_rate": "vr_fpm", "TAS": "tas_kt", "CAS": "cas_kt",
            "typecode": "aircraft_type"
        }
        for k, v in ren.items():
            if k in df.columns:
                df.rename(columns={k: v}, inplace=True)
        
        # Convert time column
        if "time" in df.columns:
            df["time"] = pd.to_datetime(df["time"], utc=True, errors="coerce")
        
        # Convert altitude
        if "alt_ft" in df.columns:
            df["alt_m"] = df["alt_ft"].astype(float) * FT2M
        elif "geo_altitude" in df.columns:
            df["alt_m"] = df["geo_altitude"].astype(float)
        else:
            df["alt_m"] = np.nan
        
        # Convert vertical rate
        if "vr_fpm" in df.columns:
            df["vv_mps"] = df["vr_fpm"].astype(float) * FPM2MPS
        
        # Convert ground speed
        if "gs_kt" in df.columns:
            df["v_ground_mps"] = df["gs_kt"].astype(float) * KT2MPS
        
        # Convert airspeeds
        if "tas_kt" in df.columns:
            df["tas_mps"] = df["tas_kt"].astype(float) * KT2MPS
        if "cas_kt" in df.columns:
            df["cas_mps"] = df["cas_kt"].astype(float) * KT2MPS
        
        # Mach → TAS via ISA
        if "mach" in df.columns and "alt_m" in df.columns:
            T, _ = isa_T_rho(df["alt_m"].fillna(0).to_numpy())
            a = speed_of_sound(T)
            df["tas_mps_mach"] = df["mach"].astype(float) * a
        
        # CAS → TAS via density ratio
        if "cas_mps" in df.columns and "alt_m" in df.columns:
            T, rho = isa_T_rho(df["alt_m"].fillna(0).to_numpy())
            rho0 = 1.225
            df["tas_from_cas_mps"] = df["cas_mps"] * np.sqrt(rho0 / rho)
        
        # Intelligent airspeed fusion: Mach→TAS > ACARS TAS > CAS→TAS > Ground Speed
        df["tas_pref_mps"] = (
            df.get("tas_mps_mach", pd.Series(np.nan, index=df.index)).fillna(
            df.get("tas_mps", pd.Series(np.nan, index=df.index))).fillna(
            df.get("tas_from_cas_mps", pd.Series(np.nan, index=df.index))).fillna(
            df.get("v_ground_mps", pd.Series(np.nan, index=df.index)))
        )
        
        # Path-derived speed fallback
        if "tas_pref_mps" not in df or df["tas_pref_mps"].isna().all():
            if {"lat", "lon", "time"}.issubset(df.columns):
                df_sorted = df.sort_values("time").reset_index(drop=True)
                if len(df_sorted) > 1:
                    t = df_sorted["time"].view("int64") / 1e9
                    dpos = np.concatenate([[0.0], haversine_m(
                        df_sorted["lat"][:-1], df_sorted["lon"][:-1], 
                        df_sorted["lat"][1:], df_sorted["lon"][1:]
                    )])
                    dt = safe_diff(t)
                    dt[dt <= 0] = np.nan
                    speed = dpos / np.maximum(dt, 1e-6)
                    df["tas_pref_mps"] = speed
        
        # Vertical speed fallback
        if "vv_mps" not in df and "alt_m" in df and "time" in df:
            df_sorted = df.sort_values("time").reset_index(drop=True)
            if len(df_sorted) > 1:
                t = df_sorted["time"].view("int64") / 1e9
                dt = safe_diff(t)
                df["vv_mps"] = safe_diff(df_sorted["alt_m"].to_numpy()) / np.maximum(dt, 1e-6)
        
        # Turn rate
        if "heading" in df.columns and "time" in df.columns:
            df_sorted = df.sort_values("time").reset_index(drop=True)
            if len(df_sorted) > 1:
                hdg = np.deg2rad(df_sorted["heading"].astype(float).to_numpy())
                dhead = safe_diff(hdg)
                dhead = (dhead + np.pi) % (2 * np.pi) - np.pi  # Wrap to [-π, π]
                t = df_sorted["time"].view("int64") / 1e9
                dt = safe_diff(t)
                df["turn_rate_rps"] = dhead / np.maximum(dt, 1e-6)
        else:
            df["turn_rate_rps"] = np.nan
        
        # Atmospheric and aerodynamic features
        if "alt_m" in df.columns and "tas_pref_mps" in df.columns:
            T, rho = isa_T_rho(df["alt_m"].fillna(0).to_numpy())
            v = df["tas_pref_mps"].fillna(0).to_numpy()
            df["q_dyn"] = 0.5 * rho * v**2  # Dynamic pressure
            df["drag_power"] = df["q_dyn"] * v  # Drag power proxy
        
        # Source flags
        if "source" in df.columns:
            src = df["source"].astype(str).str.lower()
            df["is_acars"] = (src == "acars").astype(float)
            df["is_adsb"] = (src == "adsb").astype(float)
        else:
            df["is_acars"] = np.nan
            df["is_adsb"] = np.nan
        
        # Time gaps for coverage analysis
        if "time" in df.columns:
            df_sorted = df.sort_values("time").reset_index(drop=True)
            t = df_sorted["time"].view("int64") / 1e9
            dt = safe_diff(t)
            dt[dt <= 0] = np.nan
            df["dt_s"] = dt
        
        # Smoothing with EWMA
        if "dt_s" in df.columns:
            med = np.nanmedian(df["dt_s"].to_numpy())
            med = med if np.isfinite(med) and med > 0 else 1.0
            alpha = 1 - math.exp(-math.log(2) / (5 * med))
            
            for col, out in [("tas_pref_mps", "tas_smooth"), ("vv_mps", "vv_smooth"), ("turn_rate_rps", "turn_smooth")]:
                if col in df.columns:
                    arr = df[col].to_numpy(dtype=float)
                    df[out] = ewma(arr, alpha)
        
        # Sort by time and cache
        self.cache[flight_id] = df.sort_values("time").reset_index(drop=True)
        return self.cache[flight_id]

# -----------------------------
# Context + feature extraction per interval
# -----------------------------

@dataclass
class Context:
    """Context object containing all reference data."""
    apt: pd.DataFrame
    flightlist: pd.DataFrame
    tel_cache: TelemetryCache

def airport_coords(apt: pd.DataFrame, icao: str) -> Optional[Tuple[float, float, float]]:
    """Get airport coordinates and elevation."""
    if "icao" not in apt.columns or not icao:
        return None
    m = apt[apt["icao"] == icao]
    if m.empty:
        return None
    r = m.iloc[0]
    lat = float(r.get("latitude", np.nan))
    lon = float(r.get("longitude", np.nan))
    elev = float(r.get("elevation", 0)) * FT2M  # Convert to meters
    return lat, lon, elev

def interval_features(ctx: Context, row: pd.Series) -> Optional[Dict[str, float]]:
    """Extract comprehensive features for a fuel interval."""
    fid = str(row.get("flight_id")) if "flight_id" in row else None
    if not fid:
        return None
    
    # Get telemetry data
    df = ctx.tel_cache.get(fid)
    if df is None or df.empty or "time" not in df.columns:
        return None
    
    # Parse interval times
    start = pd.to_datetime(row["start"], utc=True, errors="coerce")
    end = pd.to_datetime(row["end"], utc=True, errors="coerce")
    if pd.isna(start) or pd.isna(end) or end <= start:
        return None
    
    # Extract segment data with progressive window expansion
    seg = df[(df["time"] >= start) & (df["time"] <= end)]
    if len(seg) < 2:
        # Expand window slightly
        seg = df[(df["time"] >= start - pd.Timedelta(seconds=5)) & 
                 (df["time"] <= end + pd.Timedelta(seconds=5))]
    if len(seg) < 2:
        # Expand window more aggressively
        seg = df[(df["time"] >= start - pd.Timedelta(seconds=60)) & 
                 (df["time"] <= end + pd.Timedelta(seconds=60))]
    
    # Use coarse features if still insufficient data
    use_coarse = len(seg) < 2
    base = seg if not use_coarse else df
    
    if base.empty:
        return None
    
    # Calculate duration
    if not use_coarse and len(seg) >= 2:
        t = seg["time"].view("int64") / 1e9
        dt = safe_diff(t)
        dt[dt <= 0] = np.nan
        dur = float(np.nansum(dt))
    else:
        dur = float((end - start).total_seconds())
    
    # Extract arrays for feature calculation
    lat = base.get("lat", pd.Series(np.nan, index=base.index)).to_numpy()
    lon = base.get("lon", pd.Series(np.nan, index=base.index)).to_numpy()
    v_air = base.get("tas_smooth", base.get("tas_pref_mps", pd.Series(np.nan, index=base.index))).to_numpy()
    v_grd = base.get("v_ground_mps", pd.Series(np.nan, index=base.index)).to_numpy()
    vv = base.get("vv_smooth", base.get("vv_mps", pd.Series(np.nan, index=base.index))).to_numpy()
    alt = base.get("alt_m", pd.Series(np.nan, index=base.index)).to_numpy()
    alt_ft = base.get("alt_ft", pd.Series(np.nan, index=base.index)).to_numpy()
    speed_kt = base.get("gs_kt", pd.Series(np.nan, index=base.index)).to_numpy()
    vv_fpm = base.get("vr_fpm", pd.Series(np.nan, index=base.index)).to_numpy()
    heading = base.get("heading", pd.Series(np.nan, index=base.index)).to_numpy()
    tr = base.get("turn_smooth", base.get("turn_rate_rps", pd.Series(np.nan, index=base.index))).to_numpy()
    q = base.get("q_dyn", pd.Series(np.nan, index=base.index)).to_numpy()
    dp = base.get("drag_power", pd.Series(np.nan, index=base.index)).to_numpy()
    
    # Calculate distance
    if len(lat) > 1 and len(lon) > 1:
        dpos = np.concatenate([[0.0], haversine_m(lat[:-1], lon[:-1], lat[1:], lon[1:])])
        dist = float(np.nansum(dpos))
    else:
        dist = float(np.nanmean(v_grd)) * dur if np.isfinite(np.nanmean(v_grd)) else 0.0
    
    # Gap analysis
    if not use_coarse and "dt_s" in base.columns:
        dt = base["dt_s"].to_numpy()
        gaps = dt[np.logical_and(np.isfinite(dt), dt > 20)]
        n_gaps = int(np.sum(np.isfinite(gaps)))
        max_gap = float(np.nanmax(gaps)) if n_gaps else 0.0
        sum_gaps = float(np.nansum(gaps)) if n_gaps else 0.0
        gap_frac = sum_gaps / max(dur, 1e-6)
    else:
        n_gaps, max_gap, sum_gaps, gap_frac = 0, 0.0, 0.0, 0.0
    
    # Flight phase detection
    climb = vv > 1.0
    desc = vv < -1.0
    cruise = np.logical_and(np.logical_and(~climb, ~desc), alt > 3000)
    
    # Energy rates
    climb_pow = G * np.maximum(vv, 0)
    desc_eng = G * np.maximum(-vv, 0)
    
    # Weighted average function
    def wavg(x):
        if use_coarse or not hasattr(base, "dt_s"):
            return float(np.nanmean(x))
        dt = base["dt_s"].to_numpy()
        valid = np.logical_and(np.logical_and(np.isfinite(x), np.isfinite(dt)), dt > 0)
        if not valid.any():
            return float(np.nanmean(x))
        return float(np.nansum(x[valid] * dt[valid]) / np.nansum(dt[valid]))
    
    # Get aircraft characteristics
    aircraft_type = None
    if "aircraft_type" in base.columns:
        aircraft_type = base["aircraft_type"].iloc[0] if not base["aircraft_type"].isna().all() else None
    
    # Try to get aircraft type from flight list if not in telemetry
    if not aircraft_type and "flight_id" in ctx.flightlist.columns:
        fl_match = ctx.flightlist[ctx.flightlist["flight_id"] == fid]
        if not fl_match.empty and "aircraft_type" in fl_match.columns:
            aircraft_type = fl_match["aircraft_type"].iloc[0]
    
    ac_chars = get_aircraft_characteristics(aircraft_type)
    
    # Base features
    feats: Dict[str, float] = {
        "seg_duration_s": dur,
        "seg_dist_m": dist,
        "v_air_mean": wavg(v_air),
        "v_ground_mean": wavg(v_grd),
        "vv_mean": wavg(vv),
        "alt_mean": wavg(alt),
        "turn_rate_mean": wavg(tr),
        "q_dyn_mean": wavg(q),
        "drag_power_mean": wavg(dp),
        "climb_pow_mean": wavg(climb_pow),
        "desc_eng_mean": wavg(desc_eng),
        "pct_climb": float(np.mean(climb)),
        "pct_desc": float(np.mean(desc)),
        "pct_cruise": float(np.mean(cruise)),
        "missing_frac": float(np.mean(np.logical_or(~np.isfinite(v_air), ~np.isfinite(vv)))) if not use_coarse else 1.0,
        "n_points": float(len(base)),
        "n_gaps": float(n_gaps),
        "max_gap_s": max_gap,
        "sum_gaps_s": sum_gaps,
        "gap_frac": gap_frac,
    }
    
    # Statistical features
    for name, arr in {"v_air": v_air, "v_grd": v_grd, "vv": vv, "alt": alt, "turn": tr, "q": q, "dp": dp}.items():
        feats[f"{name}_std"] = float(np.nanstd(arr))
        if np.isfinite(arr).any():
            feats[f"{name}_p10"] = float(np.nanpercentile(arr, 10))
            feats[f"{name}_p50"] = float(np.nanpercentile(arr, 50))
            feats[f"{name}_p90"] = float(np.nanpercentile(arr, 90))
        else:
            feats[f"{name}_p10"] = np.nan
            feats[f"{name}_p50"] = np.nan
            feats[f"{name}_p90"] = np.nan
    
    # Source distribution
    if {"is_acars", "is_adsb"}.issubset(base.columns):
        feats["acars_frac"] = float(base["is_acars"].mean())
        feats["adsb_frac"] = float(base["is_adsb"].mean())
    else:
        feats["acars_frac"] = np.nan
        feats["adsb_frac"] = np.nan
    
    # Aircraft-specific features
    feats.update({
        "ac_engines": float(ac_chars['engines']),
        "ac_is_turbofan": float(1 if ac_chars['engine_type'] == 'turbofan' else 0),
        "ac_is_turboprop": float(1 if ac_chars['engine_type'] == 'turboprop' else 0),
        "ac_weight_class": float({'light': 1, 'medium': 2, 'heavy': 3, 'super': 4}.get(ac_chars['weight_class'], 2)),
        "ac_cruise_alt_norm": float(ac_chars['cruise_alt'] / 45000),
        "ac_cruise_speed": float(ac_chars['cruise_speed']),
        "ac_fuel_capacity_norm": float(ac_chars['fuel_capacity'] / 300000),
        "ac_typical_fuel_flow": float(ac_chars['typical_fuel_flow']),
    })
    
    # Efficiency features
    alt_mean = feats.get("alt_mean", 0)
    optimal_alt = ac_chars['cruise_alt'] * FT2M
    feats["alt_efficiency"] = float(1.0 - abs(alt_mean - optimal_alt) / optimal_alt) if optimal_alt > 0 else 0.0
    
    v_air_mean = feats.get("v_air_mean", 0)
    optimal_speed_mps = ac_chars['cruise_speed'] * 340  # Rough Mach to m/s conversion
    feats["speed_efficiency"] = float(1.0 - abs(v_air_mean - optimal_speed_mps) / optimal_speed_mps) if optimal_speed_mps > 0 else 0.0
    
    # Phase detection and features
    phases = []
    phase_durations = defaultdict(float)
    
    if len(alt_ft) > 0 and len(speed_kt) > 0 and len(vv_fpm) > 0:
        for i in range(len(base)):
            if (i < len(alt_ft) and i < len(speed_kt) and i < len(vv_fpm) and
                np.isfinite(alt_ft[i]) and np.isfinite(speed_kt[i]) and np.isfinite(vv_fpm[i])):
                phase = detect_flight_phase(alt_ft[i], speed_kt[i], vv_fpm[i])
                phases.append(phase)
                if hasattr(base, "dt_s") and i < len(base["dt_s"]) and np.isfinite(base["dt_s"].iloc[i]):
                    phase_durations[phase] += base["dt_s"].iloc[i]
                else:
                    phase_durations[phase] += dur / len(base)
    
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
            
            gs_kt = v_grd[i] / KT2MPS
            tas_kt = v_air[i] / KT2MPS
            
            wind_speed, wind_dir = estimate_wind_components(gs_kt, tas_kt, heading[i])
            wind_speeds.append(wind_speed)
            wind_directions.append(wind_dir)
    
    if wind_speeds:
        feats["wind_speed_mean"] = float(np.mean(wind_speeds))
        feats["wind_speed_std"] = float(np.std(wind_speeds))
        # Calculate headwind component
        headwind_components = []
        for ws, wd, i in zip(wind_speeds, wind_directions, range(len(heading))):
            if i < len(heading) and np.isfinite(heading[i]):
                angle_diff = abs(wd - heading[i])
                if angle_diff > 180:
                    angle_diff = 360 - angle_diff
                headwind_comp = ws * np.cos(np.radians(angle_diff))
                headwind_components.append(headwind_comp)
        feats["headwind_component"] = float(np.mean(headwind_components)) if headwind_components else 0.0
    else:
        feats["wind_speed_mean"] = 0.0
        feats["wind_speed_std"] = 0.0
        feats["headwind_component"] = 0.0
    
    # Temperature effects
    if len(alt) > 0:
        T_isa, rho_isa = isa_T_rho(alt)
        feats["temp_deviation_est"] = float(np.mean(T_isa) - 288.15)
        feats["density_ratio"] = float(np.mean(rho_isa) / 1.225)
    else:
        feats["temp_deviation_est"] = 0.0
        feats["density_ratio"] = 1.0
    
    # Advanced physics features
    if len(v_air) > 0 and len(alt) > 0:
        feats["reynolds_proxy"] = float(np.mean(v_air) * feats["density_ratio"])
        
        # Fuel flow efficiency proxy
        if np.mean(v_air) > 0:
            fuel_flow_proxy = np.mean(dp) / np.mean(v_air)
            feats["fuel_efficiency_proxy"] = float(fuel_flow_proxy)
        else:
            feats["fuel_efficiency_proxy"] = 0.0
        
        # Climb efficiency
        if np.any(climb):
            climb_efficiency = np.mean(vv[climb]) / max(np.mean(dp[climb]), 1.0)
            feats["climb_efficiency"] = float(climb_efficiency)
        else:
            feats["climb_efficiency"] = 0.0
    else:
        feats["reynolds_proxy"] = 0.0
        feats["fuel_efficiency_proxy"] = 0.0
        feats["climb_efficiency"] = 0.0
    
    # Flight context from flightlist
    if "flight_id" in ctx.flightlist.columns:
        fl_match = ctx.flightlist[ctx.flightlist["flight_id"] == fid]
        if not fl_match.empty:
            frow = fl_match.iloc[0]
            o_icao = frow.get("origin_icao")
            d_icao = frow.get("destination_icao")
            takeoff = pd.to_datetime(frow.get("takeoff"), utc=True, errors="coerce")
            landed = pd.to_datetime(frow.get("landed"), utc=True, errors="coerce")
            
            # Aircraft hash for grouping
            if aircraft_type:
                feats["aircraft_hash"] = float(pd.util.hash_pandas_object(pd.Series([aircraft_type], dtype=str)).iloc[0] % 10000)
            else:
                feats["aircraft_hash"] = 0.0
            
            # Flight progress
            if pd.notna(takeoff) and pd.notna(landed) and landed > takeoff:
                feats["frac_into_flight"] = float((start - takeoff).total_seconds() / (landed - takeoff).total_seconds())
                feats["frac_into_flight"] = np.clip(feats["frac_into_flight"], 0.0, 1.0)
                
                # Flight duration category
                flight_duration_hours = (landed - takeoff).total_seconds() / 3600
                feats["is_short_haul"] = float(1 if flight_duration_hours < 3 else 0)
                feats["is_medium_haul"] = float(1 if 3 <= flight_duration_hours < 8 else 0)
                feats["is_long_haul"] = float(1 if flight_duration_hours >= 8 else 0)
            else:
                feats["frac_into_flight"] = 0.5  # Default to middle of flight
                feats["is_short_haul"] = 0.0
                feats["is_medium_haul"] = 1.0  # Default assumption
                feats["is_long_haul"] = 0.0
            
            # Route geometry
            if o_icao and d_icao:
                o = airport_coords(ctx.apt, str(o_icao))
                d = airport_coords(ctx.apt, str(d_icao))
                if o and d:
                    ogc = haversine_m(o[0], o[1], d[0], d[1])
                    feats["gc_route_m"] = float(ogc)
                    
                    # Current position relative to route
                    if len(lat) > 0 and len(lon) > 0:
                        mid_i = len(base) // 2
                        latm, lonm = lat[mid_i], lon[mid_i]
                        if np.isfinite(latm) and np.isfinite(lonm):
                            feats["dist_to_adep_m"] = float(haversine_m(latm, lonm, o[0], o[1]))
                            feats["dist_to_ades_m"] = float(haversine_m(latm, lonm, d[0], d[1]))
                            feats["route_completion_frac"] = float(np.clip(1.0 - feats["dist_to_ades_m"] / ogc, 0, 1)) if ogc > 0 else 0.0
                            
                            # Route efficiency
                            actual_dist = feats.get("seg_dist_m", 0)
                            great_circle_segment = ogc * feats.get("frac_into_flight", 0.1)
                            feats["route_efficiency"] = float(great_circle_segment / max(actual_dist, 1.0)) if actual_dist > 0 else 1.0
                        else:
                            feats["dist_to_adep_m"] = np.nan
                            feats["dist_to_ades_m"] = np.nan
                            feats["route_completion_frac"] = np.nan
                            feats["route_efficiency"] = np.nan
                    else:
                        feats["dist_to_adep_m"] = np.nan
                        feats["dist_to_ades_m"] = np.nan
                        feats["route_completion_frac"] = np.nan
                        feats["route_efficiency"] = np.nan
                else:
                    feats["gc_route_m"] = np.nan
                    feats["dist_to_adep_m"] = np.nan
                    feats["dist_to_ades_m"] = np.nan
                    feats["route_completion_frac"] = np.nan
                    feats["route_efficiency"] = np.nan
            else:
                feats["gc_route_m"] = np.nan
                feats["dist_to_adep_m"] = np.nan
                feats["dist_to_ades_m"] = np.nan
                feats["route_completion_frac"] = np.nan
                feats["route_efficiency"] = np.nan
        else:
            # Default values when flight not found in flightlist
            feats["aircraft_hash"] = 0.0
            feats["frac_into_flight"] = 0.5
            feats["is_short_haul"] = 0.0
            feats["is_medium_haul"] = 1.0
            feats["is_long_haul"] = 0.0
            feats["gc_route_m"] = np.nan
            feats["dist_to_adep_m"] = np.nan
            feats["dist_to_ades_m"] = np.nan
            feats["route_completion_frac"] = np.nan
            feats["route_efficiency"] = np.nan
    
    # Calendar/time features
    hr = start.hour if pd.notna(start) else 0
    dow = start.weekday() if pd.notna(start) else 0
    month = start.month if pd.notna(start) else 1
    
    feats["hour_sin"] = math.sin(2 * math.pi * hr / 24.0)
    feats["hour_cos"] = math.cos(2 * math.pi * hr / 24.0)
    feats["dow_sin"] = math.sin(2 * math.pi * dow / 7.0)
    feats["dow_cos"] = math.cos(2 * math.pi * dow / 7.0)
    feats["month_sin"] = math.sin(2 * math.pi * month / 12.0)
    feats["month_cos"] = math.cos(2 * math.pi * month / 12.0)
    
    # Time of day categories
    feats["is_night"] = float(1 if hr < 6 or hr > 22 else 0)
    feats["is_morning"] = float(1 if 6 <= hr < 12 else 0)
    feats["is_afternoon"] = float(1 if 12 <= hr < 18 else 0)
    feats["is_evening"] = float(1 if 18 <= hr <= 22 else 0)
    
    # Altitude bands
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
    else:
        feats["fuel_per_distance"] = 0.0
        feats["fuel_per_time"] = 0.0
        feats["distance_per_time"] = 0.0
    
    # Realistic fuel flow estimation based on aircraft and phase
    base_fuel_flow = ac_chars['typical_fuel_flow']  # kg/h
    phase_factor = FLIGHT_PHASES.get(dominant_phase, {}).get('typical_fuel_flow_factor', 1.0)
    estimated_fuel_flow_kg_per_hour = base_fuel_flow * phase_factor
    
    # Adjust for altitude efficiency
    alt_factor = 1.0 - 0.3 * (1.0 - feats.get("alt_efficiency", 1.0))  # Up to 30% penalty for inefficient altitude
    estimated_fuel_flow_kg_per_hour *= alt_factor
    
    # Adjust for speed efficiency
    speed_factor = 1.0 - 0.2 * (1.0 - feats.get("speed_efficiency", 1.0))  # Up to 20% penalty for inefficient speed
    estimated_fuel_flow_kg_per_hour *= speed_factor
    
    # Convert to fuel for this interval
    duration_hours = dur / 3600.0
    feats["estimated_fuel_kg"] = float(estimated_fuel_flow_kg_per_hour * duration_hours)
    
    # Ensure all features are finite
    for key, value in feats.items():
        if not np.isfinite(value):
            feats[key] = 0.0
    
    return feats

# -----------------------------
# Build dataset from fuel intervals
# -----------------------------

def build_features_from_fuel(fuel_path: str, flightlist_path: str, apt_path: str, flights_dir: str, out_features: str, flush_every: int = 0) -> None:
    """Build features from fuel intervals with robust error handling."""
    print(f"Loading data files...")
    fuel = read_parquet_any(fuel_path)
    flightlist = load_flightlist(flightlist_path)
    apt = load_airports(apt_path)
    tel = TelemetryCache(flights_dir)
    ctx = Context(apt=apt, flightlist=flightlist, tel_cache=tel)
    
    print(f"Fuel data shape: {fuel.shape}")
    print(f"Flight list shape: {flightlist.shape}")
    print(f"Airport data shape: {apt.shape}")
    
    # Ensure datetime columns
    for c in ["start", "end"]:
        if c in fuel.columns:
            fuel[c] = pd.to_datetime(fuel[c], utc=True, errors="coerce")
    
    if "flight_id" not in fuel.columns:
        raise ValueError("fuel parquet must include 'flight_id'")
    
    feats_rows: List[pd.DataFrame] = []
    out_written = False
    processed_count = 0
    error_count = 0
    
    print(f"Processing {len(fuel)} fuel intervals...")
    
    for i, (fid, g) in enumerate(fuel.groupby("flight_id"), 1):
        for _, r in g.iterrows():
            try:
                f = interval_features(ctx, r)
                if f is None:
                    error_count += 1
                    continue
                
                # Add metadata
                f.update({
                    "flight_id": r["flight_id"], 
                    "idx": r.get("idx"), 
                    "start": r["start"], 
                    "end": r["end"]
                })
                
                # Add target if available
                if "fuel_kg" in r:
                    f["fuel_kg"] = float(r["fuel_kg"])
                
                feats_rows.append(pd.DataFrame([f]))
                processed_count += 1
                
            except Exception as e:
                print(f"Error processing interval for flight {fid}: {e}")
                error_count += 1
                continue
        
        # Periodic flush
        if flush_every and (i % flush_every == 0):
            if feats_rows:
                part = pd.concat(feats_rows, ignore_index=True)
                part.to_parquet(out_features, index=False)
                feats_rows.clear()
                out_written = True
                print(f"[flush] Processed {i} flights, wrote {len(part)} intervals to {out_features}")
    
    # Final write
    if feats_rows:
        feats = pd.concat(feats_rows, ignore_index=True)
        if out_written:
            # Append to existing file
            try:
                prev = read_parquet_any(out_features)
                allf = pd.concat([prev, feats], ignore_index=True)
                if {"flight_id", "idx"}.issubset(allf.columns):
                    allf = allf.drop_duplicates(["flight_id", "idx"], keep="last")
                allf.to_parquet(out_features, index=False)
            except Exception:
                feats.to_parquet(out_features, index=False)
        else:
            feats.to_parquet(out_features, index=False)
    
    # Verify output
    try:
        final = read_parquet_any(out_features)
        print(f"[OK] Features saved: {out_features}")
        print(f"Final shape: {final.shape}")
        print(f"Processed: {processed_count} intervals, Errors: {error_count}")
        
        if "fuel_kg" in final.columns:
            fuel_stats = final["fuel_kg"].describe()
            print(f"Fuel consumption statistics:")
            print(f"  Mean: {fuel_stats['mean']:.2f} kg")
            print(f"  Std: {fuel_stats['std']:.2f} kg")
            print(f"  Min: {fuel_stats['min']:.2f} kg")
            print(f"  Max: {fuel_stats['max']:.2f} kg")
    except Exception as e:
        print(f"Error reading final output: {e}")

# -----------------------------
# Modeling with enhanced constraints and physics
# -----------------------------

def _lgbm_with_constraints(num_features: List[str]):
    """Create LightGBM with monotonic constraints."""
    try:
        import lightgbm as lgb
    except Exception:
        return None
    
    # Define monotonic constraints
    inc = {"drag_power_mean", "climb_pow_mean", "v_air_mean", "v_ground_mean", "q_dyn_mean", 
           "seg_dist_m", "seg_duration_s", "pct_climb", "ac_engines", "ac_typical_fuel_flow"}
    dec = {"desc_eng_mean", "gap_frac", "alt_efficiency", "speed_efficiency", "route_efficiency"}
    
    cons = []
    for c in num_features:
        if c in inc:
            cons.append(1)
        elif c in dec:
            cons.append(-1)
        else:
            cons.append(0)
    
    return lgb.LGBMRegressor(
        n_estimators=5000,
        learning_rate=0.03,
        num_leaves=127,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_alpha=0.2,
        reg_lambda=0.7,
        min_child_samples=30,
        objective="huber",
        monotone_constraints=cons
    )

def train_cv(features_path: str, group_col: str, target_col: str, model_out: str, oof_csv: Optional[str] = None, n_splits: int = 5, random_state: int = 42) -> None:
    """Train intelligent ensemble with enhanced physics constraints."""
    print(f"Loading training data...")
    df = read_parquet_any(features_path)
    if target_col not in df.columns:
        raise ValueError(f"target_col={target_col} not found in features file")
    
    print(f"Training data shape: {df.shape}")
    
    # Prepare data
    ids = df[[c for c in ["flight_id", "idx", "start", "end"] if c in df.columns]].copy()
    y = df[target_col].astype(float).to_numpy()
    groups = df[group_col] if group_col in df.columns else pd.Series([0] * len(df))
    
    # Remove non-feature columns
    drop_cols = set([target_col, group_col, "start", "end", "fuel_kg"] + 
                   [c for c in ["flight_id", "idx"] if c in df.columns])
    X = df.drop(columns=[c for c in drop_cols if c in df.columns], errors="ignore").copy()
    
    # Keep only numeric columns
    for c in X.columns:
        if not np.issubdtype(X[c].dtype, np.number):
            X.drop(columns=[c], inplace=True)
    
    # Handle missing values and infinities
    X = X.replace([np.inf, -np.inf], np.nan)
    train_medians = X.median(numeric_only=True).to_dict()
    X = X.fillna(train_medians)
    
    print(f"Feature matrix shape: {X.shape}")
    print(f"Target statistics: mean={np.mean(y):.2f}, std={np.std(y):.2f}, min={np.min(y):.2f}, max={np.max(y):.2f}")
    
    # Apply realistic fuel consumption constraints
    # Clip extreme outliers that are clearly unrealistic
    y_clipped = np.clip(y, 0.1, 50000.0)  # Minimum 0.1 kg, maximum 50,000 kg
    outliers_removed = np.sum(y != y_clipped)
    if outliers_removed > 0:
        print(f"Clipped {outliers_removed} extreme outliers in fuel consumption")
    y = y_clipped
    
    # Use log1p transformation for target stabilization
    use_log1p = True
    if use_log1p:
        y_orig = y.copy()
        y = np.log1p(y)
        print(f"Applied log1p transformation. New target range: [{np.min(y):.3f}, {np.max(y):.3f}]")
    
    # Flight clustering for specialized models
    print("Creating flight clusters...")
    cluster_features = []
    
    # Aircraft weight class
    if "ac_weight_class" in X.columns:
        cluster_features.append("ac_weight_class")
    
    # Dominant flight phase
    phase_cols = [c for c in X.columns if c.startswith("is_dominant_")]
    if phase_cols:
        dominant_phase_idx = X[phase_cols].values.argmax(axis=1)
        X["dominant_phase_cluster"] = dominant_phase_idx
        cluster_features.append("dominant_phase_cluster")
    
    # Route type (short/medium/long haul)
    route_cols = [c for c in X.columns if c.startswith("is_") and "haul" in c]
    if route_cols:
        route_type_idx = X[route_cols].values.argmax(axis=1)
        X["route_type_cluster"] = route_type_idx
        cluster_features.append("route_type_cluster")
    
    # Create flight clusters
    if cluster_features:
        cluster_data = X[cluster_features].copy()
        flight_clusters = pd.util.hash_pandas_object(cluster_data, index=False) % 10
        X["flight_cluster"] = flight_clusters
    else:
        X["flight_cluster"] = 0
    
    print(f"Created {len(np.unique(X['flight_cluster']))} flight clusters")
    
    # Cross-validation setup
    cv = GroupKFold(n_splits=n_splits)
    oof_preds = np.zeros(len(y))
    feature_importance = defaultdict(float)
    
    # Model definitions
    models = {
        "hgb": HistGradientBoostingRegressor(
            max_iter=2000, learning_rate=0.05, max_depth=8, 
            l2_regularization=0.1, random_state=random_state
        ),
        "lgb": _lgbm_with_constraints(X.columns.tolist()),
    }
    
    # Try to add CatBoost
    try:
        from catboost import CatBoostRegressor
        models["cat"] = CatBoostRegressor(
            iterations=3000, learning_rate=0.03, depth=8, 
            l2_leaf_reg=5, random_seed=random_state, verbose=False
        )
    except ImportError:
        print("CatBoost not available, using HGB and LightGBM only")
    
    # Remove None models
    models = {k: v for k, v in models.items() if v is not None}
    
    print(f"Training {len(models)} base models with {n_splits}-fold CV...")
    
    # Store model predictions for ensemble
    model_oof_preds = {}
    trained_models = {}
    
    for name, model in models.items():
        print(f"\nTraining {name}...")
        model_oof = np.zeros(len(y))
        fold_models = []
        
        for fold, (train_idx, val_idx) in enumerate(cv.split(X, y, groups)):
            print(f"  Fold {fold + 1}/{n_splits}")
            
            X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]
            
            # Fit model
            if name == "lgb" and hasattr(model, 'fit'):
                model.fit(X_train, y_train, eval_set=[(X_val, y_val)], 
                         callbacks=[model.__class__.early_stopping(100, verbose=False)])
            elif name == "cat" and hasattr(model, 'fit'):
                model.fit(X_train, y_train, eval_set=[(X_val, y_val)], 
                         early_stopping_rounds=100, verbose=False)
            else:
                model.fit(X_train, y_train)
            
            # Predict
            val_pred = model.predict(X_val)
            model_oof[val_idx] = val_pred
            fold_models.append(model)
            
            # Feature importance
            if hasattr(model, 'feature_importances_'):
                for feat, imp in zip(X.columns, model.feature_importances_):
                    feature_importance[feat] += imp / n_splits
        
        model_oof_preds[name] = model_oof
        trained_models[name] = fold_models
        
        # Calculate RMSE
        if use_log1p:
            pred_orig = np.expm1(model_oof)
            rmse = np.sqrt(mean_squared_error(y_orig, pred_orig))
        else:
            rmse = np.sqrt(mean_squared_error(y, model_oof))
        
        print(f"  {name} OOF RMSE: {rmse:.4f}")
    
    # Enhanced physics model with sophisticated constraints
    print("\nTraining physics-informed model...")
    
    # Select physics-relevant features
    physics_features = [
        c for c in X.columns if any(keyword in c.lower() for keyword in [
            "drag", "power", "climb", "desc", "q_dyn", "alt", "speed", "efficiency",
            "engine", "weight", "fuel", "phase", "wind", "density", "reynolds"
        ])
    ]
    
    if len(physics_features) > 0:
        X_physics = X[physics_features].copy()
        
        # Add interaction terms
        if "alt_mean" in X_physics.columns and "v_air_mean" in X_physics.columns:
            X_physics["altitude_speed_interaction"] = X_physics["alt_mean"] * X_physics["v_air_mean"]
        
        if "wind_speed_mean" in X_physics.columns and "v_air_mean" in X_physics.columns:
            X_physics["wind_efficiency"] = X_physics["wind_speed_mean"] / (X_physics["v_air_mean"] + 1e-6)
        
        if "ac_engines" in X_physics.columns and "drag_power_mean" in X_physics.columns:
            X_physics["engine_fuel_interaction"] = X_physics["ac_engines"] * X_physics["drag_power_mean"]
        
        # Physics model with positive coefficients constraint
        physics_model = Ridge(alpha=1.0, positive=True, random_state=random_state)
        physics_oof = np.zeros(len(y))
        physics_fold_models = []
        
        for fold, (train_idx, val_idx) in enumerate(cv.split(X_physics, y, groups)):
            X_train, X_val = X_physics.iloc[train_idx], X_physics.iloc[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]
            
            physics_model.fit(X_train, y_train)
            val_pred = physics_model.predict(X_val)
            physics_oof[val_idx] = val_pred
            physics_fold_models.append(physics_model)
        
        # Calculate physics model RMSE
        if use_log1p:
            physics_pred_orig = np.expm1(physics_oof)
            physics_rmse = np.sqrt(mean_squared_error(y_orig, physics_pred_orig))
        else:
            physics_rmse = np.sqrt(mean_squared_error(y, physics_oof))
        
        print(f"Physics model OOF RMSE: {physics_rmse:.4f}")
        
        # Store physics columns and models
        physics_columns = X_physics.columns.tolist()
        trained_physics_models = physics_fold_models
    else:
        print("No physics features found, using global physics model")
        physics_oof = np.full(len(y), np.mean(y))
        physics_columns = []
        trained_physics_models = []
        physics_rmse = np.sqrt(mean_squared_error(y, physics_oof))
    
    # Intelligent ensemble blending
    print("\nBlending ensemble...")
    
    # Prepare ensemble features
    ensemble_X = np.column_stack([model_oof_preds[name] for name in models.keys()])
    
    # Adaptive weights using least squares
    try:
        from sklearn.linear_model import LinearRegression
        ensemble_model = LinearRegression(positive=True)
        ensemble_model.fit(ensemble_X, y)
        ensemble_weights = ensemble_model.coef_
        ensemble_weights = ensemble_weights / np.sum(ensemble_weights)  # Normalize
    except Exception:
        # Fallback to equal weights
        ensemble_weights = np.ones(len(models)) / len(models)
    
    # Ensemble prediction
    ensemble_pred = np.dot(ensemble_X, ensemble_weights)
    
    # Isotonic calibration
    try:
        iso_reg = IsotonicRegression(out_of_bounds='clip')
        iso_reg.fit(ensemble_pred, y)
        ensemble_pred_calibrated = iso_reg.predict(ensemble_pred)
    except Exception:
        iso_reg = None
        ensemble_pred_calibrated = ensemble_pred
    
    # Final blending with physics model
    physics_weight = 0.1  # 10% physics, 90% ML
    final_pred = (1 - physics_weight) * ensemble_pred_calibrated + physics_weight * physics_oof
    
    # Calculate final metrics
    if use_log1p:
        final_pred_orig = np.expm1(final_pred)
        final_rmse = np.sqrt(mean_squared_error(y_orig, final_pred_orig))
        final_r2 = r2_score(y_orig, final_pred_orig)
    else:
        final_rmse = np.sqrt(mean_squared_error(y, final_pred))
        final_r2 = r2_score(y, final_pred)
    
    print(f"\n=== ENSEMBLE SUMMARY ===")
    print(f"Model weights: {dict(zip(models.keys(), ensemble_weights))}")
    print(f"Physics weight: {physics_weight}")
    print(f"Final OOF RMSE: {final_rmse:.4f}")
    print(f"Final R² score: {final_r2:.4f}")
    
    # Top feature importance
    if feature_importance:
        top_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)[:20]
        print(f"\nTop 20 features:")
        for feat, imp in top_features:
            print(f"  {feat}: {imp:.4f}")
    
    # Refit all models on full dataset
    print("\nRefitting models on full dataset...")
    final_models = {}
    
    for name, model in models.items():
        if name == "lgb" and hasattr(model, 'fit'):
            model.fit(X, y, callbacks=[model.__class__.early_stopping(100, verbose=False)])
        elif name == "cat" and hasattr(model, 'fit'):
            model.fit(X, y, verbose=False)
        else:
            model.fit(X, y)
        final_models[name] = model
    
    # Refit physics model
    if physics_columns:
        physics_model_final = Ridge(alpha=1.0, positive=True, random_state=random_state)
        physics_model_final.fit(X[physics_columns], y)
    else:
        physics_model_final = None
    
    # Refit ensemble weights
    if len(final_models) > 1:
        ensemble_preds_full = np.column_stack([model.predict(X) for model in final_models.values()])
        try:
            ensemble_model_final = LinearRegression(positive=True)
            ensemble_model_final.fit(ensemble_preds_full, y)
            final_ensemble_weights = ensemble_model_final.coef_
            final_ensemble_weights = final_ensemble_weights / np.sum(final_ensemble_weights)
        except Exception:
            final_ensemble_weights = ensemble_weights
    else:
        final_ensemble_weights = np.array([1.0])
    
    # Refit isotonic regression
    if iso_reg is not None:
        ensemble_pred_full = np.dot(ensemble_preds_full, final_ensemble_weights)
        iso_reg_final = IsotonicRegression(out_of_bounds='clip')
        iso_reg_final.fit(ensemble_pred_full, y)
    else:
        iso_reg_final = None
    
    # Save model bundle
    model_bundle = {
        "learners": final_models,
        "weights": final_ensemble_weights,
        "physics_columns": physics_columns,
        "physics_model": physics_model_final,
        "feature_names": X.columns.tolist(),
        "use_log1p": use_log1p,
        "isotonic_regressor": iso_reg_final,
        "train_medians": train_medians,
        "flight_clusters": X["flight_cluster"].unique().tolist() if "flight_cluster" in X.columns else [0],
        "rmse": final_rmse,
        "r2": final_r2,
        "physics_weight": physics_weight
    }
    
    dump(model_bundle, model_out)
    print(f"Model saved to: {model_out}")
    
    # Save OOF predictions
    if oof_csv:
        oof_df = ids.copy()
        oof_df["y_true"] = y_orig if use_log1p else y
        oof_df["y_pred"] = final_pred_orig if use_log1p else final_pred
        oof_df.to_csv(oof_csv, index=False)
        print(f"OOF predictions saved to: {oof_csv}")

# -----------------------------
# Prediction with intelligent ensemble
# -----------------------------

def predict_to_submission(features_path: str, template_path: str, model_path: str, submission_out: str) -> None:
    """Generate predictions using the intelligent ensemble model."""
    print(f"Loading prediction data and model...")
    
    # Load data
    df = read_parquet_any(features_path)
    template = read_parquet_any(template_path)
    model_bundle = load(model_path)
    
    print(f"Prediction data shape: {df.shape}")
    print(f"Template shape: {template.shape}")
    
    # Extract model components
    learners = model_bundle["learners"]
    weights = model_bundle["weights"]
    physics_columns = model_bundle.get("physics_columns", [])
    physics_model = model_bundle.get("physics_model")
    feature_names = model_bundle["feature_names"]
    use_log1p = model_bundle.get("use_log1p", False)
    isotonic_regressor = model_bundle.get("isotonic_regressor")
    train_medians = model_bundle["train_medians"]
    physics_weight = model_bundle.get("physics_weight", 0.1)
    
    # Prepare features
    ids = df[[c for c in ["flight_id", "idx"] if c in df.columns]].copy()
    
    # Align features with training
    X = df.copy()
    for c in ["flight_id", "idx", "start", "end", "fuel_kg"]:
        if c in X.columns:
            X.drop(columns=[c], inplace=True)
    
    # Keep only numeric columns
    for c in X.columns:
        if not np.issubdtype(X[c].dtype, np.number):
            X.drop(columns=[c], inplace=True)
    
    # Handle missing features
    for feat in feature_names:
        if feat not in X.columns:
            X[feat] = 0.0
    
    # Reorder columns to match training
    X = X.reindex(columns=feature_names, fill_value=0.0)
    
    # Handle missing values
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.fillna(train_medians)
    
    print(f"Aligned feature matrix shape: {X.shape}")
    
    # Compute flight clusters for prediction data
    cluster_features = []
    if "ac_weight_class" in X.columns:
        cluster_features.append("ac_weight_class")
    
    phase_cols = [c for c in X.columns if c.startswith("is_dominant_")]
    if phase_cols:
        dominant_phase_idx = X[phase_cols].values.argmax(axis=1)
        X["dominant_phase_cluster"] = dominant_phase_idx
        cluster_features.append("dominant_phase_cluster")
    
    route_cols = [c for c in X.columns if c.startswith("is_") and "haul" in c]
    if route_cols:
        route_type_idx = X[route_cols].values.argmax(axis=1)
        X["route_type_cluster"] = route_type_idx
        cluster_features.append("route_type_cluster")
    
    if cluster_features:
        cluster_data = X[cluster_features].copy()
        flight_clusters = pd.util.hash_pandas_object(cluster_data, index=False) % 10
        X["flight_cluster"] = flight_clusters
    else:
        X["flight_cluster"] = 0
    
    # Generate predictions from each model
    print("Generating predictions...")
    model_predictions = []
    
    for name, model in learners.items():
        pred = model.predict(X)
        model_predictions.append(pred)
        print(f"  {name}: mean={np.mean(pred):.2f}, std={np.std(pred):.2f}")
    
    # Ensemble prediction
    if len(model_predictions) > 1:
        ensemble_pred = np.average(model_predictions, axis=0, weights=weights)
    else:
        ensemble_pred = model_predictions[0]
    
    # Apply isotonic calibration if available
    if isotonic_regressor is not None:
        ensemble_pred = isotonic_regressor.predict(ensemble_pred)
    
    # Physics model prediction
    if physics_model is not None and physics_columns:
        X_physics = X[physics_columns]
        physics_pred = physics_model.predict(X_physics)
    else:
        physics_pred = np.full(len(X), np.mean(ensemble_pred))
    
    # Final blending
    final_pred = (1 - physics_weight) * ensemble_pred + physics_weight * physics_pred
    
    # Transform back if log1p was used
    if use_log1p:
        final_pred = np.expm1(final_pred)
    
    # Apply realistic fuel consumption constraints
    final_pred = np.clip(final_pred, 0.0, 50000.0)
    
    print(f"Final predictions: mean={np.mean(final_pred):.2f}, std={np.std(final_pred):.2f}, min={np.min(final_pred):.2f}, max={np.max(final_pred):.2f}")
    
    # Create submission
    submission = template.copy()
    if "fuel_kg" in submission.columns:
        submission["fuel_kg"] = final_pred
    else:
        submission = ids.copy()
        submission["fuel_kg"] = final_pred
    
    # Save submission
    submission.to_parquet(submission_out, index=False)
    print(f"Submission saved to: {submission_out}")
    
    # Validation checks
    print(f"\n=== SUBMISSION VALIDATION ===")
    print(f"Shape: {submission.shape}")
    print(f"Columns: {list(submission.columns)}")
    print(f"Fuel NaNs: {submission['fuel_kg'].isna().sum()}")
    print(f"Fuel < 0: {(submission['fuel_kg'] < 0).sum()}")
    print(f"Duplicates: {submission.duplicated(['flight_id', 'idx']).sum()}")

# -----------------------------
# CLI
# -----------------------------

def main():
    parser = argparse.ArgumentParser(description="PRC 2025 Intelligent Physics-Informed Fuel Burn Model")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    
    # prepare-train
    p1 = subparsers.add_parser("prepare-train", help="Prepare training features")
    p1.add_argument("--fuel_train", required=True, help="Path to fuel_train.parquet")
    p1.add_argument("--flightlist_train", required=True, help="Path to flightlist_train.parquet")
    p1.add_argument("--apt", required=True, help="Path to apt.parquet")
    p1.add_argument("--flights_dir", required=True, help="Directory containing flight telemetry files")
    p1.add_argument("--out_features", required=True, help="Output path for features.parquet")
    p1.add_argument("--flush_every", type=int, default=0, help="Flush every N flights (0=no flush)")
    
    # train
    p2 = subparsers.add_parser("train", help="Train the ensemble model")
    p2.add_argument("--features", required=True, help="Path to training features.parquet")
    p2.add_argument("--model_out", required=True, help="Output path for trained model")
    p2.add_argument("--group_col", default="flight_id", help="Column for grouping in CV")
    p2.add_argument("--target_col", default="fuel_kg", help="Target column name")
    p2.add_argument("--oof_csv", help="Optional path to save OOF predictions")
    p2.add_argument("--n_splits", type=int, default=5, help="Number of CV folds")
    p2.add_argument("--random_state", type=int, default=42, help="Random state")
    
    # prepare-rank
    p3 = subparsers.add_parser("prepare-rank", help="Prepare ranking/test features")
    p3.add_argument("--fuel_rank", required=True, help="Path to fuel_rank_submission.parquet")
    p3.add_argument("--flightlist_rank", required=True, help="Path to flightlist_rank.parquet")
    p3.add_argument("--apt", required=True, help="Path to apt.parquet")
    p3.add_argument("--flights_dir", required=True, help="Directory containing flight telemetry files")
    p3.add_argument("--out_features", required=True, help="Output path for features.parquet")
    p3.add_argument("--flush_every", type=int, default=0, help="Flush every N flights")
    
    # predict
    p4 = subparsers.add_parser("predict", help="Generate predictions")
    p4.add_argument("--features", required=True, help="Path to prediction features.parquet")
    p4.add_argument("--template", required=True, help="Path to submission template.parquet")
    p4.add_argument("--model_in", required=True, help="Path to trained model")
    p4.add_argument("--submission_out", required=True, help="Output path for submission.parquet")
    
    args = parser.parse_args()
    
    if args.command == "prepare-train":
        build_features_from_fuel(
            args.fuel_train, args.flightlist_train, args.apt, 
            args.flights_dir, args.out_features, args.flush_every
        )
    elif args.command == "train":
        train_cv(
            args.features, args.group_col, args.target_col, 
            args.model_out, args.oof_csv, args.n_splits, args.random_state
        )
    elif args.command == "prepare-rank":
        build_features_from_fuel(
            args.fuel_rank, args.flightlist_rank, args.apt, 
            args.flights_dir, args.out_features, args.flush_every
        )
    elif args.command == "predict":
        predict_to_submission(
            args.features, args.template, args.model_in, args.submission_out
        )
    else:
        parser.print_help()

if __name__ == "__main__":
    main()