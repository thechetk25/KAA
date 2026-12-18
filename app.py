"""
Karnataka District-wise Road Accident Hotspot & Severity Analyzer
==================================================================

Run:
    pip install -r requirements.txt
    streamlit run app.py

Data files (put them next to this script, or in a ./data folder):
    accidents_master.parquet            all records 2016-2023 (district / trend analysis)
    accidents_2020_2023.parquet         records 2020-2023     (severity model)
    accidents_hotspot_2020_2023.parquet geocoded records 2020-2023 (hotspot maps)
You can also point to a folder with the environment variable KA_DATA_DIR.
"""

from __future__ import annotations

import html as _html
import json
import os
from pathlib import Path

import folium
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from branca.colormap import LinearColormap
from folium.elements import JavascriptLink
from folium.plugins import Fullscreen, HeatMap, MarkerCluster, MiniMap
from sklearn.cluster import DBSCAN
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder
from sklearn.tree import DecisionTreeClassifier

st.set_page_config(
    page_title="Karnataka Accident Hotspot & Severity Analyzer",
    page_icon="🚦",
    layout="wide",
)

# ----------------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
FILES = {
    "master": "accidents_master.parquet",
    "recent": "accidents_2020_2023.parquet",
    "hotspot": "accidents_hotspot_2020_2023.parquet",
}
SEV_ORDER = ["Fatal", "Grievous Injury", "Simple Injury", "Damage Only", "Not Applicable"]
SEV_SHORT = {"Fatal": "Fatal", "Grievous Injury": "Grievous", "Simple Injury": "Simple",
             "Damage Only": "Damage only", "Not Applicable": "Unknown"}
SEV_COLORS = {"Fatal": "#d62728", "Grievous Injury": "#ff7f0e", "Simple Injury": "#f2c200",
              "Damage Only": "#7f8c8d", "Not Applicable": "#c8cdd2"}
DEFAULT_WEIGHTS = {"Fatal": 10, "Grievous Injury": 5, "Simple Injury": 2, "Damage Only": 1}
EARTH_R = 6_371_008.8  # metres
KARNATAKA_CENTER = (14.8, 76.4)

CAT_COLS = ["Accident_Spot", "Accident_Location", "Accident_SubLocation", "Main_Cause", "Hit_Run",
            "Collision_Type", "Junction_Control", "Road_Character", "Road_Type", "Surface_Type",
            "Surface_Condition", "Road_Condition", "Weather"]
FACTORS = {
    "Main cause": "Main_Cause", "Collision type": "Collision_Type", "Accident spot": "Accident_Spot",
    "Weather": "Weather", "Road character": "Road_Character", "Junction control": "Junction_Control",
    "Surface condition": "Surface_Condition", "Rural / urban": "Accident_Location",
    "Road class": "Road_Class", "Hit & run": "Hit_Run",
}
ML_CAT = ["Accident_Spot", "Accident_Location", "Main_Cause", "Hit_Run", "Collision_Type",
          "Junction_Control", "Road_Character", "Road_Class", "Surface_Type", "Surface_Condition",
          "Road_Condition", "Weather", "DISTRICT"]
ML_NUM = ["Noofvehicle_involved"]

NH_REGEX = r"\b(?:N\.?\s?H|NATIONAL\s+HIGHWAY)[\s\-\.:/]*0*(\d{1,3}[A-Z]?)\b"
SH_REGEX = r"\b(?:S\.?\s?H|STATE\s+HIGHWAY)[\s\-\.:/]*0*(\d{1,3})\b"


APP_CSS = """
<style>
/* --- remove default Streamlit chrome --------------------------------- */
#MainMenu, footer, [data-testid="stToolbarActions"], [data-testid="stMainMenu"], [data-testid="stAppDeployButton"],
[data-testid="stDeployButton"], [data-testid="stDecoration"], [data-testid="stStatusWidget"] {display: none !important;}
header[data-testid="stHeader"] {background: transparent;}
/* keep the "reopen sidebar" button (it lives in the toolbar, so the toolbar itself must NOT be hidden) */
[data-testid="stExpandSidebarButton"], [data-testid="stSidebarCollapsedControl"] {
  display: flex !important; visibility: visible !important; opacity: 1 !important;
  background: linear-gradient(135deg, rgba(255,255,255,.16), rgba(255,255,255,.05));
  -webkit-backdrop-filter: blur(14px); backdrop-filter: blur(14px);
  border: 1px solid rgba(255,255,255,.25); border-radius: 12px; color: #fff;
  box-shadow: 0 4px 16px rgba(0,0,0,.5);}
[data-testid="stExpandSidebarButton"] *, [data-testid="stSidebarCollapsedControl"] * {color: #fff !important;}
.block-container {padding-top: 1.4rem; padding-bottom: 2.5rem; max-width: 1450px;}

/* --- black backdrop with faint colour glows (gives the glass something to blur) --- */
.stApp {
  color: #e5e7eb;
  background:
    radial-gradient(900px 520px at 6% 3%,   rgba(230, 126, 34, .20), transparent 62%),
    radial-gradient(800px 620px at 96% 8%,  rgba(192, 57, 43, .24), transparent 62%),
    radial-gradient(950px 700px at 72% 98%, rgba(52, 152, 219, .17), transparent 62%),
    radial-gradient(720px 520px at 4% 92%,  rgba(155, 89, 182, .16), transparent 62%),
    #05060a;
  background-attachment: fixed;
}
h1, h2, h3, h4, h5, label, p, li, span, [data-testid="stMarkdownContainer"] {color: #e5e7eb;}
[data-testid="stCaptionContainer"], .stApp small {color: #9ca3af !important;}

/* --- liquid-glass surfaces (dark) ------------------------------------------------- */
[data-testid="stMetric"], [data-testid="stPlotlyChart"], [data-testid="stDataFrame"],
[data-testid="stExpander"], [data-testid="stForm"] {
  background: linear-gradient(135deg, rgba(255,255,255,.10) 0%, rgba(255,255,255,.03) 100%) !important;
  -webkit-backdrop-filter: blur(22px) saturate(160%);
  backdrop-filter: blur(22px) saturate(160%);
  border: 1px solid rgba(255, 255, 255, .15) !important;
  border-radius: 16px !important;
  box-shadow: 0 10px 34px rgba(0, 0, 0, .55),
              inset 0 1px 0 rgba(255, 255, 255, .20),
              inset 0 -1px 0 rgba(255, 255, 255, .05);
}
[data-testid="stPlotlyChart"], [data-testid="stDataFrame"] {padding: 0; overflow: hidden;}
[data-testid="stMetric"] {border-left: 5px solid #e74c3c !important; padding: 12px 16px;}
[data-testid="stMetricLabel"], [data-testid="stMetricLabel"] * {font-weight: 600; color: #9ca3af !important;}
[data-testid="stMetricValue"], [data-testid="stMetricValue"] * {font-weight: 800; color: #ffffff !important;}
[data-testid="stExpander"] details {background: transparent;}
[data-testid="stSidebar"] {
  background: linear-gradient(180deg, rgba(255,255,255,.07), rgba(255,255,255,.02)) !important;
  -webkit-backdrop-filter: blur(26px) saturate(160%); backdrop-filter: blur(26px) saturate(160%);
  border-right: 1px solid rgba(255, 255, 255, .12);
}
[data-testid="stSidebar"] > div:first-child {background: transparent;}

/* --- hero banner (glossy glass-on-gradient) ------------------------------------------- */
.hero {position: relative; overflow: hidden;
       background: linear-gradient(120deg, rgba(127,29,29,.92) 0%, rgba(192,57,43,.88) 55%, rgba(230,126,34,.88) 100%);
       border: 1px solid rgba(255,255,255,.28); border-radius: 20px; padding: 22px 28px; margin-bottom: 14px; color: #fff;
       box-shadow: 0 12px 38px rgba(192, 57, 43, .30), inset 0 1px 0 rgba(255,255,255,.45);}
.hero::before {content: ""; position: absolute; inset: 0 0 52% 0;
       background: linear-gradient(180deg, rgba(255,255,255,.20), rgba(255,255,255,0)); pointer-events: none;}
.hero-title {font-size: 1.75rem; font-weight: 800; line-height: 1.25; letter-spacing: -.3px; position: relative; color: #fff;}
.hero-sub {font-size: .98rem; opacity: .95; margin-top: 6px; position: relative; color: #fff;}
.hero-chips {margin-top: 12px; position: relative;}
.hero-chip {display: inline-block; background: rgba(255,255,255,.18); border: 1px solid rgba(255,255,255,.40);
            -webkit-backdrop-filter: blur(8px); backdrop-filter: blur(8px); color: #fff;
            border-radius: 999px; padding: 3px 12px; margin-right: 8px; font-size: .82rem; font-weight: 600;}

/* --- tabs ----------------------------------------------------------------------------------- */
.stTabs [data-baseweb="tab-list"] {gap: 6px; border-bottom: 1px solid rgba(255,255,255,.14);}
.stTabs [data-baseweb="tab"] {height: 46px; padding: 0 18px; border-radius: 12px 12px 0 0; font-weight: 600; color: #cbd5e1;}
.stTabs [aria-selected="true"] {
  background: linear-gradient(180deg, rgba(255,255,255,.16), rgba(255,255,255,.04));
  -webkit-backdrop-filter: blur(14px); backdrop-filter: blur(14px);
  color: #ff6b5b; box-shadow: inset 0 1px 0 rgba(255,255,255,.25);}

/* --- chat ------------------------------------------------------------------------------------ */
[data-testid="stChatMessage"] {
  background: linear-gradient(135deg, rgba(255,255,255,.09), rgba(255,255,255,.03));
  -webkit-backdrop-filter: blur(18px); backdrop-filter: blur(18px);
  border: 1px solid rgba(255,255,255,.14); border-radius: 16px; padding: 14px 18px; margin-bottom: 10px;
  box-shadow: 0 6px 22px rgba(0,0,0,.45), inset 0 1px 0 rgba(255,255,255,.16);}
[data-testid="stChatInput"] {border-radius: 16px; border: 1px solid rgba(255,255,255,.18);}

/* --- misc ------------------------------------------------------------------------------------ */
iframe {border-radius: 16px; box-shadow: 0 10px 34px rgba(0, 0, 0, .55); border: 1px solid rgba(255,255,255,.15);}
.stButton > button[kind="primary"] {border-radius: 12px; font-weight: 700; padding: .5rem 1.2rem;
  box-shadow: 0 4px 16px rgba(231, 76, 60, .40), inset 0 1px 0 rgba(255,255,255,.30);}
h2, h3 {font-weight: 800 !important; letter-spacing: -.2px;}
</style>
"""

st.markdown(APP_CSS, unsafe_allow_html=True)


# ----------------------------------------------------------------------------
# Small UI helpers (work across Streamlit versions)
# ----------------------------------------------------------------------------
def show_df(df, **kw):
    try:
        st.dataframe(df, width="stretch", **kw)
    except Exception:
        st.dataframe(df, use_container_width=True, **kw)


def show_plot(fig, **kw):
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(color="#e5e7eb"), legend=dict(font=dict(size=11)))
    fig.update_xaxes(gridcolor="rgba(255,255,255,.08)", zerolinecolor="rgba(255,255,255,.12)")
    fig.update_yaxes(gridcolor="rgba(255,255,255,.08)", zerolinecolor="rgba(255,255,255,.12)")
    try:
        st.plotly_chart(fig, width="stretch", **kw)
    except Exception:
        st.plotly_chart(fig, use_container_width=True, **kw)


def render_html(html: str, height: int):
    if hasattr(st, "iframe"):
        st.iframe(html, height=height)
    else:  # older Streamlit
        import streamlit.components.v1 as components
        components.html(html, height=height)


# ----------------------------------------------------------------------------
# Data loading & preparation
# ----------------------------------------------------------------------------
def find_data_dir() -> Path | None:
    cands = [os.environ.get("KA_DATA_DIR"), HERE, HERE / "data", Path.cwd(),
             Path.cwd() / "data", "/mnt/user-data/uploads"]
    for c in cands:
        if c and all((Path(c) / FILES[k]).exists() for k in ("master", "hotspot")):
            return Path(c)
    return None


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Clean text, drop exact duplicates, derive road identifiers and flags."""
    df = df.copy()
    for c in df.columns:
        if str(df[c].dtype).startswith("string") or df[c].dtype == object:
            s = df[c].astype("object")
            s = s.where(s.notna(), np.nan)
            df[c] = s.str.strip()
    df = df.drop_duplicates().reset_index(drop=True)

    df["Accident_Road"] = (df["Accident_Road"].str.upper()
                           .str.replace(r"\s+", " ", regex=True))
    df["DISTRICT"] = df["DISTRICT"].fillna(df["DISTRICTNAME"])
    df["UNITNAME"] = df["UNITNAME"].fillna("Unknown")
    for c in CAT_COLS:
        df[c] = df[c].fillna("Unknown")
    df["Severity"] = df["Severity"].fillna("Not Applicable")

    # Road identification from the free-text road description
    txt = df["Accident_Road"].fillna("")
    nh = txt.str.extract(NH_REGEX)[0]
    sh = txt.str.extract(SH_REGEX)[0]
    road_id = pd.Series(np.nan, index=df.index, dtype=object)
    road_id[sh.notna()] = "SH " + sh[sh.notna()]
    road_id[nh.notna()] = "NH " + nh[nh.notna()]          # NH wins if both appear
    numbered = road_id.notna()
    rt = df["Road_Type"]
    road_class = np.where(road_id.fillna("").str.startswith("NH") | ((rt == "NH") & ~numbered),
                          "National Highway",
                          np.where(road_id.fillna("").str.startswith("SH") |
                                   ((rt == "State Highway") & ~numbered),
                                   "State Highway", "Other roads"))
    df["Road_Class"] = road_class
    road_id[~numbered & (road_class == "National Highway")] = "NH (number not recorded)"
    road_id[~numbered & (road_class == "State Highway")] = "SH (number not recorded)"
    road_id[road_id.isna()] = "Other / local road"
    df["Road_ID"] = road_id
    df["Road_Numbered"] = numbered

    df["Fatal"] = df["Severity"] == "Fatal"
    df["HAS_COORDS"] = df["Latitude"].notna() & df["Longitude"].notna()

    for c in CAT_COLS + ["DISTRICT", "UNITNAME", "Road_ID", "Road_Class", "Severity"]:
        df[c] = df[c].astype("category")
    return df


def flag_suspect_coordinates(df: pd.DataFrame) -> pd.DataFrame:
    """Flag default / placeholder coordinates (e.g. exactly 14.0, 76.0, or one point
    repeated 10+ times - typically a police-station default)."""
    same = df.groupby(["Latitude", "Longitude"])["Year"].transform("size")
    low_precision = (((df["Latitude"] * 1000).round() / 1000 == df["Latitude"]) &
                     ((df["Longitude"] * 1000).round() / 1000 == df["Longitude"]))
    df["Suspect_Coord"] = (same >= 10) | low_precision
    return df


@st.cache_data(show_spinner="Loading accident data (first run only)…")
def load_all(data_dir: str):
    p = Path(data_dir)
    master = prepare(pd.read_parquet(p / FILES["master"]))
    hot = prepare(pd.read_parquet(p / FILES["hotspot"]))
    hot = flag_suspect_coordinates(hot[hot["HAS_COORDS"]].reset_index(drop=True))
    rec_path = p / FILES["recent"]
    recent = prepare(pd.read_parquet(rec_path)) if rec_path.exists() else master[master["Year"] >= 2020]
    return master, recent, hot


# ----------------------------------------------------------------------------
# Analysis helpers
# ----------------------------------------------------------------------------
def add_score(df: pd.DataFrame, weights: dict) -> pd.DataFrame:
    df = df.copy()
    df["Score"] = df["Severity"].astype(str).map(weights).fillna(0).astype(float)
    return df


def summarize(df: pd.DataFrame, key: str) -> pd.DataFrame:
    """Accident counts, severity split, fatal share and severity score per `key`."""
    d = pd.DataFrame({"k": df[key].astype(object).values,
                      "sev": df["Severity"].astype(object).values,
                      "score": df["Score"].values})
    ct = pd.crosstab(d["k"], d["sev"]).reindex(columns=SEV_ORDER, fill_value=0)
    out = ct.rename(columns=SEV_SHORT)
    out.insert(0, "Accidents", ct.sum(axis=1))
    out["Fatal %"] = (ct["Fatal"] / out["Accidents"] * 100).round(1)
    out["Severity score"] = d.groupby("k")["score"].sum()
    out["Score / accident"] = (out["Severity score"] / out["Accidents"]).round(2)
    out.index.name = key
    return out.sort_values("Accidents", ascending=False)


def top_value(df: pd.DataFrame, labels: np.ndarray, col: str,
              exclude=("Not Applicable", "Unknown", "Others", "Other / local road")) -> pd.Series:
    t = pd.DataFrame({"c": labels, "v": df[col].astype(object).values})
    t = t[t["v"].notna() & ~t["v"].isin(exclude)]
    if t.empty:
        return pd.Series(dtype=object)
    cnt = t.groupby(["c", "v"]).size().reset_index(name="n")
    cnt = cnt.sort_values(["c", "n"], ascending=[True, False]).drop_duplicates("c")
    return cnt.set_index("c")["v"]


@st.cache_data(show_spinner=False)
def run_dbscan(lat: np.ndarray, lon: np.ndarray, eps_m: float, min_samples: int) -> np.ndarray:
    coords = np.radians(np.column_stack([lat, lon]))
    return DBSCAN(eps=eps_m / EARTH_R, min_samples=int(min_samples),
                  metric="haversine", algorithm="ball_tree").fit(coords).labels_


def build_clusters(pts: pd.DataFrame, labels: np.ndarray, rank_by: str) -> pd.DataFrame:
    """Aggregate DBSCAN clusters into a ranked hotspot table."""
    m = labels >= 0
    if not m.any():
        return pd.DataFrame()
    d = pts.loc[m].copy()
    lab = labels[m]
    d["cl"] = lab
    g = d.groupby("cl")
    t = pd.DataFrame({
        "Accidents": g.size(),
        "Fatal": g["Fatal"].sum().astype(int),
        "Score": g["Score"].sum(),
        "Lat": g["Latitude"].mean(),
        "Lon": g["Longitude"].mean(),
        "Years active": g["Year"].nunique(),
    })
    t["Fatal %"] = (t["Fatal"] / t["Accidents"] * 100).round(1)
    # radius covering 90 % of the cluster's points (metres)
    clat, clon = t["Lat"].reindex(lab).values, t["Lon"].reindex(lab).values
    dist = np.hypot((d["Longitude"].values - clon) * np.cos(np.radians(clat)) * 111_320,
                    (d["Latitude"].values - clat) * 110_540)
    t["Radius (m)"] = pd.Series(dist, index=d.index).groupby(lab).quantile(0.9).round(0).values
    t["District"] = top_value(d, lab, "DISTRICT")
    t["Police station"] = top_value(d, lab, "UNITNAME")
    road = top_value(d, lab, "Road_ID", exclude=("Other / local road", "NH (number not recorded)",
                                                  "SH (number not recorded)"))
    text = top_value(d, lab, "Accident_Road", exclude=("NH", "SH", "OTHER", "OTHER ROAD", "1", "NOT APPLICABLE"))
    t["Road"] = road.reindex(t.index)
    t["Location text"] = text.reindex(t.index).astype(object).str.title().str.slice(0, 48)
    t["Road / location"] = t["Road"].fillna(t["Location text"]).fillna("—")
    t["Main spot type"] = top_value(d, lab, "Accident_Spot").reindex(t.index)
    t["Main cause"] = top_value(d, lab, "Main_Cause").reindex(t.index)
    t["Score"] = t["Score"].round(0).astype(int)

    key = {"Severity score": "Score", "Accidents": "Accidents", "Fatal accidents": "Fatal",
           "Fatal %": "Fatal %"}[rank_by]
    t = t.sort_values([key, "Accidents"], ascending=False).reset_index().rename(columns={"cl": "cluster"})
    t.insert(0, "Rank", np.arange(1, len(t) + 1))
    n = len(t)
    t["Tier"] = np.where(t["Rank"] <= max(1, int(np.ceil(n * .10))), "Critical",
                         np.where(t["Rank"] <= max(2, int(np.ceil(n * .40))), "High", "Moderate"))
    t["Google Maps"] = ("https://www.google.com/maps?q=" + t["Lat"].round(6).astype(str)
                        + "," + t["Lon"].round(6).astype(str))
    return t


TIER_COLORS = {"Critical": "#d7191c", "High": "#fd8d3c", "Moderate": "#f2c200"}


# ----------------------------------------------------------------------------
# Folium map builders
# ----------------------------------------------------------------------------
def base_map(center=KARNATAKA_CENTER, zoom=7) -> folium.Map:
    m = folium.Map(location=center, zoom_start=zoom, tiles=None, control_scale=True,
                   prefer_canvas=True)
    carto = "https://{s}.basemaps.cartocdn.com/%s/{z}/{x}/{y}{r}.png"
    carto_attr = "© OpenStreetMap contributors © CARTO"
    folium.TileLayer(tiles=carto % "dark_all", attr=carto_attr, name="Dark map").add_to(m)
    folium.TileLayer(tiles=carto % "light_all", attr=carto_attr, name="Light map").add_to(m)
    folium.TileLayer(tiles="https://tile.openstreetmap.org/{z}/{x}/{y}.png",
                     attr="© OpenStreetMap contributors", name="Street map (OSM)").add_to(m)
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Esri World Imagery", name="Satellite", control=True).add_to(m)
    Fullscreen().add_to(m)
    MiniMap(toggle_display=True, position="bottomleft").add_to(m)
    return m


def _on_first_size(m: folium.Map, body: str):
    """Run JS `body` once, the first time the map container has a real (non-zero) size.
    Needed because the map lives in an iframe that is sized after Leaflet initialises, and
    maps inside not-yet-opened tabs are 0 px until the tab is shown."""
    name = m.get_name()
    m.get_root().script.add_child(folium.Element(
        f"(function () {{ var el = document.getElementById('{name}'), done = false;"
        f"function go() {{ if (done || !el.clientWidth || !el.clientHeight) return; done = true; "
        f"{name}.invalidateSize(); {body} }}"
        f"if (window.ResizeObserver) {{ new ResizeObserver(go).observe(el); }}"
        f"window.addEventListener('load', function () {{ setTimeout(go, 150); }}); }})();"))


def fit(m: folium.Map, lat: pd.Series, lon: pd.Series, pad=0.01):
    """Fit the view to the data (re-applied once the container has a real size)."""
    if len(lat):
        bnd = [[float(lat.min() - pad), float(lon.min() - pad)],
               [float(lat.max() + pad), float(lon.max() + pad)]]
        m.fit_bounds(bnd)
        _on_first_size(m, f"{m.get_name()}.fitBounds({bnd});")


def legend_html(title: str, rows: list[tuple[str, str]]) -> folium.Element:
    items = "".join(f'<div><span style="display:inline-block;width:12px;height:12px;border-radius:50%;'
                    f'background:{c};margin-right:6px;"></span>{_html.escape(l)}</div>' for l, c in rows)
    return folium.Element(
        f'<div style="position:fixed;bottom:28px;right:12px;z-index:9999;background:rgba(255,255,255,.93);'
        f'padding:8px 12px;border-radius:8px;font:12px/1.5 sans-serif;color:#222;'
        f'box-shadow:0 1px 6px rgba(0,0,0,.35)"><b>{_html.escape(title)}</b>{items}</div>')


def hotspot_popup(r: pd.Series) -> str:
    e = _html.escape
    return (f"<div style='font:13px/1.45 sans-serif;min-width:230px'>"
            f"<b>#{int(r['Rank'])} · {e(str(r['Road / location']))}</b><br>"
            f"<span style='color:#666'>{e(str(r['District']))} · {e(str(r['Police station']))}</span><hr style='margin:4px 0'>"
            f"Accidents: <b>{int(r['Accidents'])}</b> &nbsp; Fatal: <b>{int(r['Fatal'])}</b> ({r['Fatal %']}%)<br>"
            f"Severity score: <b>{int(r['Score'])}</b> &nbsp; Radius: ~{int(r['Radius (m)'])} m<br>"
            f"Main spot: {e(str(r['Main spot type']))}<br>Main cause: {e(str(r['Main cause']))}<br>"
            f"Tier: <b style='color:{TIER_COLORS[r['Tier']]}'>{r['Tier']}</b><br>"
            f"<a href='{r['Google Maps']}' target='_blank'>Open in Google Maps ↗</a></div>")


def make_hotspot_map(pts: pd.DataFrame, clusters: pd.DataFrame, *, show_heat: bool,
                     show_clusters: bool, show_points: bool, heat_by_score: bool,
                     focus: pd.Series | None, label_top: int = 15) -> folium.Map:
    if focus is not None:
        m = base_map((focus["Lat"], focus["Lon"]), 15)
        rad = max(float(focus["Radius (m)"]), 120) * 1.25
        dlat, dlon = rad / 110_540, rad / (111_320 * np.cos(np.radians(focus["Lat"])))
        fit(m, pd.Series([focus["Lat"] - dlat, focus["Lat"] + dlat]),
            pd.Series([focus["Lon"] - dlon, focus["Lon"] + dlon]), pad=0.0)
    else:
        m = base_map()
        fit(m, pts["Latitude"], pts["Longitude"])

    if show_heat and len(pts):
        h = pd.DataFrame({"lat": pts["Latitude"].round(3), "lon": pts["Longitude"].round(3),
                          "w": pts["Score"] if heat_by_score else 1.0})
        h = h.groupby(["lat", "lon"], as_index=False)["w"].sum()
        vmax = float(h["w"].quantile(0.98)) or 1.0
        h["w"] = (np.log1p(h["w"]) / np.log1p(vmax)).clip(upper=1.0).round(3)   # log scale: sparse areas stay visible
        fg_heat = folium.FeatureGroup(name="Density heatmap (KDE-style)", show=True).add_to(m)
        for hname, hurl in HeatMap.default_js:                                 # load leaflet.heat
            m.get_root().html.add_child(JavascriptLink(hurl), name=hname)   # body: loads after Leaflet (header)
        opts = {"radius": 10, "blur": 16, "minOpacity": 0.25, "maxZoom": 10, "max": 3.0,
                "gradient": {"0.2": "#2c7bb6", "0.45": "#abd9e9", "0.65": "#ffffbf",
                             "0.82": "#fdae61", "1.0": "#d7191c"}}
        # The layer is created only once the map has a real size (leaflet.heat throws on a 0-px canvas,
        # which would abort the rest of the map script) and is sent behind the vector layers.
        _on_first_size(m, (
            f"var hl = L.heatLayer({json.dumps(h[['lat', 'lon', 'w']].values.tolist())}, {json.dumps(opts)}); "
            f"{fg_heat.get_name()}.addLayer(hl); "
            f"if (hl._canvas && hl._canvas.parentNode) {{ hl._canvas.parentNode.insertBefore("
            f"hl._canvas, hl._canvas.parentNode.firstChild); }}"))

    if show_clusters and len(clusters):
        fg = folium.FeatureGroup(name="DBSCAN hotspots", show=True)
        for _, r in clusters.iterrows():
            folium.Circle((r["Lat"], r["Lon"]), radius=max(float(r["Radius (m)"]), 120),
                          color=TIER_COLORS[r["Tier"]], weight=2, fill=True, fill_opacity=0.25,
                          tooltip=f"#{int(r['Rank'])} {r['Road / location']} — {int(r['Accidents'])} accidents",
                          popup=folium.Popup(hotspot_popup(r), max_width=330)).add_to(fg)
        for _, r in clusters.head(label_top).iterrows():
            folium.Marker((r["Lat"], r["Lon"]), icon=folium.DivIcon(
                icon_size=(24, 24), icon_anchor=(12, 12),
                html=(f"<div style='width:24px;height:24px;border-radius:50%;background:{TIER_COLORS[r['Tier']]};"
                      f"color:#fff;font:bold 11px/24px sans-serif;text-align:center;border:2px solid #fff;"
                      f"box-shadow:0 0 4px rgba(0,0,0,.5)'>{int(r['Rank'])}</div>")),
                popup=folium.Popup(hotspot_popup(r), max_width=330)).add_to(fg)
        fg.add_to(m)

    if show_points and 0 < len(pts) <= 5000:
        mc = MarkerCluster(name="Individual accidents", show=bool(focus is not None),
                           disableClusteringAtZoom=17)
        for la, lo, sv, yr, rd in zip(pts["Latitude"], pts["Longitude"], pts["Severity"].astype(str),
                                      pts["Year"], pts["Accident_Road"].fillna("")):
            folium.CircleMarker((la, lo), radius=4, color="#fff", weight=1, fill=True,
                                fill_color=SEV_COLORS.get(sv, "#999"), fill_opacity=0.95,
                                tooltip=f"{sv} · {yr} · {rd[:60].title()}").add_to(mc)
        mc.add_to(m)

    if focus is not None:
        folium.Circle((focus["Lat"], focus["Lon"]), radius=max(float(focus["Radius (m)"]), 120) + 40,
                      color="#1f77b4", weight=4, fill=False, dash_array="8 6").add_to(m)

    m.get_root().html.add_child(legend_html("Hotspot tier", [("Critical (top 10 %)", TIER_COLORS["Critical"]),
                                             ("High (next 30 %)", TIER_COLORS["High"]),
                                             ("Moderate", TIER_COLORS["Moderate"])]))
    folium.LayerControl(collapsed=True).add_to(m)
    return m


# ----------------------------------------------------------------------------
# Machine-learning helpers
# ----------------------------------------------------------------------------
def make_pipelines(balance: bool, n_trees: int):
    cw = "balanced_subsample" if balance else None
    ordinal = ColumnTransformer(
        [("c", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), ML_CAT)],
        remainder="passthrough")
    onehot = ColumnTransformer(
        [("c", OneHotEncoder(handle_unknown="ignore"), ML_CAT)], remainder="passthrough")
    return {
        "Random Forest": Pipeline([("p", ordinal), ("m", RandomForestClassifier(
            n_estimators=n_trees, min_samples_leaf=3, class_weight=cw, n_jobs=-1, random_state=42))]),
        "Decision Tree (baseline)": Pipeline([("p", ordinal), ("m", DecisionTreeClassifier(
            max_depth=8, class_weight="balanced" if balance else None, random_state=42))]),
        "Logistic Regression (baseline)": Pipeline([("p", onehot), ("m", LogisticRegression(
            max_iter=300, class_weight="balanced" if balance else None))]),
    }


@st.cache_resource(show_spinner=False)
def train_models(_df: pd.DataFrame, data_key: str, task: str, balance: bool, n_trees: int, run_cv: bool):
    d = _df[_df["Severity"].astype(str) != "Not Applicable"].copy()
    X = d[ML_CAT + ML_NUM].copy()
    for c in ML_CAT:
        X[c] = X[c].astype(str)
    sev = d["Severity"].astype(str)
    y = sev if task == "multi" else sev.map(lambda s: "Fatal" if s == "Fatal" else "Non-fatal")
    labels = [s for s in SEV_ORDER[:4] if s in set(y)] if task == "multi" else ["Non-fatal", "Fatal"]

    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    rows, preds, fitted = [], {}, {}
    base = DummyClassifier(strategy="most_frequent").fit(Xtr, ytr)
    bp = base.predict(Xte)
    rows.append({"Model": "Majority-class (no skill)", "Accuracy": accuracy_score(yte, bp),
                 "Macro F1": f1_score(yte, bp, average="macro", zero_division=0),
                 "Weighted F1": f1_score(yte, bp, average="weighted", zero_division=0)})
    for name, pipe in make_pipelines(balance, n_trees).items():
        pipe.fit(Xtr, ytr)
        p = pipe.predict(Xte)
        fitted[name], preds[name] = pipe, p
        rows.append({"Model": name, "Accuracy": accuracy_score(yte, p),
                     "Macro F1": f1_score(yte, p, average="macro"),
                     "Weighted F1": f1_score(yte, p, average="weighted")})
    rf = fitted["Random Forest"]
    imp = pd.Series(rf.named_steps["m"].feature_importances_, index=ML_CAT + ML_NUM).sort_values()
    out = {
        "metrics": pd.DataFrame(rows), "labels": labels, "rf": rf,
        "cm": confusion_matrix(yte, preds["Random Forest"], labels=labels),
        "report": pd.DataFrame(classification_report(yte, preds["Random Forest"], labels=labels,
                                                      output_dict=True, zero_division=0)).T,
        "importance": imp, "n_train": len(Xtr), "n_test": len(Xte),
        "class_share": y.value_counts(normalize=True).reindex(labels),
        "options": {c: sorted(X[c].unique().tolist()) for c in ML_CAT},
        "veh_default": int(X["Noofvehicle_involved"].median()),
        "cv": None,
    }
    if run_cv:
        cv_pipe = make_pipelines(balance, max(60, n_trees // 2))["Random Forest"]
        res = cross_validate(cv_pipe, X, y, cv=StratifiedKFold(3, shuffle=True, random_state=42),
                             scoring=["accuracy", "f1_macro"], n_jobs=1)
        out["cv"] = {"acc": res["test_accuracy"], "f1": res["test_f1_macro"]}
    return out


# ----------------------------------------------------------------------------
# Guide bot (offline, rule-based: no API key, no internet, answers cannot be "made up")
# ----------------------------------------------------------------------------
GUIDES = [
    {"id": "start", "title": "Getting started: what can this dashboard do?",
     "kw": ["getting started", "start", "begin", "overview", "what can you do", "what does this app do",
            "how to use", "help", "tour", "tabs", "features", "guide me", "new here"],
     "steps": ["Use the **sidebar filters** (left) to choose years, districts, police-station areas, severity and road class. Every tab respects them.",
               "**📊 Overview**: totals, yearly trends and a contributing-factor explorer.",
               "**🗺️ Districts & Areas**: rank and map districts, compare trends, rank police-station areas.",
               "**🔥 Hotspot Map**: DBSCAN accident hotspots on a map, ranked in a table.",
               "**🛣️ Road Analysis**: most dangerous highways and danger stretches on one road.",
               "**🤖 Severity Model**: train Random Forest and try a what-if prediction.",
               "**ℹ️ Data & Notes**: data coverage, cleaning steps and limitations."],
     "tip": "Ask me anything, e.g. “how do I find hotspots in Mysuru?”", "related": ["filters", "hotspot_area", "limits"]},
    {"id": "filters", "title": "Use the sidebar filters",
     "kw": ["filter", "filters", "sidebar", "select district", "choose district", "year range", "change year",
            "select year", "choose year", "pick year", "set year", "year filter", "pick district", "date range", "time period",
            "police station", "severity filter", "road class", "narrow down", "particular area", "specific area"],
     "steps": ["Open the sidebar on the left (use the « » arrow at its top if it is collapsed).",
               "**Year range**: drag the two handles. Maps only have data for 2020–2023.",
               "**District(s)**: pick one or more. Leave empty for all of Karnataka.",
               "**Police station area(s)**: the list shows only stations in the districts you picked.",
               "**Severity** and **Road class**: remove items you want to hide.",
               "Everything on every tab updates automatically."],
     "tip": "To undo a filter, click the × on its tag or the clear (⊗) icon.", "related": ["hotspot_area", "reset", "placeholder"]},
    {"id": "hotspot_area", "title": "Find hotspots in my district or area",
     "kw": ["hotspot in my district", "hotspots for district", "find hotspot", "find hotspots", "show hotspots", "hotspot",
            "hotspots", "black spot", "blackspot", "danger zone", "dangerous place", "dangerous area", "accident prone",
            "my area", "my city", "my town", "locate", "where do accidents happen"],
     "steps": ["In the sidebar, pick your **District(s)**. Optionally narrow to a **Police station area**.",
               "Open the **🔥 Hotspot Map** tab.",
               "Choose a **Detection scale**: *Black spot (200 m)* for pin-point places, *Local hotspot (300 m)* as the default, *Wider zone (500 m)* for bigger areas.",
               "The map zooms to your selection. Numbered circles are the worst hotspots (1 = worst); colour shows the tier.",
               "Scroll to **Ranked hotspot list** for road, police station, accidents, fatal count and a Google Maps link."],
     "tip": "No hotspots? Lower **Min. accidents per hotspot** (choose *Custom*) or widen the year range.", "related": ["zoom_hotspot", "scale", "tiers"]},
    {"id": "zoom_hotspot", "title": "Zoom into one hotspot and see its accidents",
     "kw": ["zoom", "zoom to hotspot", "focus hotspot", "one hotspot", "hotspot details", "see accidents", "individual accidents",
            "accident points", "closer look", "google maps", "open in maps", "exact location"],
     "steps": ["Go to **🔥 Hotspot Map**.",
               "Use **🔍 Zoom to a hotspot** and choose one (they are listed by rank).",
               "The map fits that hotspot and shows a dashed blue ring. **Accident points** switches on, so you see individual crashes coloured by severity.",
               "Below the map you get its severity split, yearly pattern, collision types and the raw records.",
               "Click **Open in Google Maps ↗** to see the real place."],
     "tip": "Choose **— Overview —** in the same box to zoom back out.", "related": ["layers", "download", "hotspot_area"]},
    {"id": "scale", "title": "Change the hotspot sensitivity (radius and minimum accidents)",
     "kw": ["radius", "epsilon", "eps", "dbscan", "minimum accidents", "min accidents", "sensitivity", "scale", "cluster size",
            "custom", "more hotspots", "fewer hotspots", "too many hotspots", "too few hotspots", "detection scale"],
     "steps": ["Open **🔥 Hotspot Map**.",
               "Under **Detection scale** choose **Custom**. The two sliders become active.",
               "**Cluster radius ε (metres)**: how close accidents must be to belong to the same hotspot.",
               "**Min. accidents per hotspot**: how many accidents are needed to count as a hotspot.",
               "Smaller radius + higher minimum = fewer, tighter hotspots. Larger radius + lower minimum = more, bigger ones."],
     "tip": "On busy highways nearby accidents chain into long corridors. Use the 200 m scale for pin-points.", "related": ["tiers", "hotspot_area", "dbscan_what"]},
    {"id": "layers", "title": "Switch map layers, basemap and fullscreen",
     "kw": ["layer", "layers", "heatmap", "heat map", "basemap", "base map", "satellite", "dark map", "street map", "fullscreen",
            "full screen", "map style", "turn off heatmap", "hide heatmap", "heat by severity", "toggle"],
     "steps": ["Above the map use the tick boxes: **Heatmap**, **Hotspots**, **Accident points**, **Heat by severity**.",
               "**Heat by severity** weights the heatmap by the severity score instead of plain counts.",
               "Click the **layers button** (top-right corner of the map) to change basemap: Dark, Light, Street or Satellite.",
               "Use **+ / −** or scroll to zoom; the expand icon makes the map fullscreen.",
               "Click any circle or number for a popup with its details."],
     "tip": "Accident points only show when 5,000 or fewer points are in view; filter by district first.", "related": ["zoom_hotspot", "hotspot_area"]},
    {"id": "tiers", "title": "How are hotspots ranked? (tiers and severity score)",
     "kw": ["rank", "ranking", "tier", "tiers", "critical", "severity score", "score", "weights", "weight", "how ranked",
            "worst hotspot", "order", "epdo", "colour meaning", "color meaning", "legend"],
     "steps": ["Each accident gets points by severity (default: Fatal 10, Grievous 5, Simple 2, Damage only 1).",
               "A hotspot's **score** is the sum of its accidents' points. Use **Rank hotspots by** on the Hotspot Map tab to rank by score, accidents, fatal accidents or fatal %.",
               "**Tiers** are relative: *Critical* = top 10 %, *High* = next 30 %, *Moderate* = the rest.",
               "To change the points: sidebar → expand **Severity score weights** and edit the numbers."],
     "tip": "Tiers compare hotspots with each other; they are not an official risk rating.", "related": ["scale", "hotspot_area"]},
    {"id": "districts", "title": "Compare districts",
     "kw": ["compare district", "compare districts", "district ranking", "rank district", "district comparison", "district trend",
            "district map", "which district", "districts", "district wise", "district-wise", "bubble map"],
     "steps": ["Open **🗺️ Districts & Areas**.",
               "**District ranking**: pick a measure in **Rank districts by** (Accidents, Fatal, Fatal %, Severity score, Score / accident) and how many to show.",
               "**District map**: bubble size = accidents, colour = fatal share.",
               "**District trends**: under **Compare districts** pick up to 8 districts to see yearly accidents and fatal share (2016–2023).",
               "Open **Full district table** for every number, and download it as CSV."],
     "tip": "Raw counts are not per-capita. Use Fatal % or Score / accident to compare severity fairly.", "related": ["areas", "download", "limits"]},
    {"id": "areas", "title": "Rank police-station areas",
     "kw": ["police station", "station", "area ranking", "areas", "local area", "taluk", "town", "locality", "neighbourhood",
            "rank areas", "police-station areas"],
     "steps": ["(Optional) pick districts in the sidebar to list only their stations.",
               "Open **🗺️ Districts & Areas** and scroll to **Police-station areas**.",
               "Choose **Rank areas by** and set **Minimum accidents** so tiny samples do not distort percentages.",
               "Read the bar chart and the table below it."],
     "tip": "To map one station's accidents, select it in the sidebar, then open Hotspot Map.", "related": ["hotspot_area", "filters"]},
    {"id": "roads", "title": "Find the most dangerous highways",
     "kw": ["dangerous road", "dangerous highway", "highway", "highways", "road ranking", "roads", "nh", "sh", "national highway",
            "state highway", "which road", "worst road", "road analysis", "road wise"],
     "steps": ["Open **🛣️ Road Analysis**.",
               "The first table compares National Highways, State Highways and other roads.",
               "Use **Rank roads by**, **Min. accidents** and **Roads to show** to build the top-highways chart.",
               "Bar colour shows the fatal share; the table lists districts crossed, severity split and score."],
     "tip": "Road numbers come from free text, and only about 16–17 % of records name a numbered highway.", "related": ["road_explorer", "limits"]},
    {"id": "road_explorer", "title": "Find danger stretches on one highway",
     "kw": ["road explorer", "stretch", "stretches", "one highway", "specific road", "particular road", "specific highway",
            "particular highway", "nh 48", "nh 75", "nh 66", "danger stretch", "danger stretches", "along the road"],
     "steps": ["Open **🛣️ Road Analysis** and scroll to **Road explorer**.",
               "Pick a highway in **Choose a highway** (only roads with at least 20 mapped accidents appear).",
               "Adjust **Stretch radius ε (m)** and **Min. accidents per stretch**.",
               "The map shows every accident on that road plus ranked stretches; charts show accidents by district and where on the road they happen.",
               "The **Ranked danger stretches** table gives locations with Google Maps links."],
     "tip": "Filters in the sidebar apply here too, e.g. pick one district to see only its part of the highway.", "related": ["roads", "zoom_hotspot"]},
    {"id": "model", "title": "Train the severity model",
     "kw": ["train", "model", "machine learning", "random forest", "classifier", "predict", "prediction", "severity model",
            "ml", "decision tree", "logistic", "accuracy", "cross validation", "balance classes", "trees"],
     "steps": ["Open **🤖 Severity Model**.",
               "Choose the **Task**: *Fatal vs non-fatal* or *4 severity classes*.",
               "Optional: **Balance classes** (better at catching rare outcomes), **Trees in forest**, **3-fold cross-validation**.",
               "Click **🚀 Train / evaluate models** and wait roughly 20–60 seconds (results are cached).",
               "Read the table, confusion matrix and feature importance.",
               "Scroll to **Try it: predict severity for a scenario**, fill the form and click **Predict severity**."],
     "tip": "The model ignores your sidebar filters; it always trains on all 2020–2023 records.", "related": ["model_results", "limits"]},
    {"id": "model_results", "title": "How to read the model results",
     "kw": ["results", "interpret", "confusion matrix", "macro f1", "f1", "baseline", "majority", "feature importance",
            "precision", "recall", "good model", "is model good", "what does accuracy mean", "model results"],
     "steps": ["Compare every model with the **Majority-class** row. That is what you get by always guessing the most common outcome.",
               "**Macro F1** treats all classes equally, so it is fairer than accuracy when classes are imbalanced.",
               "In the **confusion matrix** (row-normalised) the diagonal shows the share of each true class predicted correctly.",
               "**Feature importance** shows which inputs the forest used most. Treat it as a hint, not proof of cause.",
               "Four-class severity is hard from these recorded fields; modest scores are expected."],
     "tip": "Report only the numbers the app measures, as your synopsis says.", "related": ["model", "limits"]},
    {"id": "download", "title": "Download tables as CSV",
     "kw": ["download", "export", "csv", "save table", "save data", "excel", "get data", "report"],
     "steps": ["**Hotspot list**: 🔥 Hotspot Map → below the ranked table, click **⬇️ Download hotspot list (CSV)**.",
               "**District table**: 🗺️ Districts & Areas → open **Full district table** → **⬇️ Download district table (CSV)**.",
               "You can also hover over any table and use its download icon (top-right)."],
     "tip": "Downloads reflect your current sidebar filters.", "related": ["hotspot_area", "districts"]},
    {"id": "factors", "title": "Explore causes and conditions",
     "kw": ["cause", "causes", "factor", "factors", "weather", "collision type", "junction", "surface", "contributing",
            "why accidents", "reason", "reasons", "road condition", "rural", "urban", "hit and run"],
     "steps": ["Open **📊 Overview** and scroll to **Contributing-factor explorer**.",
               "Choose **Break down accidents by** (main cause, collision type, accident spot, weather, road character, junction control, surface condition, rural/urban, road class, hit & run).",
               "Bar length = accidents; **colour = % fatal**.",
               "Tick or untick **Hide Not Applicable / Unknown / Others** and use **Max categories**."],
     "tip": "A higher fatal share shows a pattern in the records, not proof of cause.", "related": ["districts", "model"]},
    {"id": "reset", "title": "Reset or clear filters",
     "kw": ["reset", "reset filters", "reset filter", "clear filters", "clear filter", "clear", "remove filter", "start over", "undo", "default", "refresh", "restart"],
     "steps": ["Click the **×** on each tag in the sidebar, or the ⊗ icon to clear a whole box.",
               "Set **Year range** back to your preferred span (default 2020–2023).",
               "Or reload the page (F5) to restore all defaults."],
     "tip": "Empty District(s) means all districts.", "related": ["filters"]},
    {"id": "placeholder", "title": "What does 'Exclude placeholder coordinates' do?",
     "kw": ["placeholder", "exclude placeholder", "default coordinates", "fake coordinates", "wrong coordinates", "bad coordinates",
            "repeated coordinates", "gps error", "coordinates"],
     "steps": ["Some records carry default coordinates, e.g. exactly 14.0, 76.0 or one point repeated 10+ times (often a police-station default).",
               "With the box ticked (default) these ≈1.4 % of mapped rows are removed so they do not create fake hotspots.",
               "Untick it in the sidebar to include them and compare."],
     "tip": "Details are on the ℹ️ Data & Notes tab.", "related": ["limits", "filters"]},
    {"id": "dbscan_what", "title": "What are DBSCAN and the heatmap?",
     "kw": ["what is dbscan", "dbscan", "kde", "kernel density", "density", "how does hotspot work", "how are hotspots found",
            "algorithm", "method", "what is heatmap"],
     "steps": ["**DBSCAN** groups accidents that lie within a chosen distance (ε) of each other. A group with enough accidents becomes a hotspot; isolated accidents are left out as noise.",
               "Distances are measured on the Earth's surface (haversine) using each accident's latitude and longitude.",
               "The **heatmap** is a KDE-style density picture: warmer colour = more accidents nearby.",
               "Only accidents with coordinates are used."],
     "tip": "Adjust ε and the minimum under Detection scale → Custom.", "related": ["scale", "limits"]},
    {"id": "limits", "title": "Data limits: why some areas show few or no hotspots",
     "kw": ["limit", "limits", "limitation", "limitations", "coverage", "missing", "no data", "few hotspots", "why no hotspot",
            "monthly", "month", "time of day", "hour", "accuracy of data", "population", "per capita", "ballari", "vijayanagara",
            "data quality", "trust", "reliable", "no hotspots", "no hotspot", "why are there no hotspots",
            "hotspots missing", "not showing", "nothing on the map", "map is empty"],
     "steps": ["Only about 46 % of 2020–2023 records have GPS coordinates, so hotspots show where **mapped** accidents concentrate.",
               "Districts with low coverage (see **ℹ️ Data & Notes**) are under-represented on maps.",
               "There is **no month or time-of-day field**, so only yearly trends are possible.",
               "Counts are not adjusted for population, vehicles or road length.",
               "Old and new NH numbers (e.g. NH 4 / NH 48) can both appear and are not merged."],
     "tip": "The Data & Notes tab shows coverage per district.", "related": ["placeholder", "districts"]},
    {"id": "fatal", "title": "What does 'Fatal' mean here?",
     "kw": ["fatal", "fatal share", "fatal percent", "fatality", "death", "deaths", "killed", "meaning of fatal", "grievous", "simple injury"],
     "steps": ["**Fatal** = accidents recorded with severity *Fatal* (at least one death).",
               "The dataset has no count of deaths per accident, so the dashboard counts fatal **accidents**, not fatalities.",
               "**Fatal share / Fatal %** = fatal accidents ÷ all accidents.",
               "Other categories: Grievous Injury, Simple Injury, Damage Only, Not Applicable (unknown)."],
     "tip": "Use Fatal % to compare severity across places of different size.", "related": ["tiers", "districts"]},
]
GUIDE_BY_ID = {g["id"]: g for g in GUIDES}
QUICK_QUESTIONS = ["How do I find hotspots in my district?", "How do I zoom into one hotspot?",
                   "How do I compare districts?", "Which highways are most dangerous?",
                   "How do I train the severity model?", "How do I download the data?"]
_STOP = set("a an the is are to of in on for and or i can me my we you it this that what where which when with from at by be "
            "do does did how please would could should there their app website dashboard want need tell about".split())


def _tokens(text: str) -> list[str]:
    import re
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in _STOP]


def match_guides(query: str, top: int = 3) -> list[tuple[int, dict]]:
    """Score every guide against the question (phrase hits + fuzzy word hits)."""
    import difflib
    q = " ".join(query.lower().split())
    qt = _tokens(q)
    scored = []
    for g in GUIDES:
        score = 0
        vocab = set()
        for kw in g["kw"] + [g["title"].lower()]:
            kwt = _tokens(kw)
            vocab.update(kwt)
            if kw in q:
                score += 2 + len(kwt)
        for t in qt:
            if t in vocab:
                score += 1
            elif len(t) >= 5 and difflib.get_close_matches(t, vocab, n=1, cutoff=0.84):
                score += 1
        scored.append((score, g))
    scored.sort(key=lambda x: -x[0])
    return [x for x in scored[:top] if x[0] > 0]


def format_guide(g: dict) -> str:
    steps = "\n".join(f"{i}. {s}" for i, s in enumerate(g["steps"], 1))
    return f"**{g['title']}**\n\n{steps}\n\n💡 {g['tip']}"


def data_answer(q: str, f_all: pd.DataFrame, f_hot: pd.DataFrame, years: tuple) -> str | None:
    """Answer simple 'which/what/how many' questions live from the (filtered) data."""
    import re
    ql = q.lower()
    ctx = f"With your current filters ({years[0]}–{years[1]}): "
    if f_all.empty:
        return None
    asks_top = bool(re.search(r"\b(which|what|top|highest|most|worst|biggest|largest|max)\b", ql))
    severe = bool(re.search(r"fatal|deadl|danger|risk|severe|worst", ql))
    if re.search(r"(how many|total|number of).*(accident|crash)", ql):
        n, fa = len(f_all), int(f_all["Fatal"].sum())
        return f"{ctx}**{n:,}** accidents, of which **{fa:,}** ({fa / n * 100:.1f}%) were fatal."
    if "district" in ql and asks_top:
        ds = summarize(f_all, "DISTRICT")
        big = ds[ds["Accidents"] >= 500]
        if severe and len(big):
            r = big.sort_values("Fatal %", ascending=False)
            out = [ctx + f"highest fatal share (districts with 500+ accidents): **{r.index[0]}** at **{r['Fatal %'].iloc[0]}%**.",
                   f"Most fatal accidents in total: **{ds.sort_values('Fatal', ascending=False).index[0]}** "
                   f"(**{int(ds['Fatal'].max()):,}**). Most accidents overall: **{ds.index[0]}** (**{int(ds['Accidents'].iloc[0]):,}**)."]
        else:
            out = [ctx + f"**{ds.index[0]}** has the most recorded accidents (**{int(ds['Accidents'].iloc[0]):,}**)."]
        out.append("_Counts are not adjusted for population._")
        return "\n\n".join(out)
    if re.search(r"road|highway|\bnh\b|\bsh\b", ql) and asks_top:
        num = f_all[f_all["Road_Numbered"]]
        if num.empty:
            return None
        rs = summarize(num, "Road_ID")
        out = [ctx + f"**{rs.index[0]}** has the most accidents among numbered highways (**{int(rs['Accidents'].iloc[0]):,}**)."]
        big = rs[rs["Accidents"] >= 100]
        if len(big):
            r = big.sort_values("Fatal %", ascending=False)
            out.append(f"Highest fatal share (100+ accidents): **{r.index[0]}** at **{r['Fatal %'].iloc[0]}%**.")
        out.append("_Road numbers are parsed from free text and cover only part of the records._")
        return "\n\n".join(out)
    if "hotspot" in ql and asks_top and not f_hot.empty:
        lab = run_dbscan(f_hot["Latitude"].values, f_hot["Longitude"].values, 300.0, 15)
        cl = build_clusters(f_hot, lab, "Severity score")
        if cl.empty:
            return None
        r = cl.iloc[0]
        return (ctx + f"the top-ranked hotspot (300 m scale, ranked by severity score) is around **{r['Road / location']}**, "
                f"{r['District']} ({r['Police station']}): **{int(r['Accidents'])}** accidents, **{int(r['Fatal'])}** fatal. "
                f"[Open in Google Maps]({r['Google Maps']})")
    return None


def guide_reply(q: str, f_all, f_hot, years) -> tuple[str, list[str]]:
    """Return (answer markdown, list of related guide ids)."""
    import re
    ql = q.lower().strip()
    if re.fullmatch(r"(hi|hello|hey|hii|namaste|yo|good (morning|afternoon|evening))[!. ]*", ql):
        return ("Hi! 👋 I can walk you through any feature step by step, or answer quick questions from the data. "
                "Tap a suggestion or type your question.", ["start", "hotspot_area", "districts"])
    if re.fullmatch(r"(thanks|thank you|thx|ok|okay|great|cool)[!. ]*", ql):
        return "You're welcome! Ask me anything else about the dashboard. 🙂", []
    if re.search(r"\b(list|all)\b.*\b(guides|topics|features|things)\b|what can (you|i) (do|ask)", ql):
        return ("I can help with:\n\n" + "\n".join(f"- {g['title']}" for g in GUIDES), [])
    howto = bool(re.match(r"\s*(how|where|steps|guide|explain|what does|what is|what are|why)", ql)) or "how to" in ql
    if not howto:
        ans = data_answer(q, f_all, f_hot, years)
        if ans:
            return ans, []
    hits = match_guides(q)
    if hits and hits[0][0] >= 3:
        g = hits[0][1]
        return format_guide(g), [r for r in g["related"] if r in GUIDE_BY_ID][:3]
    if howto:
        ans = data_answer(q, f_all, f_hot, years)
        if ans:
            return ans, []
    sugg = [g["id"] for _, g in hits][:3] or ["start", "hotspot_area", "districts"]
    return ("I'm not sure I understood that. 🤔 Try rephrasing (e.g. “how do I find hotspots in Mysuru?”) "
            "or pick one of these topics:", sugg)


# ----------------------------------------------------------------------------
# Load data
# ----------------------------------------------------------------------------
data_dir = find_data_dir()
if data_dir is None:
    st.title("🚦 Karnataka Road Accident Hotspot & Severity Analyzer")
    st.error("Data files not found.")
    st.markdown(
        "Place these files next to `app.py` (or in a `data/` folder), or set the `KA_DATA_DIR` "
        "environment variable:\n\n" + "\n".join(f"- `{f}`" for f in FILES.values()))
    st.stop()

master, recent, hot = load_all(str(data_dir))

# ----------------------------------------------------------------------------
# Sidebar - global filters
# ----------------------------------------------------------------------------
st.sidebar.markdown("### 🎛️ Filters")
yr_min, yr_max = int(master["Year"].min()), int(master["Year"].max())
years = st.sidebar.slider("Year range", yr_min, yr_max, (2020, yr_max),
                          help="Hotspot maps use the geocoded 2020–2023 file; earlier years only "
                               "appear in district/trend views.")
all_districts = sorted(master["DISTRICT"].astype(str).unique())
sel_districts = st.sidebar.multiselect("District(s)", all_districts, placeholder="All districts")
unit_pool = master if not sel_districts else master[master["DISTRICT"].astype(str).isin(sel_districts)]
unit_options = sorted(unit_pool["UNITNAME"].astype(str).unique())
sel_units = st.sidebar.multiselect("Police station area(s)", unit_options,
                                   placeholder="All areas in selection")
sel_sev = st.sidebar.multiselect("Severity", SEV_ORDER, default=SEV_ORDER)
sel_road = st.sidebar.multiselect("Road class", ["National Highway", "State Highway", "Other roads"],
                                  default=["National Highway", "State Highway", "Other roads"])
drop_suspect = st.sidebar.checkbox(
    "Exclude placeholder coordinates", value=True,
    help="Removes ~1.4 % of geocoded rows whose coordinates are whole degrees (e.g. 14.0, 76.0) or a "
         "single point repeated 10+ times – these are default values, not real crash locations.")
with st.sidebar.expander("Severity score weights"):
    st.caption("Hotspots are ranked by a weighted score so a fatal crash counts more than a "
               "damage-only one (EPDO-style). Adjust to taste.")
    weights = {
        "Fatal": st.number_input("Fatal", 0, 100, DEFAULT_WEIGHTS["Fatal"]),
        "Grievous Injury": st.number_input("Grievous injury", 0, 100, DEFAULT_WEIGHTS["Grievous Injury"]),
        "Simple Injury": st.number_input("Simple injury", 0, 100, DEFAULT_WEIGHTS["Simple Injury"]),
        "Damage Only": st.number_input("Damage only", 0, 100, DEFAULT_WEIGHTS["Damage Only"]),
        "Not Applicable": 0,
    }
st.sidebar.caption(f"Data folder: `{data_dir}`")


def apply_filters(df: pd.DataFrame, use_years=True) -> pd.DataFrame:
    m = df["Severity"].astype(str).isin(sel_sev) & df["Road_Class"].astype(str).isin(sel_road)
    if use_years:
        m &= df["Year"].between(*years)
    if sel_districts:
        m &= df["DISTRICT"].astype(str).isin(sel_districts)
    if sel_units:
        m &= df["UNITNAME"].astype(str).isin(sel_units)
    return add_score(df[m], weights)


f_all = apply_filters(master)                    # full records, selected years
f_trend = apply_filters(master, use_years=False)  # all years (for trend charts)
f_hot = apply_filters(hot)                       # geocoded records
if drop_suspect:
    f_hot = f_hot[~f_hot["Suspect_Coord"]]

st.markdown(
    f"""<div class="hero">
    <div class="hero-title">🚦 Karnataka District-wise Road Accident Hotspot &amp; Severity Analyzer</div>
    <div class="hero-sub">Police-recorded road accidents across Karnataka, {yr_min}–{yr_max}</div>
    <div class="hero-chips">
      <span class="hero-chip">{len(master):,} records</span>
      <span class="hero-chip">{yr_min}–{yr_max}</span>
      <span class="hero-chip">{master['DISTRICT'].nunique()} districts</span>
      <span class="hero-chip">{len(hot):,} mapped accidents</span>
    </div></div>""", unsafe_allow_html=True)
st.caption("Decision-support & educational tool – not a substitute for official traffic-safety investigation.")

if f_all.empty:
    st.warning("No records match the current filters. Please relax the filters in the sidebar.")
    st.stop()

tab_over, tab_dist, tab_hot, tab_road, tab_ml, tab_guide, tab_about = st.tabs(
    ["📊 Overview", "🗺️ Districts & Areas", "🔥 Hotspot Map", "🛣️ Road Analysis",
     "🤖 Severity Model", "💬 Guide", "ℹ️ Data & Notes"])

# ============================================================================
# TAB 1 - OVERVIEW
# ============================================================================
with tab_over:
    n = len(f_all)
    fatal = int(f_all["Fatal"].sum())
    geo_pct = f_all["HAS_COORDS"].mean() * 100
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Accidents", f"{n:,}")
    c2.metric("Fatal accidents", f"{fatal:,}")
    c3.metric("Fatal share", f"{fatal / n * 100:.1f}%")
    c4.metric("Districts covered", f"{f_all['DISTRICT'].nunique()}")
    c5.metric("Have map coordinates", f"{geo_pct:.0f}%",
              help="Only records with GPS coordinates can appear on the hotspot map.")
    st.caption("“Fatal” = accidents recorded with severity *Fatal* (at least one death). "
               "The dataset does not hold a count of deaths per accident.")

    left, right = st.columns([3, 2])
    with left:
        yr = (f_trend.assign(Severity=f_trend["Severity"].astype(str))
              .groupby(["Year", "Severity"]).size().reset_index(name="Accidents"))
        fig = px.bar(yr, x="Year", y="Accidents", color="Severity", color_discrete_map=SEV_COLORS,
                     category_orders={"Severity": SEV_ORDER}, title="Accidents per year by severity (all years)")
        fig.update_xaxes(dtick=1)
        fig.update_layout(legend_title_text="", margin=dict(t=50, b=10))
        show_plot(fig)
    with right:
        sev = f_all["Severity"].astype(str).value_counts().reindex(SEV_ORDER).dropna().reset_index()
        sev.columns = ["Severity", "Accidents"]
        fig = px.pie(sev, names="Severity", values="Accidents", hole=.5, color="Severity",
                     color_discrete_map=SEV_COLORS, title="Severity mix (selected years)")
        fig.update_layout(margin=dict(t=50, b=10), legend_title_text="")
        show_plot(fig)

    ft = f_trend.groupby("Year").agg(Accidents=("Fatal", "size"), Fatal=("Fatal", "sum"))
    ft["Fatal share (%)"] = (ft["Fatal"] / ft["Accidents"] * 100).round(1)
    fig = px.line(ft.reset_index(), x="Year", y="Fatal share (%)", markers=True,
                  title="Share of accidents that were fatal, by year")
    fig.update_xaxes(dtick=1)
    fig.update_layout(margin=dict(t=50, b=10), height=300)
    show_plot(fig)

    st.subheader("Contributing-factor explorer")
    fc1, fc2 = st.columns([1, 3])
    with fc1:
        factor_label = st.selectbox("Break down accidents by", list(FACTORS))
        hide_na = st.checkbox("Hide “Not Applicable / Unknown / Others”", value=True)
        top_k = st.slider("Max categories", 3, 20, 10)
    col = FACTORS[factor_label]
    fs = summarize(f_all, col)
    if hide_na:
        fs = fs[~fs.index.isin(["Not Applicable", "Unknown", "Others", "Other"])]
    fs = fs.head(top_k).reset_index()
    with fc2:
        fig = px.bar(fs.sort_values("Accidents"), x="Accidents", y=col, orientation="h",
                     color="Fatal %", color_continuous_scale="OrRd", text="Accidents",
                     title=f"Accidents by {factor_label.lower()} — colour = % fatal")
        fig.update_layout(margin=dict(t=50, b=10), yaxis_title="")
        show_plot(fig)
    st.caption("Higher fatal share indicates conditions where crashes tend to be deadlier – "
               "it is an association in recorded data, not proof of cause.")

# ============================================================================
# TAB 2 - DISTRICTS & AREAS
# ============================================================================
with tab_dist:
    ds = summarize(f_all, "DISTRICT")
    geo_ct = f_all[f_all["HAS_COORDS"]].groupby("DISTRICT", observed=True).size()
    ds["Mapped records"] = [int(geo_ct.get(k, 0)) for k in ds.index]
    ds["Mapped %"] = (ds["Mapped records"] / ds["Accidents"] * 100).round(0)

    st.subheader("District ranking")
    rc1, rc2 = st.columns([1, 3])
    with rc1:
        metric = st.selectbox("Rank districts by",
                              ["Accidents", "Fatal", "Fatal %", "Severity score", "Score / accident"])
        topn = st.slider("Districts to show", 5, int(len(ds)), min(15, int(len(ds))))
    with rc2:
        top = ds.sort_values(metric, ascending=False).head(topn).reset_index()
        fig = px.bar(top.sort_values(metric), x=metric, y="DISTRICT", orientation="h",
                     color=metric, color_continuous_scale="YlOrRd", text=metric,
                     title=f"Top {topn} districts by {metric.lower()} ({years[0]}–{years[1]})")
        fig.update_layout(margin=dict(t=50, b=10), yaxis_title="", coloraxis_showscale=False,
                          height=max(320, 24 * topn + 90))
        show_plot(fig)
    st.caption("Raw counts are not adjusted for population, vehicle numbers or road length – large and "
               "busy districts naturally record more accidents. Use *Fatal %* and *Score / accident* "
               "to compare severity independent of volume.")

    with st.expander("Full district table", expanded=False):
        show_df(ds.reset_index())
        st.download_button("⬇️ Download district table (CSV)", ds.reset_index().to_csv(index=False).encode(),
                           "district_summary.csv", "text/csv")

    st.subheader("District map")
    cent = f_hot.groupby("DISTRICT", observed=True)[["Latitude", "Longitude"]].mean()
    if len(cent):
        mp = base_map()
        vmin, vmax = float(ds["Fatal %"].min()), float(ds["Fatal %"].max())
        cmap = LinearColormap(["#fee8c8", "#fc8d59", "#b30000"], vmin=vmin, vmax=max(vmax, vmin + 1))
        mp.get_root().html.add_child(folium.Element(   # plain-HTML legend (folium's colour-bar legend needs an external d3 script)
            "<div style='position:fixed;bottom:28px;right:12px;z-index:9999;background:rgba(255,255,255,.93);"
            "padding:8px 12px;border-radius:8px;font:12px/1.5 sans-serif;color:#222;box-shadow:0 1px 6px rgba(0,0,0,.35)'>"
            "<b>Fatal share of accidents</b>"
            "<div style='height:10px;width:170px;margin:4px 0;border-radius:3px;"
            "background:linear-gradient(to right,#fee8c8,#fc8d59,#b30000)'></div>"
            f"<div style='display:flex;justify-content:space-between'><span>{vmin:.0f}%</span><span>{vmax:.0f}%</span></div></div>"))
        mx = float(ds["Accidents"].max())
        for dname, r in ds.iterrows():
            if dname not in cent.index:
                continue
            la, lo = cent.loc[dname]
            folium.CircleMarker(
                (la, lo), radius=6 + 28 * np.sqrt(r["Accidents"] / mx), color="#333", weight=1,
                fill=True, fill_color=cmap(r["Fatal %"]), fill_opacity=.78,
                tooltip=(f"<b>{dname}</b><br>Accidents: {int(r['Accidents']):,}<br>"
                         f"Fatal: {int(r['Fatal']):,} ({r['Fatal %']}%)<br>Score: {int(r['Severity score']):,}")
            ).add_to(mp)
        fit(mp, cent["Latitude"], cent["Longitude"], 0.15)
        render_html(mp.get_root().render(), 520)
        st.caption("Bubble size = number of accidents · colour = fatal share. Bubbles sit at the average "
                   "location of each district's *mapped* accidents (not the official district centre).")

    st.subheader("District trends")
    default_d = ds.head(3).index.tolist()
    pick = st.multiselect("Compare districts", ds.index.tolist(), default=default_d, max_selections=8)
    if pick:
        tr = (f_trend[f_trend["DISTRICT"].astype(str).isin(pick)]
              .assign(DISTRICT=lambda d: d["DISTRICT"].astype(str))
              .groupby(["Year", "DISTRICT"]).agg(Accidents=("Fatal", "size"), Fatal=("Fatal", "sum"))
              .reset_index())
        tr["Fatal share (%)"] = (tr["Fatal"] / tr["Accidents"] * 100).round(1)
        t1, t2 = st.columns(2)
        with t1:
            fig = px.line(tr, x="Year", y="Accidents", color="DISTRICT", markers=True, title="Accidents per year")
            fig.update_xaxes(dtick=1)
            show_plot(fig)
        with t2:
            fig = px.line(tr, x="Year", y="Fatal share (%)", color="DISTRICT", markers=True,
                          title="Fatal share per year")
            fig.update_xaxes(dtick=1)
            show_plot(fig)

    st.subheader("Police-station areas")
    st.caption("Narrow the picture to a particular area – pick districts in the sidebar to list only their stations.")
    us = summarize(f_all, "UNITNAME")
    dist_of_unit = (f_all.assign(U=f_all["UNITNAME"].astype(str), D=f_all["DISTRICT"].astype(str))
                    .groupby("U")["D"].agg(lambda s: s.mode().iat[0]))
    us.insert(0, "District", dist_of_unit.reindex(us.index.astype(str)).values)
    us_metric = st.selectbox("Rank areas by", ["Accidents", "Fatal", "Fatal %", "Severity score"], key="us_m")
    min_acc = st.slider("Minimum accidents (to avoid tiny-sample percentages)", 1, 100, 20)
    ut = us[us["Accidents"] >= min_acc].sort_values(us_metric, ascending=False).head(25).reset_index()
    if len(ut):
        fig = px.bar(ut.sort_values(us_metric), x=us_metric, y="UNITNAME", orientation="h", color="District",
                     title=f"Top police-station areas by {us_metric.lower()}")
        fig.update_layout(height=max(360, 22 * len(ut) + 100), yaxis_title="", margin=dict(t=50, b=10))
        show_plot(fig)
        show_df(ut)
    else:
        st.info("No police-station area meets the minimum-accident threshold.")

# ============================================================================
# TAB 3 - HOTSPOT MAP
# ============================================================================
with tab_hot:
    st.subheader("Accident hotspots (DBSCAN clustering on GPS coordinates)")
    if years[0] < 2020:
        st.caption("ℹ️ The geocoded hotspot file covers 2020–2023, so the map ignores earlier years.")
    if f_hot.empty:
        st.warning("No geocoded accidents match the filters.")
    else:
        pc1, pc2, pc3 = st.columns([1.2, 1.2, 1.2])
        with pc1:
            preset = st.radio("Detection scale", ["Black spot (200 m)", "Local hotspot (300 m)",
                                                  "Wider zone (500 m)", "Custom"], index=1)
        presets = {"Black spot (200 m)": (200, 10), "Local hotspot (300 m)": (300, 15),
                   "Wider zone (500 m)": (500, 20)}
        d_eps, d_min = presets.get(preset, (300, 15))
        with pc2:
            eps_m = st.slider("Cluster radius ε (metres)", 50, 2000, d_eps, 50, disabled=preset != "Custom")
            min_s = st.slider("Min. accidents per hotspot", 3, 100, d_min, disabled=preset != "Custom")
            if preset != "Custom":
                eps_m, min_s = d_eps, d_min
        with pc3:
            rank_by = st.selectbox("Rank hotspots by", ["Severity score", "Accidents", "Fatal accidents", "Fatal %"])
            top_n = st.slider("Hotspots to list / draw", 5, 200, 50)

        labels = run_dbscan(f_hot["Latitude"].values, f_hot["Longitude"].values, float(eps_m), int(min_s))
        clusters_all = build_clusters(f_hot, labels, rank_by)
        n_pts = len(f_hot)
        in_cl = int((labels >= 0).sum())

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Mapped accidents analysed", f"{n_pts:,}")
        k2.metric("Hotspots found", f"{len(clusters_all):,}")
        k3.metric("Accidents inside hotspots", f"{in_cl / n_pts * 100:.1f}%")
        if len(clusters_all):
            k4.metric("Biggest hotspot (accidents)", f"{int(clusters_all.iloc[0]['Accidents'])}",
                      help=str(clusters_all.iloc[0]["Road / location"]))

        if clusters_all.empty:
            st.info("No hotspots at this scale – reduce the minimum accidents or widen ε, or widen the filters.")
            clusters = clusters_all
            focus = None
        else:
            clusters = clusters_all.head(top_n)
            fcol1, fcol2 = st.columns([2, 3])
            with fcol1:
                options = ["— Overview —"] + [
                    f"#{int(r.Rank)} · {r['Road / location']} · {r['District']} ({int(r.Accidents)})"
                    for _, r in clusters.iterrows()]
                choice = st.selectbox("🔍 Zoom to a hotspot", options)
            focus = None if choice == options[0] else clusters.iloc[options.index(choice) - 1]
            with fcol2:
                lc1, lc2, lc3, lc4 = st.columns(4)
                show_heat = lc1.checkbox("Heatmap", focus is None)
                show_cl = lc2.checkbox("Hotspots", True)
                show_pts = lc3.checkbox("Accident points", focus is not None,
                                        help="Shown only when ≤ 5,000 points are in view – filter by "
                                             "district / station or zoom to a hotspot.")
                heat_score = lc4.checkbox("Heat by severity", False)

            pts_view = f_hot
            if focus is not None:
                cid = focus["cluster"]
                pts_view = f_hot[labels == cid]
                # include nearby non-cluster points too for context
                dx = (f_hot["Longitude"] - focus["Lon"]) * np.cos(np.radians(focus["Lat"])) * 111_320
                dy = (f_hot["Latitude"] - focus["Lat"]) * 110_540
                pts_view = f_hot[np.hypot(dx, dy) <= max(focus["Radius (m)"], 120) * 1.8]
            if show_pts and len(pts_view) > 5000:
                st.warning(f"{len(pts_view):,} points in view – too many to draw individually. "
                           "Select a district / police station or zoom to a hotspot.")

            m = make_hotspot_map(f_hot if focus is None else pts_view, clusters,
                                 show_heat=show_heat, show_clusters=show_cl, show_points=show_pts,
                                 heat_by_score=heat_score, focus=focus)
            render_html(m.get_root().render(), 680)

            if focus is not None:
                st.markdown(f"#### Hotspot #{int(focus['Rank'])} — {focus['Road / location']}")
                st.markdown(f"**{focus['District']}** · {focus['Police station']} · "
                            f"[Open in Google Maps ↗]({focus['Google Maps']})")
                near = pts_view
                d1, d2, d3, d4 = st.columns(4)
                d1.metric("Accidents (nearby)", f"{len(near):,}")
                d2.metric("Fatal", f"{int(near['Fatal'].sum())}")
                d3.metric("Radius", f"~{int(focus['Radius (m)'])} m")
                d4.metric("Years active", f"{int(focus['Years active'])}/4")
                e1, e2, e3 = st.columns(3)
                with e1:
                    sv = near["Severity"].astype(str).value_counts().reset_index()
                    sv.columns = ["Severity", "n"]
                    fig = px.bar(sv, x="Severity", y="n", color="Severity", color_discrete_map=SEV_COLORS,
                                 title="Severity")
                    fig.update_layout(showlegend=False, height=280, margin=dict(t=40, b=0))
                    show_plot(fig)
                with e2:
                    yy = near.groupby("Year").size().reset_index(name="n")
                    fig = px.bar(yy, x="Year", y="n", title="By year")
                    fig.update_xaxes(dtick=1)
                    fig.update_layout(height=280, margin=dict(t=40, b=0))
                    show_plot(fig)
                with e3:
                    cs = near["Collision_Type"].astype(str).replace("Not Applicable", np.nan).dropna()
                    cs = cs.value_counts().head(6).reset_index()
                    cs.columns = ["Collision", "n"]
                    fig = px.bar(cs, x="n", y="Collision", orientation="h", title="Collision type")
                    fig.update_layout(height=280, margin=dict(t=40, b=0), yaxis_title="")
                    show_plot(fig)
                with st.expander("Individual records in this area"):
                    cols = ["Year", "Severity", "Accident_Road", "Accident_Spot", "Collision_Type",
                            "Main_Cause", "Weather", "Latitude", "Longitude"]
                    show_df(near[cols].sort_values("Year").reset_index(drop=True))

            st.markdown("#### Ranked hotspot list")
            show_cols = ["Rank", "Tier", "Road / location", "District", "Police station", "Accidents",
                         "Fatal", "Fatal %", "Score", "Radius (m)", "Years active", "Main spot type",
                         "Main cause", "Lat", "Lon", "Google Maps"]
            try:
                show_df(clusters[show_cols], hide_index=True, column_config={
                    "Google Maps": st.column_config.LinkColumn("Map", display_text="Open ↗"),
                    "Fatal %": st.column_config.NumberColumn(format="%.1f"),
                    "Lat": st.column_config.NumberColumn(format="%.5f"),
                    "Lon": st.column_config.NumberColumn(format="%.5f")})
            except Exception:
                show_df(clusters[show_cols])
            st.download_button("⬇️ Download hotspot list (CSV)",
                               clusters_all[show_cols].to_csv(index=False).encode(),
                               "hotspots.csv", "text/csv")
            st.caption("💡 On busy highways nearby accidents chain together into long *corridors* (see the Radius "
                       "column). Use the **Black spot (200 m)** scale to pin-point individual locations.")
            st.caption("Hotspots are built only from accidents with usable GPS coordinates "
                       "(see *Data & Notes*), so they show where **recorded, mapped** accidents concentrate. "
                       "Districts with few mapped records are under-represented.")

# ============================================================================
# TAB 4 - ROAD ANALYSIS
# ============================================================================
with tab_road:
    st.subheader("Which roads are most dangerous?")
    numbered = f_all[f_all["Road_Numbered"]]
    cov = len(numbered) / len(f_all) * 100
    st.caption(f"Road numbers (NH / SH) were extracted from the free-text *Accident_Road* field – "
               f"{cov:.0f}% of the selected records name a numbered highway. Roads are shown exactly as recorded; "
               "older and newer NH numbering may both appear (e.g. NH 4 / NH 48).")
    rcls = summarize(f_all, "Road_Class").reset_index()
    show_df(rcls)

    if numbered.empty:
        st.info("No numbered highways in the current selection.")
    else:
        rs = summarize(numbered, "Road_ID")
        rs.insert(0, "Districts crossed", numbered.groupby("Road_ID", observed=True)["DISTRICT"].nunique()
                  .reindex(rs.index).values)
        r1, r2, r3 = st.columns([1, 1, 3])
        with r1:
            r_metric = st.selectbox("Rank roads by", ["Accidents", "Fatal", "Fatal %", "Severity score"], key="rm")
        with r2:
            r_min = st.slider("Min. accidents", 1, 200, 30, key="rmin")
            r_top = st.slider("Roads to show", 5, 30, 15, key="rtop")
        rr = rs[rs["Accidents"] >= r_min].sort_values(r_metric, ascending=False).head(r_top).reset_index()
        with r3:
            fig = px.bar(rr.sort_values(r_metric), x=r_metric, y="Road_ID", orientation="h",
                         color="Fatal %", color_continuous_scale="OrRd", text=r_metric,
                         title=f"Top highways by {r_metric.lower()}")
            fig.update_layout(height=max(320, 24 * len(rr) + 90), yaxis_title="", margin=dict(t=50, b=10))
            show_plot(fig)
        show_df(rr)

    st.divider()
    st.subheader("Road explorer – find the danger stretches on one highway")
    hot_num = f_hot[f_hot["Road_Numbered"]]
    cnt = hot_num["Road_ID"].astype(str).value_counts()
    cnt = cnt[cnt >= 20]
    if cnt.empty:
        st.info("No numbered highway has enough mapped accidents in the current selection (need ≥ 20).")
    else:
        pick_road = st.selectbox("Choose a highway", cnt.index.tolist(),
                                 format_func=lambda r: f"{r}  ({cnt[r]:,} mapped accidents)")
        rp = hot_num[hot_num["Road_ID"].astype(str) == pick_road]
        x1, x2, x3 = st.columns(3)
        s_eps = x1.slider("Stretch radius ε (m)", 100, 2000, 500, 50, key="reps")
        s_min = x2.slider("Min. accidents per stretch", 3, 50, 6, key="rmin2")
        s_by = x3.selectbox("Rank stretches by", ["Severity score", "Accidents", "Fatal accidents", "Fatal %"], key="rby")
        lab = run_dbscan(rp["Latitude"].values, rp["Longitude"].values, float(s_eps), int(s_min))
        cl = build_clusters(rp, lab, s_by)

        a1, a2, a3, a4 = st.columns(4)
        a1.metric("Mapped accidents", f"{len(rp):,}")
        a2.metric("Fatal", f"{int(rp['Fatal'].sum()):,}")
        a3.metric("Districts crossed", f"{rp['DISTRICT'].nunique()}")
        a4.metric("Danger stretches", f"{len(cl)}")

        mr = make_hotspot_map(rp, cl.head(30) if len(cl) else cl, show_heat=True, show_clusters=True,
                              show_points=len(rp) <= 5000, heat_by_score=False, focus=None)
        render_html(mr.get_root().render(), 600)

        b1, b2 = st.columns(2)
        with b1:
            bd = summarize(rp, "DISTRICT").reset_index()
            fig = px.bar(bd.sort_values("Accidents"), x="Accidents", y="DISTRICT", orientation="h",
                         color="Fatal %", color_continuous_scale="OrRd", title=f"{pick_road}: accidents by district")
            fig.update_layout(height=max(260, 28 * len(bd) + 80), yaxis_title="", margin=dict(t=50, b=10))
            show_plot(fig)
        with b2:
            sp = rp["Accident_Spot"].astype(str).replace(["Not Applicable", "Unknown"], np.nan).dropna()
            sp = sp.value_counts().head(8).reset_index()
            sp.columns = ["Accident spot", "Accidents"]
            fig = px.bar(sp.sort_values("Accidents"), x="Accidents", y="Accident spot", orientation="h",
                         title=f"{pick_road}: where on the road?")
            fig.update_layout(height=max(260, 28 * len(sp) + 80), yaxis_title="", margin=dict(t=50, b=10))
            show_plot(fig)
        if len(cl):
            st.markdown("**Ranked danger stretches**")
            cols = ["Rank", "Tier", "District", "Police station", "Accidents", "Fatal", "Fatal %", "Score",
                    "Radius (m)", "Main spot type", "Main cause", "Lat", "Lon", "Google Maps"]
            try:
                show_df(cl[cols], hide_index=True, column_config={
                    "Google Maps": st.column_config.LinkColumn("Map", display_text="Open ↗")})
            except Exception:
                show_df(cl[cols])
        else:
            st.info("No stretch reaches the minimum – lower the minimum accidents or widen ε.")

# ============================================================================
# TAB 5 - SEVERITY MODEL
# ============================================================================
with tab_ml:
    st.subheader("Accident-severity classifier")
    st.markdown(
        "Predict the severity of an accident from **recorded conditions** (road, weather, collision type, "
        "location type, etc.). Random Forest is compared with a Decision Tree and Logistic Regression "
        "baseline on a stratified 80/20 split of the 2020–2023 records. Coordinates, year and police "
        "station are **not** used as inputs to avoid leakage and memorisation.")
    m1, m2, m3, m4 = st.columns(4)
    task = m1.radio("Task", ["Fatal vs non-fatal", "4 severity classes"], horizontal=False)
    balance = m2.checkbox("Balance classes", True,
                          help="Gives rare classes more weight → better recall on fatal / damage-only, "
                               "usually slightly lower overall accuracy.")
    n_trees = m3.select_slider("Trees in forest", [50, 100, 150, 200], value=100)
    run_cv = m4.checkbox("3-fold cross-validation (slower)", False)
    task_key = "binary" if task.startswith("Fatal") else "multi"

    if "ml_requested" not in st.session_state:
        st.session_state.ml_requested = False
    if st.button("🚀 Train / evaluate models", type="primary"):
        st.session_state.ml_requested = True

    if not st.session_state.ml_requested:
        st.info("Click **Train / evaluate models** (takes roughly 20–60 seconds the first time; results are cached).")
    else:
        with st.spinner("Training models…"):
            res = train_models(recent, str(data_dir), task_key, balance, n_trees, run_cv)

        st.success(f"Trained on {res['n_train']:,} records · tested on {res['n_test']:,} unseen records.")
        met = res["metrics"].copy()
        for c in ["Accuracy", "Macro F1", "Weighted F1"]:
            met[c] = met[c].round(3)
        show_df(met, hide_index=True)
        st.caption("Class shares in data: " + " · ".join(f"{k} {v * 100:.1f}%" for k, v in res["class_share"].items()) +
                   ". A model is only useful if it beats the **majority-class** row. **Macro F1** treats all "
                   "classes equally and is the fairer score when classes are imbalanced.")
        if res["cv"]:
            cv = res["cv"]
            st.write(f"**Random Forest 3-fold CV** – accuracy {cv['acc'].mean():.3f} ± {cv['acc'].std():.3f}, "
                     f"macro-F1 {cv['f1'].mean():.3f} ± {cv['f1'].std():.3f}")

        cA, cB = st.columns(2)
        with cA:
            norm = st.checkbox("Normalise confusion matrix by row (recall)", True)
            cm = res["cm"].astype(float)
            cmv = cm / cm.sum(axis=1, keepdims=True) if norm else cm
            fig = px.imshow(cmv, x=res["labels"], y=res["labels"], text_auto=".2f" if norm else ".0f",
                            color_continuous_scale="Blues", labels=dict(x="Predicted", y="Actual", color=""),
                            title="Random Forest – confusion matrix")
            fig.update_layout(margin=dict(t=50, b=10))
            show_plot(fig)
        with cB:
            imp = res["importance"].reset_index()
            imp.columns = ["Feature", "Importance"]
            fig = px.bar(imp, x="Importance", y="Feature", orientation="h",
                         title="Random Forest – feature importance")
            fig.update_layout(margin=dict(t=50, b=10), yaxis_title="")
            show_plot(fig)
        with st.expander("Per-class precision / recall / F1 (Random Forest)"):
            rep = res["report"].round(3)
            rep["support"] = rep["support"].astype(int)
            show_df(rep)

        st.markdown("#### Try it: predict severity for a scenario")
        opts = res["options"]
        with st.form("predict"):
            g1, g2, g3 = st.columns(3)
            def pick_default(col, pref):
                o = opts[col]
                return o.index(pref) if pref in o else 0
            vals = {}
            with g1:
                vals["DISTRICT"] = st.selectbox("District", opts["DISTRICT"],
                                                index=pick_default("DISTRICT", "Mysuru"))
                vals["Road_Class"] = st.selectbox("Road class", opts["Road_Class"])
                vals["Accident_Location"] = st.selectbox("Area type", opts["Accident_Location"])
                vals["Accident_Spot"] = st.selectbox("Accident spot", opts["Accident_Spot"])
                vals["Noofvehicle_involved"] = st.number_input("Vehicles involved", 1, 10, res["veh_default"])
            with g2:
                vals["Collision_Type"] = st.selectbox("Collision type", opts["Collision_Type"],
                                                      index=pick_default("Collision_Type", "Vehicle to Vehicle"))
                vals["Main_Cause"] = st.selectbox("Main cause", opts["Main_Cause"],
                                                  index=pick_default("Main_Cause", "Human Error"))
                vals["Hit_Run"] = st.selectbox("Hit & run", opts["Hit_Run"], index=pick_default("Hit_Run", "No"))
                vals["Junction_Control"] = st.selectbox("Junction control", opts["Junction_Control"])
                vals["Road_Character"] = st.selectbox("Road character", opts["Road_Character"])
            with g3:
                vals["Weather"] = st.selectbox("Weather", opts["Weather"], index=pick_default("Weather", "Clear"))
                vals["Surface_Type"] = st.selectbox("Surface type", opts["Surface_Type"])
                vals["Surface_Condition"] = st.selectbox("Surface condition", opts["Surface_Condition"],
                                                         index=pick_default("Surface_Condition", "Dry"))
                vals["Road_Condition"] = st.selectbox("Road condition", opts["Road_Condition"])
            go_pred = st.form_submit_button("Predict severity")
        if go_pred:
            row = pd.DataFrame([vals])[ML_CAT + ML_NUM]
            proba = res["rf"].predict_proba(row)[0]
            classes = list(res["rf"].named_steps["m"].classes_)
            pdf = pd.DataFrame({"Severity": classes, "Probability": proba})
            fig = px.bar(pdf, x="Severity", y="Probability", color="Severity", color_discrete_map=SEV_COLORS,
                         text=pdf["Probability"].map("{:.0%}".format), range_y=[0, 1])
            fig.update_layout(showlegend=False, height=330, margin=dict(t=20, b=10))
            show_plot(fig)
            st.caption("Model output reflects patterns in historical records, not a forecast for a specific "
                       "crash. Do not use for emergency or enforcement decisions.")

# ============================================================================
# TAB 6 - GUIDE (offline chat assistant)
# ============================================================================
with tab_guide:
    st.subheader("💬 Dashboard guide")
    st.caption("Ask how to do anything in this dashboard, or ask quick data questions such as "
               "“which district has the most accidents?”. Runs fully offline: answers come from a built-in "
               "step-by-step guide and from your currently filtered data.")

    if "chat_msgs" not in st.session_state:
        st.session_state.chat_msgs = [{"role": "assistant", "related": ["start", "hotspot_area", "districts"],
                                       "content": "Hi! 👋 I can walk you through any feature step by step, or answer quick "
                                                  "questions from the data. Tap a suggestion or type your question."}]

    def _ask(question: str):
        st.session_state.pending_q = question

    def _clear_chat():
        st.session_state.chat_msgs = st.session_state.chat_msgs[:1]

    st.markdown("**Quick questions**")
    qcols = st.columns(3)
    for i, qq in enumerate(QUICK_QUESTIONS):
        qcols[i % 3].button(qq, key=f"qq{i}", on_click=_ask, args=(qq,))

    msg_box = st.container()                       # messages render here (above the input box)
    typed = st.chat_input("Ask the guide, e.g. “how do I find hotspots in Mysuru?”")
    question = typed or st.session_state.pop("pending_q", None)
    if question:
        answer, related = guide_reply(question, f_all, f_hot, years)
        st.session_state.chat_msgs.append({"role": "user", "content": question})
        st.session_state.chat_msgs.append({"role": "assistant", "content": answer, "related": related})

    with msg_box:
        last = len(st.session_state.chat_msgs) - 1
        for i, m in enumerate(st.session_state.chat_msgs):
            with st.chat_message(m["role"], avatar="🚦" if m["role"] == "assistant" else "🧑"):
                st.markdown(m["content"])
                if i == last and m.get("related"):
                    st.caption("Related topics:")
                    for rid in m["related"]:
                        st.button(GUIDE_BY_ID[rid]["title"], key=f"rel{i}_{rid}", on_click=_ask,
                                  args=(GUIDE_BY_ID[rid]["title"],))
        if len(st.session_state.chat_msgs) > 1:
            st.button("🧹 Clear chat", on_click=_clear_chat)


# ============================================================================
# TAB 6 - DATA & NOTES
# ============================================================================
with tab_about:
    st.subheader("Datasets used")
    info = pd.DataFrame([
        {"File": FILES["master"], "Rows (after de-dup)": len(master),
         "Years": f"{master['Year'].min()}–{master['Year'].max()}",
         "With coordinates": f"{master['HAS_COORDS'].mean() * 100:.0f}%", "Used for": "District, area, road & trend statistics"},
        {"File": FILES["recent"], "Rows (after de-dup)": len(recent),
         "Years": f"{recent['Year'].min()}–{recent['Year'].max()}",
         "With coordinates": f"{recent['HAS_COORDS'].mean() * 100:.0f}%", "Used for": "Severity classifier"},
        {"File": FILES["hotspot"], "Rows (after de-dup)": len(hot),
         "Years": f"{hot['Year'].min()}–{hot['Year'].max()}",
         "With coordinates": "100%", "Used for": "Hotspot detection & maps"},
    ])
    show_df(info, hide_index=True)

    st.subheader("Map-coordinate coverage by district (2020–2023)")
    cov_all = master[master["Year"] >= 2020].groupby("DISTRICT", observed=True).agg(
        Records=("Year", "size"), Mapped=("HAS_COORDS", "sum"))
    cov_all["Mapped %"] = (cov_all["Mapped"] / cov_all["Records"] * 100).round(1)
    cov_all = cov_all.sort_values("Mapped %").reset_index()
    fig = px.bar(cov_all, x="Mapped %", y="DISTRICT", orientation="h", color="Mapped %",
                 color_continuous_scale="RdYlGn", range_color=[0, 100],
                 title="Share of each district's accidents that have GPS coordinates")
    fig.update_layout(height=760, yaxis_title="", coloraxis_showscale=False, margin=dict(t=50, b=10))
    show_plot(fig)
    low = cov_all[cov_all["Mapped %"] < 25]["DISTRICT"].tolist()
    if low:
        st.warning("Hotspot maps under-represent districts with low coordinate coverage: " + ", ".join(low) + ".")

    st.subheader("Method notes & limitations")
    st.markdown(f"""
- **Cleaning:** exact duplicate rows removed; district names use the harmonised `DISTRICT` column (31 districts)
  instead of the raw `DISTRICTNAME` (37 spellings such as *Mysuru City / Mysuru Dist*); missing categories → “Unknown”.
- **Placeholder coordinates:** rows whose coordinates are whole degrees or a single point repeated ≥10 times are flagged
  (≈{hot['Suspect_Coord'].mean() * 100:.1f}% of mapped rows) and excluded by default.
- **Hotspots:** DBSCAN with haversine distance on latitude / longitude. A hotspot needs *min. accidents* within *ε metres*.
  Ranking uses the severity score (weights are editable). Tiers are relative: Critical = top 10 %, High = next 30 %.
  Because DBSCAN groups by density rather than by road, adjacent clusters along a highway are reported separately.
- **Roads:** numbered NH/SH roads are parsed from free text; many records only say “NH” or “Other road” and cannot be assigned
  to a specific highway. Local-road names are too inconsistent to rank reliably.
- **No month / time-of-day field** exists in the data, so monthly or hourly patterns cannot be analysed – only yearly.
- **Counts are not rates:** no population, vehicle-registration or traffic-volume data is included.
- **Severity model:** predictive skill is modest because severity depends on factors not recorded here (speed, vehicle type,
  helmet / seat-belt use, impact angle). Report only the measured scores shown on the model tab.
- **Not an official safety assessment:** interpret results alongside field investigation and official records.
""")
