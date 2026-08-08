"""
Smart Taxi Agent
----------------
AI-Powered Intelligent Taxi Management System.

A Streamlit dashboard that predicts fare, trip duration, and demand for
a taxi ride, visualizes pickup/drop locations and demand hotspots, and
generates a downloadable PDF trip report.
"""

import os
import uuid
import logging
import datetime

import streamlit as st
import folium
import plotly.graph_objects as go
import plotly.express as px
from streamlit_folium import st_folium

# Custom modules
from pdf_report import generate_trip_report
from hotspot_map import create_hotspot_map
from utils import calculate_distance, get_peak_hour, get_weekend
from prediction import (
    predict_fare,
    predict_duration,
    predict_demand,
    predict_pickup_zone,
    get_hotspot_prediction,
)
from feature_builder import (
    build_fare_features,
    build_duration_features,
    build_demand_features,
)
from driver_matching import find_nearest_driver, get_driver_availability_summary
from demand_forecast import forecast_24h_demand, to_dataframe
from surge_engine import compute_dynamic_surge, SurgeFactors

# -----------------------------------------------------
# Logging
# -----------------------------------------------------
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# -----------------------------------------------------
# Constants
# -----------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSS_PATH = os.path.join(BASE_DIR, "assets", "style.css")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")

# FIX: local asset instead of external CDN — removes a network dependency
# and a point of failure if the CDN is down/blocked.
DRIVER_ICON_PATH = os.path.join(BASE_DIR, "assets", "driver.png")
DRIVER_ICON_FALLBACK_URL = "https://cdn-icons-png.flaticon.com/512/1995/1995574.png"

DEFAULT_PICKUP_LAT = 40.7580
DEFAULT_PICKUP_LON = -73.9855
DEFAULT_DROP_LAT = 40.7306
DEFAULT_DROP_LON = -73.9352

os.makedirs(REPORTS_DIR, exist_ok=True)

st.set_page_config(page_title="Smart Taxi Agent", layout="wide", page_icon="🚕")


# -----------------------------------------------------
# Helpers
# -----------------------------------------------------
def load_css(path: str) -> None:
    """Load and inject a CSS file if it exists, else warn without crashing."""
    try:
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)
        else:
            logger.warning("CSS file not found at %s", path)
    except Exception:
        logger.exception("Failed to load CSS")


def get_safe_weekday(year: int, month: int, day: int) -> int:
    """
    Compute weekday (0=Monday) from the user-selected date.
    Falls back to today's weekday if the combination is invalid
    (e.g. Feb 30) instead of crashing the app.
    """
    try:
        return datetime.date(year, month, day).weekday()
    except ValueError:
        logger.warning(
            "Invalid date selected (%s-%s-%s); falling back to today's weekday.",
            year, month, day,
        )
        return datetime.datetime.now().weekday()


@st.cache_data(ttl=600, show_spinner=False)
def cached_hotspot_prediction():
    """Cache demand hotspot predictions to avoid recomputation on every rerun."""
    return get_hotspot_prediction()


def init_session_state() -> None:
    defaults = {
        "fare": 0.0,
        "duration": 0.0,
        "demand": 0.0,
        "surge": 1.0,
        "surge_label": "Normal",
        "surge_breakdown": {},
        "driver_info": None,
        "report_ready": False,
        "report_path": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


# -----------------------------------------------------
# UI: Header
# -----------------------------------------------------
load_css(CSS_PATH)
init_session_state()

st.markdown(
    """
    <div class="main-title">Smart Taxi Agent</div>
    <h3 style="text-align:center;color:gray;">
        AI Powered Intelligent Taxi Management System
    </h3>
    """,
    unsafe_allow_html=True,
)
st.divider()

# -----------------------------------------------------
# Sidebar: Ride Configuration
# -----------------------------------------------------
st.sidebar.title("Ride Configuration")

vendor_id = st.sidebar.selectbox("Vendor", [1, 2])
vehicle = st.sidebar.selectbox("Vehicle", ["Mini", "Sedan", "SUV"])
passenger_count = st.sidebar.slider("Passengers", 1, 6, 1)
store_flag = st.sidebar.selectbox("Store & Forward", ["N", "Y"])

today = datetime.datetime.now()
pickup_hour = st.sidebar.slider("Pickup Hour", 0, 23, today.hour)
pickup_day = st.sidebar.slider("Pickup Day", 1, 31, today.day)
pickup_month = st.sidebar.slider("Pickup Month", 1, 12, today.month)

# FIX: year is now user-selectable too, not hardcoded to today.year.
# Previously, picking a different month/day still computed weekday using
# the current year, which silently produced a wrong weekday for
# past/future-year trips.
pickup_year = st.sidebar.number_input(
    "Pickup Year", min_value=2020, max_value=2030, value=today.year, step=1
)

pickup_weekday = get_safe_weekday(pickup_year, pickup_month, pickup_day)

is_weekend = get_weekend(pickup_weekday)
is_peak_hour = get_peak_hour(pickup_hour)

st.sidebar.markdown("---")
st.sidebar.subheader("Pickup Location")
pickup_lat = st.sidebar.number_input("Latitude", value=DEFAULT_PICKUP_LAT, format="%.6f")
pickup_lon = st.sidebar.number_input("Longitude", value=DEFAULT_PICKUP_LON, format="%.6f")

st.sidebar.subheader("Drop Location")
drop_lat = st.sidebar.number_input("Drop Latitude", value=DEFAULT_DROP_LAT, format="%.6f")
drop_lon = st.sidebar.number_input("Drop Longitude", value=DEFAULT_DROP_LON, format="%.6f")

# Basic sanity check on locations
same_location = (pickup_lat == drop_lat) and (pickup_lon == drop_lon)
if same_location:
    st.sidebar.warning("Pickup and drop locations are identical.")

st.sidebar.markdown("---")
st.sidebar.subheader("Conditions (for Surge Engine)")
st.sidebar.caption(
    "Wire these to a real weather/traffic API later — using manual "
    "sliders here since no external API is connected yet."
)
weather_severity = st.sidebar.slider("Weather Severity", 0.0, 1.0, 0.0, 0.05)
traffic_level = st.sidebar.slider("Traffic Level", 0.0, 1.0, 0.0, 0.05)

# -----------------------------------------------------
# Distance & Feature Building
# -----------------------------------------------------
try:
    distance_km = calculate_distance(pickup_lat, pickup_lon, drop_lat, drop_lon)

    fare_df = build_fare_features(
        pickup_lat, pickup_lon, drop_lat, drop_lon,
        passenger_count, pickup_hour, pickup_day,
        pickup_month, pickup_weekday, distance_km, pickup_year,
    )

    duration_df = build_duration_features(
        vendor_id, passenger_count, pickup_lon, pickup_lat,
        drop_lon, drop_lat, store_flag, pickup_hour,
        pickup_day, pickup_month, pickup_weekday,
        is_weekend, is_peak_hour, distance_km,
    )

    pickup_zone = predict_pickup_zone(pickup_lat, pickup_lon)
    demand_df = build_demand_features(pickup_zone, pickup_hour, pickup_weekday, pickup_month)

    features_ready = True
except Exception:
    logger.exception("Failed to build features")
    st.error("Something went wrong while preparing ride data. Please check your inputs.")
    features_ready = False
    pickup_zone = "Unknown"

fare = st.session_state.fare
duration = st.session_state.duration
demand = st.session_state.demand
surge = st.session_state.surge

# -----------------------------------------------------
# Prediction Button
# -----------------------------------------------------
if st.sidebar.button("Find Best Taxi", disabled=not features_ready):
    with st.spinner("Running predictions..."):
        try:
            fare = predict_fare(fare_df)
            duration = predict_duration(duration_df)
            demand = predict_demand(demand_df)

            # Dynamic, multi-factor surge instead of a single demand threshold
            surge_result = compute_dynamic_surge(
                SurgeFactors(
                    demand=demand,
                    is_peak_hour=bool(is_peak_hour),
                    is_weekend=bool(is_weekend),
                    weather_severity=weather_severity,
                    traffic_level=traffic_level,
                )
            )
            surge = surge_result["display_surge"]

            # Real nearest-available-driver matching instead of a hardcoded name
            driver_info = find_nearest_driver(pickup_lat, pickup_lon, vehicle_type=vehicle)

            pickup_time = datetime.datetime.now()
            pickup_location = f"{pickup_lat:.6f}, {pickup_lon:.6f}"
            drop_location = f"{drop_lat:.6f}, {drop_lon:.6f}"

            driver_name = driver_info.get("name", "Unknown Driver")
            vehicle_type = vehicle

            # FIX: unique filename per report avoids collisions between
            # concurrent users/sessions on a shared server
            report_filename = f"trip_report_{uuid.uuid4().hex}.pdf"
            report_path = os.path.join(REPORTS_DIR, report_filename)

            generate_trip_report(
                report_path, pickup_time, pickup_location, drop_location,
                fare, duration, demand, surge, driver_name, vehicle_type, distance_km,
            )

            st.session_state.fare = fare
            st.session_state.duration = duration
            st.session_state.demand = demand
            st.session_state.surge = surge
            st.session_state.surge_label = surge_result["label"]
            st.session_state.surge_breakdown = surge_result["breakdown"]
            st.session_state.driver_info = driver_info
            st.session_state.report_ready = True
            st.session_state.report_path = report_path

            st.sidebar.success("Prediction completed successfully.")
        except Exception as e:
            logger.exception("Prediction failed")
            st.sidebar.error(f"Prediction failed: {e}")

if st.session_state.report_ready and st.session_state.report_path:
    if os.path.exists(st.session_state.report_path):
        with open(st.session_state.report_path, "rb") as file:
            st.download_button(
                label="Download Trip Report",
                data=file,
                file_name="Smart_Taxi_Trip_Report.pdf",
                mime="application/pdf",
            )
    else:
        st.warning("Report file is no longer available. Please regenerate it.")
        st.session_state.report_ready = False

# -----------------------------------------------------
# KPI Cards
# -----------------------------------------------------
st.divider()
col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Estimated Fare", f"${fare:.2f}")
with col2:
    st.metric("Duration", f"{duration:.1f} min")
with col3:
    st.metric("Demand", f"{demand:.0f}")
with col4:
    st.metric("Surge", f"{surge:.1f}x", help=st.session_state.get("surge_label", ""))

if st.session_state.get("surge_breakdown"):
    with st.expander("Why this surge? (factor breakdown)"):
        for factor, value in st.session_state.surge_breakdown.items():
            st.write(f"**{factor.replace('_', ' ').title()}:** +{value}")

# -----------------------------------------------------
# Driver & Map Section
# -----------------------------------------------------
driver_col, map_col = st.columns([1, 2])

with driver_col:
    st.subheader("Recommended Driver")

    # FIX: local asset instead of external CDN, with a URL fallback only
    # if the local file is somehow missing
    if os.path.exists(DRIVER_ICON_PATH):
        st.image(DRIVER_ICON_PATH, width=140)
    else:
        st.image(DRIVER_ICON_FALLBACK_URL, width=140)

    driver_info = st.session_state.get("driver_info") or {
        "name": "Not matched yet — click 'Find Best Taxi'",
        "rating": "-",
        "driver_id": "-",
    }
    st.markdown(f"### {driver_info.get('name', 'Unknown')}")
    st.caption(f"Driver ID: {driver_info.get('driver_id', '-')}")
    st.metric("Rating", driver_info.get("rating", "-"))
    st.metric("Vehicle", vehicle)
    st.metric("Distance", f"{distance_km:.2f} km" if features_ready else "N/A")
    st.metric("ETA", f"{max(2, duration / 5):.0f} min")
    st.metric("Pickup Zone", pickup_zone)

with map_col:
    # FIX: renamed from "Live Taxi Tracking" — the driver marker below is
    # an offset from the pickup point, not a real GPS feed. Labeling it
    # accurately avoids overselling the feature. Wire a GPS/telemetry API
    # here to make this genuinely live.
    st.subheader("Simulated Taxi Tracking")
    st.caption("Driver position shown here is simulated, not live GPS.")
    try:
        m = folium.Map(location=[pickup_lat, pickup_lon], zoom_start=13)
        folium.Marker(
            [pickup_lat, pickup_lon], popup="Pickup", icon=folium.Icon(color="red")
        ).add_to(m)
        folium.Marker(
            [drop_lat, drop_lon], popup="Drop", icon=folium.Icon(color="blue")
        ).add_to(m)
        folium.Marker(
            [pickup_lat + 0.01, pickup_lon + 0.01],
            popup="Driver (simulated position)",
            icon=folium.Icon(color="green"),
        ).add_to(m)
        folium.PolyLine(
            [[pickup_lat, pickup_lon], [drop_lat, drop_lon]], color="blue", weight=5
        ).add_to(m)
        st_folium(m, width=900, height=550, key="live_tracking_map")
    except Exception:
        logger.exception("Failed to render live tracking map")
        st.error("Could not render the map. Please check the coordinates.")


    except Exception:
        logger.exception("Failed to render hotspot map")
        st.error("Could not load demand hotspot predictions right now.")

    except Exception as e:
        logger.exception("Failed to render hotspot map")
        st.error(f"Hotspot Error: {e}")

hotspot_df = cached_hotspot_prediction()

st.write(hotspot_df.head())
st.write(hotspot_df.columns)

# -----------------------------------------------------
# Hotspot Map (AI Based)
# -----------------------------------------------------
st.divider()
st.subheader("Demand Hotspot Map (AI Prediction)")
try:
    hotspot_df = cached_hotspot_prediction()
    hotspot_map = create_hotspot_map(hotspot_df)
    st_folium(hotspot_map, width=900, height=550, key="hotspot_map")
except Exception:
    logger.exception("Failed to render hotspot map")
    st.error("Could not load demand hotspot predictions right now.")

# -----------------------------------------------------
# Analytics Dashboard
# -----------------------------------------------------
st.subheader("Analytics Dashboard")

col1, col2 = st.columns(2)

# Demand Gauge
with col1:
    fig_demand = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=demand,
            title={"text": "Demand Level"},
            gauge={
                "axis": {"range": [0, 150]},
                "bar": {"color": "blue"},
                "steps": [
                    {"range": [0, 50], "color": "lightgreen"},
                    {"range": [50, 100], "color": "yellow"},
                    {"range": [100, 150], "color": "red"},
                ],
            },
        )
    )
    st.plotly_chart(fig_demand, use_container_width=True)

# Fare Gauge
with col2:
    fig_fare = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=fare,
            title={"text": "Estimated Fare ($)"},
            gauge={"axis": {"range": [0, 100]}, "bar": {"color": "green"}},
        )
    )
    st.plotly_chart(fig_fare, use_container_width=True)

# 24 Hour Demand Trend — now driven by the actual demand model per hour,
# not a fake linear formula. Falls back gracefully per-hour if the model
# call fails, and clearly labels the chart if any fallback was used.
if features_ready:
    forecast = forecast_24h_demand(
        pickup_zone, pickup_weekday, pickup_month,
        predict_demand_fn=predict_demand,
        build_demand_features_fn=build_demand_features,
    )
    forecast_df = to_dataframe(forecast)

    chart_title = "24 Hour Demand Forecast (AI Model)"
    if not forecast["is_model_based"]:
        chart_title += " — partial fallback used"

    fig_trend = px.line(
        forecast_df,
        x="Hour",
        y="Demand",
        markers=True,
        title=chart_title,
    )
    st.plotly_chart(fig_trend, use_container_width=True)
else:
    st.info("Demand forecast unavailable until ride data is ready.")

# Driver Availability — now pulled from the real driver dataset
availability_summary = get_driver_availability_summary()
driver_data = {
    "Status": list(availability_summary.keys()),
    "Drivers": list(availability_summary.values()),
}
fig_availability = px.pie(
    driver_data, values="Drivers", names="Status", title="Driver Availability"
)
st.plotly_chart(fig_availability, use_container_width=True)
