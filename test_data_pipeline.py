import requests
import os
import json
from dotenv import load_dotenv
import datetime as dt
import ee
from data_pipeline import *

load_dotenv()
firms_map_key = str(os.getenv('FIRMS_MAP_KEY'))

def test_env_secrets():
    assert os.getenv('FIRMS_MAP_KEY'), "FIRMS_MAP_KEY missing from .env."
    assert os.getenv('EE_KEY_JSON'), "EE_KEY_JSON missing from .env."
    ee_key = json.loads(os.getenv('EE_KEY_JSON'))
    assert 'client_email' in ee_key and 'project_id' in ee_key and 'private_key' in ee_key, "EE_KEY_JSON missing expected fields."

def test_firms_api_key():
    url = "https://firms.modaps.eosdis.nasa.gov/mapserver/mapkey_status/?MAP_KEY=" + firms_map_key
    response = requests.get(url)
    assert response.status_code == 200, "API key is invalid or request failed."

def test_firms_data_fetch():
    start_date = dt.date(2025, 12, 24)
    end_date = dt.date(2025, 12, 25)
    data = load_firms_data(start_date, end_date)
    assert not data.empty, "FIRMS data fetch returned an empty DataFrame."
    assert 'latitude' in data.columns and 'longitude' in data.columns and 'acq_date' in data.columns, "FIRMS data missing expected columns."

def test_ee_initialization():
    try:
        ee.Initialize(EE_CREDS, project=EE_PROJECT)
    except Exception as e:
        assert False, f"Earth Engine initialization failed: {e}"

def test_burned_area_data_fetch():
    start_date = dt.date(2025, 10, 1)
    end_date = dt.date(2025, 12, 31)
    data = load_burned_area_data(start_date, end_date)
    assert not data.empty, "Burned area data fetch returned an empty DataFrame."
    assert 'date' in data.columns and 'burned_km2' in data.columns, "Burned area data missing expected columns."

def test_temperature_data_fetch():
    start_date = dt.date(2025, 12, 24)
    end_date = dt.date(2025, 12, 25)
    data = load_temperature_data(start_date, end_date)
    assert not data.empty, "Temperature data fetch returned an empty DataFrame."
    assert 'date' in data.columns and 't2m_c' in data.columns and 't2m_min_c' in data.columns and 't2m_max_c' in data.columns, "Temperature data missing expected columns."

def test_rainfall_data_fetch():
    start_date = dt.date(2025, 12, 24)
    end_date = dt.date(2025, 12, 25)
    data = load_rainfall_data(start_date, end_date)
    assert not data.empty, "Rainfall data fetch returned an empty DataFrame."
    assert 'date' in data.columns and 'rain_mm' in data.columns, "Rainfall data missing expected columns."

def test_wind_data_fetch():
    start_date = dt.date(2025, 12, 24)
    end_date = dt.date(2025, 12, 25)
    data = load_wind_data(start_date, end_date)
    assert not data.empty, "Wind data fetch returned an empty DataFrame."
    assert 'date' in data.columns and 'u10m_ms' in data.columns and 'v10m_ms' in data.columns and 'speed_ms' in data.columns, "Wind data missing expected columns."

def test_humidity_data_fetch():
    start_date = dt.date(2025, 12, 24)
    end_date = dt.date(2025, 12, 25)
    data = load_humidity_data(start_date, end_date)
    assert not data.empty, "Humidity data fetch returned an empty DataFrame."
    assert 'date' in data.columns and 'rh_pct' in data.columns, "Humidity data missing expected columns."
