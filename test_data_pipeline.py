import requests
import os
import json
from dotenv import load_dotenv
import datetime as dt
import ee
import shapely
from data_pipeline import *

load_dotenv()
firms_map_key = str(os.getenv('FIRMS_MAP_KEY'))


def _check_gridded(data, start_date, end_date, columns):
    # One row per (date, cell_id) over the whole grid, no missing values (missing values are not expected in test fetches)
    n_cells = len(load_region_grid())
    n_days = (end_date - start_date).days + 1
    assert not data.empty, "Gridded fetch returned an empty DataFrame."
    assert {'date', 'cell_id', *columns} <= set(data.columns), "Gridded data missing expected columns."
    assert len(data) == n_days * n_cells, f"Expected {n_days * n_cells} rows (days x cells), got {len(data)}."
    assert not data.duplicated(['date', 'cell_id']).any(), "Duplicate (date, cell_id) rows."
    assert data[list(columns)].notna().all().all(), "Gridded data has missing values."


def test_env_secrets():
    assert os.getenv('FIRMS_MAP_KEY'), "FIRMS_MAP_KEY missing from .env."
    assert os.getenv('EE_KEY_JSON'), "EE_KEY_JSON missing from .env."
    assert os.getenv('REGION_NAMES'), "REGION_NAMES missing from .env."
    ee_key = json.loads(os.getenv('EE_KEY_JSON'))
    assert 'client_email' in ee_key and 'project_id' in ee_key and 'private_key' in ee_key, "EE_KEY_JSON missing expected fields."

def test_region_polygon():
    region = load_region_polygon()
    assert len(region) == 1 and region.crs.to_epsg() == 4326, "Region should be one row."
    polygon = region.geometry.iloc[0]
    assert polygon.is_valid and not polygon.is_empty, "Region polygon is invalid or empty."

def test_region_grid():
    grid = load_region_grid()
    polygon = load_region_polygon().geometry.iloc[0]
    assert 100 < len(grid) < 1000, f"Implausible number of grid cells: {len(grid)}."
    assert grid['cell_id'].is_unique, "cell_id is not unique."
    assert shapely.contains_xy(polygon, grid['lon'], grid['lat']).all(), "A cell centre lies outside the region."
    areas = shapely.area(grid.geometry.values)  # in deg^2, fine for an overlap check
    assert abs(shapely.area(grid.geometry.union_all()) - areas.sum()) < 1e-9, "Grid cells overlap."

def test_firms_api_key():
    # The key is in the URL, and requests' error messages include the URL, so they are replaced
    url = "https://firms.modaps.eosdis.nasa.gov/mapserver/mapkey_status/?MAP_KEY=" + firms_map_key
    try:
        status_code = requests.get(url, timeout=60).status_code
    except requests.RequestException as error:
        status_code = f"no response ({type(error).__name__})"
    assert status_code == 200, f"API key is invalid or request failed: {status_code}"

def test_firms_data_fetch():
    # One full request's worth of days, to check the API accepts FIRMS_MAX_DAY_RANGE
    start_date = dt.date(2025, 12, 16)
    end_date = start_date + dt.timedelta(days=FIRMS_MAX_DAY_RANGE - 1)
    data = load_firms_data(start_date, end_date)
    assert not data.empty, "FIRMS data fetch returned an empty DataFrame."
    assert 'latitude' in data.columns and 'longitude' in data.columns and 'acq_date' in data.columns, "FIRMS data missing expected columns."
    assert data['acq_date'].min().date() == start_date and data['acq_date'].max().date() == end_date, "FIRMS data doesn't span the full day range."
    grid = load_region_grid()
    assert data['cell_id'].isin(grid['cell_id']).all(), "FIRMS detection without a grid cell."
    cells = grid.geometry.union_all()
    assert shapely.intersects_xy(cells, data['longitude'], data['latitude']).all(), "FIRMS detection outside the grid."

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
    assert (data['burned_km2'] >= 0).all(), "Negative burned area."

def test_temperature_data_fetch():
    start_date = dt.date(2025, 12, 24)
    end_date = dt.date(2025, 12, 25)
    data = load_temperature_data(start_date, end_date)
    _check_gridded(data, start_date, end_date, ['t2m_c', 't2m_min_c', 't2m_max_c'])
    assert (data['t2m_min_c'] <= data['t2m_c']).all() and (data['t2m_c'] <= data['t2m_max_c']).all(), "Temperature min / mean / max out of order."

def test_rainfall_data_fetch():
    start_date = dt.date(2025, 12, 24)
    end_date = dt.date(2025, 12, 25)
    data = load_rainfall_data(start_date, end_date)
    _check_gridded(data, start_date, end_date, ['rain_mm'])
    assert (data['rain_mm'] >= 0).all(), "Negative rainfall."

def test_wind_data_fetch():
    start_date = dt.date(2025, 12, 24)
    end_date = dt.date(2025, 12, 25)
    data = load_wind_data(start_date, end_date)
    _check_gridded(data, start_date, end_date, ['u10m_ms', 'v10m_ms', 'speed_ms'])

def test_humidity_data_fetch():
    start_date = dt.date(2025, 12, 24)
    end_date = dt.date(2025, 12, 25)
    data = load_humidity_data(start_date, end_date)
    _check_gridded(data, start_date, end_date, ['qv2m_kgkg', 'rh_pct'])

def test_weather_month_fetch():
    # A month in one go: reducing each day separately used to fail with 'Too many concurrent aggregations'
    start_date = dt.date(2019, 12, 1)
    end_date = dt.date(2019, 12, 31)
    _check_gridded(load_temperature_data(start_date, end_date), start_date, end_date, ['t2m_c'])
    _check_gridded(load_rainfall_data(start_date, end_date), start_date, end_date, ['rain_mm'])

def test_rainfall_single_day_fetch():
    # edge case test: One day of a one-band dataset is a one-band stack.
    day = dt.date(2019, 12, 31)
    _check_gridded(load_rainfall_data(day, day), day, day, ['rain_mm'])


# download_year

def test_download_year(tmp_path):
    import pandas as pd
    n_cells = len(load_region_grid())
    failed = download_year(2019, ['temperature', 'rainfall', 'burned_area'], tmp_path)
    assert failed == [], f"Datasets failed: {failed}"
    weather = pd.read_parquet(tmp_path / 'weather_2019.parquet')
    _check_gridded(weather, dt.date(2019, 1, 1), dt.date(2019, 12, 31), ['t2m_c', 'rain_mm'])
    assert len(pd.read_csv(tmp_path / 'burned_area.csv')) == 12, "Expected 12 months of burned area."

    # Redoing one dataset adds its columns to the year's weather file, keeping the others
    assert download_year(2019, ['wind'], tmp_path) == []
    weather = pd.read_parquet(tmp_path / 'weather_2019.parquet')
    _check_gridded(weather, dt.date(2019, 1, 1), dt.date(2019, 12, 31), ['t2m_c', 'rain_mm', 'speed_ms'])

    # Redoing burned area doesn't add months that are already there
    assert download_year(2019, ['burned_area'], tmp_path) == []
    assert len(pd.read_csv(tmp_path / 'burned_area.csv')) == 12, "Burned area months duplicated."

def test_save_burned_area_adds_only_new_months(tmp_path):
    import pandas as pd
    import data_pipeline as dp
    path = tmp_path / 'burned_area.csv'
    dp._save_burned_area(pd.DataFrame({'date': pd.to_datetime(['2019-01-01', '2019-02-01']), 'burned_km2': [1.0, 2.0]}), path)
    dp._save_burned_area(pd.DataFrame({'date': pd.to_datetime(['2019-02-01', '2019-03-01']), 'burned_km2': [99.0, 3.0]}), path)
    saved = pd.read_csv(path)
    assert list(saved['date']) == ['2019-01-01', '2019-02-01', '2019-03-01'], "Months missing, duplicated or unsorted."
    assert list(saved['burned_km2']) == [1.0, 2.0, 3.0], "An existing month was overwritten."

def test_download_year_firms(tmp_path):
    import pandas as pd
    assert download_year(2019, ['firms'], tmp_path) == []
    fires = pd.read_parquet(tmp_path / 'firms_2019.parquet')
    assert (fires['acq_date'].dt.year == 2019).all() and (fires['source'] == 'MODIS_SP').all(), "Wrong FIRMS data."

def test_download_year_failure_is_reported(tmp_path, monkeypatch, capsys):
    import data_pipeline as dp
    def broken(*args, **kwargs):
        raise RuntimeError("simulated failure")
    monkeypatch.setitem(dp.WEATHER_DATASETS, 'temperature', broken)
    failed = download_year(2019, ['temperature', 'burned_area'], tmp_path)
    assert failed == ['temperature'], f"Expected only temperature to fail, got {failed}"
    output = capsys.readouterr()
    assert 'ERROR: 2019 temperature failed' in output.err, "Failure not reported on stderr."
    assert '2019 temperature: FAILED' in output.out, "Failure not marked in stdout."
    assert (tmp_path / 'burned_area.csv').exists(), "The other dataset wasn't saved."
