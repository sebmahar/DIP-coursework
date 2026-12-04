import pandas as pd
import geopandas as gpd
import numpy as np
import shapely
import datetime as dt
import functools
import sys
import time
import io
import requests
import os
from pathlib import Path
from dotenv import load_dotenv
import json
import ee


load_dotenv(Path(__file__).parent / '.env')  # explicit path, so it works wherever the script is run from (e.g. Slurm)

DATA_DIR = Path(__file__).parent / 'data'

# Earth Engine credentials (used by everything except FIRMS)

EE_KEY = os.environ["EE_KEY_JSON"]
EE_EMAIL = json.loads(EE_KEY)["client_email"]
EE_PROJECT = json.loads(EE_KEY)["project_id"]
EE_CREDS = ee.ServiceAccountCredentials(EE_EMAIL, key_data=EE_KEY)


def _ee_init():
    ee.Initialize(EE_CREDS, project=EE_PROJECT)


# Region polygon from .env (for generalisation).
# REGION_NAMES are Natural Earth admin-1 'name' values (';'-separated, unioned together),
# REGION_COUNTRY is the Natural Earth 'admin' (country) they belong to.
# For NSW, the ACT is included, and Lord Howe Island is left out.

REGION_NAMES = [name.strip() for name in os.environ["REGION_NAMES"].split(';') if name.strip()]
REGION_COUNTRY = os.getenv("REGION_COUNTRY")

NATURAL_EARTH_URL = 'https://naciscdn.org/naturalearth/10m/cultural/ne_10m_admin_1_states_provinces.zip'
NATURAL_EARTH_FILE = DATA_DIR / 'natural_earth' / 'ne_10m_admin_1_states_provinces.zip'

EE_SIMPLIFY_DEG = 0.005  # ~500 m, keeps the polygon sent to Earth Engine small. Raw is ~10m.


@functools.cache # Avoid repeated API calls / compute.
def _region_polygon():
    if not NATURAL_EARTH_FILE.exists():
        NATURAL_EARTH_FILE.parent.mkdir(parents=True, exist_ok=True)
        response = requests.get(NATURAL_EARTH_URL, timeout=120)
        response.raise_for_status()
        NATURAL_EARTH_FILE.write_bytes(response.content)

    states = gpd.read_file(NATURAL_EARTH_FILE)
    if REGION_COUNTRY:
        states = states[states['admin'] == REGION_COUNTRY]
    chosen = states[states['name'].isin(REGION_NAMES)]

    missing = set(REGION_NAMES) - set(chosen['name'])
    if missing:
        raise ValueError(f"Region names not found in Natural Earth: {sorted(missing)}")
    if len(chosen) != len(REGION_NAMES):
        raise ValueError("Region names are ambiguous, set REGION_COUNTRY in .env.")

    return gpd.GeoDataFrame({'name': [' + '.join(REGION_NAMES)]}, geometry=[chosen.union_all()], crs=states.crs)


def load_region_polygon(): # Copy so the cached one can't get modified.
    return _region_polygon().copy()


def _region_to_ee():
    # Simplified region polygon as an Earth Engine geometry (planar, so edges follow lat / lon lines)
    polygon = _region_polygon().geometry.iloc[0].simplify(EE_SIMPLIFY_DEG, preserve_topology=True)
    return ee.Geometry(polygon.__geo_interface__, 'EPSG:4326', False)


# Grid: MERRA-2's own pixels (0.625 deg lon x 0.5 deg lat, ~55-60 km), so temperature, wind and humidity
# need no resampling. Only cells whose centre lies inside the region are kept.

MERRA2_COLLECTION = 'NASA/GSFC/MERRA/slv/2'  # Hourly ~50km MERRA-2 single-level diagnostics
IMERG_COLLECTION = 'NASA/GPM_L3/IMERG_V07'  # Half-hourly 10km precipitation


@functools.cache
def _projection(collection: str, band: str):
    # Transforms satellite pixel coordinates to lat/lon. From earth engine docs.
    _ee_init()
    return ee.ImageCollection(collection).first().select(band).projection().getInfo()


@functools.cache # again the grid doesn't change.
def _region_grid():
    x_scale, _, x0, _, y_scale, y0 = _projection(MERRA2_COLLECTION, 'T2M')['transform']
    polygon = _region_polygon().geometry.iloc[0]
    west, south, east, north = polygon.bounds

    # Pixel column / row indices that cover the region's bounding box
    cols = np.arange(*sorted([np.floor((west - x0) / x_scale), np.ceil((east - x0) / x_scale)]))
    rows = np.arange(*sorted([np.floor((south - y0) / y_scale), np.ceil((north - y0) / y_scale)]))
    col, row = (a.ravel() for a in np.meshgrid(cols, rows))

    lon_a, lat_a = x0 + col * x_scale, y0 + row * y_scale
    lon_b, lat_b = lon_a + x_scale, lat_a + y_scale
    lon, lat = (lon_a + lon_b) / 2, (lat_a + lat_b) / 2

    inside = shapely.contains_xy(polygon, lon, lat)
    cells = shapely.box(np.minimum(lon_a, lon_b), np.minimum(lat_a, lat_b),
                        np.maximum(lon_a, lon_b), np.maximum(lat_a, lat_b))

    grid = gpd.GeoDataFrame({'lat': lat[inside], 'lon': lon[inside]}, geometry=cells[inside], crs='EPSG:4326')
    grid = grid.sort_values(['lat', 'lon'], ascending=[False, True], ignore_index=True)  # north-west first
    grid.insert(0, 'cell_id', grid.index)
    return grid


def load_region_grid():
    # GeoDataFrame of grid cells: cell_id, centre lat / lon, and the cell polygon
    return _region_grid().copy()


def _grid_to_ee(grid):
    # Grid cells as an Earth Engine FeatureCollection (planar rectangles, so they match the pixel edges)
    return ee.FeatureCollection([
        ee.Feature(ee.Geometry.Rectangle(list(cell.bounds), 'EPSG:4326', False), {'cell_id': int(cell_id)})
        for cell_id, cell in zip(grid['cell_id'], grid.geometry)])


def _reduce_daily_to_grid(daily_image, start_date: dt.date, end_date: dt.date, grid, projection):
    # Builds one image per day with daily_image(day), takes the mean of each band in every grid cell
    # (on the source's own pixel grid, so MERRA-2 cells are exactly one pixel), and returns a long
    # DataFrame with one row per (date, cell_id).
    # The days are stacked as bands of ONE image ('<index>_<YYYYMMDD>_<band>') and reduced once: reducing each
    # day separately runs one aggregation per day, and Earth Engine rejects that ('Too many concurrent
    # aggregations') for anything over a few days. A year is ~7 s this way.
    if grid is None:
        grid = _region_grid()
    _ee_init()
    cells = _grid_to_ee(grid)
    start = ee.Date(str(start_date))
    n_days = (end_date - start_date).days + 1

    def day_bands(day_offset):
        day = start.advance(day_offset, 'day')
        image = daily_image(day)
        return image.rename(image.bandNames().map(lambda band: day.format('YYYYMMdd').cat('_').cat(band)))

    stack = ee.ImageCollection(ee.List.sequence(0, n_days - 1).map(day_bands)).toBands()
    reduced = stack.reduceRegions(collection=cells, reducer=ee.Reducer.mean().forEachBand(stack),
                                  crs=projection['crs'], crsTransform=projection['transform'])
    wide = ee.data.computeFeatures({'expression': reduced.map(lambda f: f.setGeometry(None)),
                                    'fileFormat': 'PANDAS_DATAFRAME'})
    wide = wide.drop(columns=['geo'], errors='ignore')
    if wide.empty or len(wide.columns) == 1:  # only cell_id: no data at all in the range
        return pd.DataFrame()

    long = wide.melt(id_vars='cell_id', var_name='key', value_name='value')
    key = long['key'].str.split('_', n=2, expand=True)  # band names can contain '_', so split twice only
    long['date'], long['band'] = pd.to_datetime(key[1], format='%Y%m%d'), key[2]
    df = long.pivot(index=['date', 'cell_id'], columns='band', values='value')

    # Every (date, cell) row, even for days with no data (left as NaN)
    dates = pd.date_range(start_date, end_date, freq='D')
    df = df.reindex(pd.MultiIndex.from_product([dates, grid['cell_id'].astype(int)], names=['date', 'cell_id']))
    df.columns.name = None
    return df.reset_index()


# FIRMS wildfire data

firms_api_url = 'https://firms.modaps.eosdis.nasa.gov/api'
firms_map_key = os.getenv('FIRMS_MAP_KEY')

FIRMS_SOURCES = [
 'MODIS_SP', 'VIIRS_SNPP_SP', 'VIIRS_NOAA20_SP', 'VIIRS_NOAA21_SP'
] # Relevant sources for Australia. Each also has a NRT (near real-time) version, could be used later.

FIRMS_MAX_DAY_RANGE = 5  # API limit on days per request (it rejects more with 'Expects [1..5]')
# The map key has a limit of 5000 'transactions' per 10 minutes, which I keep hitting, so adding a delay.
FIRMS_PAUSE_S = 1.5


def _redact_key(text: str):
    # Hide the FIRMS map key in any text that might be shown (it's part of every request URL)
    return text.replace(firms_map_key, '<FIRMS_MAP_KEY>') if firms_map_key else text


def _fetch_firms_chunk(source: str, bbox: tuple, day_range: int, date: dt.date):
    # requests' own error messages include the URL, which contains the map key, so they are replaced
    # with messages that don't ('from None' also hides the original exception in tracebacks)
    area = ','.join(str(c) for c in bbox)
    url = f"{firms_api_url}/area/csv/{firms_map_key}/{source}/{area}/{day_range}/{date:%Y-%m-%d}"
    request = f"{source}, {day_range} day(s) from {date:%Y-%m-%d}"
    try:
        response = requests.get(url, timeout=60)
    except requests.RequestException as error:
        raise ConnectionError(f"FIRMS request failed ({request}): {_redact_key(str(error))}") from None
    if not response.ok:
        raise requests.HTTPError(f"FIRMS returned {response.status_code} ({request}): "
                                 f"{_redact_key(response.text.strip())}", response=response)
    text = response.text

    return pd.read_csv(io.StringIO(text))


def _assign_cells(df, grid):
    # Keeps only fire detections inside the union of the grid cells, and adds the cell_id each one falls in.
    # 'intersects' keeps points sitting exactly on a cell edge; those match both cells, so keep the first.
    points = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df['longitude'], df['latitude']), crs='EPSG:4326')
    joined = gpd.sjoin(points, grid[['cell_id', 'geometry']], how='inner', predicate='intersects')
    joined = joined[~joined.index.duplicated(keep='first')].sort_index()
    return pd.DataFrame(joined.drop(columns=['geometry', 'index_right']))


def load_firms_data(start_date: dt.date, end_date: dt.date, source='all', grid=None):
    # Fire detections inside the grid (default: the region grid), with the cell_id of each
    if grid is None:
        grid = _region_grid()

    if source == 'all':
        sources = FIRMS_SOURCES
    elif isinstance(source, str): # single source
        sources = [source]
    else:
        raise ValueError("Invalid FIRMS source!")

    bbox = tuple(round(float(c), 4) for c in grid.total_bounds)  # API takes a box, the grid mask is applied after

    frames = []
    for src in sources:
        # Split the date range into chunks of at most FIRMS_MAX_DAY_RANGE days
        chunk_start = start_date
        while chunk_start <= end_date:
            day_range = min(FIRMS_MAX_DAY_RANGE, (end_date - chunk_start).days + 1)
            chunk = _fetch_firms_chunk(src, bbox, day_range, chunk_start)
            time.sleep(FIRMS_PAUSE_S)
            if not chunk.empty:
                chunk['source'] = src
                frames.append(chunk)
            chunk_start += dt.timedelta(days=day_range)

    if not frames:
        return pd.DataFrame()

    df = pd.concat(frames, ignore_index=True)
    df['acq_date'] = pd.to_datetime(df['acq_date'])
    return _assign_cells(df, grid)

# Next, Google earth engine burned area data.

BURNED_AREA_COLLECTION = 'MODIS/061/MCD64A1'  # Monthly 500m MODIS burned area


def _burned_area(image, region):
    # Total burned area (km^2) within the region for a monthly ee image
    area = image.gt(0).multiply(ee.Image.pixelArea()).divide(1e6)
    total = area.reduceRegion(ee.Reducer.sum(), region, scale=500, maxPixels=1e10)
    return ee.Feature(None, {'date': image.date().format('YYYY-MM-dd'), 'burned_km2': total.get('BurnDate')})


def load_burned_area_data(start_date: dt.date, end_date: dt.date):
    # Monthly burned area (km^2) inside the region polygon
    _ee_init()
    region = _region_to_ee()

    collection = (ee.ImageCollection(BURNED_AREA_COLLECTION)
                  .filterDate(str(start_date), str(end_date + dt.timedelta(days=1)))
                  .select('BurnDate'))

    features = ee.FeatureCollection(collection.map(lambda image: _burned_area(image, region))).getInfo()['features']
    if not features:
        return pd.DataFrame()

    df = pd.DataFrame([f['properties'] for f in features])
    df['date'] = pd.to_datetime(df['date'])
    return df

# Weather data, all daily per grid cell.
# NOTE: days are UTC days. This needs sorting out before matching weather to fires by date.

# First, MERRA-2 air temperature data (via Google Earth Engine)
# I'm using this instead of GLDAS because I think air temperature is far more relevant than surface.


def _daily_temperature(day):
    # Mean, min and max 2m air temperature (K) for one day (min / max are hourly, per pixel)
    return (ee.ImageCollection(MERRA2_COLLECTION)
            .filterDate(day, day.advance(1, 'day'))
            .select('T2M')
            .reduce(ee.Reducer.mean().combine(ee.Reducer.minMax(), sharedInputs=True)))


def load_temperature_data(start_date: dt.date, end_date: dt.date, grid=None):
    df = _reduce_daily_to_grid(_daily_temperature, start_date, end_date, grid, _projection(MERRA2_COLLECTION, 'T2M'))
    if df.empty:
        return df

    df = df.rename(columns={'T2M_mean': 't2m_k', 'T2M_min': 't2m_min_k', 'T2M_max': 't2m_max_k'})
    df['t2m_c'] = df['t2m_k'] - 273.15
    df['t2m_min_c'] = df['t2m_min_k'] - 273.15
    df['t2m_max_c'] = df['t2m_max_k'] - 273.15
    return df[['date', 'cell_id', 't2m_k', 't2m_min_k', 't2m_max_k', 't2m_c', 't2m_min_c', 't2m_max_c']]


# Next, IMERG rainfall data (also via google earth engine). The 10 km pixels are area-averaged into each cell.


def _daily_rainfall(day):
    # Rainfall (mm) for one day
    return (ee.ImageCollection(IMERG_COLLECTION)
            .filterDate(day, day.advance(1, 'day'))
            .select('precipitation')
            .mean()
            .multiply(24))  # mm/hr to daily total (mm)


def load_rainfall_data(start_date: dt.date, end_date: dt.date, grid=None):
    df = _reduce_daily_to_grid(_daily_rainfall, start_date, end_date, grid,
                               _projection(IMERG_COLLECTION, 'precipitation'))
    return df.rename(columns={'precipitation': 'rain_mm'})

# Next, MERRA-2 wind data (same collection as temperature, kept separate for consistency)


def _wind_speed(image):
    # Hourly 10m wind speed (m/s) from the components, kept alongside them
    speed = image.expression('sqrt(u**2 + v**2)', {'u': image.select('U10M'), 'v': image.select('V10M')}).rename('speed')
    return image.select(['U10M', 'V10M']).addBands(speed)


def _daily_wind(day):
    # Mean 10m eastward (U) and northward (V) wind components and speed (m/s) for one day
    # Speed is built hourly then averaged (averaging components first would cancel out changes in direction)
    return (ee.ImageCollection(MERRA2_COLLECTION)
            .filterDate(day, day.advance(1, 'day'))
            .map(_wind_speed)
            .mean())


def load_wind_data(start_date: dt.date, end_date: dt.date, grid=None):
    df = _reduce_daily_to_grid(_daily_wind, start_date, end_date, grid, _projection(MERRA2_COLLECTION, 'U10M'))
    return df.rename(columns={'U10M': 'u10m_ms', 'V10M': 'v10m_ms', 'speed': 'speed_ms'})


# Next, MERRA-2 humidity data (same collection again). Only specific humidity is provided,
# so relative humidity is derived hourly from it... I think both might be useful.

# I'm using this instead of GLDAS because I think air humidity is far more relevant than soil moisture,
# and because the model is the same for the whole dataset.


def _relative_humidity(image):
    # Hourly 2m height relative humidity (%) from specific humidity (kg/kg), air temperature (K) and surface pressure (Pa)
    # Vapour pressure e = q*p / (0.622 + 0.378*q), saturation vapour pressure from the 'Bolton' formula.
    rh = image.expression(
        '100 * (q * p / (0.622 + 0.378 * q)) / (611.2 * exp(17.67 * (t - 273.15) / (t - 29.65)))',
        {'q': image.select('QV2M'), 't': image.select('T2M'), 'p': image.select('PS')}).rename('rh')
    return image.select('QV2M').addBands(rh)


def _daily_humidity(day):
    # Mean 2m specific and relative humidity for one day
    return (ee.ImageCollection(MERRA2_COLLECTION)
            .filterDate(day, day.advance(1, 'day'))
            .map(_relative_humidity)
            .mean())


def load_humidity_data(start_date: dt.date, end_date: dt.date, grid=None):
    df = _reduce_daily_to_grid(_daily_humidity, start_date, end_date, grid, _projection(MERRA2_COLLECTION, 'QV2M'))
    return df.rename(columns={'QV2M': 'qv2m_kgkg', 'rh': 'rh_pct'})


# Downloading training data, one year at a time. Each dataset is fetched separately: if one fails, the error
# is printed to stderr and the rest are still saved, so a failed one can be rerun on its own later.
#   weather_<year>.parquet   temperature, rainfall, wind and humidity, one row per (date, cell_id)
#   firms_<year>.parquet     fire detections (MODIS only by default), with the cell_id of each
#   burned_area.csv          monthly burned area (km^2) for the region polygon, every year in one file

TRAINING_DIR = DATA_DIR / 'training'
WEATHER_DATASETS = {'temperature': load_temperature_data, 'rainfall': load_rainfall_data,
                    'wind': load_wind_data, 'humidity': load_humidity_data}
DATASETS = [*WEATHER_DATASETS, 'firms', 'burned_area']


def _save_weather(df, path: Path):
    # Adds these columns to the year's weather file (replacing any with the same name), so one dataset can be redone
    if path.exists():
        old = pd.read_parquet(path)
        old = old.drop(columns=[c for c in df.columns if c not in ('date', 'cell_id')], errors='ignore')
        df = old.merge(df, on=['date', 'cell_id'], how='outer')
    df.to_parquet(path, index=False)


def _save_burned_area(df, path: Path):
    # One CSV for all years: only months not already in the file are added
    if path.exists():
        old = pd.read_csv(path, parse_dates=['date'])
        df = pd.concat([old, df[~df['date'].isin(old['date'])]])
    df.sort_values('date')[['date', 'burned_km2']].to_csv(path, index=False)


def download_year(year: int, datasets='all', out_dir=TRAINING_DIR, firms_source='MODIS_SP'):
    # Downloads one year of each dataset (default: all of them) into out_dir. Returns the datasets that failed.
    datasets = DATASETS if datasets == 'all' else list(datasets)
    unknown = set(datasets) - set(DATASETS)
    if unknown:
        raise ValueError(f"Unknown datasets: {sorted(unknown)}, choose from {DATASETS}")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    start_date, end_date = dt.date(year, 1, 1), dt.date(year, 12, 31)

    failed = []
    for dataset in datasets:
        print(f"{year} {dataset}: downloading...", flush=True)
        started = time.time()
        try:
            if dataset in WEATHER_DATASETS:
                df = WEATHER_DATASETS[dataset](start_date, end_date)
            elif dataset == 'firms':
                df = load_firms_data(start_date, end_date, source=firms_source)
            else:
                df = load_burned_area_data(start_date, end_date)
            if df.empty:
                raise ValueError("no data returned")

            if dataset in WEATHER_DATASETS:
                _save_weather(df, out_dir / f'weather_{year}.parquet')
            elif dataset == 'firms':
                df.to_parquet(out_dir / f'firms_{year}.parquet', index=False)
            else:
                _save_burned_area(df, out_dir / 'burned_area.csv')
            print(f"{year} {dataset}: {len(df)} rows in {time.time() - started:.0f} s", flush=True)
        except Exception as error:
            print(f"{year} {dataset}: FAILED after {time.time() - started:.0f} s (error in stderr)", flush=True)
            print(f"ERROR: {year} {dataset} failed: {type(error).__name__}: {_redact_key(str(error))}",
                  file=sys.stderr, flush=True)
            failed.append(dataset)
    return failed
