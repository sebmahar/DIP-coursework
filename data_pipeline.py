import pandas as pd
import geopandas as gpd
import numpy as np
import datetime as dt
import io
import requests
import os
from dotenv import load_dotenv
import json
import ee


load_dotenv()

# FIRMS wildfire data first

firms_api_url = 'https://firms.modaps.eosdis.nasa.gov/api'
firms_map_key = os.getenv('FIRMS_MAP_KEY')

FIRMS_SOURCES = [
 'MODIS_SP', 'VIIRS_SNPP_SP', 'VIIRS_NOAA20_SP', 'VIIRS_NOAA21_SP'
] # Relevant sources for Australia. Each also has a NRT (near real-time) version, could be used later.

FIRMS_MAX_DAY_RANGE = 5  # API limit on days per request

# New South Wales bounding box (overruns - need polygon test later)
NSW_BBOX = (140.99, -37.51, 153.64, -28.15)


def _fetch_firms_chunk(source: str, bbox: tuple, day_range: int, date: dt.date):
    area = ','.join(str(c) for c in bbox)
    url = f"{firms_api_url}/area/csv/{firms_map_key}/{source}/{area}/{day_range}/{date:%Y-%m-%d}"
    response = requests.get(url, timeout=60)
    response.raise_for_status()
    text = response.text

    return pd.read_csv(io.StringIO(text))


def load_firms_data(start_date: dt.date, end_date: dt.date, source='all', bbox=NSW_BBOX):

    if source == 'all':
        sources = FIRMS_SOURCES
    elif isinstance(source, str):
        sources = [source]
    else:
        raise ValueError("Invalid FIRMS source!")

    frames = []
    for src in sources:
        # Split the date range into chunks of at most FIRMS_MAX_DAY_RANGE days
        chunk_start = start_date
        while chunk_start <= end_date:
            day_range = min(FIRMS_MAX_DAY_RANGE, (end_date - chunk_start).days + 1)
            chunk = _fetch_firms_chunk(src, bbox, day_range, chunk_start)
            if not chunk.empty:
                chunk['source'] = src
                frames.append(chunk)
            chunk_start += dt.timedelta(days=day_range)

    if not frames:
        return pd.DataFrame()

    df = pd.concat(frames, ignore_index=True)
    df['acq_date'] = pd.to_datetime(df['acq_date'])
    return df

# Next, Google earth engine burned area data.

EE_KEY = os.environ["EE_KEY_JSON"]
EE_EMAIL = json.loads(EE_KEY)["client_email"]
EE_PROJECT = json.loads(EE_KEY)["project_id"]
EE_CREDS = ee.ServiceAccountCredentials(EE_EMAIL, key_data=EE_KEY)

BURNED_AREA_COLLECTION = 'MODIS/061/MCD64A1'  # Monthly 500m MODIS burned area


def _burned_area(image, region):
    # Total burned area (km^2) within the region for a monthly image
    area = image.gt(0).multiply(ee.Image.pixelArea()).divide(1e6)
    total = area.reduceRegion(ee.Reducer.sum(), region, scale=500, maxPixels=1e10)
    return ee.Feature(None, {'date': image.date().format('YYYY-MM-dd'), 'burned_km2': total.get('BurnDate')})


def load_burned_area_data(start_date: dt.date, end_date: dt.date, bbox=NSW_BBOX):
    ee.Initialize(EE_CREDS, project=EE_PROJECT)
    region = ee.Geometry.Rectangle(list(bbox))

    collection = (ee.ImageCollection(BURNED_AREA_COLLECTION)
                  .filterDate(str(start_date), str(end_date + dt.timedelta(days=1)))
                  .select('BurnDate'))

    features = ee.FeatureCollection(collection.map(lambda image: _burned_area(image, region))).getInfo()['features']
    if not features:
        return pd.DataFrame()

    df = pd.DataFrame([f['properties'] for f in features])
    df['date'] = pd.to_datetime(df['date'])
    return df

# Next, MERRA-2 air temperature data (also via Google Earth Engine)
# I'm using this instead of GLDAS because I think air temperature is far more relevant than surface.

MERRA2_COLLECTION = 'NASA/GSFC/MERRA/slv/2'  # Hourly ~50km MERRA-2 single-level diagnostics


def _daily_mean_temperature(day_offset, start, region):
    # Mean, min and max 2m air temperature (K) for one day (min / max are hourly, per pixel), averaged over the region
    day = start.advance(day_offset, 'day')
    image = (ee.ImageCollection(MERRA2_COLLECTION)
             .filterDate(day, day.advance(1, 'day'))
             .select('T2M')
             .reduce(ee.Reducer.mean().combine(ee.Reducer.minMax(), sharedInputs=True)))
    mean = image.reduceRegion(ee.Reducer.mean(), region, scale=50000)
    return ee.Feature(None, {'date': day.format('YYYY-MM-dd'), 't2m_k': mean.get('T2M_mean'),
                             't2m_min_k': mean.get('T2M_min'), 't2m_max_k': mean.get('T2M_max')})


def load_temperature_data(start_date: dt.date, end_date: dt.date, bbox=NSW_BBOX):
    ee.Initialize(EE_CREDS, project=EE_PROJECT)
    region = ee.Geometry.Rectangle(list(bbox))
    start = ee.Date(str(start_date))
    n_days = (end_date - start_date).days + 1

    days = ee.List.sequence(0, n_days - 1)
    features = ee.FeatureCollection(days.map(lambda d: _daily_mean_temperature(d, start, region))).getInfo()['features']
    if not features:
        return pd.DataFrame()

    df = pd.DataFrame([f['properties'] for f in features])
    df['date'] = pd.to_datetime(df['date'])
    df['t2m_c'] = df['t2m_k'] - 273.15
    df['t2m_min_c'] = df['t2m_min_k'] - 273.15
    df['t2m_max_c'] = df['t2m_max_k'] - 273.15
    return df


# Next, IMERG rainfall data (also via google earth engine)

IMERG_COLLECTION = 'NASA/GPM_L3/IMERG_V07'  # Half-hourly 10km precipitation


def _daily_rainfall(day_offset, start, region):
    # Mean rainfall (mm/day) over the region for one day
    day = start.advance(day_offset, 'day')
    image = (ee.ImageCollection(IMERG_COLLECTION)
             .filterDate(day, day.advance(1, 'day'))
             .select('precipitation')
             .mean()
             .multiply(24))  # mm/hr to daily total (mm)
    mean = image.reduceRegion(ee.Reducer.mean(), region, scale=10000)
    return ee.Feature(None, {'date': day.format('YYYY-MM-dd'), 'rain_mm': mean.get('precipitation')})


def load_rainfall_data(start_date: dt.date, end_date: dt.date, bbox=NSW_BBOX):
    ee.Initialize(EE_CREDS, project=EE_PROJECT)
    region = ee.Geometry.Rectangle(list(bbox))
    start = ee.Date(str(start_date))
    n_days = (end_date - start_date).days + 1

    days = ee.List.sequence(0, n_days - 1)
    features = ee.FeatureCollection(days.map(lambda d: _daily_rainfall(d, start, region))).getInfo()['features']
    if not features:
        return pd.DataFrame()

    df = pd.DataFrame([f['properties'] for f in features])
    df['date'] = pd.to_datetime(df['date'])
    return df

# Next, MERRA-2 wind data (same collection as temperature, kept separate for consistency)


def _wind_speed(image):
    # Hourly 10m wind speed (m/s) from the components, kept alongside them
    speed = image.expression('sqrt(u**2 + v**2)', {'u': image.select('U10M'), 'v': image.select('V10M')}).rename('speed')
    return image.select(['U10M', 'V10M']).addBands(speed)


def _daily_mean_wind(day_offset, start, region):
    # Mean 10m eastward (U) and northward (V) wind components and speed (m/s) over the region for one day
    # Speed is built hourly then averaged (averaging components first would cancel out changes in direction)
    day = start.advance(day_offset, 'day')
    image = (ee.ImageCollection(MERRA2_COLLECTION)
             .filterDate(day, day.advance(1, 'day'))
             .map(_wind_speed)
             .mean())
    mean = image.reduceRegion(ee.Reducer.mean(), region, scale=50000)
    return ee.Feature(None, {'date': day.format('YYYY-MM-dd'), 'u10m_ms': mean.get('U10M'), 'v10m_ms': mean.get('V10M'),
                             'speed_ms': mean.get('speed')})


def load_wind_data(start_date: dt.date, end_date: dt.date, bbox=NSW_BBOX):
    ee.Initialize(EE_CREDS, project=EE_PROJECT)
    region = ee.Geometry.Rectangle(list(bbox))
    start = ee.Date(str(start_date))
    n_days = (end_date - start_date).days + 1

    days = ee.List.sequence(0, n_days - 1)
    features = ee.FeatureCollection(days.map(lambda d: _daily_mean_wind(d, start, region))).getInfo()['features']
    if not features:
        return pd.DataFrame()

    df = pd.DataFrame([f['properties'] for f in features])
    df['date'] = pd.to_datetime(df['date'])
    return df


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


def _daily_mean_humidity(day_offset, start, region):
    # Mean 2m specific and relative humidity over the region for one day
    day = start.advance(day_offset, 'day')
    image = (ee.ImageCollection(MERRA2_COLLECTION)
             .filterDate(day, day.advance(1, 'day'))
             .map(_relative_humidity)
             .mean())
    mean = image.reduceRegion(ee.Reducer.mean(), region, scale=50000)
    return ee.Feature(None, {'date': day.format('YYYY-MM-dd'), 'qv2m_kgkg': mean.get('QV2M'), 'rh_pct': mean.get('rh')})


def load_humidity_data(start_date: dt.date, end_date: dt.date, bbox=NSW_BBOX):
    ee.Initialize(EE_CREDS, project=EE_PROJECT)
    region = ee.Geometry.Rectangle(list(bbox))
    start = ee.Date(str(start_date))
    n_days = (end_date - start_date).days + 1

    days = ee.List.sequence(0, n_days - 1)
    features = ee.FeatureCollection(days.map(lambda d: _daily_mean_humidity(d, start, region))).getInfo()['features']
    if not features:
        return pd.DataFrame()

    df = pd.DataFrame([f['properties'] for f in features])
    df['date'] = pd.to_datetime(df['date'])
    return df
