# Data Intensive Physics (PHYSM0070) Coursework - Seb Ma'Har

The task is to present 3 potential solutions, with feasibility studies, to a client for the prediction of wildfires in a region of choice. New South Wales, Australia is my chosen region. We are recommended to use Nasa data and permitted to use any other public datasets.

## Data Pipeline `data_pipeline.py`:

I have chosen to use some of the recommended datasets, and in some cases I have chosen different publicly available resources (all from Nasa or Google Earth Engine); in these cases the reasoning is stated. For almost all of these datasets, there are both delayed scientific quality (cleaned / validated) collections and near real-time collections (much more current, but messy). For the feasibility analysis project, only scientific quality data will be used - the chosen solution will be adapted to include NRT data for production. The pipeline functions also all take a bounding box, which defaults to the whole NSW box - this will be reduced down to necessary pixels / regions for training and prediction later.

The pipeline uses private functions as helpers and public functions to be called for data. Each public function has a `pytest`-friendly test in `test_data_pipeline.py` (run with pytest).

### Dataset \#1: FIRMS wildfire detection (recommended)
1 km (MODIS) / 375 m (VIIRS) pixels, with latitude / longitude and date / time of detected wildfires, confidence scores of the detection and actual pixel brightnesses. This contains data from different satellites: MODIS, and VIIRS on SNPP, NOAA-20 and NOAA-21. I will probably only use MODIS for feasibility, as those are the most complete records. Pulled from the FIRMS API in 5-day chunks (API limit).

### Dataset \#2: MODIS burned area (recommended)
Monthly 500 m pixel burned area, summed to a total km² over the region.

### Dataset \#3: MERRA-2 air temperature (instead of GLDAS)
Hourly 50 km pixel 2 m height air temperature, as daily mean, min and max (per pixel), averaged over the region. Chosen over GLDAS as I think air temperature is far more relevant than surface temperature.

### Dataset \#4: IMERG rainfall (recommended)
Half-hourly 10 km pixel precipitation, converted to daily totals (mm) over the region.

### Dataset \#5: MERRA-2 wind (recommended)
Hourly 10 m wind velocity as east / north components (so direction is kept), plus scalar speed. All averaged to daily over the region. Speed worked out per hour then averaged, so that components don't cancel out.

### Dataset \#6: MERRA-2 humidity (instead of GLDAS)
Specific humidity, plus relative humidity derived hourly from it (with temperature and pressure), averaged to daily. Chosen over GLDAS soil moisture since I think air humidity is more relevant, and it keeps the same model across the data (which I think GLDAS does not).


