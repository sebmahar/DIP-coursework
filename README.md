# Data Intensive Physics (PHYSM0070) Coursework - Seb Ma'Har

The task is to present 3 potential solutions, with feasibility studies, to a client for the prediction of wildfires in a region of choice. New South Wales, Australia is my chosen region (including the ACT). We are recommended to use Nasa data and permitted to use any other public datasets.

## Data Pipeline `data_pipeline.py`:

I have chosen to use some of the recommended datasets, and in some cases I have chosen different publicly available resources (all from Nasa or Google Earth Engine); in these cases the reasoning is stated. For almost all of these datasets, there are both delayed scientific quality (cleaned / validated) collections and near real-time collections (much more current, but messy). For the feasibility analysis project, only scientific quality data will be used - the chosen solution will be adapted to include NRT data for production. 

The pipeline uses private functions as helpers and public functions to be called for data. Each public function has a `pytest`-friendly test in `test_data_pipeline.py`.

### Region and grid

`REGION_NAMES` (Natural Earth admin-1 `name` values) and `REGION_COUNTRY` (admin they belong to) are in the `.env` file so the code is generalisable. The Natural Earth file is downloaded once into `data/` (git-ignored).

- `load_region_polygon()`: one-row GeoDataFrame of the region.
- `load_region_grid()`: the analysis grid - MERRA-2's own pixels as Earth Engine has them (0.625° lon x 0.5° lat, ~58 x 55 km in NSW), keeping only cells whose centre lies inside the region (249 cells for NSW + ACT). I chose this grid because humidity, wind and temperature are from MERRA-2, and the IMERG rainfall data is on a smaller grid - so can easily be binned to match.
All weather loaders return one row per `(date, cell_id)`, which joins to the grid on `cell_id`.

All weather data (not fire data) fetchers are averaged to per-day per-grid values for homogeneity. 

#### Note: All data times are in UTC, not local time.


### Dataset \#1: FIRMS wildfire detection (recommended)
1 km height (MODIS) / 375 m height (VIIRS) pixels, with latitude / longitude and date / time of detected wildfires, confidence scores of the detection and actual pixel brightnesses. This contains data from different satellites: MODIS, and VIIRS on SNPP, NOAA-20 and NOAA-21. I will probably only use MODIS for feasibility, as those are the most complete records. Pulled from the FIRMS API in 5-day chunks (API limit) over the grid's bounding box, then masked to the union of the grid cells, with the `cell_id` of each detection added.

### Dataset \#2: MODIS burned area (recommended)
Monthly 500 m pixel burned area, summed to a total km² inside the region polygon.

### Dataset \#3: MERRA-2 air temperature (instead of GLDAS)
Hourly 50 km pixel 2 m height air temperature, as daily mean, min and max per grid cell. Chosen over GLDAS as I think air temperature is far more relevant than surface temperature.

### Dataset \#4: IMERG rainfall (recommended)
Half-hourly 10 km pixel precipitation, converted to daily totals (mm) and area-averaged into each grid cell.

### Dataset \#5: MERRA-2 wind (recommended)
Hourly 10 m height 50 km pixel wind velocity as east / north components (so direction is kept), plus scalar speed. All averaged to daily per grid cell. Speed worked out per hour then averaged, so that components don't cancel out.

### Dataset \#6: MERRA-2 humidity (instead of GLDAS)
Specific humidity on 50 km pixels, plus relative humidity derived hourly from it (with temperature and pressure), averaged to daily per grid cell. Chosen over GLDAS soil moisture since I think air humidity is more relevant, and it keeps the same model across the data (which I think GLDAS does not).



## Downloading training data:

`download_year(year, datasets='all')` downloads one year of every dataset (or just the ones listed) into `data/training/`:

- `weather_<year>.parquet`: temperature, rainfall, wind and humidity, one row per (date, cell_id).
- `firms_<year>.parquet`: fire detections (MODIS only by default), with the cell each falls in.
- `burned_area.csv`: monthly burned area (km²), all years in one file.

Each dataset is fetched separately. If one fails, an error goes to stderr and the others are still saved, and it returns the list of failed datasets. Rerunning a single dataset adds or replaces just its part of the files.

`download_training_data.py` is a runner file for this.
