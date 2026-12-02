import requests
import os
from dotenv import load_dotenv

load_dotenv()
firms_api_url = 'https://firms.modaps.eosdis.nasa.gov/api'
firms_map_key = os.getenv('FIRMS_MAP_KEY')

def test_firms_api_key():
    url = 'https://firms.modaps.eosdis.nasa.gov/mapserver/mapkey_status/?MAP_KEY=' + firms_map_key
    response = requests.get(url)
    assert response.status_code == 200, "API key is invalid or request failed."