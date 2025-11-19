import numpy as np
from map import *

# from ecmwf.opendata import Client

# client = Client()

# result = client.retrieve(
#     step=48,
#     type="fc",
#     # date="2023-06-25 00:00:00",
#     param=["10u", "10v"],
#     area= [49.5, -3, 47, -6],
#     target="forecast.grib",
# )

# print(result.datetime)

map = Map("data/era5_bzh.grib", "data/gebco_trans.nc", facteur=1, offset=12)

import netCDF4 as nc
ds = nc.Dataset('data/gebco_nc.nc')
print(-np.sign(ds["elevation"]))