"""Assign IMD grid cells to states (DataMeet India state polygons, CC BY 4.0, file SHA-256 efef67f6...377f,
https://raw.githubusercontent.com/datameet/maps/master/website/docs/data/geojson/states.geojson).
Cell centre inside the polygon; states with < 2 cells also take cells within 0.72 grid steps. Output:
data/external/imd_gridded/cell_state_map.json (states, rf25 = 0.25 deg rainfall grid, t1 = 1 deg Tmax grid)."""
import json, sys
import numpy as np
from shapely.geometry import shape, Point
from shapely.prepared import prep

g = json.load(open(sys.argv[1]))
ren = {'Andaman & Nicobar Island': 'Andaman and Nicobar Islands', 'Arunanchal Pradesh': 'Arunachal Pradesh',
       'Dadara & Nagar Havelli': 'Dadra and Nagar Haveli', 'Jammu & Kashmir': 'Jammu and Kashmir'}
panel = ['Andaman and Nicobar Islands', 'Andhra Pradesh', 'Arunachal Pradesh', 'Assam', 'Bihar', 'Chhattisgarh',
         'Dadra and Nagar Haveli', 'Goa', 'Gujarat', 'Haryana', 'Himachal Pradesh', 'Jammu and Kashmir', 'Jharkhand',
         'Karnataka', 'Kerala', 'Madhya Pradesh', 'Maharashtra', 'Manipur', 'Meghalaya', 'Mizoram', 'Nagaland',
         'Odisha', 'Puducherry', 'Punjab', 'Rajasthan', 'Sikkim', 'Tamil Nadu', 'Telangana', 'Tripura',
         'Uttar Pradesh', 'Uttarakhand', 'West Bengal']
polys = {ren.get(f['properties']['ST_NM'], f['properties']['ST_NM']): shape(f['geometry']) for f in g['features']}
polys = {k: v for k, v in polys.items() if k in panel}
idx = list(polys); pp = {k: prep(v) for k, v in polys.items()}


def grid(res, lat0, lon0, nlat, nlon):
    lat = lat0 + res * np.arange(nlat); lon = lon0 + res * np.arange(nlon); a = np.full(nlat * nlon, -1)
    for j, la in enumerate(lat):
        for i, lo in enumerate(lon):
            pt = Point(lo, la)
            for k, n in enumerate(idx):
                if pp[n].contains(pt):
                    a[j * nlon + i] = k; break
    for k, n in enumerate(idx):
        if (a == k).sum() < 2:
            for j, la in enumerate(lat):
                for i, lo in enumerate(lon):
                    if a[j * nlon + i] == -1 and polys[n].distance(Point(lo, la)) <= res * 0.72:
                        a[j * nlon + i] = k
    return a


json.dump({'states': idx, 'rf25': grid(0.25, 6.5, 66.5, 129, 135).tolist(), 't1': grid(1.0, 7.5, 67.5, 31, 31).tolist()},
          open(sys.argv[2], 'w'))
