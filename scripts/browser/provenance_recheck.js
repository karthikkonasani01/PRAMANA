// NASA POWER (tab at https://power.larc.nasa.gov/...) and SoilGrids (tab at https://rest.isric.org/...) re-checks.
// Both rebuild the shipped CSV exactly as pramana/data/nasa_power.py and pramana/data/soilgrids.py do (toFixed =
// round half up on the binary value, as Python's fixed()) and compare SHA-256 with the shipped file.
// NASA POWER: monthly point API v2.10.1, parameters T2M,T2M_MAX,T2M_MIN,RH2M,PRECTOTCORR,ALLSKY_SFC_SW_DWN,GWETROOT,
//   community AG, 1995-2016, the 53 points of pramana/data/sampling_points.py.
// SoilGrids: properties/query, phh2o,soc,nitrogen,clay,sand,cec, depths 0-5,5-15,15-30 cm, mean, at the recorded
//   (lat, lon) of data/raw/soilgrids/soilgrids_points_0_30cm.csv, 12.5 s between requests.
// Results: reports/tables/final/provenance_recheck.json
