"""The 53 sampling locations used for NASA POWER weather and ISRIC SoilGrids soil.

One to three agricultural locations per state or union territory (three for the largest states), in the
order used to build the raw files. A state's value is the plain mean over its locations.

Columns: state, lat, lon (NASA POWER location), soil_lat, soil_lon (SoilGrids location).
SoilGrids returns no data for built-up areas and water, so its locations are offset by 0.15 degrees from the
weather location (the first offset that returned data, in the order (+,+), (+,-), (-,+), (-,-)).
"""

POINTS = [
    ("Andhra Pradesh", 16.5, 80.6, 16.65, 80.75),
    ("Andhra Pradesh", 14.7, 78, 14.85, 78.15),
    ("Arunachal Pradesh", 27.1, 93.6, 27.25, 93.75),
    ("Assam", 26.2, 91.7, 26.35, 91.85),
    ("Assam", 26.8, 94.2, 26.65, 94.05),
    ("Bihar", 25.6, 85.1, 25.75, 85.25),
    ("Bihar", 26.1, 85.9, 26.25, 86.05),
    ("Chhattisgarh", 21.25, 81.6, 21.4, 81.75),
    ("Goa", 15.4, 74, 15.55, 74.15),
    ("Gujarat", 22.3, 72.6, 22.45, 72.75),
    ("Gujarat", 22.3, 70.8, 22.45, 70.95),
    ("Haryana", 29.4, 76.5, 29.55, 76.65),
    ("Himachal Pradesh", 31.7, 76.9, 31.85, 77.05),
    ("Jammu and Kashmir", 32.7, 74.9, 32.85, 75.05),
    ("Jammu and Kashmir", 34.1, 74.8, 34.25, 74.95),
    ("Jharkhand", 23.4, 85.3, 23.55, 85.45),
    ("Karnataka", 15.4, 75.1, 15.55, 75.25),
    ("Karnataka", 12.5, 76.9, 12.65, 77.05),
    ("Kerala", 10.5, 76.2, 10.65, 76.35),
    ("Madhya Pradesh", 22.7, 75.9, 22.85, 76.05),
    ("Madhya Pradesh", 23.25, 77.4, 23.4, 77.55),
    ("Madhya Pradesh", 23.2, 79.95, 23.35, 80.1),
    ("Maharashtra", 19.9, 75.3, 20.05, 75.45),
    ("Maharashtra", 20.9, 77.75, 21.05, 77.9),
    ("Maharashtra", 18.5, 74, 18.65, 74.15),
    ("Manipur", 24.8, 93.9, 24.95, 94.05),
    ("Meghalaya", 25.5, 91.4, 25.65, 91.55),
    ("Mizoram", 23.7, 92.7, 23.85, 92.85),
    ("Nagaland", 25.9, 93.7, 26.05, 93.85),
    ("Odisha", 20.3, 85.8, 20.45, 85.95),
    ("Odisha", 21.5, 83.9, 21.65, 84.05),
    ("Puducherry", 11.9, 79.8, 11.75, 79.65),
    ("Punjab", 30.9, 75.85, 31.05, 76),
    ("Punjab", 30.2, 74.95, 30.35, 75.1),
    ("Rajasthan", 26.9, 75.8, 27.05, 75.95),
    ("Rajasthan", 26.3, 73, 26.45, 73.15),
    ("Rajasthan", 25.2, 75.85, 25.35, 76),
    ("Sikkim", 27.3, 88.6, 27.45, 88.75),
    ("Tamil Nadu", 10.8, 79.1, 10.95, 79.25),
    ("Tamil Nadu", 11, 77, 11.15, 77.15),
    ("Tamil Nadu", 9.9, 78.1, 10.05, 78.25),
    ("Telangana", 17.4, 78.5, 17.55, 78.65),
    ("Telangana", 18, 79.6, 18.15, 79.75),
    ("Tripura", 23.8, 91.3, 23.95, 91.45),
    ("Uttar Pradesh", 26.85, 80.95, 27, 81.1),
    ("Uttar Pradesh", 29, 77.7, 29.15, 77.85),
    ("Uttar Pradesh", 25.3, 83, 25.45, 83.15),
    ("Uttarakhand", 28.98, 79.4, 29.13, 79.55),
    ("West Bengal", 23.25, 87.85, 23.4, 88),
    ("West Bengal", 25, 88.1, 25.15, 88.25),
    ("Chandigarh", 30.73, 76.78, 30.88, 76.93),
    ("Dadra and Nagar Haveli", 20.27, 73.02, 20.42, 73.17),
    ("Andaman and Nicobar Islands", 11.67, 92.74, 11.82, 92.59),
]


def states_in_order() -> list[str]:
    seen = []
    for p in POINTS:
        if p[0] not in seen:
            seen.append(p[0])
    return seen
