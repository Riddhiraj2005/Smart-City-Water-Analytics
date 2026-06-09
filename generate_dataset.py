import pandas as pd
import numpy as np
from datetime import datetime, timedelta

np.random.seed(42)

rows = 5000

locations = {
    "Rajasthan": {
        "Udaipur": ["Hiran Magri", "Fatehpura", "Surajpole"],
        "Jaipur": ["Mansarovar", "Malviya Nagar", "Vaishali Nagar"]
    },
    "Gujarat": {
        "Ahmedabad": ["Maninagar", "Satellite", "Navrangpura"],
        "Surat": ["Adajan", "Vesu", "Katargam"]
    },
    "Maharashtra": {
        "Mumbai": ["Andheri", "Borivali", "Dadar"],
        "Pune": ["Kothrud", "Shivajinagar", "Hadapsar"]
    }
}

materials = [
    "PVC",
    "Iron",
    "Steel",
    "Concrete"
]

data = []

start_date = datetime(2025, 1, 1)

for i in range(rows):

    timestamp = start_date + timedelta(hours=i)

    state = np.random.choice(list(locations.keys()))
    district = np.random.choice(list(locations[state].keys()))
    area = np.random.choice(locations[state][district])
    hour = timestamp.hour
    day_of_week = timestamp.weekday()

    population = np.random.randint(1000, 10000)

    temperature = np.random.uniform(20, 42)

    humidity = np.random.uniform(30, 90)

    pipe_age = np.random.randint(1, 40)

    pipe_material = np.random.choice(materials)

    base_consumption = population * np.random.uniform(0.08, 0.15)

    if 6 <= hour <= 10 or 18 <= hour <= 22:
        consumption = base_consumption * np.random.uniform(1.3, 1.8)
    else:
        consumption = base_consumption * np.random.uniform(0.6, 1.0)

    flow_rate = consumption / 60 + np.random.uniform(5, 20)

    pressure = np.random.uniform(2, 6)

    leak_status = 0

    if pressure < 2.8 and flow_rate > 25 and pipe_age > 20:
        leak_status = 1

    if leak_status == 1:
        severity = np.random.choice(["Medium", "High"])
    else:
        severity = "Low"

    latitude = np.random.uniform(24.55, 24.65)
    longitude = np.random.uniform(73.65, 73.75)

    data.append([
        timestamp,
        state,
        district,
        area,
        latitude,
        longitude,
        flow_rate,
        pressure,
        temperature,
        humidity,
        pipe_age,
        pipe_material,
        population,
        day_of_week,
        hour,
        consumption,
        leak_status,
        severity
    ])

columns = [
    "timestamp",
    "state",
    "district",
    "area",
    "latitude",
    "longitude",
    "flow_rate_lpm",
    "pressure_bar",
    "temperature",
    "humidity",
    "pipe_age_years",
    "pipe_material",
    "population",
    "day_of_week",
    "hour",
    "water_consumption_liters",
    "leak_status",
    "leak_severity"
]

df = pd.DataFrame(data, columns=columns)

df.to_csv("data/water_data.csv", index=False)

print("Dataset generated successfully")
print(df.head())