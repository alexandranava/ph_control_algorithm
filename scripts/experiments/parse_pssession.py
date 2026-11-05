import json
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path


def extract_data(file_path):
  file_path = Path(
    file_path
  )
  with open(file_path, "r", encoding="utf-16") as f:
    content = f.read().strip("\ufeff").strip()

  data = json.loads(content)  

  measurement = data["Measurements"][0]
  values = measurement["DataSet"]["Values"]

  columns = {}
  for item in values:
      name = item["Description"]
      columns[name] = [point["V"] for point in item["DataValues"]]

  df = pd.DataFrame(columns)

  # print("\nAvailable columns:")
  # print(df.columns.tolist())


  # ----------------------------------------
  # 4. RENAME COLUMNS
  # ----------------------------------------

  df = df.rename(columns={
      "time": "time_s",
      "potential": "voltage_V",
      "current": "current_uA",
      "charge": "charge_uC"
  })

  df = df.drop(columns=["MeasuredStepStartIndex"], errors="ignore")

  # print("\nFirst five rows:")
  # print(df.head())

  # print("\nData shape:", df.shape)


  
  return df

if __name__ == '__main__':
   path = '/Users/alexandra/Library/CloudStorage/Dropbox/ARO Engineering Consciousness/Microscopy Images/2026_10_20/Voltage/CurrentVTime Spores.pssession'
   output_path = '/Users/alexandra/Library/CloudStorage/Dropbox/ARO Engineering Consciousness/Microscopy Images/2026_10_20/Voltage/CurrentVTime.csv'

   df = extract_data(path)
   df.to_csv(output_path)