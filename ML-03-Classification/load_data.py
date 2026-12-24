import os
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR , "Data" , "earthquake1826_2026.csv")
RESULT_CSV_DIR = os.path.join(BASE_DIR , "result_csv")
RESULT_PLOT_DIR = os.path.join(BASE_DIR , "result_plot")
MODEL_DIR = os.path.join(BASE_DIR , "model")

os.makedirs(RESULT_CSV_DIR , exist_ok=True)
os.makedirs(RESULT_PLOT_DIR , exist_ok=True)
os.makedirs(MODEL_DIR , exist_ok=True)

def load_data():

    #print("download to file ur Data : https://www.kaggle.com/datasets/dhrubangtalukdar/200-years-of-global-major-earthquakes-18262026")
    print("START LOAD DATA...")

    df = pd.read_csv(DATA_PATH)

    print("READ PASS...")
    #print(f"shape: {df.shape[0]:,} rows x {df.shape[1]} columns")

    Summary = pd.DataFrame({
        "dtype" : df.dtypes.astype(str),
        "non_null" : df.notnull().sum(),
        "null_count" : df.isnull().sum(),
        "null_pct" : (df.isnull().mean() * 100).round(2),
        "unique_values" : df.nunique()
    })

    #print (Summary.to_string())

    Summary_path = os.path.join(RESULT_CSV_DIR, "01_data_summary.csv")
    Summary.to_csv(Summary_path)

    print (df["mag"].describe().round(3))

    print("LOAD DATA PASS...")

    return df
    
if __name__ == "__main__":
    load_data()