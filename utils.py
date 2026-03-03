# This file is deprecated - functionality moved to src/data_processor.py
# Keeping for backwards compatibility

import pandas as pd
import os

def load_data():
    base_path = os.path.dirname(__file__)
    file_path = os.path.join(base_path, "data", "Online Retail II.xlsx")

    df = pd.read_excel(file_path)

    df = df.dropna(subset=["Customer ID"])
    df = df[~df["Invoice"].astype(str).str.startswith("C")]
    df["TotalAmount"] = df["Quantity"] * df["Price"]

    return df