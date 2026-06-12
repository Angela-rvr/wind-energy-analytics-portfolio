import pandas as pd

def qc_wind_speed(ws):
    return ((ws >= 0) & (ws <= 60)).astype(int)

def qc_wind_dir(wd):
    return ((wd >= 0) & (wd <= 360)).astype(int)
