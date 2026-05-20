import pandas as pd

def get_cat_jour(date):
    if date.weekday() == 6: return "DIJFP"
    if date.weekday() == 5: return "SAHV"
    return "JOVS"

def extract_hour(time_str):
    try:
        return int(str(time_str).split('h')[0])
    except:
        return 0

def get_features(df):
    df = df.copy()
    df['jour'] = pd.to_datetime(df['jour'])
    df['dow'] = df['jour'].dt.dayofweek
    df['month'] = df['jour'].dt.month
    df['is_weekend'] = df['dow'].apply(lambda x: 1 if x >= 5 else 0)
    df['STIF_KEY'] = pd.to_numeric(df['STIF_KEY'], errors='coerce').fillna(0)
    return df

def crowd_level(value):
    if value < 20: return "Très Faible"
    if value < 100: return "Faible"
    if value < 250: return "Modéré"
    if value < 500: return "Élevé"
    return "Critique"