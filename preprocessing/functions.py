# preprocessing/functions.py

import pandas as pd

def add_income_per_age(df: pd.DataFrame) -> pd.DataFrame:
    """Añade la feature 'income_per_age' al DataFrame."""
    df = df.copy()
    df['income_per_age'] = df['MonthlyIncome'] / df['Age']
    return df