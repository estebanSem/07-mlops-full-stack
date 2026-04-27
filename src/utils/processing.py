#Transformaciones, escalados, encoding
import pandas as pd
import numpy as np

def get_one_value_col(df: pd.DataFrame) -> list[str] :
    """Devuelve una lista de las columnas con un unico valor

    Args:
        df (pd.Dataframe): data

    Returns:
        list[str]: nombres de las columnas
    """

    cols = [col for col in df.columns if df[col].nunique() == 1]

    return cols

def get_binary_cols(df: pd.DataFrame) -> list[str] :
    """Devuelve una lista de las columnas object con dos valores

    Args:
        df (pd.Dataframe): data

    Returns:
        list[str]: nombres de las columnas
    """

    cols = [col for col in df.columns if df[col].dtype == 'object' and df[col].nunique() == 2 and col != 'Attrition']

    return cols

def get_more_two_values_cols(df: pd.DataFrame) -> list[str] :
    """Devuelve una lista de las columnas object con mas de dos valores

    Args:
        df (pd.Dataframe): data

    Returns:
        list[str]: nombres de las columnas
    """

    cols = [col for col in df.columns if df[col].dtype == 'object' and df[col].nunique() > 2]

    return cols


     