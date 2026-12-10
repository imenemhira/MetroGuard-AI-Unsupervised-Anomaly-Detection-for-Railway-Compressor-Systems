
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler


numerical_features = [
    "TP2",
    "TP3",
    "H1",
    "DV_pressure",
    "Reservoirs",
    "Oil_temperature",
    "Motor_current",
    "pressure_diff",
    "temperature_change"
]

binary_features = [
    "COMP",
    "DV_eletric",
    "Towers",
    "MPG",
    "LPS",
    "Pressure_switch",
    "Oil_level"
]


preprocessor = ColumnTransformer(
    transformers=[
        ("numerical", RobustScaler(), numerical_features),
        ("binary", "passthrough", binary_features)
    ]
)
