
import logging
import pandas as pd
from src.data.ingestion import get_data
from pathlib import Path

input_path = Path('data/processed/metro_cleaned_data.csv')
output_path = Path('data/processed/metro_final_data.csv')

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

data = get_data(input_path)

def new_features(df: pd.DataFrame) -> pd.DataFrame:

    df = df.copy()

    df['pressure_diff'] = df['TP3'] - df['TP2']
    df['temperature_change'] = (
    df['Oil_temperature'].diff().fillna(0)
)
    df['temperature_change'] = df['temperature_change'].fillna(0)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

    logger.info("Feature engineering completed.")
    logger.info("Final dataset saved to %s", output_path)

    return df

if __name__ == '__main__':
    final_data = new_features(data)
