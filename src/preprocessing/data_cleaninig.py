
from src.data.ingestion import get_data
import pandas as pd
from pathlib import Path
import logging

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

input_path = Path('data/raw/metro.csv')
output_path = Path('data/processed/metro_cleaned_data.csv')

data = get_data(input_path)

def clean_data(data: pd.DataFrame) -> pd.DataFrame:
    logger.info('Start cleaning')

    data = data.drop(
        columns=['Unnamed: 0', 'Unnamed: 0.1'],
        errors='ignore'
    )

    data['timestamp'] = pd.to_datetime(data['timestamp'])
    data = data.sort_values('timestamp').reset_index(drop=True)

    binary_values = []

    for col in data.columns:
        if col != 'timestamp' and data[col].isin([0, 1]).all():
            binary_values.append(col)

    for col in binary_values:
        data[col] = data[col].astype(int)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(output_path, index=False)

    logger.info(f"Binary columns detected: {binary_values}")
    logger.info(f"Cleaned data saved to {output_path}")

    return data

if __name__ == "__main__":
    cleaned_data = clean_data(data)
