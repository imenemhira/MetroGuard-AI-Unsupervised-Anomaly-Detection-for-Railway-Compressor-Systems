import logging
import pandas as pd
from src.data.ingestion import get_data
from pathlib import Path
input_path=Path('data/processed/metro_cleaned_data.csv')
output_path=Path('data/processed/metro_final.csv')
logger = logging.getLogger(__name__)
logging.basicConfig(format='$(asctime)s-%(levelname)s-%(message)s')
data=get_data(input_path)
def new_features(df: pd.DataFrame)-> pd.DataFrame :
    df=data.copy()
    df['pressure_diff']=df['TP3']-df['TP2']
    df["temperature_change"] = df["Oil_temperature"].diff()
    df.to_csv(output_path)
    logger.info("Feature engineering completed.")
    logger.info("Final dataset saved to %s", output_path)
    return df
if __name__=='__main__':
    final_data=new_features(data)