import pandas as pd
import logging
from pathlib import Path

logging.basicConfig(format='$(asctime)s-%(levelname)s-%(message)s')
logger=logging.getLogger(__name__)
def get_data(input_path:Path)-> pd.DataFrame :
    logger.info('importing data')
    if not input_path.exists():
        raise FileNotFoundError(' where is you data man ?')
    else :
        data=pd.read_csv(input_path)
    logger.info('data loaded succefully')
    return data