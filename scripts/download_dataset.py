import sys
import os
import logging

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import kagglehub
from src.config import settings

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def main():
    logger.info(f"Downloading dataset: {settings.kaggle_dataset}")
    
    try:
        # Download dataset
        path = kagglehub.dataset_download(settings.kaggle_dataset)
        logger.info(f"Dataset downloaded to: {path}")
        
        # List files
        if os.path.isdir(path):
            files = os.listdir(path)
            logger.info(f"Dataset files: {files}")
        else:
            logger.info(f"Dataset file: {path}")
        
        return path
    except Exception as e:
        logger.error(f"Failed to download dataset: {e}")
        raise


if __name__ == "__main__":
    main()



