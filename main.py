import os
from trainer import RNNTrainer
from config import settings
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
if __name__ == '__main__':
    print(f"Starting experiment with detector: {settings.detector_type}")
    trainer = RNNTrainer()
    print(f"Trainer Initialized: {trainer}")
    trainer.evaluate()