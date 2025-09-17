import torch
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
RESOURCES_DIR = ROOT_DIR / 'resources'
RESULTS_DIR = ROOT_DIR / 'results'


config_dict = {
    'seed': 0,
    'detector_type': 'joint_rnn',
    'memory_length': 1,
    'loss_type': 'FocalLoss',
    'optimizer_type': 'Adam'
}

# --- 配置加载 ---
class Settings:
    """
    一个简单的类，用于从字典加载和存储配置。
    """
    def __init__(self, config_data: dict):
        # 将字典转换为命名空间，允许使用点号访问 (e.g., settings.seed)
        for k, v in config_data.items():
            setattr(self, k, v)

        # 也可以保留原始字典
        self.config_dict = config_data

    def set_value(self, field: str, value):
        setattr(self, field, value)

settings = Settings(config_dict)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

if __name__ == '__main__':
    print(f"Device: {DEVICE}")