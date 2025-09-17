import torch
import torch.nn as nn
from config import DEVICE

INPUT_SIZE = 4
NUM_LAYERS = 2
HIDDEN_SIZE = 64


class RNNDetector(nn.Module):
    """
    RNN 检测器模型
    """

    def __init__(self, memory_length: int):
        super(RNNDetector, self).__init__()
        self.output_size = 2 ** memory_length
        self.lstm = nn.LSTM(INPUT_SIZE, HIDDEN_SIZE, NUM_LAYERS).to(DEVICE)
        self.linear = nn.Linear(HIDDEN_SIZE, self.output_size).to(DEVICE)

    def forward(self, rx: torch.Tensor) -> torch.Tensor:
        seq_len = len(rx) // INPUT_SIZE
        rx_reshaped = rx.view(seq_len, 1, INPUT_SIZE)
        # 初始化隐藏状态和细胞状态
        h_0 = torch.zeros(NUM_LAYERS, 1, HIDDEN_SIZE).to(DEVICE)
        c_0 = torch.zeros(NUM_LAYERS, 1, HIDDEN_SIZE).to(DEVICE)
        # LSTM 前向传播
        rnn_out, _ = self.lstm(rx_reshaped, (h_0, c_0))
        # 线性层输出
        out = self.linear(rnn_out.squeeze(1))
        return out