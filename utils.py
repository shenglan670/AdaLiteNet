import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class FocalLoss(nn.Module):
    def __init__(self, class_num=2, alpha=None, gamma=1.33, size_average=True):
        super(FocalLoss, self).__init__()
        if alpha is None:
            self.alpha = torch.ones(class_num, 1)
        else:
            self.alpha = alpha
        self.gamma = gamma
        self.class_num = class_num
        self.size_average = size_average

    def forward(self, input, target):
        N, C = input.size(0), input.size(1)
        P = F.softmax(input, dim=1)

        class_mask = input.data.new(N, C).fill_(0)
        ids = target.view(-1, 1)
        class_mask.scatter_(1, ids.data, 1.)

        if input.is_cuda and not self.alpha.is_cuda:
            self.alpha = self.alpha.cuda()
        alpha = self.alpha[ids.data.view(-1)]

        probs = (P * class_mask).sum(1).view(-1, 1)
        log_p = probs.log()

        batch_loss = -alpha * (torch.pow((1 - probs), self.gamma)) * log_p

        return batch_loss.mean() if self.size_average else batch_loss.sum()


def calculate_symbols(size: int, est_tmp: torch.Tensor, device) -> torch.Tensor:
    mask = 2 ** torch.arange(size).to(device, est_tmp.dtype)
    return est_tmp.unsqueeze(-1).bitwise_and(mask).ne(0).long()

def calculate_ser(prediction: torch.Tensor, target: torch.Tensor) -> float:
    prediction = prediction.long()
    target = target.long()
    ser = 1 - torch.mean(torch.all(prediction.cpu() == target.cpu(), dim=1).float()).item()
    return ser

def normalize_signal(message: np.ndarray) -> np.ndarray:
    for i in range(len(message)):
        m_max = max(message[i])
        message[i] = message[i] / m_max
    return message