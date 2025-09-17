# trainer.py
import torch
from torch.optim import Adam, RMSprop, SGD
from torch.nn import CrossEntropyLoss, MSELoss
import numpy as np
import h5py
from sklearn.utils import shuffle
from random import randint
from matplotlib import pyplot as plt

from config import settings, DEVICE
from model import RNNDetector
from utils import (
    FocalLoss, calculate_symbols,
    calculate_ser, normalize_signal
)

# 设置随机种子
torch.manual_seed(settings.seed)
np.random.seed(settings.seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed(settings.seed)


class RNNTrainer:
    """
    一个统一的训练器，用于RNN检测器。
    合并了原有的 Trainer, RNNTrainer 和 JointRNNTrainer 的功能。
    """

    def __init__(self):
        # 从配置初始化参数
        self.memory_length = settings.memory_length
        self.detector_type = settings.detector_type

        self.n_states = 2 ** self.memory_length
        self.lr = 5e-3
        self.is_joint_training = (self.detector_type == 'joint_rnn')

        self.detector = RNNDetector(self.memory_length).to(DEVICE)
        self._setup_optimizer_and_loss()

    def __str__(self) -> str:
        # 动态生成名称
        return 'Joint RNN Detector' if self.is_joint_training else 'RNN Detector'

    def _setup_optimizer_and_loss(self):
        """设置优化器和损失函数"""
        optimizer_map = {'Adam': Adam, 'RMSprop': RMSprop, 'SGD': SGD}
        loss_map = {'CrossEntropy': CrossEntropyLoss, 'MSE': MSELoss, 'FocalLoss': FocalLoss}

        if settings.optimizer_type not in optimizer_map:
            raise NotImplementedError(f"Optimizer {settings.optimizer_type} not implemented!")
        if settings.loss_type not in loss_map:
            raise NotImplementedError(f"Loss function {settings.loss_type} not implemented!")

        self.optimizer = optimizer_map[settings.optimizer_type](
            filter(lambda p: p.requires_grad, self.detector.parameters()), lr=self.lr
        )
        self.criterion = loss_map[settings.loss_type]().to(DEVICE)

    def _load_data(self):
        """集中处理数据加载和预处理"""
        # 注意：硬编码的路径是不好的实践，最好通过配置文件传入
        data_path = r'D:\rch_data'

        with h5py.File(f'{data_path}\\tx_3600_bad.mat', 'r') as f:
            tx1 = torch.tensor(np.array(f['tx']), dtype=torch.float32)
        with h5py.File(f'{data_path}\\rx_3600_bad.mat', 'r') as f:
            rx1 = torch.tensor(np.array(f['rx']), dtype=torch.float32)

        with h5py.File(f'{data_path}\\tx_test_bad.mat', 'r') as f:
            tx2 = torch.tensor(np.array(f['tx']), dtype=torch.float32)
        with h5py.File(f'{data_path}\\rx_test_bad.mat', 'r') as f:
            rx2 = torch.tensor(np.array(f['rx']), dtype=torch.float32)

        with h5py.File(f'{data_path}\\tx_verify_1080.mat', 'r') as f:
            tx3 = torch.tensor(np.array(f['tx']), dtype=torch.float32)
        with h5py.File(f'{data_path}\\rx_verify_1080.mat', 'r') as f:
            rx3 = torch.tensor(np.array(f['rx']), dtype=torch.float32)

        rx1 = normalize_signal(rx1)
        rx1, tx1 = shuffle(rx1, tx1, random_state=1)
        rx2 = normalize_signal(rx2)
        rx3 = normalize_signal(rx3.numpy())
        len1 = len(tx1)
        len3 = len(tx3)
        tx = torch.empty(0)
        rx = torch.empty(0)
        tx_test = torch.empty(0)
        rx_test = torch.empty(0)
        # # #准备训练数据
        for i in range(len1):
            tx = torch.tensor(np.concatenate((tx, tx1[i])))
            rx = torch.tensor(np.concatenate((rx, rx1[i])))
        # 准备验证数据
        for i in range(len(tx3)):
            tx_test = torch.tensor(np.concatenate((tx_test, tx3[i])))
            rx_test = torch.tensor(np.concatenate((rx_test, rx3[i])))

        tx = torch.tensor(tx.view(-1, 1)).to(DEVICE)
        tx_test = torch.tensor(tx_test.view(-1, 1)).to(DEVICE)
        rx = torch.tensor(rx).to(DEVICE)
        rx_test = torch.tensor(rx_test).to(DEVICE)

        self.tx_train, self.rx_train = tx, rx
        self.tx_val, self.rx_val = tx_test, rx_test
        self.tx_test, self.rx_test =tx2, rx2

    def calc_loss(self, est: torch.Tensor, tx: torch.Tensor) -> torch.Tensor:
        """计算RNN的损失"""
        tmp = torch.tensor([[1.0]], device=DEVICE)
        re_ttp = torch.sum(tx * tmp, dim=1).long()
        return self.criterion(input=est, target=re_ttp)

    def forward(self, rx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """模型前向传播"""
        soft_estimation = self.detector(rx.float())
        estimated_tmp = torch.argmax(soft_estimation, dim=1)
        estimated_words = calculate_symbols(2 ** self.memory_length, estimated_tmp, DEVICE)
        detected_word = estimated_words[:, 0].reshape(-1, 1).long()
        return detected_word, soft_estimation

    def run_train_step(self, est: torch.Tensor, tx: torch.Tensor) -> float:
        """执行单个训练步骤"""
        loss = self.calc_loss(est=est, tx=tx)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return loss.item()

    def _online_training(self):
        """在线训练循环"""
        EPOCHS = 1000
        BATCH_SIZE = 100 * 112
        SAMPLE_RATE = 4

        losses, bers = [], []

        print("Starting online training...")
        for i in range(EPOCHS):
            subword_ind = randint(0, len(self.rx_train) // SAMPLE_RATE - BATCH_SIZE)

            rx_batch = self.rx_train[subword_ind * SAMPLE_RATE: (subword_ind + BATCH_SIZE) * SAMPLE_RATE]
            tx_batch = self.tx_train[subword_ind: subword_ind + BATCH_SIZE]

            soft_estimation = self.detector(rx_batch.float())

            current_loss = self.run_train_step(est=soft_estimation, tx=tx_batch)
            losses.append(current_loss)

            # 计算BER
            detected_word, _ = self.forward(rx_batch)
            current_ber = calculate_ser(detected_word, tx_batch)
            bers.append(current_ber)

            if (i % 100) == 0:
                print(f"Epoch {i}/{EPOCHS}, Loss: {current_loss:.4f}, BER: {current_ber:.4f}")

        # 训练后绘图
        plt.figure(figsize=(12, 5))
        plt.subplot(1, 2, 1)
        plt.plot(losses)
        plt.title("Training Loss")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")

        plt.subplot(1, 2, 2)
        plt.plot(bers)
        plt.title("Training BER")
        plt.xlabel("Epoch")
        plt.ylabel("BER")
        plt.show()

    def evaluate(self):
        """执行评估流程"""
        if self.is_joint_training:
            self._load_data()
            self._online_training()

        print("\nStarting evaluation...")
        total_ber, pass_num, total_time = 0, 0, 0
        ber_tot = 0
        blocks_num = len(self.rx_test)

        self.detector.eval()  # 将模型设置为评估模式
        with torch.no_grad():  # 在评估期间不计算梯度
            for i in range(blocks_num):
                rx = self.rx_test[i].view(-1, 1)
                rx_data = self.rx_test[i].view(-1, 1).to(DEVICE)
                tx_data = torch.tensor(self.tx_test[i].view(-1, 1)).to(DEVICE)
                target = tx_data
                detected_word, soft_estimation = self.forward(rx_data)
                ber = calculate_ser(detected_word, target)
                ber_tot = ber_tot + ber

                if ber < (2.5 / 112):
                    pass_num += 1

                print(f'Block {i + 1}/{blocks_num}, BER: {ber:.4f}')

        avg_ber = ber_tot / blocks_num
        pass_rate = pass_num / blocks_num

        print(f'\n--- Evaluation Summary ---')
        print(f'Average BER: {avg_ber:.6f}')
        print(f'Pass Rate: {pass_rate:.4f} ({pass_num}/{blocks_num})')