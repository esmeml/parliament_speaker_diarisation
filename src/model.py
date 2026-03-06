import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np

# ==========================================
# 1. LA COUCHE MAGIQUE : SINC-CONVOLUTION
# ==========================================
class SincConv(nn.Module):
    def __init__(self, out_channels, kernel_size, sample_rate=16000, in_channels=1):
        super(SincConv, self).__init__()
        self.out_channels = out_channels
        self.kernel_size = kernel_size if kernel_size % 2 != 0 else kernel_size + 1 
        self.sample_rate = sample_rate

        mel = np.linspace(self.to_mel(30), self.to_mel(self.sample_rate / 2), self.out_channels + 1)
        hz = self.to_hz(mel)
        
        self.filt_b1 = nn.Parameter(torch.from_numpy(hz[:-1]).float() / (self.sample_rate / 2))
        self.filt_band = nn.Parameter(torch.from_numpy(np.diff(hz)).float() / (self.sample_rate / 2))

        n = torch.linspace(0, (self.kernel_size / 2) - 1, steps=int((self.kernel_size / 2)))
        window = 0.54 - 0.46 * torch.cos(2 * math.pi * n / self.kernel_size)
        self.register_buffer('window', window.float())
        
        n_ = 2 * math.pi * torch.arange(-int(self.kernel_size/2), 0).float()
        self.register_buffer('n_', n_)

    def to_mel(self, hz):
        return 2595 * np.log10(1 + hz / 700)

    def to_hz(self, mel):
        return 700 * (10 ** (mel / 2595) - 1)

    def forward(self, x):
        filt_beg_freq = torch.abs(self.filt_b1)
        filt_end_freq = filt_beg_freq + (torch.abs(self.filt_band))

        n = self.n_.to(x.device)
        window = self.window.to(x.device)

        f1 = filt_beg_freq.view(-1, 1) * n
        f2 = filt_end_freq.view(-1, 1) * n

        sinc_f1 = torch.sin(f1) / f1
        sinc_f2 = torch.sin(f2) / f2
        
        band_pass_left = (2 * filt_end_freq.view(-1, 1) * sinc_f2) - (2 * filt_beg_freq.view(-1, 1) * sinc_f1)
        band_pass_center = 2 * (filt_end_freq.view(-1, 1) - filt_beg_freq.view(-1, 1))
        band_pass_right = torch.flip(band_pass_left, dims=[1])
        
        filters = torch.cat([band_pass_left * window, band_pass_center, band_pass_right * window], dim=1)
        filters = filters.view(self.out_channels, 1, self.kernel_size)

        return F.conv1d(x, filters, stride=1, padding=self.kernel_size // 2)

# ==========================================
# 2. L'ARCHITECTURE COMPLÈTE SINCNET
# ==========================================
class SpeakerSincNet(nn.Module):
    def __init__(self, num_classes):
        super(SpeakerSincNet, self).__init__()
        
        self.sinc_conv = SincConv(out_channels=80, kernel_size=251)
        self.pool1 = nn.MaxPool1d(3)
        self.norm1 = nn.BatchNorm1d(80)

        self.conv2 = nn.Conv1d(80, 60, kernel_size=5)
        self.pool2 = nn.MaxPool1d(3)
        self.norm2 = nn.BatchNorm1d(60)

        self.conv3 = nn.Conv1d(60, 60, kernel_size=5)
        self.pool3 = nn.MaxPool1d(3)
        self.norm3 = nn.BatchNorm1d(60)

        # Taille ajustée pour nos fenêtres de 48000 échantillons
        self.fc1 = nn.Linear(60 * 1776, 2048)
        self.norm_fc1 = nn.BatchNorm1d(2048)
        
        self.fc2 = nn.Linear(2048, 2048)
        self.norm_fc2 = nn.BatchNorm1d(2048)

        self.out_layer = nn.Linear(2048, num_classes)

    def forward(self, x):
        x = self.sinc_conv(x)
        x = F.leaky_relu(self.norm1(self.pool1(torch.abs(x))))

        x = F.leaky_relu(self.norm2(self.pool2(self.conv2(x))))
        x = F.leaky_relu(self.norm3(self.pool3(self.conv3(x))))

        x = x.view(x.size(0), -1)

        x = F.leaky_relu(self.norm_fc1(self.fc1(x)))
        x = F.leaky_relu(self.norm_fc2(self.fc2(x)))

        x = self.out_layer(x)
        return F.log_softmax(x, dim=1)
        