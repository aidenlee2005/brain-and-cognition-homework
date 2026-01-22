import os
import os.path as op
import numpy as np  
import matplotlib.pyplot as plt  
import mne
from sklearn.preprocessing import MinMaxScaler 
import torch


# 加载数据
def get_data(env_dir, eeg_data_dir):  
    #env_dir是包络文件夹，eeg_data_dir是某个被试的文件夹
    env_f = np.load(op.join(env_dir, 'Envelope_F.npy'))
    env_m = np.load(op.join(env_dir, 'Envelope_M.npy'))
      
    resp_set = []  
    stim_set = []  
    stim_unatt = []  
  
    eeg_files = [f for f in os.listdir(eeg_data_dir) if f.endswith('.fif')]  
    envelope_att = np.zeros((len(eeg_files), 60 * 64))  
    envelope_unatt = np.zeros((len(eeg_files), 60 * 64))  
  
    for i, eeg_file in enumerate(eeg_files):  
        data = mne.read_epochs(op.join(eeg_data_dir, eeg_file), preload=True) 
        eeg_data = np.squeeze(data.get_data())
        fs1 = int(data.info['sfreq']) 
        eeg_data = np.delete(eeg_data, [62, 63], axis=0)  # 删除水平眼电和垂直眼电 
        eeg_data = eeg_data[:, fs1:]  # 删除前1s的数据 
        eeg_data = eeg_data.astype(np.float64)
        scaler = MinMaxScaler(feature_range=(-1, 1))
        eeg_data = scaler.fit_transform(eeg_data.T).T
  
        resp_set.append(eeg_data.T)  
  
        s = eeg_file.split('_')  
        audio_index = int(s[0])  
        gender = s[1][0]  
  
        if gender == 'f':  
            envelope_att[i, :] = env_f[audio_index-1, :]  
            envelope_unatt[i, :] = env_m[audio_index-1, :]  
        else:  
            envelope_att[i, :] = env_m[audio_index-1, :]  
            envelope_unatt[i, :] = env_f[audio_index-1, :]  
  
    envelope_att = scaler.fit_transform(envelope_att.T).T 
    envelope_unatt = scaler.fit_transform(envelope_unatt.T).T
    for i in range(len(eeg_files)):  
        stim_set.append(envelope_att[i, :].reshape(-1, 1))  
        stim_unatt.append(envelope_unatt[i, :].reshape(-1, 1))  
  
    return stim_set, resp_set, stim_unatt 

#生成滞后矩阵 
def lag_gen(x, lags):  
    x_lag = np.zeros((x.shape[0], x.shape[1] * len(lags)))  
    for i, lag in enumerate(lags):  
        if lag < 0:  
            x_lag[:lag, i * x.shape[1]:(i + 1) * x.shape[1]] = x[-lag:, :]  
        elif lag > 0:  
            x_lag[lag:, i * x.shape[1]:(i + 1) * x.shape[1]] = x[:-lag, :]  
        else:  
            x_lag[:, i * x.shape[1]:(i + 1) * x.shape[1]] = x  
    return torch.tensor(x_lag)