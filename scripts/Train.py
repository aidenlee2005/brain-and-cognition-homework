import function as f
import numpy as np
import matplotlib.pyplot as plt  
import os 
import os.path as op
from scipy.stats import pearsonr 
import torch
import mne
import pickle

AAD_dir=op.dirname(op.dirname(__file__))
ProcessedData_dir=op.join(AAD_dir,'ProcessedData')

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')  
print(f'Using device: {device}') 

def mtrf_train(stim, resp, fs, map, tmin, tmax, best_lambda):
    # 使用最优系数训练模型。使用训练集中所有被试的所有试次作为训练数据
    if tmin > tmax:  
        raise ValueError('Value of TMIN must be < TMAX')  
    best_lambda=torch.tensor(best_lambda, device=device)
    if map == 1:  
        x = stim  
        y = resp  
    elif map == -1:  
        x = resp
        y = stim
        tmin, tmax = tmax, tmin  
    else:  
        raise ValueError('Value of MAP must be 1 (forward) or -1 (backward)')  
  
    tmin = int(np.floor(tmin / 1e3 * fs * map))  
    tmax = int(np.ceil(tmax / 1e3 * fs * map))  
  
    dim1 = x[0].shape[1] * len(range(tmin, tmax + 1)) + x[0].shape[1]  
    dim2 = y[0].shape[1]  

    if x[0].shape[1] == 1:  
        d = 2 * torch.eye(dim1)  
        d[0, 0] = 1  
        d[-1, -1] = 1  
        u = torch.hstack((torch.zeros((dim1, 1)), torch.eye(dim1)[:, :-1]))  
        l = torch.vstack((torch.zeros((1, dim1)), torch.eye(dim1)[:-1, :]))  
        M = d - u - l  
    else:  
        M = torch.eye(dim1,dtype=torch.float64, device=device) 
    X = [torch.hstack((torch.ones((stim.shape[0], stim.shape[1]), device=device), f.lag_gen(stim, range(tmin, tmax + 1)).to(device))) for stim in x]  
    Y = [torch.tensor(resp, device=device) for resp in y] 
    X_training = torch.vstack(X) 
    Y_training = torch.vstack(Y)
    decoder=torch.linalg.inv(X_training.T @ X_training + best_lambda * M) @ X_training.T @ Y_training
    t=-np.arange(tmin, tmax + 1)/fs # t数组中第i个数据表示decoder[:,i]对应的延迟时间
    return decoder,t
if __name__=='__main__':
    env_dir = op.join(ProcessedData_dir,'AudioEnvelope')
    fs = 64  
    tau_range = [1, 500]  
  
    eeg_data_set_dir_train = op.join(ProcessedData_dir,'EEGDataset0') # 更换为你使用的训练集
    best_lambda=147 # 这里输入你得到的最优系数  
    Stim_set=[]
    Resp_set=[]
    for i0 in range(4):  
        eeg_data_dir = op.join(eeg_data_set_dir_train, 'S' + str(i0 + 1))  
        stim_set, resp_set, _ = f.get_data(env_dir, eeg_data_dir)  
        Stim_set=Stim_set+stim_set
        Resp_set=Resp_set+resp_set

    decoder,t=mtrf_train(Stim_set, Resp_set, fs, -1, tau_range[0], tau_range[1], best_lambda)
    decoder_file=op.join(AAD_dir,'scripts','decoder.pkl') # 保存你的最优模型，路径可以自定义
    with open(decoder_file, 'wb') as f:  
        pickle.dump((decoder), f)

    # 将模型参数与电极通道与时间相对应
    c=decoder[:62] # 提取偏置
    decoder=decoder[62:].reshape(62,-1) # 对应每个通道在对应的延迟下的权重系数
    # 加载电极位置  
    montage = mne.channels.read_custom_montage(op.join(AAD_dir, 'scripts','new_standard-10-5-cap385.sfp'))  
    # 创建一个空的info  
    info = mne.create_info(ch_names=montage.ch_names, sfreq=64, ch_types='eeg')
    info.set_montage(montage)
    # 排除实验不需要的通道
    exclude_channels = ['M1', 'M2', 'EKG', 'EMG','VEO','HEO']  
    include_channels = [ch for ch in info['ch_names'] if ch not in exclude_channels]  
    # 更新 info 对象  
    info = mne.pick_info(info, mne.pick_channels(info['ch_names'], include_channels))  
    # 提取指定滞后时间
    lag=22 #自己指定
    decoder=decoder.cpu().numpy()[:, ::-1] # 这里对decoder做翻转的原因是，第1列实际对应延迟500ms时各电极的权重
    # 创建一个 EvokedArray对象来存储权重数据  
    evoked = mne.EvokedArray(decoder, info)  
    #print("EvokedArray time points:", evoked.times)
    # 绘制拓扑图  
    try:
        evoked.plot_topomap(times=t[lag], scalings=1, time_unit='s', show=True)
    except AttributeError:
        # 兼容不同 matplotlib/mne 版本，禁用等高线回退
        evoked.plot_topomap(times=t[lag], scalings=1, time_unit='s', show=True, contours=0)
    plt.savefig('evoked.png') # 自定义路径
    #plt.show()

