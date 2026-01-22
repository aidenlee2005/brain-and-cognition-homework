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

def mtrf_predict(stim,resp,decoder,fs,map,tmin,tmax):
    # 使用最优模型在测试集上测试结果，该函数的输入为单个被试单个试次的数据，返回一个预测包络
    if tmin > tmax:  
        raise ValueError('Value of TMIN must be < TMAX')  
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
  

    X = torch.hstack((torch.ones((x.shape[0], x.shape[1]), device=device), f.lag_gen(x, range(tmin, tmax + 1)).to(device)))   
    model=decoder.to(device)
    pred = X @ model
    return pred
  
# 初始化相关系数矩阵  
Corr_att = np.zeros((4, 10))  
Corr_unatt = np.zeros((4, 10))  

if __name__=='__main__':
    env_dir = op.join(ProcessedData_dir,'AudioEnvelope')
    fs = 64  
    tau_range = [1, 500]  

    decoder_file=op.join(AAD_dir,'scripts','decoder.pkl') # 更换为你自己的文件路径
    with open(decoder_file, 'rb') as file:  
        decoder=pickle.load(file)
  
    eeg_data_set_dir_train = op.join(ProcessedData_dir,'EEGDataset1') # 更换为你使用的测试集
    for i0 in range(4):  
        eeg_data_dir = op.join(eeg_data_set_dir_train, 'S' + str(i0 + 1))  
        stim_set, resp_set, stim_unatt = f.get_data(env_dir, eeg_data_dir) 
        for i1 in range(len(stim_set)):
            pred = mtrf_predict(stim_set[i1], resp_set[i1], decoder, fs, -1, tau_range[0], tau_range[1]).cpu().numpy()
            # 把所有信号展平为 1D，并按最小长度对齐
            p = np.asarray(pred).ravel()
            att = np.asarray(stim_set[i1]).ravel()
            unatt = np.asarray(stim_unatt[i1]).ravel()
            L = min(p.size, att.size, unatt.size)
            if L < 2:
                r_att, r_unatt = 0.0, 0.0
            else:
                p_al = p[:L]
                att_al = att[:L]
                unatt_al = unatt[:L]
                def safe_pearson(a, b):
                    if a.std() == 0 or b.std() == 0:
                        return 0.0
                    return pearsonr(a, b)[0]
                r_att = safe_pearson(p_al, att_al)
                r_unatt = safe_pearson(p_al, unatt_al)
            Corr_att[i0, i1] = r_att
            Corr_unatt[i0, i1] = r_unatt
            
    overall_accs=[]
    for s in range(Corr_att.shape[0]):
        # 对应试次上判定 r_att > r_unatt 为成功
        successes = np.sum(Corr_att[s, :] > Corr_unatt[s, :])
        n_trials = Corr_att.shape[1]
        acc = successes / n_trials
        overall_accs.append(acc)
        print(f"Subject {s+1}: {successes}/{n_trials} correct, accuracy = {acc:.2%}")
    mean_acc = np.mean(overall_accs)
    print(f"Mean decoding accuracy across subjects = {mean_acc:.2%}")
    
    # 可视化相关系数矩阵
    fig, axs = plt.subplots(1, 2, figsize=(12, 5))
    im0 = axs[0].imshow(Corr_att, aspect='auto', vmin=-0.2, vmax=0.2)
    axs[0].set_title('Corr with attended envelope')
    axs[0].set_xlabel('Trial')
    axs[0].set_ylabel('Subject')
    fig.colorbar(im0, ax=axs[0])

    im1 = axs[1].imshow(Corr_unatt, aspect='auto', vmin=-0.2, vmax=0.2)
    axs[1].set_title('Corr with unattended envelope')
    axs[1].set_xlabel('Trial')
    axs[1].set_ylabel('Subject')
    fig.colorbar(im1, ax=axs[1])

    plt.suptitle(f'Decoding acc per subject (mean = {mean_acc:.2%})')
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.show()
    
    # 另外可视化每个被试的条形图
    plt.figure(figsize=(8,4))
    plt.bar(np.arange(1, len(overall_accs)+1), overall_accs)
    plt.ylim(0,1)
    plt.xlabel('Subject')
    plt.ylabel('Decoding accuracy')
    plt.title('Decoding accuracy per subject')
    plt.xticks(np.arange(1, len(overall_accs)+1))
    plt.show()


