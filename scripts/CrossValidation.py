import function as f
import numpy as np
import matplotlib
import matplotlib.pyplot as plt  
import os 
import os.path as op
from scipy.stats import pearsonr 
import torch

AAD_dir=op.dirname(op.dirname(__file__))
ProcessedData_dir=op.join(AAD_dir,'ProcessedData')

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')  # 为了提高运算速度，使用GPU进行运算
print(f'Using device: {device}') 

def mtrf_crossval(stim, resp, fs, map, tmin, tmax, lambdas): 
    # 交叉验证的训练逻辑是，对于每个被试的10个试次，每次选择其中的9个进行训练，另一个用来做验证，计算预测结果和真实包络的相关系数
    # 使用滞后矩阵作为X,即用某个时间点开始0-500ms的脑电数据预测该时间点的语音包络值
    # 这是因为人脑对语音的响应具有滞后性
    if tmin > tmax:  
        raise ValueError('Value of TMIN must be < TMAX')  
    lambdas=torch.tensor(lambdas, device=device)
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
    model = torch.zeros((len(x), len(lambdas), dim1, dim2),dtype=torch.float64, device=device)  
  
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
    X_training=[]
    Y_training=[]
    for i in range(len(X)):  
    # 排除第 i 个元素后剩下的矩阵  
        remaining_matrices_X = X[:i] + X[i+1:]  
        remaining_matrices_Y = Y[:i] + Y[i+1:]  
    # 将剩下的 9 个矩阵沿列方向堆叠在一起  
        stacked_matrix_X = torch.vstack(remaining_matrices_X) 
        stacked_matrix_Y = torch.vstack(remaining_matrices_Y)
    # 将结果矩阵添加到结果列表中  
        X_training.append(stacked_matrix_X)
        Y_training.append(stacked_matrix_Y)

    for i in range(len(x)):  
        for j in range(len(lambdas)):  
            model[i, j, :, :] = torch.linalg.inv(X_training[i].T @ X_training[i] + lambdas[j] * M) @ X_training[i].T @ Y_training[i]#岭回归构建模型
  
    pred = [torch.zeros((len(lambdas), y[i].shape[0], dim2), device=device) for i in range(len(x))]  
    r = np.zeros((len(x), len(lambdas), dim2))  
    p = np.zeros((len(x), len(lambdas), dim2))  
    mse = np.zeros((len(x), len(lambdas), dim2)) 
  
    for i in range(len(x)):  
        for j in range(len(lambdas)):  
            pred[i][j, :, :] = X[i] @ model[i, j, :, :]  
            for k in range(dim2):  
                r[i, j, k], p[i, j, k] = pearsonr(Y[i][:, k].cpu().numpy(), pred[i][j, :, k].cpu().numpy())  #计算相关系数
                mse[i, j, k] = np.mean((Y[i][:, k].cpu().numpy() - pred[i][j, :, k].cpu().numpy()) ** 2)  
  
    return r, p, mse, pred, model  
  
if __name__=='__main__':
    env_dir = op.join(ProcessedData_dir,'AudioEnvelope')
    fs = 64  
    tau_range = [1, 500]    
  
    eeg_data_set_dir_train = op.join(ProcessedData_dir,'EEGDataset0') # 更换为你使用的训练集
    lambdas = np.array([i for i in range(145,155)])  # 修改λ的值以寻找最优系数
  
    correlation = np.zeros((4, 10, len(lambdas),1))  
  
    for i0 in range(4):  
        eeg_data_dir = op.join(eeg_data_set_dir_train, 'S' + str(i0 + 1))  
        stim_set, resp_set, _ = f.get_data(env_dir, eeg_data_dir)  
        correlation[i0, :, :], _, _, _, _ = mtrf_crossval(stim_set, resp_set, fs, -1, tau_range[0], tau_range[1], lambdas)  
  
    correlation = np.mean(np.mean(correlation, axis=1), axis=0)  # 对于每个λ，将所有被试所有试次的结果取平均，选取平均结果最大的λ作为最优系数
  
    plt.plot(lambdas, correlation, 'b.-')  
    plt.xlabel('Ridge parameter λ')  
    plt.ylabel('Correlation coefficient')  
    # plt.xscale('log')  
    #plt.show()  
    plt.savefig('correlation_plot.png') # 自定义路径
    # 寻找最优系数
    best_lambda_idx = np.argmax(correlation)  
    best_lambda = lambdas[best_lambda_idx]  
    print(f'Best lambda: {best_lambda}')  