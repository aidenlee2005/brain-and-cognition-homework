import os  
import os.path as op
import numpy as np   
from scipy.signal import firwin, lfilter, hilbert, resample  
import soundfile as sf
import librosa

AAD_dir=op.dirname(op.dirname(__file__))
RawData_Dir=op.join(AAD_dir,'RawData')
ProcessedData_dir=op.join(AAD_dir,'ProcessedData')

def my_filter(data, fs):  #自定义滤波器，使用FIR滤波器组
    order = 2**12  #阶数为4096
    window = 'hamming'  #汉明窗
    hn = usefir1(2, order, 8, [], window, fs)  
    filtered_data = np.convolve(hn, data, mode='full')  
    return filtered_data  
  
def usefir1(mode, n, fp, fs, window, sample, r=None):   
    wp = 2 * fp / sample  
    if mode == 1:  #高通滤波
        h = firwin(n+1, wp, pass_zero=False, window=window)  
    elif mode == 2:  #低通滤波
        h = firwin(n+1, wp, pass_zero=True, window=window)  
    elif mode == 3:  #带通滤波
        ws = 2 * fs / sample  
        h = firwin(n+1, [wp, ws], pass_zero=False, window=window)  
    elif mode == 4:  #带阻滤波
        ws = 2 * fs / sample  
        h = firwin(n+1, [wp, ws], pass_zero=True, window=window)  
    return h  

if __name__=='__main__':
    os.makedirs(ProcessedData_dir,exist_ok=True)
    AudioDir = op.join(RawData_Dir,'Audio')
    EnvSaveDir = op.join(ProcessedData_dir,'AudioEnvelope')
    if not os.path.exists(EnvSaveDir):  
        os.makedirs(EnvSaveDir)  
  
    cutoffFre = [80, 205, 405, 724, 1236, 2055, 3366, 5463, 8820]  
    fs2 = 64  
  
    Envelope_F = []  
    Envelope_M = []  
  
    for i1 in range(1, 21):  #20段音频分别处理
        print(f'{i1}/20')  
        FileName_F = f'F{i1}_delay.wav'  
        sig_F, fs = sf.read(op.join(AudioDir, FileName_F))  
        FileName_M = f'M{i1}_delay.wav'  
        sig_M, fs = sf.read(op.join(AudioDir, FileName_M))  
        sig_F = np.concatenate([np.zeros(int(0.4*fs)), sig_F])  
        sig_M = np.concatenate([np.zeros(int(0.4*fs)), sig_M])  
  
        Envelope_SubBand_fil_F = []  
        Envelope_SubBand_fil_M = []  
  
        for i2 in range(len(cutoffFre) - 1):  #分频带处理
            #定义带通滤波器
            b = firwin(257, [cutoffFre[i2] / (fs / 2), cutoffFre[i2 + 1] / (fs / 2)], pass_zero=False, window='hamming')  

            #先进行带通滤波，过滤出待处理频带的数据
            Signal_SubBand_F = lfilter(b, 1, sig_F)  
            #使用希尔伯特变换计算包络
            Envelope_SubBand_hil_F = np.abs(hilbert(Signal_SubBand_F)) 
            Envelope_SubBand_com_F = Envelope_SubBand_hil_F**0.3  
            #低通滤波（<8Hz）
            Envelope_SubBand_fil_temp_F = my_filter(Envelope_SubBand_com_F, fs)  
            Envelope_SubBand_fil_temp2_F = my_filter(Envelope_SubBand_fil_temp_F[::-1], fs)[::-1]  
            Envelope_SubBand_fil_temp2_F = Envelope_SubBand_fil_temp2_F[4096:-4096]  
            Envelope_SubBand_fil_F.append(Envelope_SubBand_fil_temp2_F)  
  
            Signal_SubBand_M = lfilter(b, 1, sig_M)  
            Envelope_SubBand_hil_M = np.abs(hilbert(Signal_SubBand_M))  
            Envelope_SubBand_com_M = Envelope_SubBand_hil_M**0.3  
            Envelope_SubBand_fil_temp_M = my_filter(Envelope_SubBand_com_M, fs)  
            Envelope_SubBand_fil_temp2_M = my_filter(Envelope_SubBand_fil_temp_M[::-1], fs)[::-1]  
            Envelope_SubBand_fil_temp2_M = Envelope_SubBand_fil_temp2_M[4096:-4096]  
            Envelope_SubBand_fil_M.append(Envelope_SubBand_fil_temp2_M)  
        
        #合并不同频带的结果，并降采样至64Hz
        Envelope_DS_F = librosa.resample(np.sum(Envelope_SubBand_fil_F, axis=0), orig_sr=fs, target_sr=fs2)  
        Envelope_DS_F = Envelope_DS_F[:64*60]  #取前60s的数据
        Envelope_F.append(Envelope_DS_F)  
  
        Envelope_DS_M = librosa.resample(np.sum(Envelope_SubBand_fil_M, axis=0), orig_sr=fs, target_sr=fs2)  
        Envelope_DS_M = Envelope_DS_M[:64*60]  
        Envelope_M.append(Envelope_DS_M)  
  
    Envelope_F = np.array(Envelope_F)  
    Envelope_M = np.array(Envelope_M)  
  
    np.save(op.join(EnvSaveDir, 'Envelope_F.npy'), Envelope_F) 
    np.save(op.join(EnvSaveDir, 'Envelope_M.npy'), Envelope_M) 