import mne  
import numpy as np  
import os  
import os.path as op
from mne.preprocessing import ICA, create_eog_epochs 

AAD_dir=op.dirname(op.dirname(__file__))
RawData_Dir=op.join(AAD_dir,'RawData')
ProcessedData_dir=op.join(AAD_dir,'ProcessedData')

def EEG_Preprocessing(input, output):
    #读取cnt文件，并配置电极位置信息
    raw = mne.io.read_raw_cnt(input, data_format='int32', preload=True)
    montage = mne.channels.read_custom_montage(op.join(AAD_dir, 'scripts','new_standard-10-5-cap385.sfp')) 
    raw.set_montage(montage)  
    #raw.plot()
    #排除无用电极
    channels_to_drop = ['M1', 'M2', 'EKG', 'EMG'] 
    raw.drop_channels(channels_to_drop) 
    raw.set_channel_types({'VEO': 'eog', 'HEO': 'eog'}) #添加EOG电极 
    #插值坏道，下面两个通道只是示例，应用时要根据实际情况选择
    bad_channels = ['FC3', 'C4']  #示例
    raw.info['bads'] = bad_channels  
    raw.interpolate_bads(exclude=['VEO', 'HEO']) #插值时不需要使用眼电电极   
    #重参考，同样需要排除眼电电极 
    eeg_channel_names = [raw.ch_names[pick] for pick in mne.pick_types(raw.info, meg=False, eeg=True)] #获取所有EEG通道的名称    
    exclude_indices = [62, 63] #排除通道62和63，即垂直眼电（VEO）与水平眼电（HEO）
    included_channel_names = [ch for i, ch in enumerate(eeg_channel_names) if i not in exclude_indices]  
    picks_included = mne.pick_channels(raw.info['ch_names'], included_channel_names) 
    data_included, times = raw[picks_included, :] #获取剩余通道的数据
    avg_ref_signal = np.mean(data_included, axis=0) #计算平均参考信号   
    raw._data[picks_included] -= avg_ref_signal #将平均参考信号应用到非排除的EEG通道 
    #降采样到64Hz
    raw.resample(sfreq=64, npad='auto') 
    #raw.plot()
    #创建epochs，并移除基线漂移
    events, event_id = mne.events_from_annotations(raw) #将注释转换为事件   
    if '255' in event_id: #检查event_id以确保事件255存在
        event_id = {'255': event_id['255']}  
    else:  
        raise ValueError("Event 255 not found in the annotations.")    
    tmin = -1 #设置时间窗口（例如，从-1秒到60秒）
    tmax = 59.984375 
    epochs = mne.Epochs(raw, events, event_id, tmin, tmax, baseline=(tmin, tmax), preload=True) #创建epochs，并移除基线漂移 
    epochs.info['description'] = 'CNT file resampled epochs' #给epochs命名 
    #epochs[0].plot()
    #对epochs进行带通滤波  
    epochs_filtered = epochs.copy().filter(2.0, 8.0, fir_design='firwin', phase='zero') 
    #ICA分析以排除眼动伪影
    #epochs_filtered[0].plot() 
    ica = ICA(n_components=20, method='infomax', random_state=97)  
    ica.fit(epochs_filtered)   
    eog_epochs = create_eog_epochs(raw, ch_name=['VEO', 'HEO']) #查找与眼动和眨眼相关的独立成分  
    eog_inds, scores = ica.find_bads_eog(eog_epochs)   
    #ica.plot_components() #可视化ICA成分以检查EOG相关成分 
    #ica.plot_scores(scores)   
    ica.exclude = eog_inds # 排除EOG相关成分   
    epochs_cleaned = ica.apply(epochs_filtered) #应用ICA结果，去除眼动和眨眼伪影 
    #epochs_cleaned[0].plot() #可视化脑电数据  
    # 保存处理后的EEG数据  
    epochs_cleaned.save(output, overwrite=True) 
    
if __name__=='__main__':
    os.makedirs(ProcessedData_dir,exist_ok=True)
    for i in range(4):
        raw_ds_dir=op.join(RawData_Dir,f'EEGDataset{i}')
        processed_ds_dir=op.join(ProcessedData_dir,f'EEGDataset{i}')
        os.makedirs(processed_ds_dir,exist_ok=True)
        for sub in range(1,5):
            raw_ds_sub_dir=op.join(raw_ds_dir,f'S{sub}')
            processed_ds_sub_dir=op.join(processed_ds_dir,f'S{sub}')
            os.makedirs(processed_ds_sub_dir,exist_ok=True)
            for item in os.listdir(raw_ds_sub_dir):
                raw_path=op.join(raw_ds_sub_dir,item)
                processed_path=op.join(processed_ds_sub_dir,item[:-4]+'.fif')
                EEG_Preprocessing(raw_path,processed_path)
    print('Finished')

    
