import os
import numpy as np
import pandas as pd

import torch
from torch.utils.data import Dataset, DataLoader
# from sklearn.preprocessing import StandardScaler

from utils.tools import StandardScaler
from utils.timefeatures import time_features

import warnings
warnings.filterwarnings('ignore')


class Dataset_TUSZ(Dataset):
    def __init__(self, root_path, flag='train', size=None, 
                 features='M', data_path='processed_data/train', 
                 target='OT', scale=False, inverse=False, cols=None, n_channels=33):
        # size [seq_len, label_len, pred_len]
        # info
        if size == None:
            self.seq_len = 24*4*4
            self.label_len = 24*4
            self.pred_len = 24*4
        else:
            self.seq_len = size[0]
            self.label_len = size[1]
            self.pred_len = size[2]
        # init
        assert flag in ['train', 'test', 'val']
        type_map = {'train':0, 'val':1, 'test':2}
        self.set_type = type_map[flag]
        
        self.features = features
        self.target = target
        self.scale = scale
        self.inverse = inverse
        self.n_channels = n_channels
        
        self.class_map = {'absz':0, 'cpsz':1, 'fnsz':2, 'gnsz':3, 'mysz':4, 'spsz':5, 'tcsz':6, 'tnsz':7}

        self.root_path = root_path
        self.data_path = data_path
        self.__read_data__()

    def __read_data__(self):
        # Scan for all .npy files
        self.files = []
        for root, dirs, files in os.walk(os.path.join(self.root_path, self.data_path)):
            for file in files:
                if file.endswith('.npy'):
                    self.files.append(os.path.join(root, file))
        
        self.files.sort()
        # Split files
        num_files = len(self.files)
        num_train = int(num_files * 0.7)
        num_test = int(num_files * 0.1)
        num_vali = num_files - num_train - num_test
        
        border1s = [0, num_train, num_train + num_vali]
        border2s = [num_train, num_train + num_vali, num_files]
        
        border1 = border1s[self.set_type]
        border2 = border2s[self.set_type]
        
        self.files = self.files[border1:border2]
        
    def __getitem__(self, index):
        file_path = self.files[index]
        
        # Extract label
        # Path: .../class_name/filename.npy
        class_name = os.path.basename(os.path.dirname(file_path))
        label = self.class_map.get(class_name, 0) # Default to 0 if not found, usually strict
        
        data = np.load(file_path)
        
        # Standardize channels
        if data.shape[0] > self.n_channels:
            data = data[:self.n_channels, :]
        elif data.shape[0] < self.n_channels:
            pad_len = self.n_channels - data.shape[0]
            data = np.pad(data, ((0, pad_len), (0, 0)), 'constant')
            
        # data shape is (channels, time) -> transpose to (time, channels)
        data = data.T  
        
        # Classification: we just need a sequence of seq_len
        # For training, random crop. For test/val, crop from start (or sliding window? Keeping simple for now)
        if data.shape[0] < self.seq_len:
             # Pad if shorter
            pad_len = self.seq_len - data.shape[0]
            data = np.pad(data, ((0, pad_len), (0, 0)), 'constant')
            s_begin = 0
        else:
            if self.set_type == 0: # Train - Random Crop
                max_start = data.shape[0] - self.seq_len
                s_begin = np.random.randint(0, max_start + 1)
            else: # Val/Test
                s_begin = 0
        
        s_end = s_begin + self.seq_len
        seq_x = data[s_begin:s_end]
        
        # Fake timestamps (zeros)
        seq_x_mark = np.zeros((seq_x.shape[0], 1))
        
        return seq_x, label, seq_x_mark
    
    def __len__(self):
        return len(self.files)

    def inverse_transform(self, data):
        return data # No scaling yet
