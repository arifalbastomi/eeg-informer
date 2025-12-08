
import numpy as np
import torch
from data.data_loader import Dataset_TUSZ
import time

def test_tusz_loader():
    print("Initializing Dataset_TUSZ...")
    start_time = time.time()
    # Note: freq and timeenc removed
    dataset = Dataset_TUSZ(
        root_path='/home/deepbrain/disertasi/code/eeg-infomer',
        flag='train',
        size=[96, 48, 24],
        features='M',
        data_path='processed_data/train'
    )
    print(f"Dataset initialized in {time.time() - start_time:.2f} seconds")
    print(f"Number of samples: {len(dataset)}")
    
    if len(dataset) == 0:
        print("Error: Dataset is empty!")
        return

    print("Testing particular sample...")
    seq_x, seq_y, seq_x_mark, seq_y_mark = dataset[0]
    print(f"seq_x shape: {seq_x.shape}")
    print(f"seq_y shape: {seq_y.shape}")
    print(f"seq_x_mark shape: {seq_x_mark.shape}")
    print(f"seq_y_mark shape: {seq_y_mark.shape}")
    
    assert seq_x.shape == (96, 33)
    # label_len (48) + pred_len (24) = 72
    assert seq_y.shape == (72, 33)
    
    print("Test passed!")

if __name__ == "__main__":
    test_tusz_loader()
