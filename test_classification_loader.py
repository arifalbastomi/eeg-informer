
import numpy as np
import torch
from data.data_loader import Dataset_TUSZ
import time
import os

def test_classification_loader():
    print("Initializing Dataset_TUSZ for classification...")
    # Note: freq and timeenc removed
    dataset = Dataset_TUSZ(
        root_path='/home/deepbrain/disertasi/code/eeg-infomer',
        flag='train',
        size=[96, 48, 24],
        features='M',
        data_path='processed_data/train'
    )
    
    if len(dataset) == 0:
        print("Error: Dataset is empty!")
        return

    print("Testing particular sample...")
    seq_x, label, seq_x_mark = dataset[0]
    print(f"seq_x shape: {seq_x.shape}")
    print(f"label: {label} (type: {type(label)})")
    print(f"seq_x_mark shape: {seq_x_mark.shape}")
    
    assert seq_x.shape == (96, 33), f"Expected (96, 33), got {seq_x.shape}"
    assert isinstance(label, int), "Label should be an int"
    
    # Check if we can find all classes
    class_counts = {}
    for i in range(min(len(dataset), 500)): # Check first 500
        _, l, _ = dataset[i]
        class_counts[l] = class_counts.get(l, 0) + 1
        
    print("Class counts in first 500 samples:", class_counts)
    print("Test passed!")

if __name__ == "__main__":
    test_classification_loader()
