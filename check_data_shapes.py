
import os
import numpy as np
from collections import Counter

def check_shapes(root_path):
    shapes = Counter()
    files = []
    for root, dirs, fnames in os.walk(root_path):
        for f in fnames:
            if f.endswith('.npy'):
                files.append(os.path.join(root, f))
    
    print(f"Found {len(files)} files. Checking shapes...")
    
    # Check random sample of 1000 files if too many
    if len(files) > 1000:
        import random
        random.shuffle(files)
        files = files[:1000]
        
    for f in files:
        try:
            data = np.load(f)
            # data shape is (channels, time)
            shapes[data.shape[0]] += 1
        except Exception as e:
            print(f"Error reading {f}: {e}")
            
    print("Channel counts distribution:")
    for channels, count in shapes.most_common():
        print(f"Channels: {channels}, Count: {count}")

if __name__ == "__main__":
    check_shapes('processed_data/train')
