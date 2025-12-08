# Informer-Based EEG Seizure Detection Using the TUSZ Dataset

This repository implements an optimized version of the **Informer architecture**, originally proposed for long sequence time-series forecasting [Link](https://github.com/zhouhaoyi/Informer2020) , and adapts it for **epileptic seizure detection using EEG signals**. The model is trained and evaluated on the **Temple University Hospital Seizure Corpus (TUSZ)**—the world’s largest open EEG seizure dataset.[TUSZ Dataset - NEDC](https://isip.piconepress.com/projects/nedc/html/tuh_eeg/)

---

## 1. Overview

Epileptic seizure detection requires the ability to model **long-range temporal dependencies** from multi-channel EEG signals. Traditional Transformer architectures struggle with long sequences due to their high computational complexity.

The **Informer** model introduces several innovations that make it suitable for long EEG sequences:

- **ProbSparse Self-Attention** to reduce quadratic complexity  
- **Self-Attention Distilling** for hierarchical feature compression  
- **Long-sequence modeling capability** without memory overflow  

This project adapts these innovations to EEG data characteristics, enabling efficient seizure detection on large-scale clinical datasets.

---

## 2. Why Informer for EEG?

EEG signals present several challenges:

- Long-duration recordings (minutes to hours)  
- Sparse seizure events  
- Complex temporal dynamics (pre-ictal, ictal, post-ictal phases)  
- High sampling rates (250–500 Hz)  
- Multiple channels (19–36 depending on montage)

Informer provides key advantages:

### ✔ Efficient Attention (O(L log L))  
Processes long EEG windows without exploding memory.

### ✔ Self-Attention Distilling  
Captures hierarchical temporal structures common in neural activity.

### ✔ Handles Very Long Sequences  
Useful for datasets like TUSZ that contain long non-seizure periods.

---

## 3. Architecture Adaptation for EEG

The original Informer architecture is modified to accommodate the structure of EEG data.

### 3.1 Multi-Channel Input Processing
- Raw EEG is preprocessed and segmented into fixed-length windows  
- A **1D CNN encoder** extracts short-term features  
- Channel and positional encodings are added  
- Outputs fed into the Informer encoder  

### 3.2 Encoder–Decoder Model
- Encoder: ProbSparse attention + distillation layers  
- Decoder: Predicts seizure vs. non-seizure or multi-class seizure type  
- Classification head: Fully connected layers with softmax  

### 3.3 EEG-Specific Preprocessing
Typical preprocessing steps include:

- Band-pass filter (0.5–70 Hz)  
- Notch filter (50/60 Hz)  
- Optional ICA or Wavelet-based artifact reduction  
- Windowing (2–10 seconds)  
- Per-channel normalization  

---

## 4. Dataset: Temple University Hospital Seizure Corpus (TUSZ)

TUSZ is widely used for clinical-grade seizure detection research.

Dataset link:  
https://isip.piconepress.com/projects/nedc/html/tuh_eeg/

### Key Features:
- Multi-class seizure annotations  
- Real hospital EEG recordings  
- Noise and artifacts preserved (realistic conditions)  
- Long continuous sessions  
- Train / Dev / Eval structure  

---



