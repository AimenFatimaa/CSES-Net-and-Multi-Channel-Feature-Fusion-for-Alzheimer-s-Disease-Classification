# CSES-Net and Multi-Channel Feature Fusion for Alzheimer's Disease Classification

## Overview

This repository presents an **independent implementation** inspired by the work of Qiao et al. (2024), *"Deep Neural Network CSES-Net and Multi-Channel Feature Fusion for Alzheimer's Disease Diagnosis."*

The implementation explores the combination of deep features extracted from three-dimensional structural MRI volumes with handcrafted radiomics and surface-derived features. A compact CSES-style convolutional network is used to learn image representations, which are subsequently concatenated with the ranked tabular features for classification.

Two separate binary classification experiments are implemented:

1. **CN vs. AD:** Classification of cognitively normal individuals and individuals with Alzheimer's disease.
2. **sMCI vs. pMCI:** Classification of stable and progressive mild cognitive impairment, investigating the distinction between individuals who remain stable and those who progress toward Alzheimer's disease.

This project was developed for research, methodological exploration, and comparative analysis. It is an independent implementation rather than an exact reproduction of the original publication.

## Original Research

**Reference paper:**

J. Qiao, M. Zhang, Y. Fan, K. Fang, X. Zhao, S. Wang, and Z. Wang, "Deep neural network CSES-net and multi-channel feature fusion for Alzheimer's disease diagnosis," *Biomedical Signal Processing and Control*, vol. 87, Article 105482, 2024.

**DOI:** https://doi.org/10.1016/j.bspc.2023.105482

The study investigates a multi-channel feature fusion framework involving MRI patch-based features, cortical surface features, and radiomics. Its CSES-Net architecture incorporates convolutional feature extraction and channel-wise attention mechanisms.

## Methodology

### 1. Data and Feature Preparation

The experiments use structural MRI volumes and corresponding feature tables prepared from the ADNI dataset.

Three input sources are used:

- **Structural MRI:** Preprocessed three-dimensional MRI volumes stored in NumPy format.
- **Radiomics:** Quantitative image-derived features, including first-order, shape, and texture descriptors.
- **Surface features:** Regional features derived from cortical surface measurements.

For the sMCI–pMCI experiment, the input feature tables initially contained:

| Feature source | Samples | Columns |
|---|---:|---:|
| Radiomics | 836 | 295 |
| Surface features | 836 | 150 |

The subject identifier and class label are included in these column counts.

The two feature tables are merged using subject identifiers and class labels, resulting in 441 numerical features per sample.

### 2. LightGBM-Based Feature Ranking

LightGBM classifiers are trained separately on the radiomics and surface feature tables to obtain feature importance scores.

The features are reordered according to their importance scores. All available features are retained at this stage; the ranking is used to establish their ordering rather than to select a reduced subset.

The ranked radiomics and surface features are subsequently combined to form the tabular input for the fusion model.

### 3. Subject-Wise Data Splitting

For the sMCI–pMCI experiment, the data are divided into training, validation, and testing subsets using a 70:15:15 split.

Subject identifiers are normalized to group scans belonging to the same subject before splitting. This is intended to prevent scans from the same subject from appearing across different subsets.

Three MRI files were unavailable and were excluded during data preparation.

The resulting scan counts are:

| Subset | Scans |
|---|---:|
| Training | 585 |
| Validation | 121 |
| Testing | 127 |
| **Total** | **833** |

StandardScaler is fitted using the training data and subsequently applied to the validation and test data.

### 4. CSES-Style Deep Feature Extraction

A three-dimensional convolutional network is implemented to extract deep representations from MRI volumes.

The implemented architecture consists of:

- An initial 3D convolutional layer.
- Sixteen residual CSES blocks.
- Channel-wise squeeze-and-excitation attention.
- Global adaptive average pooling.

Each residual block contains convolutional operations, batch normalization, ReLU activation, and channel attention. The attention module uses adaptive average pooling followed by two 1 × 1 × 1 convolutions and softmax-based channel weighting.

For the sMCI–pMCI implementation, the network uses:
- Input volume size: 96 × 96 × 96
- Initial feature channels: 8
- Number of residual blocks: 16
- Deep representation dimension: 8

### 5. Multi-Channel Feature Fusion

The deep representation extracted from the MRI volume is concatenated with the standardized tabular features.

For the sMCI–pMCI experiment, the fused representation contains:

- 8 deep MRI features
- 441 radiomics and surface features

The resulting 449-dimensional representation is passed through a fully connected classification network:

- Fully connected layer: 449 → 256
- ReLU activation
- Dropout: 0.3
- Output layer: 256 → 2

The model is trained using cross-entropy loss and the Adam optimizer.

### 6. Training and Evaluation

The implemented training configuration for the sMCI–pMCI experiment includes:

| Parameter | Setting |
|---|---|
| Epochs | 100 |
| Batch size | 2 |
| Optimizer | Adam |
| Learning rate | 0.0001 |
| Weight decay | 0.0001 |
| Loss function | Cross-Entropy Loss |
| Learning-rate scheduler | ReduceLROnPlateau |

Training and validation loss and accuracy are monitored throughout training.

The final model is evaluated on the held-out test subset using accuracy, precision, recall, F1-score, and confusion matrices.

## Experimental Results

### Experiment 1: CN vs. AD Classification

The CN–AD experiment evaluates the model's ability to distinguish cognitively normal individuals from individuals with Alzheimer's disease.

**Test-set performance:**

| Metric | CN | AD |
|---|---:|---:|
| Precision | 0.84 | 0.94 |
| Recall | 0.96 | 0.80 |
| F1-score | 0.90 | 0.86 |
| Support | 68 | 60 |

**Overall test accuracy: 88.28%**

Total test samples: 128.

### Experiment 2: sMCI vs. pMCI Classification

The second experiment investigates the distinction between stable and progressive mild cognitive impairment.

**Test-set performance:**

| Metric | sMCI | pMCI |
|---|---:|---:|
| Precision | 0.70 | 0.60 |
| Recall | 0.68 | 0.62 |
| F1-score | 0.69 | 0.61 |
| Support | 72 | 55 |

**Overall test accuracy: 65.35%**

Total test samples: 127.

These results illustrate the greater difficulty of distinguishing stable from progressive MCI in this experimental setting.

*Note: The reported values are from the current notebook runs and should be interpreted in light of the methodological limitations described below.*

## Implementation Limitations

This repository is an independent adaptation, and several differences and limitations should be considered when interpreting its results:

1. **Model generalization:** Training and validation behaviour indicates possible overfitting, particularly in the CN–AD experiment. The validation loss should be examined alongside accuracy rather than interpreting accuracy alone.

2. **Model selection:** The current training procedure evaluates the final model after 100 epochs. It does not implement explicit best-validation-checkpoint restoration or early stopping.

3. **Independent implementation:** Differences in feature preparation, experimental datasets, and classification tasks mean that the results should not be directly interpreted as reproducing the performance reported in the original paper.

These limitations provide important directions for further experimentation and improvement.

## Requirements

The implementation uses the following Python libraries:

- Python
- NumPy
- Pandas
- LightGBM
- Scikit-learn
- PyTorch
- Matplotlib

## Data Availability

The structural MRI data used in this research originate from the Alzheimer's Disease Neuroimaging Initiative (ADNI).

Access to ADNI data is subject to its data-sharing and usage policies. MRI volumes and participant-level datasets are therefore not included in this repository.

## Citation and Acknowledgement

This repository is an independent implementation inspired by the following publication.
Qiao, J., Zhang, M., Fan, Y., Fang, K., Zhao, X., Wang, S., & Wang, Z. (2024). Deep neural network CSES-net and multi-channel feature fusion for Alzheimer's disease diagnosis. *Biomedical Signal Processing and Control, 87*, 105482. https://doi.org/10.1016/j.bspc.2023.105482
This implementation is intended for academic research and methodological exploration, not clinical diagnosis.
