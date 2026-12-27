# Breast Tumour Classifier

A small neural network that predicts whether a breast tumour is **malignant** or **benign**, built with the Keras Functional API.

> This is a learning project. It is not a diagnostic tool.

## Dataset

The Breast Cancer Wisconsin (Diagnostic) dataset, loaded with `sklearn.datasets.load_breast_cancer`.

- 569 samples, 30 numeric features
- Labels flipped so that `1` = malignant and `0` = benign

## Method

1. Split 80/20 into training and test sets, stratified, with `random_state=42`.
2. Scaled the features with `StandardScaler`, fitted on the training data only.
3. Built the model:

   ```
   Input (30)
   → Dense(64, relu) → BatchNormalization → Dropout(0.5)
   → Dense(64, relu) → BatchNormalization → Dropout(0.5)
   → Dense(1, sigmoid)
   ```

4. Trained with the Adam optimizer and binary cross-entropy loss for 50 epochs, batch size 32, validation split 0.2.

## Results

Test set of 114 samples:

| Metric | Value |
|---|---|
| Accuracy | 96.5% |
| Loss | 0.056 |
| Recall (malignant) | 92.9% |

| | Predicted benign | Predicted malignant |
|---|---|---|
| **Actually benign** | 71 | 1 |
| **Actually malignant** | 3 | 39 |

The model missed 3 of 42 malignant tumours at a threshold of 0.5. Lowering the threshold may catch more of them, possibly with more false alarms. The threshold should be chosen on validation data, not the test set.

Results can differ slightly between runs because no TensorFlow random seed is set.

## Requirements

```
pip install tensorflow scikit-learn
```