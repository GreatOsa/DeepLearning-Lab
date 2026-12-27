# Forest Cover Type Classifier

A two-input neural network, built with the Keras Functional API, that predicts which of **7 forest cover types** grows on a patch of land using map measurements.

## Dataset

The Covertype dataset, loaded with `sklearn.datasets.fetch_covtype`.

- 581,012 samples, 54 features
- 10 numeric features (elevation, slope, distances and others)
- 44 yes/no features (wilderness area and soil type)
- Labels shifted to run from 0 to 6

## Method

1. Split 70/15/15 into training (406,708), validation (87,152) and test (87,152) sets, stratified, with `random_state=42`.
2. Scaled the numeric features with `StandardScaler`, fitted on the training data only.
3. Built the model:

   ```
   Numeric input (10) → Dense(64, relu) ─┐
                                         ├→ Concatenate → Dense(128, relu) → Dense(7, softmax)
   Yes/no input (44)  → Dense(64, relu) ─┘
   ```

4. Trained with the Adam optimizer and sparse categorical cross-entropy loss, batch size 256, up to 50 epochs, with early stopping (patience 10).

## Results

- Validation accuracy (final epoch): **89.8%**
- Test accuracy: **about 90%**
- Average recall across classes: **0.85**

| Cover type | Precision | Recall | F1 | Test samples |
|---|---|---|---|---|
| Spruce/Fir | 0.91 | 0.88 | 0.89 | 31,776 |
| Lodgepole Pine | 0.90 | 0.93 | 0.92 | 42,496 |
| Ponderosa Pine | 0.87 | 0.92 | 0.90 | 5,363 |
| Cottonwood/Willow | 0.83 | 0.80 | 0.81 | 412 |
| Aspen | 0.79 | 0.72 | 0.75 | 1,424 |
| Douglas-fir | 0.82 | 0.79 | 0.80 | 2,605 |
| Krummholz | 0.94 | 0.90 | 0.92 | 3,076 |

## Findings

- **Aspen is the weakest class.** 315 of its 1,424 test samples were predicted as Lodgepole Pine. Likely reasons are the small number of examples and similar growing conditions, though neither was tested.
- **Most mistakes by count** are between Spruce/Fir and Lodgepole Pine (about 6,100).

## Possible improvements

- Give rare classes more weight during training.
- Train for more epochs or use wider layers.

Compare any changes on the validation set, keeping the test set for a final check.

## Requirements

```
pip install tensorflow scikit-learn
```