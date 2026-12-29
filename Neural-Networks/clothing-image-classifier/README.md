# Clothing Image Classifier

A neural network built with a custom Keras layer that looks at small photos of clothing items and predicts which of 10 types each item belongs to.

I built this project while learning Keras, so this README also documents the challenges I encountered and how I resolved them.

## Dataset

The project uses **Fashion-MNIST**, loaded with `tensorflow.keras.datasets.fashion_mnist`.

- 70,000 grayscale images, each 28 × 28 pixels
- 60,000 training images
- 10,000 test images
- 10 classes:
  - T-shirt/top
  - Trouser
  - Pullover
  - Dress
  - Coat
  - Sandal
  - Shirt
  - Sneaker
  - Bag
  - Ankle boot

## Method

1. Divided pixel values by 255 to scale them from `0–255` to `0–1`.
2. Flattened each 28 × 28 image into a row of 784 values using `reshape(X.shape[0], -1)`.
3. Reused the `CustomDenseLayer`, which accepts the number of units and an activation function.
4. Built the model:

   ```text
   Input (784)
   → CustomDenseLayer(512, relu) → Dropout(0.2)
   → CustomDenseLayer(256, relu) → Dropout(0.2)
   → CustomDenseLayer(128, relu) → Dropout(0.2)
   → CustomDenseLayer(10, softmax)
   ```

5. Trained the model with:
   - Adam optimizer
   - Sparse categorical cross-entropy loss
   - Batch size of 128
   - Validation split of 0.2
   - Up to 50 epochs
   - Early stopping on `val_loss`, with patience of 5 and the best weights restored

## Challenges and Fixes

### 1. Scaling and Flattening the Images

The pixel values range from 0 to 255, while the custom layer expects one row of values per image rather than a 28 × 28 grid.

**Fix:** Divide by 255, then reshape with `-1` so NumPy calculates the row length of 784.

> **Lesson:** Re-running the scaling code divides the data again. Reload the data before scaling if the maximum pixel value is no longer `1.0`.

### 2. Typos in the Custom Layer

I initially used `tf.keras.activation.get` instead of `tf.keras.activations.get`. I also wrote `CustomDenselayer` in one place and `CustomDenseLayer` in another.

**Fix:** Use `activations` with an **s**, and use the same capitalization for the class name throughout the code. Python treats names with different capitalization as different identifiers.

### 3. Choosing the Number of Units

I did not initially know how to select the number of units for each layer.

I learned that:

- The output layer is fixed by the problem: it needs 10 units for 10 classes.
- The size of the hidden layers is a design choice.
- Model results should guide the next adjustment:
  - **Low training and validation accuracy:** the model may be too weak; try more units.
  - **Training accuracy much higher than validation accuracy:** the model may be memorizing; try more dropout or fewer units.
  - **High training and validation accuracy with a small gap:** the model is likely working well.

I tested a larger `(512, 256, 128)` model with approximately 567,000 weights, rather than the original `(128, 128)` model.

### 4. Overfitting and Training Time

The larger model took longer to train and had a greater risk of memorizing the training data.

**Fix:** I used dropout and early stopping, and I compared training and validation accuracy. The best epoch was epoch 4, with:

- Training accuracy: **91.4%**
- Validation accuracy: **89.3%**
- Gap: **2.1 percentage points**

## Results

- **Validation accuracy at the best epoch:** 89.3%
- **Test accuracy:** 88.5% (target: 87%)
- **Test loss:** 0.345

| Item | Recall |
|---|---:|
| Bag | 0.98 |
| Trouser | 0.97 |
| Sandal | 0.97 |
| Ankle boot | 0.96 |
| Sneaker | 0.96 |
| T-shirt/top | 0.86 |
| Dress | 0.85 |
| Pullover | 0.81 |
| Coat | 0.79 |
| Shirt | 0.71 |

**Shirt** is the hardest item to classify. A likely reason is that shirts, T-shirts, pullovers, and coats have similar outlines, while details such as buttons and collars are difficult to distinguish in 28 × 28 grayscale images. I did not test this hypothesis.

Items with distinctive shapes, such as bags, trousers, and sandals, achieved recall scores of 0.97 or higher.

## Requirements

```bash
pip install tensorflow scikit-learn matplotlib
```