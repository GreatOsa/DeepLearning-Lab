# Handwritten Digit Classifier

A neural network with a **custom Keras layer** that reads a small image of a handwritten digit and predicts which digit, 0 to 9, it shows. I built it while learning Keras, so this README also records what I found hard and how I fixed it.

## Dataset

The handwritten digits dataset from `sklearn.datasets.load_digits`: 1,797 images of 8×8 pixels, each flattened to 64 values, in 10 classes.

## Method

1. Split 80/20 into training and test sets, stratified, with `random_state=42`.
2. Divided pixel values by 16 to scale them from 0–16 to 0–1.
3. Wrote `CustomDenseLayer`, which takes the number of units and an activation function.
4. Built the model: `CustomDenseLayer(128, relu) → Dropout(0.2) → CustomDenseLayer(10, softmax)`.
5. Trained with Adam and sparse categorical cross-entropy for 30 epochs, batch size 32, validation split 0.2.

## The custom layer

```python
class CustomDenseLayer(Layer):
    def __init__(self, units=64, activation='relu'):
        super().__init__()
        self.units = units
        self.activation = tf.keras.activations.get(activation)

    def build(self, input_shape):
        self.w = self.add_weight(shape=(input_shape[-1], self.units),
                                 initializer='random_normal', trainable=True)
        self.b = self.add_weight(shape=(self.units,),
                                 initializer='zeros', trainable=True)

    def call(self, inputs):
        return self.activation(tf.matmul(inputs, self.w) + self.b)
```

- `__init__` stores the settings.
- `build` creates the weights `w` and bias `b` once the input size is known.
- `call` does the calculation.

## Challenges and fixes

### 1. Scaling the pixels
I used `StandardScaler` and fitted it again on the test set. **Fix:** divide both sets by 16, since the pixel range is already known.

**Lesson:** never fit a scaler on test data.

### 2. Writing the custom layer
My first version had a missing comma, no bias `b`, and ReLU fixed inside the layer. **Fix:** added the comma, created `b` in `build` and made the activation an argument.

### 3. Adding Dropout
I left out the `Dropout` layer at first. **Fix:** added `Dropout(0.2)` between the two custom layers to reduce overfitting.

### 4. The model was not learning
Accuracy stayed at about 10%, the same as guessing among 10 digits. **Fix:** checked that the layer used `self.activation` instead of ReLU, then re-ran the class, model and training cells in order.

**Lesson:** changing a class does not update a model that is already built.

### 5. Saving the model diagram
`plot_model` failed even after installing `pydot`, because the Graphviz program was also needed. **Fix:** installed the Windows 64-bit [Graphviz](https://graphviz.org/download/) program, added it to the PATH and restarted Jupyter.

### 6. Understanding the diagram
![Model architecture](model_architecture.png)

Read it from top to bottom. In `(32, 64)`, 32 is the batch size and 64 is the number of values per image.

- The first layer turns 64 pixels into 128 features.
- Dropout switches off some features during training only, so the shape stays the same.
- The last layer gives 10 probabilities, one per digit.

## Results

- Validation accuracy (final epoch): **96.2%**
- Test accuracy: **97.5%** (351 of 360 images)
- Test loss: **0.106**

The most common mistake was an **8 predicted as 1** (4 of 35 eights). The low image resolution is a possible reason, though I did not test this.

## Requirements

```
pip install tensorflow scikit-learn pydot
```

Saving the diagram also needs the Graphviz program.