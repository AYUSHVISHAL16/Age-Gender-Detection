import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import (
    Dense,
    Dropout,
    GlobalAveragePooling2D
)
from tensorflow.keras.models import Model


def build_model():

    # Load Pre-trained MobileNetV2
    base_model = MobileNetV2(
        weights="imagenet",
        include_top=False,
        input_shape=(128, 128, 3)
    )

    # Freeze all layers
    base_model.trainable = False

    # Feature Extraction
    x = base_model.output

    x = GlobalAveragePooling2D()(x)

    x = Dropout(0.3)(x)

    # -------------------------------
    # Age Prediction (Regression)
    # -------------------------------

    age_output = Dense(
        1,
        activation="linear",
        name="age_output"
    )(x)

    # -------------------------------
    # Gender Prediction (Classification)
    # -------------------------------

    gender_output = Dense(
        2,
        activation="softmax",
        name="gender_output"
    )(x)

    # Create Model
    model = Model(
        inputs=base_model.input,
        outputs=[
            age_output,
            gender_output
        ]
    )

    return model