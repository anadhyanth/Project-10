import tensorflow as tf
from tensorflow.keras.layers import (
    Input,
    Conv1D,
    BatchNormalization,
    MaxPooling1D,
    Dropout,
    Dense,
    GlobalAveragePooling1D,
    LayerNormalization,
    MultiHeadAttention,
    Add
)
from tensorflow.keras.models import Model

# ==================================================
# TRANSFORMER BLOCK
# ==================================================

def transformer_encoder(inputs,
                        head_size=64,
                        num_heads=4,
                        ff_dim=128,
                        dropout=0.2):

    x = LayerNormalization(epsilon=1e-6)(inputs)

    attention = MultiHeadAttention(
        num_heads=num_heads,
        key_dim=head_size,
        dropout=dropout
    )(x, x)

    attention = Dropout(dropout)(attention)

    res = Add()([attention, inputs])

    x = LayerNormalization(epsilon=1e-6)(res)

    x = Dense(ff_dim, activation="relu")(x)

    x = Dropout(dropout)(x)

    x = Dense(inputs.shape[-1])(x)

    return Add()([x, res])

# ==================================================
# MODEL
# ==================================================

def build_neuroformer(
        input_shape=(128, 14),
        num_classes=2):

    inputs = Input(shape=input_shape)

    # CNN BLOCK 1
    x = Conv1D(
        filters=32,
        kernel_size=3,
        padding="same",
        activation="relu"
    )(inputs)

    x = BatchNormalization()(x)

    x = Conv1D(
        filters=32,
        kernel_size=3,
        padding="same",
        activation="relu"
    )(x)

    x = BatchNormalization()(x)

    x = MaxPooling1D(2)(x)

    x = Dropout(0.25)(x)

    # CNN BLOCK 2

    x = Conv1D(
        filters=64,
        kernel_size=3,
        padding="same",
        activation="relu"
    )(x)

    x = BatchNormalization()(x)

    x = Conv1D(
        filters=64,
        kernel_size=3,
        padding="same",
        activation="relu"
    )(x)

    x = BatchNormalization()(x)

    x = MaxPooling1D(2)(x)

    x = Dropout(0.25)(x)

    # CNN BLOCK 3

    x = Conv1D(
        filters=128,
        kernel_size=3,
        padding="same",
        activation="relu"
    )(x)

    x = BatchNormalization()(x)

    x = Conv1D(
        filters=128,
        kernel_size=3,
        padding="same",
        activation="relu"
    )(x)

    x = BatchNormalization()(x)

    x = MaxPooling1D(2)(x)

    x = Dropout(0.30)(x)

    # TRANSFORMER

    x = transformer_encoder(
        x,
        head_size=64,
        num_heads=4,
        ff_dim=256,
        dropout=0.2
    )

    x = transformer_encoder(
        x,
        head_size=64,
        num_heads=4,
        ff_dim=256,
        dropout=0.2
    )

    # CLASSIFIER

    x = GlobalAveragePooling1D()(x)

    x = Dense(
        512,
        activation="relu"
    )(x)

    x = Dropout(0.5)(x)

    x = Dense(
        256,
        activation="relu"
    )(x)

    x = Dropout(0.4)(x)

    x = Dense(
        128,
        activation="relu"
    )(x)

    x = Dropout(0.3)(x)

    if num_classes == 2:

        outputs = Dense(
            1,
            activation="sigmoid"
        )(x)

        loss_function = "binary_crossentropy"

    else:

        outputs = Dense(
            num_classes,
            activation="softmax"
        )(x)

        loss_function = "sparse_categorical_crossentropy"

    model = Model(
        inputs,
        outputs,
        name="NeuroFormer"
    )

    model.compile(
        optimizer="adam",
        loss=loss_function,
        metrics=["accuracy"]
    )

    return model

# ==================================================
# CREATE MODEL
# ==================================================

model = build_neuroformer(
    input_shape=(128,14),
    num_classes=2
)

model.summary()