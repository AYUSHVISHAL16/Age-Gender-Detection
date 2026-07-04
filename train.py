import os
from sklearn.model_selection import train_test_split

from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    ReduceLROnPlateau
)

from data_loader import load_dataset
from model import build_model
from utils import plot_history


# =====================================
# STEP 1 : Load Dataset
# =====================================

dataset_path = "../dataset/utkFACE/UTKFace"

print("Loading Dataset...")

images, ages, genders = load_dataset(dataset_path)

print("Dataset Loaded Successfully!")
print("Images Shape :", images.shape)
print("Age Shape :", ages.shape)
print("Gender Shape :", genders.shape)


# =====================================
# STEP 2 : Split Dataset
# =====================================

X_train, X_test, age_train, age_test, gender_train, gender_test = train_test_split(
    images,
    ages,
    genders,
    test_size=0.2,
    random_state=42
)

print("\nDataset Split Successfully!")
print("Training Images :", X_train.shape)
print("Testing Images :", X_test.shape)


# =====================================
# STEP 3 : Build Model
# =====================================

print("\nBuilding Model...")

model = build_model()

print("Model Built Successfully!")

model.summary()


# =====================================
# STEP 4 : Compile Model
# =====================================

print("\nCompiling Model...")

model.compile(
    optimizer="adam",
    loss={
        "age_output": "mse",
        "gender_output": "sparse_categorical_crossentropy"
    },
    metrics={
        "age_output": ["mae"],
        "gender_output": ["accuracy"]
    }
)

print("Model Compiled Successfully!")


# =====================================
# STEP 5 : Create Callbacks
# =====================================

os.makedirs("../models", exist_ok=True)

early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=3,
    restore_best_weights=True,
    verbose=1
)

checkpoint = ModelCheckpoint(
    "../models/best_model.keras",
    monitor="val_loss",
    save_best_only=True,
    verbose=1
)

reduce_lr = ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.2,
    patience=2,
    verbose=1
)


# =====================================
# STEP 6 : Train Model
# =====================================

print("\nStarting Training...")

history = model.fit(
    X_train,
    {
        "age_output": age_train,
        "gender_output": gender_train
    },
    validation_split=0.2,
    epochs=15,
    batch_size=32,
    callbacks=[
        early_stopping,
        checkpoint,
        reduce_lr
    ],
    verbose=1
)


# =====================================
# STEP 7 : Evaluate Model
# =====================================

print("\nEvaluating Model...")

results = model.evaluate(
    X_test,
    {
        "age_output": age_test,
        "gender_output": gender_test
    }
)

print("\nEvaluation Results:")
print(results)


# =====================================
# STEP 8 : Save Final Model
# =====================================

print("\nSaving Model...")

model.save("../models/final_model.keras")

print("Model Saved Successfully!")


# =====================================
# STEP 9 : Plot Training Graphs
# =====================================

print("\nGenerating Training Graphs...")

plot_history(history)

print("Graphs Saved Successfully!")

print("\nProject Completed Successfully!")