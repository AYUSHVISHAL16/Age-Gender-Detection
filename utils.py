import os
import matplotlib.pyplot as plt


def plot_history(history):

    # Create outputs folder if it doesn't exist
    os.makedirs("../outputs", exist_ok=True)

    # -----------------------------
    # Total Loss Graph
    # -----------------------------
    plt.figure(figsize=(8,5))

    plt.plot(history.history["loss"], label="Training Loss")
    plt.plot(history.history["val_loss"], label="Validation Loss")

    plt.title("Training vs Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()

    plt.savefig("../outputs/loss.png")
    plt.show()


    # -----------------------------
    # Gender Accuracy Graph
    # -----------------------------
    plt.figure(figsize=(8,5))

    plt.plot(history.history["gender_output_accuracy"], label="Training Accuracy")
    plt.plot(history.history["val_gender_output_accuracy"], label="Validation Accuracy")

    plt.title("Gender Classification Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()

    plt.savefig("../outputs/gender_accuracy.png")
    plt.show()


    # -----------------------------
    # Age MAE Graph
    # -----------------------------
    plt.figure(figsize=(8,5))

    plt.plot(history.history["age_output_mae"], label="Training MAE")
    plt.plot(history.history["val_age_output_mae"], label="Validation MAE")

    plt.title("Age Prediction MAE")
    plt.xlabel("Epoch")
    plt.ylabel("Mean Absolute Error")
    plt.legend()

    plt.savefig("../outputs/age_mae.png")
    plt.show()