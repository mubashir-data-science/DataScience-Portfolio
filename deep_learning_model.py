"""
╔══════════════════════════════════════════════════════════╗
║   Muhammad Mubashir - Deep Learning Module              ║
║   Neural Network for Customer Churn Prediction          ║
╚══════════════════════════════════════════════════════════╝
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, roc_auc_score
import warnings
warnings.filterwarnings('ignore')


# ─────────────────────────────────────────────
# Neural Network from Scratch (Pure NumPy)
# ─────────────────────────────────────────────
class NeuralNetwork:
    """
    Multi-layer Neural Network built from scratch using NumPy.
    Architecture: Input → Hidden1 → Hidden2 → Output
    """

    def __init__(self, layer_sizes, learning_rate=0.01, epochs=500, batch_size=64):
        self.layer_sizes   = layer_sizes
        self.lr            = learning_rate
        self.epochs        = epochs
        self.batch_size    = batch_size
        self.weights       = []
        self.biases        = []
        self.train_losses  = []
        self.val_losses    = []
        self.train_accs    = []
        self.val_accs      = []
        self._init_weights()

    def _init_weights(self):
        """He initialization for better convergence."""
        np.random.seed(42)
        for i in range(len(self.layer_sizes) - 1):
            fan_in = self.layer_sizes[i]
            W = np.random.randn(fan_in, self.layer_sizes[i+1]) * np.sqrt(2.0 / fan_in)
            b = np.zeros((1, self.layer_sizes[i+1]))
            self.weights.append(W)
            self.biases.append(b)

    # ── Activations ──────────────────────────
    def _relu(self, z):
        return np.maximum(0, z)

    def _relu_deriv(self, z):
        return (z > 0).astype(float)

    def _sigmoid(self, z):
        return 1 / (1 + np.exp(-np.clip(z, -500, 500)))

    def _sigmoid_deriv(self, z):
        s = self._sigmoid(z)
        return s * (1 - s)

    # ── Loss ─────────────────────────────────
    def _binary_crossentropy(self, y_true, y_pred):
        eps = 1e-8
        y_pred = np.clip(y_pred, eps, 1 - eps)
        return -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))

    # ── Forward Pass ─────────────────────────
    def _forward(self, X):
        self.activations = [X]
        self.z_values    = []
        A = X
        for i, (W, b) in enumerate(zip(self.weights, self.biases)):
            Z = A @ W + b
            self.z_values.append(Z)
            if i < len(self.weights) - 1:
                A = self._relu(Z)
            else:
                A = self._sigmoid(Z)
            self.activations.append(A)
        return A

    # ── Backward Pass ────────────────────────
    def _backward(self, y):
        m  = y.shape[0]
        dA = self.activations[-1] - y.reshape(-1, 1)
        grads_W, grads_b = [], []

        for i in reversed(range(len(self.weights))):
            dZ = dA if i == len(self.weights) - 1 else dA * self._relu_deriv(self.z_values[i])
            dW = (self.activations[i].T @ dZ) / m
            db = np.mean(dZ, axis=0, keepdims=True)
            dA = dZ @ self.weights[i].T
            grads_W.insert(0, dW)
            grads_b.insert(0, db)

        for i in range(len(self.weights)):
            self.weights[i] -= self.lr * grads_W[i]
            self.biases[i]  -= self.lr * grads_b[i]

    # ── Training ─────────────────────────────
    def fit(self, X_train, y_train, X_val=None, y_val=None):
        print("\n🧠 Training Neural Network...")
        print(f"   Architecture : {' → '.join(map(str, self.layer_sizes))}")
        print(f"   Learning Rate: {self.lr}  |  Epochs: {self.epochs}  |  Batch: {self.batch_size}")
        print()

        for epoch in range(self.epochs):
            # Mini-batch SGD
            indices = np.random.permutation(X_train.shape[0])
            X_shuf, y_shuf = X_train[indices], y_train[indices]

            for start in range(0, X_train.shape[0], self.batch_size):
                Xb = X_shuf[start:start+self.batch_size]
                yb = y_shuf[start:start+self.batch_size]
                self._forward(Xb)
                self._backward(yb)

            # Record metrics every 50 epochs
            if epoch % 50 == 0 or epoch == self.epochs - 1:
                train_pred  = self._forward(X_train).flatten()
                train_loss  = self._binary_crossentropy(y_train, train_pred)
                train_acc   = np.mean((train_pred > 0.5) == y_train)
                self.train_losses.append(train_loss)
                self.train_accs.append(train_acc)

                log = f"  Epoch {epoch+1:>4}/{self.epochs}  |  Loss: {train_loss:.4f}  |  Acc: {train_acc:.4f}"

                if X_val is not None:
                    val_pred = self._forward(X_val).flatten()
                    val_loss = self._binary_crossentropy(y_val, val_pred)
                    val_acc  = np.mean((val_pred > 0.5) == y_val)
                    self.val_losses.append(val_loss)
                    self.val_accs.append(val_acc)
                    log += f"  |  Val Loss: {val_loss:.4f}  |  Val Acc: {val_acc:.4f}"

                print(log)

    def predict_proba(self, X):
        return self._forward(X).flatten()

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X) > threshold).astype(int)

    # ── Training Curves ───────────────────────
    def plot_training(self):
        epochs_recorded = range(0, self.epochs, 50)
        if self.epochs - 1 not in list(epochs_recorded):
            epochs_recorded = list(epochs_recorded) + [self.epochs - 1]

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        fig.suptitle("Muhammad Mubashir — Neural Network Training",
                     fontsize=13, fontweight='bold')

        # Loss
        axes[0].plot(self.train_losses, label='Train Loss', color='#2196F3', linewidth=2)
        if self.val_losses:
            axes[0].plot(self.val_losses, label='Val Loss', color='#F44336',
                         linewidth=2, linestyle='--')
        axes[0].set_title('Training & Validation Loss')
        axes[0].set_xlabel('Epoch (×50)')
        axes[0].set_ylabel('Binary Cross-Entropy')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        # Accuracy
        axes[1].plot(self.train_accs, label='Train Acc', color='#4CAF50', linewidth=2)
        if self.val_accs:
            axes[1].plot(self.val_accs, label='Val Acc', color='#FF9800',
                         linewidth=2, linestyle='--')
        axes[1].set_title('Training & Validation Accuracy')
        axes[1].set_xlabel('Epoch (×50)')
        axes[1].set_ylabel('Accuracy')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig('visualizations/nn_training.png', dpi=150, bbox_inches='tight')
        plt.close()
        print("✅ Training curves saved → visualizations/nn_training.png")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def main():
    print("=" * 60)
    print("  Muhammad Mubashir — Neural Network from Scratch")
    print("=" * 60)

    # Load or generate data
    try:
        df = pd.read_csv('data/customer_data.csv')
        print("📦 Loaded existing dataset")
    except FileNotFoundError:
        from data_analysis import generate_customer_data, FeatureEngineer
        import os; os.makedirs('data', exist_ok=True)
        df = generate_customer_data()
        df.to_csv('data/customer_data.csv', index=False)
        print("📦 Generated new dataset")

    # Feature engineering
    from data_analysis import FeatureEngineer
    fe     = FeatureEngineer()
    df_eng = fe.transform(df)
    X = df_eng.drop(columns=['churn']).values
    y = df_eng['churn'].values

    # Scale
    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.15, stratify=y_train, random_state=42)

    # Build & Train
    nn = NeuralNetwork(
        layer_sizes=[X_train.shape[1], 128, 64, 32, 1],
        learning_rate=0.005,
        epochs=500,
        batch_size=64
    )
    nn.fit(X_train, y_train, X_val, y_val)

    # Evaluate
    y_pred  = nn.predict(X_test)
    y_proba = nn.predict_proba(X_test)
    auc     = roc_auc_score(y_test, y_proba)

    print(f"\n🏆 Test ROC-AUC : {auc:.4f}")
    print("\n📋 Classification Report:")
    print(classification_report(y_test, y_pred,
                                target_names=['Retained', 'Churned']))

    # Plot
    nn.plot_training()
    print("\n✅ Deep Learning module complete!")


if __name__ == '__main__':
    main()
