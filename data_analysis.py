"""
╔══════════════════════════════════════════════════════════╗
║     Muhammad Mubashir - Data Science Portfolio          ║
║     Advanced Data Analysis & Machine Learning           ║
╚══════════════════════════════════════════════════════════╝
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (classification_report, confusion_matrix,
                             accuracy_score, roc_auc_score, roc_curve)
from sklearn.pipeline import Pipeline
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# 1. DATA GENERATION (Simulated Real-World Data)
# ─────────────────────────────────────────────
def generate_customer_data(n_samples=5000, random_state=42):
    """Generate realistic customer churn dataset."""
    np.random.seed(random_state)

    data = {
        'customer_id':       np.arange(1, n_samples + 1),
        'age':               np.random.randint(18, 75, n_samples),
        'tenure_months':     np.random.randint(1, 72, n_samples),
        'monthly_charges':   np.round(np.random.uniform(20, 150, n_samples), 2),
        'total_charges':     np.round(np.random.uniform(100, 8000, n_samples), 2),
        'num_products':      np.random.randint(1, 6, n_samples),
        'support_calls':     np.random.poisson(2, n_samples),
        'satisfaction_score':np.random.randint(1, 11, n_samples),
        'contract_type':     np.random.choice(['Month-to-Month', 'One Year', 'Two Year'],
                                               n_samples, p=[0.5, 0.3, 0.2]),
        'payment_method':    np.random.choice(['Credit Card', 'Bank Transfer',
                                               'Electronic Check', 'Mailed Check'],
                                               n_samples),
        'internet_service':  np.random.choice(['DSL', 'Fiber Optic', 'No'],
                                               n_samples, p=[0.4, 0.4, 0.2]),
        'has_tech_support':  np.random.choice([0, 1], n_samples, p=[0.4, 0.6]),
        'has_streaming':     np.random.choice([0, 1], n_samples, p=[0.5, 0.5]),
    }

    df = pd.DataFrame(data)

    # Realistic churn logic
    churn_prob = (
        0.3 * (df['satisfaction_score'] < 5).astype(int) +
        0.25 * (df['tenure_months'] < 12).astype(int) +
        0.2 * (df['contract_type'] == 'Month-to-Month').astype(int) +
        0.15 * (df['support_calls'] > 4).astype(int) +
        0.1 * (df['monthly_charges'] > 100).astype(int)
    )
    churn_prob = np.clip(churn_prob / churn_prob.max(), 0.05, 0.95)
    df['churn'] = (np.random.random(n_samples) < churn_prob).astype(int)

    return df


# ─────────────────────────────────────────────
# 2. EXPLORATORY DATA ANALYSIS
# ─────────────────────────────────────────────
class ExploratoryAnalysis:
    def __init__(self, df):
        self.df = df

    def overview(self):
        print("=" * 60)
        print("📊 DATASET OVERVIEW")
        print("=" * 60)
        print(f"  Shape        : {self.df.shape[0]:,} rows × {self.df.shape[1]} columns")
        print(f"  Missing vals : {self.df.isnull().sum().sum()}")
        print(f"  Duplicates   : {self.df.duplicated().sum()}")
        churn_rate = self.df['churn'].mean() * 100
        print(f"  Churn Rate   : {churn_rate:.1f}%")
        print()
        print("📋 Data Types:")
        print(self.df.dtypes.to_string())
        print()
        print("📈 Numeric Summary:")
        print(self.df.describe().round(2).to_string())

    def plot_eda(self):
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        fig.suptitle("Muhammad Mubashir — Customer Churn EDA",
                     fontsize=16, fontweight='bold', y=1.01)
        palette = ['#2196F3', '#F44336']

        # 1. Churn distribution
        churn_counts = self.df['churn'].value_counts()
        axes[0, 0].pie(churn_counts, labels=['Retained', 'Churned'],
                       autopct='%1.1f%%', colors=['#2196F3', '#F44336'],
                       startangle=90, explode=(0, 0.05))
        axes[0, 0].set_title('Churn Distribution')

        # 2. Tenure vs Churn
        sns.histplot(data=self.df, x='tenure_months', hue='churn',
                     ax=axes[0, 1], palette=palette, bins=30, alpha=0.7)
        axes[0, 1].set_title('Tenure vs Churn')
        axes[0, 1].legend(['Retained', 'Churned'])

        # 3. Monthly Charges vs Churn
        sns.boxplot(data=self.df, x='churn', y='monthly_charges',
                    ax=axes[0, 2], palette=palette)
        axes[0, 2].set_title('Monthly Charges vs Churn')
        axes[0, 2].set_xticklabels(['Retained', 'Churned'])

        # 4. Contract Type vs Churn
        ct = self.df.groupby('contract_type')['churn'].mean().sort_values(ascending=False)
        ct.plot(kind='bar', ax=axes[1, 0], color='#2196F3', edgecolor='white')
        axes[1, 0].set_title('Churn Rate by Contract Type')
        axes[1, 0].set_ylabel('Churn Rate')
        axes[1, 0].tick_params(axis='x', rotation=30)

        # 5. Satisfaction Score vs Churn
        sns.boxplot(data=self.df, x='churn', y='satisfaction_score',
                    ax=axes[1, 1], palette=palette)
        axes[1, 1].set_title('Satisfaction Score vs Churn')
        axes[1, 1].set_xticklabels(['Retained', 'Churned'])

        # 6. Correlation Heatmap
        num_cols = ['age', 'tenure_months', 'monthly_charges',
                    'total_charges', 'num_products', 'support_calls',
                    'satisfaction_score', 'churn']
        corr = self.df[num_cols].corr()
        sns.heatmap(corr, ax=axes[1, 2], annot=True, fmt='.2f',
                    cmap='coolwarm', linewidths=0.5, cbar_kws={'shrink': 0.8})
        axes[1, 2].set_title('Feature Correlation Heatmap')

        plt.tight_layout()
        plt.savefig('visualizations/eda_plots.png', dpi=150, bbox_inches='tight')
        plt.close()
        print("✅ EDA plots saved → visualizations/eda_plots.png")


# ─────────────────────────────────────────────
# 3. FEATURE ENGINEERING
# ─────────────────────────────────────────────
class FeatureEngineer:
    def __init__(self):
        self.le = LabelEncoder()
        self.label_cols = []

    def transform(self, df):
        df = df.copy()
        df.drop(columns=['customer_id'], inplace=True)

        # New features
        df['charge_per_month']  = (df['total_charges'] / (df['tenure_months'] + 1)).round(2)
        df['calls_per_product'] = (df['support_calls'] / (df['num_products'] + 1)).round(2)
        df['is_senior']         = (df['age'] > 60).astype(int)
        df['is_new_customer']   = (df['tenure_months'] < 6).astype(int)
        df['high_value']        = (df['monthly_charges'] > 100).astype(int)

        # Encode categoricals
        cat_cols = df.select_dtypes(include='object').columns.tolist()
        for col in cat_cols:
            df[col] = self.le.fit_transform(df[col])
            self.label_cols.append(col)

        return df


# ─────────────────────────────────────────────
# 4. MODEL TRAINING & EVALUATION
# ─────────────────────────────────────────────
class ChurnPredictor:
    def __init__(self):
        self.models = {
            'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
            'Random Forest':       RandomForestClassifier(n_estimators=200, random_state=42,
                                                          n_jobs=-1),
            'Gradient Boosting':   GradientBoostingClassifier(n_estimators=200,
                                                              learning_rate=0.05,
                                                              random_state=42),
        }
        self.scaler = StandardScaler()
        self.best_model = None
        self.best_name  = None

    def train_evaluate(self, X_train, X_test, y_train, y_test):
        results = {}
        X_train_sc = self.scaler.fit_transform(X_train)
        X_test_sc  = self.scaler.transform(X_test)

        print("\n" + "=" * 60)
        print("🤖 MODEL TRAINING & EVALUATION")
        print("=" * 60)

        best_auc = 0
        for name, model in self.models.items():
            model.fit(X_train_sc, y_train)
            y_pred  = model.predict(X_test_sc)
            y_proba = model.predict_proba(X_test_sc)[:, 1]

            acc = accuracy_score(y_test, y_pred)
            auc = roc_auc_score(y_test, y_proba)
            cv  = cross_val_score(model, X_train_sc, y_train, cv=5, scoring='roc_auc').mean()

            results[name] = {'Accuracy': acc, 'ROC-AUC': auc, 'CV-AUC': cv}
            print(f"\n  [{name}]")
            print(f"    Accuracy : {acc:.4f}")
            print(f"    ROC-AUC  : {auc:.4f}")
            print(f"    CV-AUC   : {cv:.4f}")

            if auc > best_auc:
                best_auc = auc
                self.best_model = model
                self.best_name  = name

        print(f"\n🏆 Best Model: {self.best_name}  (AUC = {best_auc:.4f})")
        return results

    def plot_results(self, X_test, y_test, results):
        X_test_sc = self.scaler.transform(X_test)
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        fig.suptitle("Muhammad Mubashir — Model Evaluation",
                     fontsize=14, fontweight='bold')

        # 1. ROC Curves
        for name, model in self.models.items():
            y_proba = model.predict_proba(X_test_sc)[:, 1]
            fpr, tpr, _ = roc_curve(y_test, y_proba)
            auc = roc_auc_score(y_test, y_proba)
            axes[0].plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})", linewidth=2)
        axes[0].plot([0, 1], [0, 1], 'k--', linewidth=1)
        axes[0].set_title('ROC Curves — All Models')
        axes[0].set_xlabel('False Positive Rate')
        axes[0].set_ylabel('True Positive Rate')
        axes[0].legend(fontsize=8)
        axes[0].grid(True, alpha=0.3)

        # 2. Model Comparison Bar Chart
        model_names = list(results.keys())
        aucs = [results[m]['ROC-AUC'] for m in model_names]
        bars = axes[1].bar(model_names, aucs, color=['#2196F3', '#4CAF50', '#FF9800'],
                           edgecolor='white', linewidth=1.5)
        for bar, val in zip(bars, aucs):
            axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                         f'{val:.3f}', ha='center', va='bottom', fontweight='bold')
        axes[1].set_title('ROC-AUC by Model')
        axes[1].set_ylabel('ROC-AUC Score')
        axes[1].set_ylim(0.5, 1.05)
        axes[1].tick_params(axis='x', rotation=15)
        axes[1].grid(True, axis='y', alpha=0.3)

        # 3. Feature Importance (Best Model)
        if hasattr(self.best_model, 'feature_importances_'):
            feat_imp = pd.Series(self.best_model.feature_importances_,
                                 index=X_test.columns).sort_values(ascending=True).tail(12)
            feat_imp.plot(kind='barh', ax=axes[2], color='#2196F3', edgecolor='white')
            axes[2].set_title(f'Feature Importance\n({self.best_name})')
            axes[2].grid(True, axis='x', alpha=0.3)

        plt.tight_layout()
        plt.savefig('visualizations/model_results.png', dpi=150, bbox_inches='tight')
        plt.close()
        print("✅ Model results saved → visualizations/model_results.png")

    def confusion_matrix_plot(self, X_test, y_test):
        X_test_sc = self.scaler.transform(X_test)
        y_pred    = self.best_model.predict(X_test_sc)
        cm        = confusion_matrix(y_test, y_pred)

        plt.figure(figsize=(6, 5))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=['Retained', 'Churned'],
                    yticklabels=['Retained', 'Churned'],
                    linewidths=1)
        plt.title(f'Confusion Matrix — {self.best_name}', fontweight='bold')
        plt.ylabel('Actual')
        plt.xlabel('Predicted')
        plt.tight_layout()
        plt.savefig('visualizations/confusion_matrix.png', dpi=150, bbox_inches='tight')
        plt.close()
        print("✅ Confusion matrix saved → visualizations/confusion_matrix.png")

        print("\n📋 Classification Report:")
        print(classification_report(y_test, y_pred,
                                    target_names=['Retained', 'Churned']))


# ─────────────────────────────────────────────
# 5. MAIN PIPELINE
# ─────────────────────────────────────────────
def main():
    print("=" * 60)
    print("  Muhammad Mubashir — Customer Churn Prediction")
    print("  Advanced Data Science Portfolio Project")
    print("=" * 60)

    # Generate data
    print("\n📦 Generating dataset...")
    df = generate_customer_data(n_samples=5000)
    df.to_csv('data/customer_data.csv', index=False)
    print(f"   Saved → data/customer_data.csv  ({df.shape[0]:,} rows)")

    # EDA
    eda = ExploratoryAnalysis(df)
    eda.overview()
    eda.plot_eda()

    # Feature Engineering
    print("\n⚙️  Feature Engineering...")
    fe = FeatureEngineer()
    df_eng = fe.transform(df)
    X = df_eng.drop(columns=['churn'])
    y = df_eng['churn']
    print(f"   Features: {X.shape[1]}  |  Samples: {X.shape[0]:,}")

    # Train/Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
    print(f"   Train: {X_train.shape[0]:,}  |  Test: {X_test.shape[0]:,}")

    # Train & Evaluate
    predictor = ChurnPredictor()
    results   = predictor.train_evaluate(X_train, X_test, y_train, y_test)
    predictor.plot_results(X_test, y_test, results)
    predictor.confusion_matrix_plot(X_test, y_test)

    print("\n" + "=" * 60)
    print("✅ ALL DONE! Check the visualizations/ folder.")
    print("=" * 60)


if __name__ == '__main__':
    main()
