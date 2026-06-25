import pandas as pd
import shap
import mlflow
import mlflow.sklearn
import joblib
import logging
import yaml


from sklearn.compose import ColumnTransformer
from xgboost import XGBClassifier
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.pipeline import Pipeline 
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)



# =========== LOGGING =============

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s -%(levelname)s -%(message)s",
    handlers=[
        logging.FileHandler("training.log"),
        logging.StreamHandler()
    ]
)


# =============== LOAD CONFIG FILE =================

def load_config(config_path):

    with open(config_path, 'r') as file:
        config = yaml.safe_load(file)
    return config 




# ============= LOAD THE DATASET ===============

def load_dataset(file_path):

    df = pd.read_csv(file_path)
    logging.info(f"Dataset shape: {df.shape}")

    missing = df.isnull().sum()
    logging.info(f"Missing values: {missing[missing > 0]}")

    return df 



# =============== BUILD PIPELINE ==============

def build_pipeline(config):

    categorical_cols = config['columns']['categorical_cols']
    numerical_cols = config['columns']['numerical_cols']

    logging.info(f"Categorical cols: {categorical_cols}")
    logging.info(f"Numerical cols: {numerical_cols}")

    categorical_transformers = Pipeline(steps=[
        ('impute', SimpleImputer(strategy='constant', fill_value='missing')),
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])

    numerical_transformer = Pipeline(steps=[
        ('impute', SimpleImputer(strategy='median')),
        ('scale', StandardScaler())
    ])

    preprocessor = ColumnTransformer(transformers=[
        ('num', numerical_transformer, numerical_cols),
        ('cat', categorical_transformers, categorical_cols)
    ])

    return preprocessor 




# ================== MAIN ===================

def main():

    config = load_config(config_path="/home/munyanza/Documents/LOAN_ASSESSMENT/config.yaml")

    df = load_dataset(file_path=config['file_path'])

    X = df.drop(columns=[config['target']])
    y = df[config['target']]
    logging.info(f"Target distribution: {y.value_counts(normalize=True)}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        random_state=config['random_state'],
        test_size=config['test_size'],
        stratify=y
    )

    preprocessor = build_pipeline(config)

    model_pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', XGBClassifier(
            random_state=config['random_state'],
            n_estimators=config['n_estimators'],
            n_jobs=config['n_jobs']
        ))
    ])

    logging.info("Starting MLflow run")
    with mlflow.start_run():

        model_pipeline.fit(X_train, y_train)

        prediction = model_pipeline.predict(X_test)
        pred_proba = model_pipeline.predict_proba(X_test)[:,1]

        acc = accuracy_score(y_test, prediction)
        pre = precision_score(y_test, prediction)
        recall = recall_score(y_test, prediction)
        f1 = f1_score(y_test, prediction)
        roc  = roc_auc_score(y_test, pred_proba)
        cr = classification_report(y_test, prediction)
        cm  = confusion_matrix(y_test, prediction)

        logging.info(f"Accuracy: {acc:.4f}")
        logging.info(f"Precision: {pre:.4f}")
        logging.info(f"Recall: {recall:.4f}")
        logging.info(f"F1: {f1:.4f}")
        logging.info(f"Roc-AUC: {roc:.4f}")
        logging.info(f"Classification Report: {cr}")
        logging.info(f"Confusion Matrix: \n {cm}")

        mlflow.log_param("n_estimators", config['n_estimators'])
        mlflow.log_metric("Accuracy", acc)
        mlflow.log_metric("Precision", pre)
        mlflow.log_metric("Recall", recall)
        mlflow.log_metric("F1", f1)
        mlflow.log_metric("Roc", roc)
        mlflow.sklearn.log_model(model_pipeline, "random_forest_model")

        joblib.dump(model_pipeline, config['model_save_path'])
        logging.info(f"model saved to {config['model_save_path']}")

        X_test_transformed = preprocessor.transform(X_test)
        rf_model = model_pipeline.named_steps['classifier']

        explainer = shap.TreeExplainer(rf_model)
        shap_values = explainer.shap_values(X_test_transformed)
        shap.summary_plot(shap_values, X_test_transformed, show=False)
        plt.savefig("summary_plot.png", bbox_inches='tight')
        logging.info(f"Summary plot saved successfully")


if __name__ == "__main__":
    main()