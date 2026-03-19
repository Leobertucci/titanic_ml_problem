import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from titanic_models import prepare_dataset
from logger_training import setup_logger

logger = setup_logger("rf_analysis")

df = pd.read_csv('../input/train.csv')
X, y = prepare_dataset(df.copy())

X_train, X_test, y_train, y_test = train_test_split(X, y, shuffle=False, test_size=0.2)

logger.info(f"Dataset: X_train shape: {X_train.shape}, X_test shape: {X_test.shape}")
logger.info(f"Classes: {y.value_counts().to_dict()}")

# Diferentes configurações para testar
configs = [
    {
        "name": "Atual (200 trees, depth 400, split 10, leaf 5)",
        "n_estimators": 200,
        "max_depth": 400,
        "min_samples_split": 10,
        "min_samples_leaf": 5,
    },
    {
        "name": "Menos árvores (100)",
        "n_estimators": 100,
        "max_depth": 400,
        "min_samples_split": 10,
        "min_samples_leaf": 5,
    },
    {
        "name": "Profundidade limitada (10)",
        "n_estimators": 200,
        "max_depth": 10,
        "min_samples_split": 10,
        "min_samples_leaf": 5,
    },
    {
        "name": "Profundidade limitada (15)",
        "n_estimators": 200,
        "max_depth": 15,
        "min_samples_split": 10,
        "min_samples_leaf": 5,
    },
    {
        "name": "Min samples split 5",
        "n_estimators": 200,
        "max_depth": 400,
        "min_samples_split": 5,
        "min_samples_leaf": 5,
    },
    {
        "name": "Min samples leaf 3",
        "n_estimators": 200,
        "max_depth": 400,
        "min_samples_split": 10,
        "min_samples_leaf": 3,
    }
]

logger.info("\n" + "="*80)
logger.info("TESTANDO DIFERENTES CONFIGURAÇÕES DE RANDOM FOREST")
logger.info("="*80)

for config in configs:
    name = config.pop("name")

    model = RandomForestClassifier(
        random_state=42,
        **config
    )

    model.fit(X_train, y_train)

    train_acc = accuracy_score(y_train, model.predict(X_train))
    test_acc = accuracy_score(y_test, model.predict(X_test))

    logger.info(f"\n{name}")
    logger.info(f"  Config: {config}")
    logger.info(f"  Train Accuracy: {train_acc:.4f}")
    logger.info(f"  Test Accuracy: {test_acc:.4f}")

