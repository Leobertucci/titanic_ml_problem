import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from titanic_models import prepare_dataset
from logger_training import setup_logger

logger = setup_logger("knn_analysis")

df = pd.read_csv('../input/train.csv')
X, y = prepare_dataset(df.copy())

X_train, X_test, y_train, y_test = train_test_split(X, y, shuffle=False, test_size=0.2)

logger.info(f"Dataset: X_train shape: {X_train.shape}, X_test shape: {X_test.shape}")
logger.info(f"Classes: {y.value_counts().to_dict()}")

# Diferentes configurações para testar
configs = [
    {
        "name": "K=3",
        "n_neighbors": 3,
        "metric": "minkowski",
    },
    {
        "name": "K=5 (Atual)",
        "n_neighbors": 5,
        "metric": "minkowski",
    },
    {
        "name": "K=7",
        "n_neighbors": 7,
        "metric": "minkowski",
    },
    {
        "name": "K=9",
        "n_neighbors": 9,
        "metric": "minkowski",
    },
    {
        "name": "K=11",
        "n_neighbors": 11,
        "metric": "minkowski",
    },
    {
        "name": "K=15",
        "n_neighbors": 15,
        "metric": "minkowski",
    },
    {
        "name": "K=20",
        "n_neighbors": 20,
        "metric": "minkowski",
    },
    {
        "name": "K=25",
        "n_neighbors": 25,
        "metric": "minkowski",
    },
    {
        "name": "K=3 com euclidean",
        "n_neighbors": 3,
        "metric": "euclidean",
    },
    {
        "name": "K=5 com euclidean",
        "n_neighbors": 5,
        "metric": "euclidean",
    },
    {
        "name": "K=7 com euclidean",
        "n_neighbors": 7,
        "metric": "euclidean",
    },
    {
        "name": "K=15 com euclidean",
        "n_neighbors": 15,
        "metric": "euclidean",
    },
    {
        "name": "K=3 com manhattan",
        "n_neighbors": 3,
        "metric": "manhattan",
    },
    {
        "name": "K=5 com manhattan",
        "n_neighbors": 5,
        "metric": "manhattan",
    },
    {
        "name": "K=7 com manhattan",
        "n_neighbors": 7,
        "metric": "manhattan",
    },
    {
        "name": "K=7 com manhattan",
        "n_neighbors": 8,
        "metric": "manhattan",
    },
    {
        "name": "K=7 com manhattan",
        "n_neighbors": 9,
        "metric": "manhattan",
    },
    {
        "name": "K=15 com manhattan",
        "n_neighbors": 15,
        "metric": "manhattan",
    }
]

logger.info("\n" + "="*80)
logger.info("TESTANDO DIFERENTES CONFIGURAÇÕES DE KNN")
logger.info("="*80)

for config in configs:
    name = config.pop("name")

    model = KNeighborsClassifier(
        n_jobs=-1,
        **config
    )

    model.fit(X_train, y_train)

    train_acc = accuracy_score(y_train, model.predict(X_train))
    test_acc = accuracy_score(y_test, model.predict(X_test))

    logger.info(f"\n{name}")
    logger.info(f"  Config: {config}")
    logger.info(f"  Train Accuracy: {train_acc:.4f}")
    logger.info(f"  Test Accuracy: {test_acc:.4f}")




