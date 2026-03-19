import pandas as pd
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from titanic_models import prepare_dataset
from logger_training import setup_logger

logger = setup_logger("mlp_analysis")

df = pd.read_csv('../input/train.csv')
X, y = prepare_dataset(df.copy())

X_train, X_test, y_train, y_test = train_test_split(X, y, shuffle=False, test_size=0.2)

logger.info(f"Dataset: X_train shape: {X_train.shape}, X_test shape: {X_test.shape}")
logger.info(f"Classes: {y.value_counts().to_dict()}")

# Diferentes configurações para testar
configs = [
    {
        "name": "Atual (64, 32)",
        "hidden_layer_sizes": (64, 32),
        "activation": "relu",
        "alpha": 0.001,
        "max_iter": 300,
        "learning_rate_init": 0.001
    },
    {
        "name": "Maior com Dropout (128, 64, 32)",
        "hidden_layer_sizes": (128, 64, 32),
        "activation": "relu",
        "alpha": 0.0001,
        "max_iter": 500,
        "learning_rate_init": 0.001
    },
    {
        "name": "Profundo (100, 50, 25)",
        "hidden_layer_sizes": (100, 50, 25),
        "activation": "relu",
        "alpha": 0.001,
        "max_iter": 400,
        "learning_rate_init": 0.0005
    },
    {
        "name": "Mais iterações (64, 32)",
        "hidden_layer_sizes": (64, 32),
        "activation": "relu",
        "alpha": 0.001,
        "max_iter": 600,
        "learning_rate_init": 0.001
    },
    {
        "name": "Tanh activation (64, 32)",
        "hidden_layer_sizes": (64, 32),
        "activation": "tanh",
        "alpha": 0.001,
        "max_iter": 300,
        "learning_rate_init": 0.001
    },
    {
        "name": "Menor regularização (64, 32)",
        "hidden_layer_sizes": (64, 32),
        "activation": "relu",
        "alpha": 0.0001,
        "max_iter": 300,
        "learning_rate_init": 0.001
    }
]

logger.info("\n" + "="*80)
logger.info("TESTANDO DIFERENTES CONFIGURAÇÕES DE MLP")
logger.info("="*80)

for config in configs:
    name = config.pop("name")

    model = MLPClassifier(
        random_state=42,
        # early_stopping=True,
        # validation_fraction=0.1,
        **config
    )

    model.fit(X_train, y_train)

    train_acc = accuracy_score(y_train, model.predict(X_train))
    test_acc = accuracy_score(y_test, model.predict(X_test))

    logger.info(f"\n{name}")
    logger.info(f"  Config: {config}")
    logger.info(f"  Train Accuracy: {train_acc:.4f}")
    logger.info(f"  Test Accuracy: {test_acc:.4f}")
    logger.info(f"  Iterations: {model.n_iter_}")

