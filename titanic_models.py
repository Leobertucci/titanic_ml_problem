import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix, accuracy_score
import logging

# Usar o logger raiz (configurado pelo script principal)
logger = logging.getLogger()

def prepare_features(df):
    """
    Prepara apenas as features (X) do dataset, sem a variável target.

    Tratamentos realizados:
    - Remove colunas não numéricas e irrelevantes (PassengerId, Name, Ticket)
    - Processa Cabin: extrai primeira letra e codifica numericamente
    - Codifica variáveis categóricas: Sex (LabelEncoder), Embarked (One Hot Encoding)
    - Preenche valores ausentes (NaN) com a mediana

    Args:
        df: DataFrame com as features (pode incluir ou não a coluna target)

    Returns:
        X: DataFrame com features numéricas preparadas
    """

    # Fazer uma cópia para não modificar o original
    X = df.copy()

    if 'Survived' in X.columns:
        X = X.drop(columns=['Survived'])

    # 1. Remover colunas não numéricas e irrelevantes
    columns_to_drop = ['PassengerId', 'Name', 'Ticket']
    # Só remover se existirem
    columns_to_drop = [col for col in columns_to_drop if col in X.columns]
    if columns_to_drop:
        X = X.drop(columns=columns_to_drop)

    # Removendo umas colunas para teste de relevância
    # X = X.drop(columns=['Cabin'])
    # X = X.drop(columns=['SibSp', 'Parch', 'Embarked'])

    # 2. Processar Cabin: extrair primeira letra
    if 'Cabin' in X.columns:
        # Extrair primeira letra, preenchendo NaN com uma categoria especial
        X['Cabin'] = X['Cabin'].fillna('U')  # U para Unknown
        X['Cabin'] = X['Cabin'].str[0]  # Pega primeira letra

        # Codificar as letras para números
        le_cabin = LabelEncoder()
        X['Cabin'] = le_cabin.fit_transform(X['Cabin'])

    # 3. Codificar variáveis categóricas
    # Sex: male/female -> 0/1 (mantém LabelEncoder pois é binária)
    le_sex = LabelEncoder()
    X['Sex'] = le_sex.fit_transform(X['Sex'])

    # Embarked: C/Q/S -> colunas separadas (One Hot Encoding)
    # Preencher NaN com moda antes
    X['Embarked'] = X['Embarked'].fillna(X['Embarked'].mode()[0])
    # Criar colunas dummy para Embarked
    embarked_dummies = pd.get_dummies(X['Embarked'], prefix='Embarked')
    # Remover coluna original e adicionar as dummies
    X = X.drop(columns=['Embarked'])
    X = pd.concat([X, embarked_dummies], axis=1)

    # 4. Preencher valores ausentes (NaN)
    # Age tem alguns valores faltantes - usar a mediana
    X['Age'] = X['Age'].fillna(X['Age'].median())

    # Verificar se há outros NaN
    X = X.fillna(X.median(numeric_only=True))

    # Teste usando poucas colunas
    # X = X[['Sex', 'Fare', 'Pclass', 'Cabin', 'Age']]

    logger.info(f"Features preparadas - Shape: {X.shape}")
    logger.info(f"Colunas finais: {list(X.columns)}")
    # logger.info(f"Tipos de dados:\n{X.dtypes}")

    return X

def prepare_dataset(df):
    # Preparar features
    X = prepare_features(df)

    # Separar y (target)
    y = df['Survived']

    return X, y

def train_random_forest(X_train, y_train, X_test=None, y_test=None):

    model = RandomForestClassifier(
        n_estimators=200,  # número de árvores (comece entre 100–300)
        max_depth=400,  # deixe crescer naturalmente ou limite se houver overfitting
        min_samples_split=10,  # para evitar overfitting
        min_samples_leaf=5,  # idem
        max_features=5, # padrão sqrt
        # class_weight='balanced',  # importante se sua target estiver desbalanceada
        random_state=42,
        n_jobs=-1  # usa todos os núcleos da sua CPU
    )
    model.fit(X_train, y_train)
    logger.info(f"feature_importances_:{model.feature_importances_}")

    if X_test is not None and y_test is not None:
        y_pred = model.predict(X_test)
        y_pred_train = model.predict(X_train)

        logger.info("Random Forest Model")
        logger.info(f"Acc_train: {accuracy_score(y_train, y_pred_train):.4f}")
        logger.info(f"Acc_test: {accuracy_score(y_test, y_pred):.4f}")
        logger.info(f"Confusion Matrix:\n {confusion_matrix(y_test, y_pred)}")

        return model, y_pred
    else:
        y_pred_train = model.predict(X_train)
        logger.info("Random Forest Model (trained on full data)")
        logger.info(f"Acc_train: {accuracy_score(y_train, y_pred_train):.4f}")
        logger.info(f"Confusion Matrix Train:\n {confusion_matrix(y_train, y_pred_train)}")

        return model

def train_mlp_classifier(X_train, y_train, X_test=None, y_test=None):
    model = MLPClassifier(
        hidden_layer_sizes=(64, 32),  # duas camadas: 64 neurônios, depois 32
        activation='relu',
        solver='adam',
        alpha=0.001,  # regularização L2 (evita overfitting)
        max_iter=300,
        random_state=42
    )
    model.fit(X_train, y_train)

    if X_test is not None and y_test is not None:
        y_pred = model.predict(X_test)
        y_pred_train = model.predict(X_train)

        logger.info("MLP Model")
        logger.info(f"Acc_train: {accuracy_score(y_train, y_pred_train):.4f}")
        logger.info(f"Acc_test: {accuracy_score(y_test, y_pred):.4f}")
        logger.info(f"Confusion Matrix:\n {confusion_matrix(y_test, y_pred)}")

        return model, y_pred
    else:
        y_pred_train = model.predict(X_train)
        logger.info("MLP Model (trained on full data)")
        logger.info(f"Acc_train: {accuracy_score(y_train, y_pred_train):.4f}")
        logger.info(f"Confusion Matrix Train:\n {confusion_matrix(y_train, y_pred_train)}")

        return model

def train_knn(X_train, y_train, X_test=None, y_test=None):
    n_neighbors = 15
    metric = 'manhattan'
    model = KNeighborsClassifier(
        n_neighbors=n_neighbors,  # número de vizinhos
        metric=metric,
        n_jobs=-1  # usa todos os núcleos da CPU
    )
    model.fit(X_train, y_train)

    if X_test is not None and y_test is not None:
        y_pred = model.predict(X_test)
        y_pred_train = model.predict(X_train)

        logger.info(f"KNN Model - n_neighbors={n_neighbors} - metric={metric}")
        logger.info(f"Acc_train: {accuracy_score(y_train, y_pred_train):.4f}")
        logger.info(f"Acc_test: {accuracy_score(y_test, y_pred):.4f}")
        logger.info(f"Confusion Matrix:\n {confusion_matrix(y_test, y_pred)}")

        return model, y_pred
    else:
        y_pred_train = model.predict(X_train)
        logger.info(f"KNN Model - n_neighbors={n_neighbors} - metric={metric} (trained on full data)")
        logger.info(f"Acc_train: {accuracy_score(y_train, y_pred_train):.4f}")
        logger.info(f"Confusion Matrix Train:\n {confusion_matrix(y_train, y_pred_train)}")

        return model

def save_training_data(X_train, y_train, y_pred_train, model_name, passenger_id=None):
    """
    Salva os dados de treinamento (features, predições e target) em um CSV para análise

    Args:
        X_train: DataFrame com as features de treinamento
        y_train: Series com o target original
        y_pred_train: Array com as predições do modelo
        model_name: Nome do modelo (para nomear o arquivo)
        passenger_id: Series ou array com PassengerId (opcional)
    """
    # Criar DataFrame com as features
    train_data = X_train.copy()

    # Adicionar PassengerId como primeira coluna se fornecido
    if passenger_id is not None:
        train_data.insert(0, 'PassengerId', passenger_id)

    # Adicionar as colunas de predição e target original
    train_data['survived'] = y_train.values
    train_data[f'y_pred_{model_name}'] = y_pred_train

    # Salvar como CSV em data_analyses
    output_path = f'data_analyses/{model_name}_train.csv'
    train_data.to_csv(output_path, index=False)

    logger.info(f"Dados de treinamento salvos em {output_path}")
    logger.info(f"Shape: {train_data.shape}")
