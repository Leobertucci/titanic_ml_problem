import sys
from datetime import datetime
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, accuracy_score
from sklearn.model_selection import train_test_split
from pre_processing import prepare_features, prepare_dataset
from logger_training import setup_logger

logger = setup_logger("random_forest")

def train_random_forest(X_train, y_train, X_test=None, y_test=None):

    model = RandomForestClassifier(
        n_estimators=200,  # número de árvores (comece entre 100–300)
        max_depth=400,  # deixe crescer naturalmente ou limite se houver overfitting
        min_samples_split=10,  # para evitar overfitting
        min_samples_leaf=5,  # idem
        # class_weight='balanced',  # importante se sua target estiver desbalanceada
        random_state=42,
        n_jobs=-1  # usa todos os núcleos da sua CPU
    )
    model.fit(X_train, y_train)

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

        return model


def main(train_mode="test"):
    logger.info("Iniciando treinamento do modelo Random Forest...")

    df = pd.read_csv('input/train.csv')
    X, y = prepare_dataset(df.copy())

    if train_mode == "full":
        logger.info("Treinando modelo com todos os dados")
        model_rf = train_random_forest(X, y)
    else:
        logger.info("Treinando modelo com split para validação")
        X_train, X_test, y_train, y_test = train_test_split(X, y, shuffle=False, test_size=0.2)
        model_rf, y_pred1 = train_random_forest(X_train, y_train, X_test, y_test)

    logger.info("Modelo treinado com sucesso!")

    logger.info("Aplicando modelo no test.csv...")

    df_test = pd.read_csv('input/test.csv')
    X_test_final = prepare_features(df_test)
    predictions = model_rf.predict(X_test_final)

    logger.info(f"Predições realizadas - {len(predictions)} amostras")

    # Criar DataFrame no formato da resposta esperada
    output_df = pd.DataFrame({
        'PassengerId': df_test['PassengerId'],
        'Survived': predictions
    })

    # Salvar como CSV
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output_path = f'output/random_forest_output_{timestamp}.csv'
    output_df.to_csv(output_path, index=False)

    logger.info(f"Previsões salvas em {output_path}")
    logger.info(f"Shape do output: {output_df.shape}")

if __name__ == "__main__":
    # parâmetro 'full' caso queira treinar com todos os dados
    mode = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] == "full" else "test"

    main(mode)