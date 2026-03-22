import sys
from datetime import datetime
import pandas as pd
from sklearn.model_selection import train_test_split
from titanic_models import prepare_features, prepare_dataset, train_random_forest, train_mlp_classifier, train_knn, save_training_data
from logger_training import setup_logger

def main(model="random_forest", train_mode="test"):

    logger = setup_logger(model)
    logger.info(f"Iniciando treinamento do modelo {model}...")

    df = pd.read_csv('input/train.csv')
    X, y = prepare_dataset(df.copy())

    if train_mode != "full":
        logger.info("Treinando modelo com split para validação")
        X_train, X_test, y_train, y_test = train_test_split(X, y, shuffle=False, test_size=0.2)
        if model == "random_forest":
            model_rf, y_pred1 = train_random_forest(X_train, y_train, X_test, y_test)
        elif model == "mlp":
            model_rf, y_pred1 = train_mlp_classifier(X_train, y_train, X_test, y_test)
        elif model == "knn":
            model_rf, y_pred1 = train_knn(X_train, y_train, X_test, y_test)
        else:
            logger.info("Modelo incorreto")
            sys.exit()
        logger.info("Modelo treinado com sucesso!")
    else:
        logger.info("Treinando modelo com todos os dados")

        if model == "random_forest":
            model_rf = train_random_forest(X, y)
        elif model == "mlp":
            model_rf = train_mlp_classifier(X, y)
        elif model == "knn":
            model_rf = train_knn(X, y)
        else:
            logger.info("Modelo incorreto")
            sys.exit()

        logger.info("Modelo treinado com sucesso!")

        # Gerar predições no conjunto de treinamento para salvar para análise
        y_pred_train = model_rf.predict(X)
        save_training_data(X, y, y_pred_train, model, df['PassengerId'].reset_index(drop=True))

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
        output_path = f'output/{model}_output_{timestamp}.csv'
        output_df.to_csv(output_path, index=False)

        logger.info(f"Previsões salvas em {output_path}")
        logger.info(f"Shape do output: {output_df.shape}")

if __name__ == "__main__":
    # modelo utilizado
    model = sys.argv[1] if len(sys.argv) > 1 else "random_forest"

    # parâmetro 'full' caso queira treinar com todos os dados e gerar o arquivo de output
    train_mode = sys.argv[2] if len(sys.argv) > 2 else "test"

    main(model, train_mode)
