import pandas as pd
import os
from sklearn.model_selection import train_test_split
from titanic_ml import *

# Fazendo treinamento do modelo com os dados de train.csv
df = pd.read_csv('input/train.csv')
X, y = prepare_dataset(df.copy())
X_train, X_test, y_train, y_test = train_test_split(X, y, shuffle=False, test_size=0.2)

model_rf, y_pred1 = train_random_forest(X_train, X_test, y_train, y_test)

# Aplicando modelo no test.csv
print("Aplicando modelo no test.csv...")

df_test = pd.read_csv('input/test.csv')
X_test_final = prepare_features(df_test)
predictions = model_rf.predict(X_test_final)

# Criar DataFrame no formato da resposta esperada
output_df = pd.DataFrame({
    'PassengerId': df_test['PassengerId'],
    'Survived': predictions
})

# Salvar como CSV
output_path = 'output/random_forest_output.csv'
output_df.to_csv(output_path, index=False)

print(f"✅ Previsões salvas em {output_path}")
print(f"Shape do output: {output_df.shape}")
# print("Primeiras 5 linhas do output:")
# print(output_df.head())
