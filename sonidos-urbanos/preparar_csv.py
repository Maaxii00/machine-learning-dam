"""Crea un CSV solo con los folds 1 a 4 para entrenar en un ordenador sin GPU."""
import pandas as pd

df = pd.read_csv('UrbanSound8K.csv')
df_filtrado = df[df['fold'].isin([1, 2, 3, 4])]
df_filtrado.to_csv('UrbanSound8K_folds1to4.csv', index=False)
print(f"{len(df_filtrado)} audios de {len(df)}")
