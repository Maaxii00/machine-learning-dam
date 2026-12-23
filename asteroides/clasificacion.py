# Importamos las librerías necesarias
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, classification_report, roc_auc_score, roc_curve
import matplotlib.pyplot as plt

#1. Comienzo de limpieza y selección de variables
df = pd.read_csv('nasa.csv')
print(f"Dimensiones iniciales: {df.shape[0]} filas y {df.shape[1]} columnas.")
nulos_totales = df.isnull().sum().sum() #Doble sum para enseñar el numero total, no el de cada columna
print(f"Total de valores nulos: {nulos_totales}")
columnas_a_borrar = [
    'Neo Reference ID', 'Name', 'Orbit ID', 'Orbiting Body', 'Equinox',
    'Close Approach Date', 'Epoch Date Close Approach', 'Orbit Determination Date', 'Perihelion Time', 'Epoch Osculation',
    'Est Dia in M(min)', 'Est Dia in M(max)', 'Est Dia in Miles(min)', 'Est Dia in Miles(max)', 'Est Dia in Feet(min)', 'Est Dia in Feet(max)', 
    'Relative Velocity km per hr', 'Miles per hour', 
    'Miss Dist.(Astronomical)', 'Miss Dist.(lunar)', 'Miss Dist.(miles)'
]
df = df.drop(columns=columnas_a_borrar)
print(f"Dimensiones tras limpiar columnas: {df.shape[0]} filas y {df.shape[1]} columnas.")
df['Hazardous'] = df['Hazardous'].astype(int)
caracteristicas_asteroides = df.drop('Hazardous', axis=1)
respuestas_correctas = df['Hazardous']
datos_entrenamiento, datos_prueba, respuestas_entrenamiento, respuestas_prueba = train_test_split(caracteristicas_asteroides, respuestas_correctas, test_size=0.2, random_state=42, stratify=respuestas_correctas) 
print(f"Tamaño de Entrenamiento: {datos_entrenamiento.shape[0]} filas")
print(f"Tamaño de Prueba: {datos_prueba.shape[0]} filas")

#2. Comienzo de entrenamiento de modelos
modelo_regresion = LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42)
modelo_arbol = DecisionTreeClassifier(class_weight='balanced', random_state=42)
modelo_bosque = RandomForestClassifier(class_weight='balanced', random_state=42)
print("Comenzando entrenamiento de regresión logística")
modelo_regresion.fit(datos_entrenamiento, respuestas_entrenamiento)
print("Comenzando entrenamiento de árbol de decisión")
modelo_arbol.fit(datos_entrenamiento, respuestas_entrenamiento)
print("Comenzando entrenamiento de random forest")
modelo_bosque.fit(datos_entrenamiento, respuestas_entrenamiento)
predicciones_regresion = modelo_regresion.predict(datos_prueba)
predicciones_arbol = modelo_arbol.predict(datos_prueba)
predicciones_bosque = modelo_bosque.predict(datos_prueba)

#3. Comienzo de análisis
plt.rcParams.update({'font.size': 14})
print("Resultados Regresión Logística")
matriz_regresion = confusion_matrix(respuestas_prueba, predicciones_regresion)
print("Matriz de confusión:", matriz_regresion)

print("Informe de clasificación:")
print(classification_report(respuestas_prueba, predicciones_regresion))

# Cálculo del AUC del modelo de Regresión Logística
probabilidades_totales_regresion = modelo_regresion.predict_proba(datos_prueba)
probabilidad_peligro_regresion = probabilidades_totales_regresion[:, 1] # Cogemos la columna 1 (probabilidad de que SÍ sea peligroso)
auc_regresion = roc_auc_score(respuestas_prueba, probabilidad_peligro_regresion)
auc_regresion_redondeado = round(auc_regresion, 4) # Redondeamos a 4 decimales de forma básica
print("AUC (ROC):", auc_regresion_redondeado)

print("Resultados Árbol de Decisión")
matriz_arbol = confusion_matrix(respuestas_prueba, predicciones_arbol)
print("Matriz de confusión:", matriz_arbol)

print("Informe de clasificación:")
print(classification_report(respuestas_prueba, predicciones_arbol))

# Cálculo del AUC del modelo de Árbol de Decisión
probabilidades_totales_arbol = modelo_arbol.predict_proba(datos_prueba)
probabilidad_peligro_arbol = probabilidades_totales_arbol[:, 1]
auc_arbol = roc_auc_score(respuestas_prueba, probabilidad_peligro_arbol)
auc_arbol_redondeado = round(auc_arbol, 4)
print("AUC (ROC):", auc_arbol_redondeado)

print("Resultados Random Forest")
matriz_bosque = confusion_matrix(respuestas_prueba, predicciones_bosque)
print("Matriz de confusión:", matriz_bosque)
print("Informe de clasificación:")
print(classification_report(respuestas_prueba, predicciones_bosque))

# Cálculo del AUC del modelo Random Forest
probabilidades_totales_bosque = modelo_bosque.predict_proba(datos_prueba)
probabilidad_peligro_bosque = probabilidades_totales_bosque[:, 1]
auc_bosque = roc_auc_score(respuestas_prueba, probabilidad_peligro_bosque)
auc_bosque_redondeado = round(auc_bosque, 4)
print("AUC (ROC):", auc_bosque_redondeado)

# Matriz de confusión
figura, grafico = plt.subplots(figsize=(12, 10))
imagen_color = grafico.imshow(matriz_bosque, cmap="Blues")

grafico.set_title("Matriz de Confusión - Random Forest", fontsize=26)
grafico.set_xlabel("Predicción", fontsize=24)
grafico.set_ylabel("Valor real", fontsize=24)
grafico.set_xticks([0, 1])
grafico.set_yticks([0, 1])
grafico.set_xticklabels(["No Peligroso", "Peligroso"], fontsize=22)
grafico.set_yticklabels(["No Peligroso", "Peligroso"], fontsize=22)

# Código para poner los números en las celdas en blanco o negro según el fondo
valor_mas_alto = matriz_bosque.max()
for fila in range(matriz_bosque.shape[0]):
    for columna in range(matriz_bosque.shape[1]):
        color_texto = "white" if matriz_bosque[fila, columna] > valor_mas_alto / 2 else "black"
        grafico.text(columna, fila, matriz_bosque[fila, columna], ha="center", va="center", color=color_texto, fontsize=24)

plt.colorbar(imagen_color)
plt.tight_layout()
plt.savefig("matriz_confusion_rf.png", dpi=300) 
plt.show()

falsos_positivos_regresion, verdaderos_positivos_regresion, valores_ignorados = roc_curve(respuestas_prueba, probabilidad_peligro_regresion)
falsos_positivos_arbol, verdaderos_positivos_arbol, valores_ignorados = roc_curve(respuestas_prueba, probabilidad_peligro_arbol)
falsos_positivos_bosque, verdaderos_positivos_bosque, valores_ignorados = roc_curve(respuestas_prueba, probabilidad_peligro_bosque)

plt.figure(figsize=(10, 8))

plt.plot(falsos_positivos_regresion, verdaderos_positivos_regresion, label="Regresión Logística (AUC = " + str(auc_regresion_redondeado) + ")")
plt.plot(falsos_positivos_arbol, verdaderos_positivos_arbol, label="Árbol de Decisión (AUC = " + str(auc_arbol_redondeado) + ")")
plt.plot(falsos_positivos_bosque, verdaderos_positivos_bosque, label="Random Forest (AUC = " + str(auc_bosque_redondeado) + ")")

plt.plot([0, 1], [0, 1], 'k--', label='Clasificador aleatorio') 
plt.title('Curva ROC - Comparativa de Modelos', fontsize=20)
plt.xlabel('Tasa de Falsos Positivos (FPR)', fontsize=16)
plt.ylabel('Tasa de Verdaderos Positivos (TPR - Recall)', fontsize=16)
plt.legend(fontsize=14, loc='lower right')
plt.tight_layout()
plt.savefig("curva_roc.png", dpi=300)
plt.show()