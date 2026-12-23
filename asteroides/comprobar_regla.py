"""Comprueba si una regla de dos condiciones acierta tanto como el Random Forest."""
import pandas as pd

df = pd.read_csv('nasa.csv')

# La NASA considera peligroso a un asteroide que pasa cerca de la órbita de la Tierra
# (menos de 0,05 unidades astronómicas) y es grande (magnitud absoluta de 22 o menos)
regla = (df['Minimum Orbit Intersection'] <= 0.05) & (df['Absolute Magnitude'] <= 22)

acierto = (regla == df['Hazardous']).mean()
print(f"La regla coincide con la etiqueta en el {acierto:.2%} de los asteroides")
