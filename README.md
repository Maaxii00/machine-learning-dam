# Machine learning en DAM

Dos proyectos de la optativa de Python de 2.º de DAM. En los dos cuento el resultado y también **qué falla**, que es lo que más me ha enseñado.

| Proyecto | Pregunta | Resultado |
|---|---|---|
| [Asteroides](#asteroides-peligrosos) | ¿Se puede saber si un asteroide es peligroso con sus medidas? | 2 errores en 938 con Random Forest |
| [Sonidos urbanos](#sonidos-urbanos) | ¿Puede una red reconocer un ladrido, una sirena o un taladro? | 88,3 % de acierto en 10 clases |

## Asteroides peligrosos

Con datos de 4.687 asteroides de la NASA comparo tres modelos que intentan predecir si cada uno está clasificado como peligroso.

| Modelo | AUC |
|---|---|
| Regresión logística | 0,7608 |
| Árbol de decisión | 0,9888 |
| Random Forest | 0,99999 (la gráfica lo redondea a 1,0) |

![Curva ROC de los tres modelos](asteroides/img/curva-roc.png)

Solo el 16 % de los asteroides son peligrosos. Un modelo que dijera siempre "no" acertaría el 84 % y no serviría para nada. Por eso no me fijo en el acierto total, sino en **cuántos peligrosos se escapan**. Al Random Forest no se le escapa ninguno, y da dos falsas alarmas.

![Matriz de confusión del Random Forest](asteroides/img/matriz-confusion.png)

### Un resultado demasiado bueno

Un AUC casi perfecto hace sospechar, y hay una explicación. La NASA [llama peligroso](https://cneos.jpl.nasa.gov/about/neo_groups.html) a un asteroide según dos medidas: lo cerca que pasa su órbita de la Tierra y su magnitud absoluta, que da idea del tamaño. **Las dos están entre los datos que recibe el modelo.**

El modelo no predice un peligro: vuelve a descubrir la regla con la que se puso la etiqueta. Lo compruebo en `comprobar_regla.py`: esas dos condiciones, sin ningún modelo, coinciden con la etiqueta en el 99,55 % de los casos.

También explica por qué falla la regresión logística. La regla tiene dos cortes a la vez, y eso encaja con un árbol, no con una sola línea.

## Sonidos urbanos

Una red convolucional que clasifica sonidos de la calle con el conjunto UrbanSound8K.

Una red convolucional trabaja con imágenes, así que cada audio se convierte antes en un **espectrograma de Mel**: un dibujo de 40 × 174 puntos con las frecuencias que suenan en cada momento.

![Curvas de entrenamiento](sonidos-urbanos/img/curvas-entrenamiento.png)

Entrené en CPU, así que usé solo 3.676 audios, los de los *folds* 1 a 4. El entrenamiento se para solo cuando deja de mejorar.

### Qué tiene de optimista ese 88,3 %

- **Trozos del mismo audio en los dos lados.** Los 3.676 clips salen de 534 grabaciones. Al repartirlos al azar, la red puede entrenar con un trozo de una grabación y examinarse con otro. Lo correcto es separar por *folds*, como vienen en el conjunto de datos.
- **El examen se usa para decidir cuándo parar.** Haría falta un tercer grupo de datos que la red no viera hasta el final.

Con esos dos cambios espero un resultado más bajo, pero más real. Es lo siguiente que quiero hacer.

## Cómo ejecutarlo

```bash
pip install -r requirements.txt
```

**Asteroides:** descarga [NASA Asteroids Classification](https://www.kaggle.com/datasets/shrutimehta/nasa-asteroids-classification) y deja el archivo en `asteroides/nasa.csv`.

```bash
cd asteroides
python clasificacion.py
python comprobar_regla.py
```

**Sonidos:** descarga [UrbanSound8K](https://www.kaggle.com/datasets/chrisfilo/urbansound8k) y deja en `sonidos-urbanos/` el archivo `UrbanSound8K.csv` y las carpetas `fold1` a `fold4`.

```bash
cd sonidos-urbanos
python preparar_csv.py
python redes_neuronales.py
```

Los datos no están en el repositorio porque son de sus autores. Según la versión de scikit-learn, los números pueden cambiar un poco.

---

Hecho por Maximiliano González Segura.
