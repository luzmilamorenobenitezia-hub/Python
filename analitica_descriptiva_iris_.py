# ============================================
# Analítica descriptiva del dataset Iris
# ============================================
##Importamos pandas, una librería para trabajar con tablas de datos.
import pandas as pd
##Importamos numpy, que sirve para cálculos numéricos y matemáticos.
import numpy as np
##Importamos matplotlib, que sirve para hacer gráficos.
import matplotlib.pyplot as plt
##Importamos seaborn, una librería que facilita gráficos bonitos y estadísticos.
import seaborn as sns
##Importamos la función load_iris, que nos permite cargar la base de datos Iris ya preparada
from sklearn.datasets import load_iris

# --------------------------------------------
# 1. Carga del dataset
# --------------------------------------------
##Cargamos el dataset Iris --tabla-- y lo guardamos en la variable iris
iris = load_iris()
##Creamos una tabla --df--(DataFrame) con:
##iris.data → los valores numéricos
##iris.feature_names → los nombres de las columnas
df = pd.DataFrame(
    data=iris.data,
    columns=iris.feature_names
)
##Añadimos una nueva columna llamada species, Contiene números: 0, 1, 2
##Cada número representa una especie distinta.
df["species"] = iris.target
##Convertimos los números en nombres reales:
##0 → setosa
##1 → versicolor
##2 → virginica
df["species"] = df["species"].map(
    dict(enumerate(iris.target_names))
)

# --------------------------------------------
# 2. Exploración inicial
# --------------------------------------------
print("Primeras filas del dataset:")
print(df.head(), "\n")
##Sirve para comprobar que todo está bien cargado.
print("Información general:")
print(df.info(), "\n")

print("Dimensiones del dataset:")
##shape indica: número de filas, número de columnas
print(df.shape, "\n")

# --------------------------------------------
# 3. Estadística descriptiva global
# --------------------------------------------
##describe() calcula automáticamente:
##media
##desviación típica
##mínimo
##máximo
##percentiles
print("Estadísticos descriptivos:")
print(df.describe(), "\n")

# --------------------------------------------
# 4. Estadística descriptiva por especie
# --------------------------------------------
##Agrupa los datos por especie y calcula estadísticas para cada una.
grouped_stats = df.groupby("species").describe()
print("Estadísticos por especie:")
##Permite comparar especies entre sí.
print(grouped_stats, "\n")

# --------------------------------------------
# 5. Medidas adicionales
# --------------------------------------------
##La varianza mide cuánto se dispersan los datos.
##numeric_only=True evita errores con columnas de texto.
print("Varianza:")
print(df.var(numeric_only=True), "\n")
##La correlación indica si dos variables están relacionadas:
##Cerca de 1 → relación fuerte positiva
##Cerca de -1 → relación negativa
##Cerca de 0 → sin relación
print("Coeficiente de correlación:")
print(df.corr(numeric_only=True), "\n")

# --------------------------------------------
# 6. Distribución de especies
# --------------------------------------------
print("Número de observaciones por especie:")
##Cuenta cuántas flores hay de cada especie.
print(df["species"].value_counts(), "\n")

# --------------------------------------------
# 7. Visualizaciones descriptivas
# --------------------------------------------

# Histogramas
##Dibuja histogramas para cada variable numérica.
df.hist(figsize=(10, 6))
##Título general del gráfico.
plt.suptitle("Distribución de variables", fontsize=14)
##Muestra el gráfico en pantalla.
plt.show()

# Boxplots por especie
##Define el tamaño del gráfico.
plt.figure(figsize=(10, 6))
##Muestra cómo se distribuye la longitud del sépalo por especie.
sns.boxplot(data=df, x="species", y="sepal length (cm)")
##Añade título y muestra el gráfico.
plt.title("Longitud del sépalo por especie")
plt.show()

# Matriz de dispersión
sns.pairplot(df, hue="species")
plt.show()

# Heatmap de correlaciones
##Dibuja gráficos cruzados entre todas las variables.
##hue="species" colorea por especie.
##plt.figure(figsize=(8, 6))
##Muestra la correlación en forma de colores:
##rojo → relación fuerte
##azul → relación débil
sns.heatmap(
    df.corr(numeric_only=True),
    annot=True,
    cmap="coolwarm"
)
plt.title("Matriz de correlación")
##Muestra los gráficos.
plt.show()