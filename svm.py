import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report

def entrenar_svm_con_csv():
    """
    Función principal para cargar datos desde un CSV, entrenar un clasificador SVM
    y evaluar su rendimiento.
    """
    
    # --- 1. Solicitar información al usuario ---
    archivo_csv = input(" Ingresa el nombre del archivo CSV: ")
    columna_clase = input(" Ingresa el nombre de la columna de la CLASE (variable a predecir): ")
    
    try:
        # --- 2. Cargar el Conjunto de Datos (CSV) ---
        data = pd.read_csv(archivo_csv)
        print(f"\nDatos cargados exitosamente. Forma del dataset: {data.shape}")
        print("Columnas disponibles:", data.columns.tolist())
    except FileNotFoundError:
        print(f"\n Error: El archivo '{archivo_csv}' no se encontró. Verifica el nombre y la ruta.")
        return
    except KeyError:
        print(f"\n Error: La columna de clase '{columna_clase}' no se encontró en el archivo.")
        return
    
    # --- 3. Separar Características (X) y la Clase (y) ---
    try:
        X = data.drop(columna_clase, axis=1) # Características (Todas las demás columnas)
        y = data[columna_clase] # Clase (Columna a predecir)
    except KeyError:
        print(f"\n Error al separar X e y. Asegúrate que '{columna_clase}' es el nombre correcto de la clase.")
        return

    # Limpieza básica: manejar posibles valores no numéricos o faltantes
    X = X.select_dtypes(include=['number']).fillna(0)
    
    if X.empty:
        print("\n Error: No hay columnas numéricas válidas para usar como características después de la limpieza.")
        return

    # --- 4. Dividir los datos en conjuntos de Entrenamiento y Prueba (70/30) ---
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    
    # --- 5. Escalado de Características ---
    # Esencial para el buen funcionamiento de SVM.
    sc = StandardScaler()
    X_train = sc.fit_transform(X_train)
    X_test = sc.transform(X_test)
    
    # --- 6. Inicializar y Entrenar la Máquina de Soporte Vectorial (SVM) ---
    print("\n Entrenando el modelo SVM (Kernel RBF)...")
    
    # Usamos el kernel RBF, que es excelente para clasificación no lineal.
    classifier = SVC(kernel='rbf', C=1.0, random_state=42) 
    classifier.fit(X_train, y_train)
    
    # --- 7. Realizar Predicciones y Evaluar el Modelo ---
    y_pred = classifier.predict(X_test)
    
    print("\n--- Resultados de Evaluación ---")
    
    # Precisión general
    accuracy = accuracy_score(y_test, y_pred)
    print(f" Precisión (Accuracy) del modelo: {accuracy*100:.2f}%")

    # Reporte de clasificación detallado
    print("\n Reporte de Clasificación:")
    try:
        print(classification_report(y_test, y_pred))
    except ValueError as e:
        # Esto ocurre si y_pred y y_test solo tienen una clase, o la clasificación es trivial
        print(f"Error al generar reporte detallado: {e}")
        print("Asegúrate de que tu columna de clase tiene al menos dos valores distintos.")

# Ejecutar la función
if __name__ == '__main__':
    entrenar_svm_con_csv()