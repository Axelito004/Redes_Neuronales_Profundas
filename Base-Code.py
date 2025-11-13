# Importación de librerías necesarias
# Librerias
# ==========================================
#pip install tensorflow matplotlib scikit-learn numpy 
# ==========================================
from tensorflow.keras.models import Sequential      # Modelo secuencial (capas una tras otra)
from tensorflow.keras.layers import Dense           # Capas densas (totalmente conectadas)
from tensorflow.keras.datasets import fashion_mnist # Dataset de ropa y accesorios
from tensorflow.keras.utils import to_categorical   # Convertir etiquetas a formato one-hot

# PASO 1: Cargar y preparar los datos
# ------------------------------------
# Cargamos el dataset Fashion MNIST (60,000 imágenes de entrenamiento, 10,000 de test)
(x_train, y_train), (x_test, y_test) = fashion_mnist.load_data()

# Normalizamos los píxeles de [0,255] a [0,1] y remodelamos de 28x28 a 784 pixels
# Esto ayuda a que el entrenamiento sea más estable y rápido
x_train = x_train.reshape(-1, 784) / 255.0   # -1 significa "calcula automáticamente el tamaño"
x_test = x_test.reshape(-1, 784) / 255.0

# Convertimos las etiquetas a formato one-hot encoding
# Ejemplo: si y_train[0] = 2 → y_train[0] = [0,0,1,0,0,0,0,0,0,0]
y_train = to_categorical(y_train, num_classes=10)
y_test = to_categorical(y_test, num_classes=10)

# PASO 2: Construir la arquitectura del MLP
# -----------------------------------------
# Creamos un modelo secuencial (capas en línea recta)
model = Sequential([
    # Primera capa oculta: 256 neuronas, activación ReLU
    # input_shape=(784,) especifica que entran 784 características (28x28 píxeles)
    Dense(256, activation='relu', input_shape=(784,)),
    
    # Segunda capa oculta: 128 neuronas, activación ReLU
    Dense(128, activation='relu'),
    
    # Capa de salida: 10 neuronas (una por cada clase), activación SoftMax
    # SoftMax convierte los valores en probabilidades que suman 1
    Dense(10, activation='softmax')
])

# PASO 3: Compilar el modelo
# --------------------------
# Configuramos el proceso de aprendizaje
model.compile(
    optimizer='adam',           # Optimizador que ajusta los pesos eficientemente
    loss='categorical_crossentropy',  # Función de pérdida para problemas multi-clase
    metrics=['accuracy']        # Métrica a monitorear: precisión
)

# PASO 4: Entrenar el modelo
# --------------------------
# Alimentamos los datos al modelo para que aprenda
history = model.fit(
    x_train, y_train,          # Datos de entrenamiento
    epochs=10,                 # Número de veces que ve todo el dataset
    validation_split=0.1,      # Usa 10% de datos para validación durante entrenamiento
    verbose=1                  # Muestra progreso del entrenamiento
)

# PASO 5: Evaluar el modelo
# -------------------------
# Probamos el modelo con datos nunca vistos (test)
test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)
print(f"Precisión en test: {test_accuracy:.4f}")