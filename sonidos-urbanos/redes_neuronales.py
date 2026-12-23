import pandas as pd
import numpy as np
import librosa
import os
import matplotlib.pyplot as plt
from tensorflow import keras
from sklearn.model_selection import train_test_split
from tensorflow.keras.callbacks import EarlyStopping



def extract_mel_spectrogram(file_path, max_pad_len=174):
    try:
        audio, sample_rate = librosa.load(file_path, sr=22050, res_type='kaiser_fast')
        mel_spec = librosa.feature.melspectrogram(y=audio, sr=sample_rate, n_mels=40)
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
        
        pad_width = max_pad_len - mel_spec_db.shape[1]
        if pad_width > 0:
            mel_spec_db = np.pad(mel_spec_db, pad_width=((0, 0), (0, pad_width)), mode='constant')
        else:
            mel_spec_db = mel_spec_db[:, :max_pad_len]
            
        return mel_spec_db
    except Exception as e:
        print(f"Error procesando {file_path}: {e}")
        return None

def procesar_dataset(csv_path, audio_dir):
    df = pd.read_csv(csv_path)
    features = []
    labels = []
    
    print("Iniciando la extracción de características. Esto puede tardar unos minutos...")
    
    for index, row in df.iterrows():
        file_name = row['slice_file_name']
        fold = f"fold{row['fold']}"
        class_id = row['classID']

        file_path = os.path.join(audio_dir, fold, file_name)
        
        data = extract_mel_spectrogram(file_path)
        
        if data is not None:
            features.append(data)
            labels.append(class_id)
            
        if (index + 1) % 500 == 0:
            print(f"Procesados {index + 1} / {len(df)} archivos...")

    X = np.array(features)
    y = np.array(labels)
    
    X = X.reshape(X.shape[0], 40, 174, 1)
    return X, y


CSV_REDUCIDO = "UrbanSound8K_folds1to4.csv"
AUDIO_DIR = "" 

X, y = procesar_dataset(CSV_REDUCIDO, AUDIO_DIR)

print(f"\nForma de los datos de entrada (X): {X.shape}")
print(f"Forma de las etiquetas (y): {y.shape}")

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = keras.Sequential([
    keras.layers.Input(shape=(40, 174, 1)),
    
    keras.layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
    keras.layers.MaxPooling2D((2, 2)),
    keras.layers.Dropout(0.2), 
    
    keras.layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
    keras.layers.MaxPooling2D((2, 2)),
    keras.layers.Dropout(0.2),
    
    keras.layers.Conv2D(128, (3, 3), activation="relu", padding="same"),
    keras.layers.MaxPooling2D((2, 2)),
    keras.layers.Dropout(0.3),
    
    keras.layers.Flatten(),
    keras.layers.Dense(128, activation="relu"),
    keras.layers.Dropout(0.4),
    
    keras.layers.Dense(10, activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True
)

print("\nIniciando el entrenamiento de la red neuronal...")
history = model.fit(
    X_train, y_train,
    validation_data=(X_test, y_test),
    epochs=30,
    batch_size=32,
    callbacks=[early_stopping],
    verbose=1
)

test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
print(f"\nAccuracy final en test: {test_acc:.4f}")

plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(history.history['loss'], label='Loss entrenamiento')
plt.plot(history.history['val_loss'], label='Loss validación')
plt.title('Evolución de la Pérdida (Loss)')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history['accuracy'], label='Accuracy entrenamiento')
plt.plot(history.history['val_accuracy'], label='Accuracy validación')
plt.title('Evolución de la Precisión (Accuracy)')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()

plt.tight_layout()
plt.savefig('curvas_entrenamiento.png')
plt.show()