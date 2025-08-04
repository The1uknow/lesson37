import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.losses import MeanSquaredError
import os

# создание model
os.makedirs("model", exist_ok=True)

# синтетическая генерация данных
def generate_data(samples=10000):
    X, y = [], []
    for _ in range(samples):
        base = np.random.uniform(15, 35)  # базовая температура
        noise = np.random.normal(0, 1, 10)
        sequence = base + np.cumsum(noise)
        X.append(sequence[:7])   # вход (7 дней)
        y.append(sequence[7:10]) # выход (3 дня прогноза)
    return np.array(X), np.array(y)

# обучение
X, y = generate_data()

model = Sequential([
    Dense(64, activation='relu', input_shape=(7,)),
    Dense(64, activation='relu'),
    Dense(3)
])

# используем объект потерь
model.compile(optimizer=Adam(0.001), loss=MeanSquaredError())
model.fit(X, y, epochs=20, batch_size=32)

# сохраняем
model.save("model/model.h5")
print("✅ Модель сохранена")