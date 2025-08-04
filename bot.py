import telebot
import numpy as np
from tensorflow.keras.models import load_model
import matplotlib
matplotlib.use('Agg')  # отключаю GUI ибо я на mac
import matplotlib.pyplot as plt
import os

# настройки
TOKEN = '7770885406:AAErYZOq-W01DYBBQPZ4v_rJMibSn6H-Qwo'
bot = telebot.TeleBot(TOKEN)

# загрузка модели
model = load_model('model/model.h5')

# обработка сообщений
@bot.message_handler(commands=['start'])
def send_welcome(message):
    bot.reply_to(message, "Привет! Отправь мне температуру за 7 дней через запятую.\n\nПример: 23,24,25,26,27,26,25")

@bot.message_handler(func=lambda message: True)
def handle_temperature_input(message):
    try:
        # парсим числа
        temps = [float(t.strip()) for t in message.text.split(',')]
        if len(temps) != 7:
            bot.reply_to(message, "Пожалуйста, отправь ровно 7 чисел.")
            return

        input_data = np.array(temps).reshape(1, 7)

        # предсказание
        prediction = model.predict(input_data)[0]

        # объединяем вход и прогноз
        all_days = list(temps) + list(prediction)

        # график
        days = [f'Day {i+1}' for i in range(10)]
        plt.figure(figsize=(10, 5))
        plt.plot(days[:7], temps, marker='o', label='Твоя температура')
        plt.plot(days[7:], prediction, marker='x', label='Прогноз')
        plt.title('Температура за 7 дней и прогноз')
        plt.ylabel('°C')
        plt.grid(True)
        plt.legend()

        # сохраняем
        chart_path = f'temp_{message.chat.id}.png'
        plt.savefig(chart_path)
        plt.close()

        # отправляем
        with open(chart_path, 'rb') as photo:
            bot.send_photo(message.chat.id, photo, caption="Вот твой график 🌡️")

        os.remove(chart_path)

    except Exception as e:
        bot.reply_to(message, f"Что-то пошло не так: {str(e)}")

# щапуск
bot.polling()