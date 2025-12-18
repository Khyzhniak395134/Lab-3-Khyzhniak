# Хижняк Тарас Володимирович, курс 3

import tkinter as tk
from tkinter import ttk
import numpy as np

# backend
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# Дані (Варіант 1)
x_data = np.array([0, 1, 1.5, 2.5, 3, 4.5, 5, 6], dtype=float)
y_data = np.array([0, 67, 101, 168, 202, 310, 334, 404], dtype=float)


class LinearRegressionGUI:
    def __init__(self, root):
        # Головне вікно програми
        self.root = root
        self.root.title("Лінійна регресія (МНК)")
        self.root.geometry("800x600")

        control = ttk.Frame(root, padding=10)
        control.pack(side=tk.TOP, fill=tk.X)

        # Кнопка для запуску обчислення регресії
        btn = ttk.Button(control, text="Побудувати регресію", command=self.build_regression)
        btn.pack(side=tk.LEFT)

        # Напис для відображення рівняння прямої y = a·x + b
        self.result = ttk.Label(control, text="y = a·x + b", font=("Arial", 12))
        self.result.pack(side=tk.LEFT, padx=15)

        self.fig = plt.Figure(figsize=(6, 4), dpi=100)
        self.ax = self.fig.add_subplot(111)

        self.canvas = FigureCanvasTkAgg(self.fig, master=root)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        self.plot_points()

    def plot_points(self):
        self.ax.clear() # Очищаємо графік
        self.ax.scatter(x_data, y_data) # Малюємо точки (x_i, y_i)
        self.ax.set_xlabel("x")
        self.ax.set_ylabel("y")
        self.ax.set_title("Експериментальні точки")
        self.ax.grid(True)
        self.canvas.draw()  # Оновлюємо графік

    def build_regression(self):
        A = np.vstack([x_data, np.ones(len(x_data))]).T
        # Розв'язуємо задачу МНК і отримуємо a та b
        a, b = np.linalg.lstsq(A, y_data, rcond=None)[0]

        x_line = np.linspace(x_data.min(), x_data.max(), 100)
        y_line = a * x_line + b

        # Очищаємо графік і малюємо все заново
        self.ax.clear()
        self.ax.scatter(x_data, y_data, label="Експериментальні точки")
        self.ax.plot(x_line, y_line, label="Лінія регресії")
        self.ax.set_xlabel("x")
        self.ax.set_ylabel("y")
        self.ax.set_title("Лінійна регресія методом МНК")
        self.ax.legend()
        self.ax.grid(True)
        self.canvas.draw()

        # Виводимо рівняння прямої у вікні
        self.result.config(text=f"y = {a:.3f}·x + {b:.3f}")


if __name__ == "__main__":
    root = tk.Tk()  # Створення головного вікна
    app = LinearRegressionGUI(root) # Створення об'єкта програми
    root.mainloop() # Запуск циклу обробки подій