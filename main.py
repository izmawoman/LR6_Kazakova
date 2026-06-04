# импортируем функцию make_blobs для генерации искусственного набора данных (кластеров) из библиотеки sklearn.datasets
from sklearn.datasets import make_blobs 

# импортируем библиотеку pandas и даём ей сокращённое имя pd для удобства
import pandas as pd

# генерируем датасет из 200 точек (n_samples=200) в двумерном пространстве (n_features=2),
# с 4 кластерами (centers=4), стандартным отклонением внутри кластера 0.5 (cluster_std=0.5),
# и фиксируем зерно генератора случайных чисел random_state=0 для воспроизводимости результата
dataset, classes = make_blobs(
    n_samples=200, 
    n_features=2,
    centers=4, 
    cluster_std=0.5, 
    random_state=0
)

# создаём DataFrame pandas из сгенерированного массива dataset и даём названия столбцам 'var1' и 'var2'
df = pd.DataFrame(dataset, columns=['var1', 'var2'])

# выводим в консоль первые две строки DataFrame, чтобы посмотреть на структуру и значения данных
print(df.head(2))


# импортируем визуализатор KElbowVisualizer из библиотеки yellowbrick.cluster,
# который помогает подобрать оптимальное количество кластеров методом локтя
from yellowbrick.cluster import KElbowVisualizer  # ty:ignore[unresolved-import]

# импортируем алгоритм кластеризации KMeans из библиотеки sklearn.cluster
from sklearn.cluster import KMeans  # ty:ignore[unresolved-import]

# импортируем библиотеку matplotlib.pyplot для построения графиков и даём сокращённое имя plt
import matplotlib.pyplot as plt

# задаём семейство шрифтов по умолчанию как sans-serif (без засечек) для всех графиков matplotlib
plt.rcParams["font.family"] = "sans-serif"

# задаём конкретный sans-serif шрифт "DejaVu Sans" (обычно он предустановлен в matplotlib)
plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]


# создаём объект модели KMeans без указания числа кластеров — оно будет подбираться далее визуализатором локтя
model = KMeans()

# создаём визуализатор KElbowVisualizer, передаём ему модель KMeans
# и диапазон возможного числа кластеров k от 1 до 12
visualizer = KElbowVisualizer(model, k=(1, 12))

# обучаем визуализатор на наших данных df, внутри он многократно обучает KMeans
# для разных значений k и вычисляет метрику для построения графика локтя
visualizer.fit(df)

# сохраняем построенный график метода локтя в файл elbow_method.png с разрешением 150 dpi
# и обрезкой лишних полей вокруг рисунка (bbox_inches="tight")
plt.savefig("elbow_method.png", dpi=150, bbox_inches="tight")

# закрываем текущую фигуру matplotlib, чтобы освободить ресурсы и не накладывать следующие графики друг на друга
plt.close()


# создаём и сразу обучаем модель KMeans с фиксированным количеством кластеров n_clusters=4
# используем инициализацию центроидов 'k-means++' и фиксируем random_state=0 для воспроизводимости
kmeans = KMeans(
    n_clusters=4, 
    init='k-means++', 
    random_state=0
).fit(df)

# выводим в консоль метки кластеров (для каждой строки df своя метка кластера от 0 до 3)
print(kmeans.labels_)

# выводим в консоль координаты центров кластеров (центроидов) в пространстве переменных var1 и var2
print(kmeans.cluster_centers_)

# выводим в консоль значение функции стоимости KMeans — суммарную внутрикластерную сумму квадратов (inertia_)
print(kmeans.inertia_)

# выводим в консоль количество итераций, которое потребовалось алгоритму KMeans для сходимости
print(kmeans.n_iter_)


# импортируем класс Counter из коллекции collections для подсчёта количества элементов по значениям
from collections import Counter

# создаём объект Counter, который посчитает, сколько точек попало в каждый кластер
Counter(kmeans.labels_)

# выводим в консоль результат подсчёта: размер каждого кластера по меткам
print(Counter(kmeans.labels_))


# импортируем библиотеку визуализации seaborn и даём ей сокращённое имя sns
import seaborn as sns 

# строим диаграмму рассеяния (scatter plot) точек из DataFrame df с помощью seaborn
# по оси x используем столбец "var1", по оси y — столбец "var2",
# параметр hue=kmeans.labels_ окрашивает точки в разные цвета в зависимости от номера кластера
sns.scatterplot(data=df, x="var1", y="var2", hue=kmeans.labels_)

# сохраняем получившийся график кластеров в файл name.png
plt.savefig("name.png")

# закрываем текущую фигуру, чтобы не мешать построению следующего графика
plt.close()


# снова строим диаграмму рассеяния тех же данных df с раскраской по меткам кластеров
sns.scatterplot(data=df, x="var1", y="var2", hue=kmeans.labels_)

# поверх точек данных дополнительно рисуем центроиды кластеров в виде красных маркеров "X"
# берём координаты центроидов по первой и второй координате (столбцы 0 и 1)
plt.scatter(
    kmeans.cluster_centers_[:, 0],  # координата X центров
    kmeans.cluster_centers_[:, 1],  # координата Y центров
    marker="X",                     # форма маркера — крестик X
    c="r",                          # цвет маркера — красный
    s=80,                           # размер маркера
    label="centroids"               # подпись для легенды
)

# отображаем легенду на графике, чтобы подписать цвета кластеров и центроиды
plt.legend()

# сохраняем итоговый график с кластерами и центроидами в файл klasterowanie.png
# с разрешением 150 dpi и обрезкой лишних полей
plt.savefig("klasterowanie.png", dpi=150, bbox_inches='tight')

# закрываем фигуру, чтобы завершить построение графиков и освободить ресурсы
plt.close()


##Индивидуальное задание по варианту 2
# БЛОК ИМПОРТА БИБЛИОТЕК
# импортируем библиотеку numpy для генерации случайных чисел
import numpy as np

# импортируем библиотеку pandas для работы с таблицами
import pandas as pd

# импортируем matplotlib для построения и сохранения графиков
import matplotlib.pyplot as plt

# импортируем модуль Axes3D для построения графиков в трёхмерном пространстве
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

# импортируем Counter для подсчёта размеров кластеров
from collections import Counter

# импортируем LabelEncoder для преобразования категориальных значений в числа
from sklearn.preprocessing import LabelEncoder

# импортируем StandardScaler для масштабирования признаков
from sklearn.preprocessing import StandardScaler

# импортируем алгоритм кластеризации KMeans
from sklearn.cluster import KMeans

# импортируем визуализатор метода локтя
from yellowbrick.cluster import KElbowVisualizer  # ty:ignore[unresolved-import]

# БЛОК НАСТРОЙКИ ГРАФИКОВ
# задаём шрифт без засечек
plt.rcParams["font.family"] = "sans-serif"

# задаём шрифт DejaVu Sans для корректного отображения кириллицы
plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]

# БЛОК ГЕНЕРАЦИИ ИСХОДНЫХ ДАННЫХ ПО ВАРИАНТУ 2

# фиксируем начальное значение генератора случайных чисел для воспроизводимости результата
np.random.seed(42)

# задаём количество записей
n_samples = 200

# генерируем первый параметр в диапазоне от 0.01 до 1
param1 = np.random.uniform(0.01, 1.0, n_samples)

# генерируем второй параметр в диапазоне от 1 до 300
param2 = np.random.uniform(1, 300, n_samples)

# задаём возможные значения третьего параметра
cities = ["Самара", "Тольятти", "Москва"]

# случайно выбираем значение третьего параметра для каждой записи
param3 = np.random.choice(cities, n_samples)

# формируем таблицу DataFrame из трёх параметров
df = pd.DataFrame({
    "param1": param1,
    "param2": param2,
    "city": param3
})

# выводим первые 10 строк исходного набора данных
print("Первые 10 строк исходного набора данных:")
print(df.head(10))

# БЛОК ПРЕОБРАЗОВАНИЯ ДАННЫХ
# создаём объект кодировщика категориальных значений
label_encoder = LabelEncoder()

# преобразуем названия городов в числовые коды и сохраняем в новый столбец
df["city_encoded"] = label_encoder.fit_transform(df["city"])

# выводим соответствие между городами и их числовыми кодами
print("\nКодировка категориального признака city:")
for city, code in zip(label_encoder.classes_, label_encoder.transform(label_encoder.classes_)):
    print(f"{city} -> {code}")

# выделяем признаки, которые будут участвовать в кластеризации
X = df[["param1", "param2", "city_encoded"]]

# создаём объект масштабирования данных
scaler = StandardScaler()

# выполняем стандартизацию признаков
X_scaled = scaler.fit_transform(X)

# БЛОК ПОИСКА ОПТИМАЛЬНОГО ЧИСЛА КЛАСТЕРОВ
# создаём базовую модель KMeans
model = KMeans(random_state=42)

# создаём визуализатор метода локтя для количества кластеров от 1 до 10
visualizer = KElbowVisualizer(model, k=(1, 10))

# обучаем визуализатор на масштабированных данных
visualizer.fit(X_scaled)

# сохраняем график метода локтя в файл
visualizer.show(outpath="elbow_method_variant2_3d.png")

# закрываем текущую фигуру
plt.close()

# БЛОК ОБУЧЕНИЯ МОДЕЛИ KMEANS
# создаём модель KMeans с тремя кластерами
kmeans = KMeans(
    n_clusters=3,
    init="k-means++",
    random_state=42
)

# обучаем модель на масштабированных данных
kmeans.fit(X_scaled)

# получаем метки кластеров
labels = kmeans.labels_

# добавляем найденные кластеры в исходную таблицу
df["cluster"] = labels

# БЛОК ВЫВОДА РЕЗУЛЬТАТОВ В КОНСОЛЬ

# выводим метки кластеров для каждой записи
print("\nМетки кластеров для каждой записи:")
print(labels)

# выводим координаты центроидов в масштабированном пространстве
print("\nКоординаты центроидов кластеров (в масштабированном виде):")
print(kmeans.cluster_centers_)

# выводим внутрикластерную сумму квадратов
print("\nВнутрикластерная сумма квадратов (inertia):")
print(kmeans.inertia_)

# выводим число итераций алгоритма до сходимости
print("\nКоличество итераций KMeans:")
print(kmeans.n_iter_)

# считаем размер каждого кластера
cluster_sizes = Counter(labels)

# выводим размеры кластеров
print("\nРазмер каждого кластера:")
print(cluster_sizes)

# выводим первые 20 строк итоговой таблицы
print("\nПервые 20 строк итоговой таблицы:")
print(df.head(20))

# БЛОК ПОСТРОЕНИЯ 3D-ГРАФИКА КЛАСТЕРОВ
# создаём новую фигуру
fig = plt.figure(figsize=(10, 7))

# добавляем трёхмерную систему координат
ax = fig.add_subplot(111, projection='3d')

# строим 3D-диаграмму рассеяния по трём признакам
scatter = ax.scatter(
    df["param1"],           # ось X
    df["param2"],           # ось Y
    df["city_encoded"],     # ось Z
    c=df["cluster"],        # цвет точки определяется номером кластера
    cmap="viridis",         # используем цветовую карту viridis
    s=50                    # размер маркеров
)

# задаём подпись оси X
ax.set_xlabel("param1")

# задаём подпись оси Y
ax.set_ylabel("param2")

# задаём подпись оси Z
ax.set_zlabel("city_encoded")

# задаём заголовок графика
ax.set_title("3D-визуализация кластеров KMeans (вариант 2)")

# настраиваем деления оси Z в соответствии с кодами городов
ax.set_zticks(range(len(label_encoder.classes_)))

# задаём подписи делений оси Z названиями городов
ax.set_zticklabels(label_encoder.classes_)

# добавляем цветовую шкалу
fig.colorbar(scatter, ax=ax, label="Номер кластера")

# сохраняем 3D-график кластеров
plt.savefig("clusters_3d_variant2.png", dpi=150, bbox_inches="tight")

# закрываем фигуру
plt.close()


# БЛОК ПОСТРОЕНИЯ 3D-ГРАФИКА КЛАСТЕРОВ С ЦЕНТРОИДАМИ

# создаём новую фигуру
fig = plt.figure(figsize=(10, 7))

# добавляем трёхмерную систему координат
ax = fig.add_subplot(111, projection='3d')

# строим 3D-диаграмму рассеяния объектов
scatter = ax.scatter(
    df["param1"],           # ось X
    df["param2"],           # ось Y
    df["city_encoded"],     # ось Z
    c=df["cluster"],        # цвет по номеру кластера
    cmap="viridis",         # цветовая карта
    s=50                    # размер точек
)

# выполняем обратное преобразование координат центроидов из масштабированного пространства в исходное
centers_original = scaler.inverse_transform(kmeans.cluster_centers_)

# строим центроиды на 3D-графике
ax.scatter(
    centers_original[:, 0],   # координаты центроидов по оси X
    centers_original[:, 1],   # координаты центроидов по оси Y
    centers_original[:, 2],   # координаты центроидов по оси Z
    c="red",                  # цвет центроидов
    marker="X",               # форма маркера
    s=200,                    # размер маркера
    label="centroids"         # подпись для легенды
)

# задаём подпись оси X
ax.set_xlabel("param1")

# задаём подпись оси Y
ax.set_ylabel("param2")

# задаём подпись оси Z
ax.set_zlabel("city_encoded")

# задаём заголовок графика
ax.set_title("3D-кластеры и центроиды KMeans (вариант 2)")

# настраиваем деления оси Z
ax.set_zticks(range(len(label_encoder.classes_)))

# задаём текстовые подписи делений оси Z
ax.set_zticklabels(label_encoder.classes_)

# добавляем цветовую шкалу
fig.colorbar(scatter, ax=ax, label="Номер кластера")

# добавляем легенду
ax.legend()

# сохраняем итоговый 3D-график с центроидами
plt.savefig("clusters_3d_centroids_variant2.png", dpi=150, bbox_inches="tight")

# закрываем фигуру
plt.close()