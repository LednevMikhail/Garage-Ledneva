# Импорт библиотек
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
from sklearn.pipeline import Pipeline
import warnings
warnings.filterwarnings('ignore')

# Настройка визуализации
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

" 1. Загрузка данных
print("1. Загрузка данных...")
df = pd.read_csv('automobile.csv')  # Укажите путь к вашему файлу

print(f"Размер датасета: {df.shape}")
print("\nИнформация о столбцах:")
print(df.info())

" 2. Очистка данных
print("\n2. Очистка данных...")

" Проверяем пропуски
print("\nПропуски в данных:")
print(df.isnull().sum())

" Удаляем строки без цены
df = df.dropna(subset=['price'])

" Заполняем пропуски для числовых признаков медианой
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
numeric_cols.remove('price')
for col in numeric_cols:
    df[col] = df[col].fillna(df[col].median())

" Для категориальных — наиболее частым значением
categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
for col in categorical_cols:
    df[col] = df[col].fillna(df[col].mode()[0])

" 3. Анализ распределений
print("\n3. Анализ распределений...")

plt.figure(figsize=(10, 6))
sns.histplot(df['price'], kde=True)
plt.title('Распределение цен на автомобили')
plt.xlabel('Цена (USD)')
plt.ylabel('Частота')
plt.show()

" 4. Создание целевой переменной (категории цен)
print("\n4. Создание категорий цен...")

# Разбиваем цену на 3 категории: низкий, средний, высокий
df['price_category'] = pd.qcut(df['price'], q=3, labels=['Low', 'Medium', 'High'])

print("Распределение по категориям:")
print(df['price_category'].value_counts())

" 5. Преобразование признаков
print("\n5. Преобразование признаков...")

" Копирование датасета для обработки
df_processed = df.copy()

" One-Hot Encoding для категориальных признаков с малым числом категорий
cols_for_onehot = []
for col in categorical_cols:
    if df[col].nunique() <= 5:
        cols_for_onehot.append(col)

if cols_for_onehot:
    df_onehot = pd.get_dummies(df[cols_for_onehot], prefix=cols_for_onehot)
    df_processed = pd.concat([df_processed, df_onehot], axis=1)
    df_processed = df_processed.drop(columns=cols_for_onehot)

" Label Encoding для остальных категориальных
remaining_categorical = [col for col in categorical_cols 
                           if col not in cols_for_onehot and col != 'price_category']
le = LabelEncoder()
for col in remaining_categorical:
    df_processed[col] = le.fit_transform(df_processed[col].astype(str))

" 6. Подготовка данных для моделирования
print("\n6. Подготовка данных...")

# Признаки (X) и целевая переменная (y)
X = df_processed.drop(['price', 'price_category'], axis=1)
y = df_processed['price_category']

# Разделение на обучающую и тестовую выборки (70%/3 Newton)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

" 7. Обучение моделей
print("\n7. Обучение моделей...")

" Модель 1: Логистическая регрессия
lr_pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('lr', LogisticRegression(max_iter=1000, random_state=42))
])
lr_pipeline.fit(X_train, y_train)
y_pred_lr = lr_pipeline.predict(X_test)

" Модель 2: Случайный лес
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)

" Модель 3: SVM
svm_pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('svm', SVC(random_state