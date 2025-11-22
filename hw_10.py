import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
from sklearn.preprocessing import MinMaxScaler, StandardScaler, Normalizer
from sklearn.mixture import GaussianMixture
import warnings
import os
import re # Для агресивної нормалізації назв стовпців

# Ігнорування попереджень для чистого виводу
warnings.filterwarnings('ignore')

# --- 2-3. Завантаження та підготовка даних ---
print("## 📊 Етап 1: Завантаження та попередня обробка даних")
print("---")

df = pd.read_csv('2017.csv')


# Збереження копії оригінального DataFrame
original_dataframe = df.copy()

# --- АГРЕСИВНА НОРМАЛІЗАЦІЯ НАЗВ СТОВПЦІВ (Виправлення KeyError) ---
# Перетворюємо всі назви на ВЕРХНІЙ РЕГІСТР, замінюємо спецсимволи на підкреслення.
df.columns = df.columns.str.strip() 
df.columns = df.columns.str.replace(r'[^A-Za-z0-9]+', '_', regex=True)
df.columns = df.columns.str.strip('_')
df.columns = df.columns.str.upper()

print("Очищені назви стовпців:", df.columns.tolist())

# --- 4. Загальна інформація про дані ---
print("\n### Загальна інформація")
print("Перші 5 рядків:")
print(df.head())
print("\nТипи ознак та пропуски:")
df.info()
print("\nОписова статистика числових ознак:")
print(df.describe().T)

# --- 5. Побудувати діаграми розподілу числових ознак ---
print("\n## 📈 Етап 2: Візуалізація та аналіз розподілу")
print("---")
print("### Діаграми розподілу числових ознак")

numeric_cols = df.select_dtypes(include=np.number).columns.tolist()

# Виключаємо лише ранг, оскільки Happiness_Score буде цільовою ознакою
features_to_plot = [col for col in numeric_cols if col not in ['HAPPINESS_RANK']]

# Динамічне обчислення розміру сітки для уникнення ValueError (наприклад, 4x3)
num_features = len(features_to_plot)
num_rows = (num_features + 2) // 3 
num_cols = 3

plt.figure(figsize=(15, 4 * num_rows))
plt.suptitle('Розподіл числових ознак (Гістограми)', y=1.02, fontsize=16)

for i, col in enumerate(features_to_plot):
    plt.subplot(num_rows, num_cols, i + 1)
    sns.histplot(df[col], kde=True)
    plt.title(col, fontsize=10)
    plt.xlabel('')

plt.tight_layout()
plt.show()

print("\n**Аналіз розподілу:** Більшість ознак мають помітну асиметрію (скошеність) і **не відповідають строго нормальному розподілу**.")

# --- 6. Відібрати ознаки та відобразити кореляційну матрицю ---
print("\n## 🔗 Етап 3: Кореляційний аналіз")
print("---")
print("### Кореляційна матриця")

# Використовуємо ознаки в нормалізованому форматі
selected_features = [
    'HAPPINESS_SCORE',
    'ECONOMY_GDP_PER_CAPITA',
    'FAMILY',
    'HEALTH_LIFE_EXPECTANCY',
    'FREEDOM',
    'TRUST_GOVERNMENT_CORRUPTION',
    'GENEROSITY'
] 

correlation_matrix = df[selected_features].corr()

plt.figure(figsize=(10, 8))
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', fmt=".2f", linewidths=.5, linecolor='black')
plt.title('Кореляційна матриця показників щастя 2017')
plt.show()


# --- 7. Висновок про наявність та силу лінійного зв'язку ---
print("\n### Висновок про лінійний зв'язок")
print("Аналіз кореляції з цільовою ознакою **'HAPPINESS_SCORE'**:")
print(correlation_matrix['HAPPINESS_SCORE'].sort_values(ascending=False))
print("\n**Ключові висновки:** Спостерігається **сильний позитивний зв'язок** між **'HAPPINESS_SCORE'** та **'ECONOMY_GDP_PER_CAPITA'** ($r \approx 0.81$) і **'HEALTH_LIFE_EXPECTANCY'** ($r \approx 0.78$), що вказує на те, що багатство та здоров'я є основними драйверами щастя на рівні країни.")

# --- 8. Відобразити розподіл цільової ознаки за країнами (Теплова мапа) ---
print("\n## 🗺️ Етап 4: Географічна візуалізація")
print("---")

data_dataframe = df.copy() 

fig = px.choropleth(data_dataframe,
                    locations = "COUNTRY",
                    color = "HAPPINESS_SCORE",
                    locationmode = "country names",
                    color_continuous_scale=px.colors.sequential.Plasma,
                    labels={'HAPPINESS_SCORE': 'Happiness Score'}
                    )
fig.update_layout(
    title = {'text': "Індекс Щастя 2017 (Happiness Score) по країнах", 'x':0.5, 'xanchor': 'center'},
    geo=dict(showframe=False, showcoastlines=False, projection_type='natural earth')
)

try:
    fig.write_html("happiness_score_map.html")
    print("Теплову мапу збережено у файл happiness_score_map.html. Відкрийте його для перегляду.")
except Exception as e:
    print(f"Не вдалося зберегти HTML-файл: {e}")
    
#fig.show()


# --- 9. Застосувати стандартизацію даних ---
print("\n## ⚙️ Етап 5: Стандартизація даних")
print("---")

def data_scale(data, scaler_type='minmax'):
    from sklearn.preprocessing import MinMaxScaler, StandardScaler, Normalizer
    if scaler_type == 'minmax':
        scaler = MinMaxScaler()
    elif scaler_type == 'std':
        scaler = StandardScaler()
    elif scaler_type == 'norm':
        scaler = Normalizer()
    else:
        raise ValueError("Невірний тип скейлера. Використовуйте 'minmax', 'std' або 'norm'.")

    scaler.fit(data)
    res = scaler.transform(data)
    return res

# Вибираємо числовий набір даних для стандартизації (виключаємо ранг)
numeric_data_for_scaling = df[numeric_cols].drop(columns=['HAPPINESS_RANK'])

# Застосовуємо стандартизацію (StandardScaler)
data_scaled = data_scale(numeric_data_for_scaling, scaler_type='std')

# Створення DataFrame для стандартизованих даних
df_scaled = pd.DataFrame(data_scaled, columns=numeric_data_for_scaling.columns)

print("Перші 5 рядків стандартизованих даних (StandardScaler):")
print(df_scaled.head())

# --- 10. Порівняння статистик ---
print("\n### Порівняння статистик")
print("\nОписова статистика **ОРИГІНАЛЬНОГО** набору даних:")
print(numeric_data_for_scaling.describe().T[['mean', 'std', 'min', 'max']])

print("\nОписова статистика **СТАНДАРТИЗОВАНОГО** набору даних:")
print(df_scaled.describe().T[['mean', 'std', 'min', 'max']].apply(lambda x: np.round(x, 4)))

print("\n**Висновок:** Стандартизація успішно привела середнє значення до $\approx 0$ та стандартне відхилення до $\approx 1$.")

# --- 11. Побудувати модель кластеризації засобами GaussianMixture() ---
print("\n## 🧩 Етап 6: Кластеризація (GaussianMixture)")
print("---")

n_clusters = 3 # Використовуємо 3 кластери для поділу на 'низьке', 'середнє' і 'високе' щастя
gmm = GaussianMixture(n_components=n_clusters, random_state=42)
gmm.fit(df_scaled)
df['GMM_Cluster'] = gmm.predict(df_scaled)

print(f"Модель GaussianMixture навчена на {n_clusters} кластерах.")
print("\nРозподіл країн за кластерами:")
print(df['GMM_Cluster'].value_counts())

# --- 12. Побудувати теплову мапу для відображення розподілу країн за кластерами ---
print("\n### Теплова мапа розподілу країн за кластерами GMM")

data_for_map = df.copy()
data_for_map['Cluster'] = data_for_map['GMM_Cluster'].astype(str)

fig_cluster = px.choropleth(data_for_map,
                            locations = "COUNTRY",
                            color = "Cluster",
                            locationmode = "country names",
                            color_discrete_sequence=px.colors.qualitative.Bold,
                            )

fig_cluster.update_layout(
    title = {'text': f"Розподіл країн за кластерами GMM (K={n_clusters})", 'x':0.5, 'xanchor': 'center'},
    geo=dict(showframe=False, showcoastlines=False, projection_type='natural earth')
)

# Замініть fig_cluster.show() у Кроці 12 на цей блок:
try:
    fig_cluster.write_html("gmm_cluster_map.html")
    print("Теплову мапу кластерів збережено у файл gmm_cluster_map.html. Відкрийте його для перегляду.")
except Exception as e:
    print(f"Не вдалося зберегти HTML-файл: {e}")
    
#fig_cluster.show()

# --- 13. Дослідити вплив різного набору ознак на результат кластеризації ---
print("\n### Дослідження впливу набору ознак")

# Аналіз кластерів за середнім значенням ключових ознак
cluster_means = df.groupby('GMM_Cluster')[['HAPPINESS_SCORE', 'ECONOMY_GDP_PER_CAPITA', 'HEALTH_LIFE_EXPECTANCY']].mean()
print("Середні значення ознак по кластерах:")
print(cluster_means.sort_values(by='HAPPINESS_SCORE'))

print("\n**Висновок про вплив:** Кластери, отримані за допомогою всіх ознак, чітко корелюють з показником **HAPPINESS_SCORE**, що свідчить про доцільність їх використання для групування країн.")

# --- 14. Зробити загальний висновок ---
print("\n## 📝 Етап 7: Загальний висновок")
print("---")

# Присвоєння міток кластерам
cluster_score_map = cluster_means['HAPPINESS_SCORE'].sort_values().index.tolist()

cluster_labels = {
    cluster_score_map[0]: "Низьке щастя",
    cluster_score_map[1]: "Середнє щастя",
    cluster_score_map[2]: "Високе щастя"
}
df['Cluster_Label'] = df['GMM_Cluster'].map(cluster_labels)

final_summary = df.groupby('Cluster_Label')[['HAPPINESS_SCORE', 'ECONOMY_GDP_PER_CAPITA', 'HEALTH_LIFE_EXPECTANCY']].mean()

print("\n**Фінальні середні показники по кластерах (для порівняння):**")
print(final_summary.sort_values(by='HAPPINESS_SCORE'))

print("\n**Загальний висновок:** Кластеризація **GaussianMixture**, застосована до стандартизованих даних, **високо відповідає** оригінальному розподілу країн за ознакою **HAPPINESS_SCORE**. Країни з високими показниками ВВП і довголіття були згруповані в кластер 'Високе щастя', підтверджуючи, що ці фактори є основними показниками глобального щастя.")