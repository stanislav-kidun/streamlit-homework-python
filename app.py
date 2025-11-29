import streamlit as st
import pandas as pd
import seaborn as sns
import plotly.express as px
import matplotlib.pyplot as plt
import numpy as np
import pickle
import os

st.set_page_config(
    page_title="Анализ цен компов",
    layout="wide",
    initial_sidebar_state="expanded"
)

@st.cache_data
def load_data():
    try:
        data = pd.read_csv('all_computer_prices.csv')
        return data
    except FileNotFoundError:
        st.error("Скачай датасет, всё упало")
        return None

st.sidebar.title("Сайт с ценами компов")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigation",
    ["О нас", "Визуализация данных", "Динамика по годам",
     "Q&A", "Карта производителей", "Предсказатель цены!"]
)

dataset = load_data()



if page == "О нас":
    st.title("Сайт с ценниками компов и тупым ИИ")
    st.markdown("## Добро пожаловать на сайт с ценниками компов и тупым ИИ")

    st.markdown("""
    ### Описание проекта

    Это сайт был выполнен в учебных целях и позволяет получить анализ цен на компьютеры от различных производителей. Данные были взяты с Kaggle и содержат подробные характеристики и информацию о ценах, что позволяет пользователям:

    - **Анализировать временные закономерности** выпуска новых моделей и их влияние на стоимость
    - **Прогнозировать стоимость** компьютеров на основе их технических параметров
    - **Сравнивать предложения** разных производителей и их распределение по регионам мира
    - **Получать ответы на простые вопросы через взаимодействие с AI-помощником (Но он туповат)**

    ### О данных

    Данные содержат подробную информацию о компьютерных моделях, включая бренды, процессоры, память, хранилища, дисплеи, видеокарты, операционные системы и цены в различных валютах.
    """)

    column_1, column_2 = st.columns(2)

    with column_1:
        st.markdown("### Картынке номер 1")
        st.image("images/img1.jpg", width=500)

    with column_2:
        st.markdown("### Картынке номер 2")
        st.image("images/img2.jpg", width=400)

    if dataset is not None:
        st.markdown("### Данные")
        st.markdown(f"**Форма датасета:** {dataset.shape[0]} строк × {dataset.shape[1]} столбцов")
        st.dataframe(dataset.head(10), use_container_width=True)
        
        

elif page == "Визуализация данных":
    st.title("Визуализация данных")

    if dataset is None:
        st.error("Скачай датасет, всё упало")
    else:
        st.markdown("### Анализ данных и какие-то статистики (Тут долго грузятся графики, прошу проявить немного терпения)")

        data_numeric_columns = dataset.select_dtypes(include=[np.number]).columns.tolist()
        data_categorical_columns = dataset.select_dtypes(include=['object']).columns.tolist()

        tab_1, tab_2, tab_3 = st.tabs(["Общая статистика", "Распределение", "Корреляция"])

        with tab_1:
            num_of_columns_for_plot = [column for column in data_categorical_columns if dataset[column].nunique() < 50][:6]

            for i in range(0, len(num_of_columns_for_plot), 2):
                column_1, column_2 = st.columns(2)

                with column_1:
                    if i < len(num_of_columns_for_plot):
                        data_column_name = num_of_columns_for_plot[i]
                        plot_data = dataset[data_column_name].value_counts()
                        fig, plot = plt.subplots(figsize=(4, 4))
                        plot.pie(plot_data.values, labels=plot_data.index)
                        plot.set_title(f'Распределение {data_column_name}', fontsize=14, fontweight='bold')
                        plt.tight_layout()
                        st.pyplot(fig)

                with column_2:
                    if i + 1 < len(num_of_columns_for_plot):
                        data_column_name = num_of_columns_for_plot[i + 1]
                        plot_data = dataset[data_column_name].value_counts()
                        fig, plot = plt.subplots(figsize=(8, 6))
                        plot.bar(plot_data.index, plot_data.values)
                        plot.set_title(f'Топ 10 {data_column_name}', fontsize=14, fontweight='bold')
                        plot.set_xlabel(data_column_name)
                        plot.set_ylabel('Количество')
                        plt.xticks(rotation=45)
                        plt.tight_layout()
                        st.pyplot(fig)

        with tab_2:
            for i in range(0, len(data_numeric_columns), 2):
                column_1, column_2 = st.columns(2)

                with column_1:
                    if i < len(data_numeric_columns):
                        data_column_name = data_numeric_columns[i]
                        fig, (plot_1) = plt.subplots(1, 1, figsize=(8, 6))

                        plot_1.hist(dataset[data_column_name].dropna(), bins=30, alpha=0.7, color='skyblue', edgecolor='black')
                        plot_1.set_title(f'Распределение {data_column_name}', fontsize=16, fontweight='bold')
                        plot_1.set_ylabel('Частота')
                        plot_1.grid(alpha=0.3)

                        plt.tight_layout()
                        st.pyplot(fig)

                with column_2:
                    if i + 1 < len(data_numeric_columns):
                        data_column_name = data_numeric_columns[i + 1]
                        fig, (plot_1) = plt.subplots(1, 1, figsize=(8, 6))

                        plot_1.hist(dataset[data_column_name].dropna(), bins=30, alpha=0.7, color='skyblue', edgecolor='black')
                        plot_1.set_title(f'Распределение {data_column_name}', fontsize=16, fontweight='bold')
                        plot_1.set_ylabel('Частота')
                        plot_1.grid(alpha=0.3)

                        plt.tight_layout()
                        st.pyplot(fig)

        with tab_3:
            if len(data_numeric_columns) > 1:
                corr_matrix = dataset[data_numeric_columns].corr()
                fig, plot = plt.subplots(figsize=(10, 8))
                sns.heatmap(corr_matrix, fmt=".2f", cmap="RdBu_r", square=True, ax=plot)

                plot.set_title('Карта тепла корреляции', fontsize=16, fontweight='bold')
                plt.xticks(rotation=45, ha='right')
                plt.yticks(rotation=0)
                plt.tight_layout()
                st.pyplot(fig)



elif page == "Динамика по годам":
    st.title("Динамика по годам")

    if dataset is None:
        st.error("Скачай датасет, всё упало")
    else:
        st.markdown("### Динамика по годам")

        year_column = None
        for column in dataset.columns:
            if 'year' in column.lower():
                year_column = column
                break

        st.subheader("Выберите временной промежуток")
        column_1, column_2 = st.columns(2)

        min_year = int(dataset[year_column].min())
        max_year = int(dataset[year_column].max())

        with column_1:
            start_year = st.number_input("Первый год", min_value=min_year, max_value=max_year, value=None, placeholder="Опционально")

        with column_2:
            end_year = st.number_input("Последний год", min_value=min_year, max_value=max_year, value=None, placeholder="Опционально")

        filtered_dataset = dataset.copy()
        if start_year is not None:
            filtered_dataset = filtered_dataset[filtered_dataset[year_column] >= start_year]
        if end_year is not None:
            filtered_dataset = filtered_dataset[filtered_dataset[year_column] <= end_year]

        yearly_counts = filtered_dataset.groupby(year_column).size().reset_index(name='Count')
        
        fig, plot = plt.subplots(figsize=(10, 5))
        plot.plot(yearly_counts[year_column], 
                yearly_counts['Count'], 
                linewidth=2.5, 
                markersize=8, 
                color='blue')

        plot.set_title("Всего релизов по годам", fontsize=16, fontweight='bold')
        plot.set_xlabel('Год')
        plot.set_ylabel('Количество релизов')
        plot.grid(True, alpha=0.3)
        plt.xticks(rotation=45)
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)

        if 'Brand' in dataset.columns or 'Manufacturer' in dataset.columns:
            brand_column = 'Brand' if 'Brand' in dataset.columns else 'Manufacturer'
            top_brands = filtered_dataset[brand_column].value_counts().head(5).index
            data_brand_yearly = filtered_dataset[filtered_dataset[brand_column].isin(top_brands)].groupby([year_column, brand_column]).size().reset_index(name='Count')

            fig, plot = plt.subplots(figsize=(10, 5))
            for brand in data_brand_yearly[brand_column].unique():
                brand_data = data_brand_yearly[data_brand_yearly[brand_column] == brand]
                plot.plot(brand_data[year_column], 
                          brand_data['Count'], 
                          label=brand, 
                          linewidth=2)

            plot.set_title(f'Топ 5 {brand_column}', fontsize=16, fontweight='bold')
            plot.set_xlabel('Год')
            plot.set_ylabel('Количество')
            plot.legend()
            plot.grid(True, alpha=0.3)
            plt.xticks(rotation=45)
            plt.tight_layout()
            st.pyplot(fig, use_container_width=True)



elif page == "Q&A":
    st.title("Быстрые Q&A")

    if dataset is None:
        st.error("Скачай датасет, всё упало")
    else:
        st.markdown("### Вопросы по датасету")

        st.subheader("Быстрые вопросы")
        column_1, column_2, column_3 = st.columns(3)

        with column_1:
            if st.button("Сколько всего записей в датасете?"):
                st.success(f"Датасет содержит **{len(dataset):,} записей**")

        with column_2:
            if st.button("Какова средняя цена?"):
                price_column = None
                for column in dataset.columns:
                    if 'price' in column.lower():
                        price_column = column
                        break
                if price_column:
                    st.success(f"Средняя цена: **${dataset[price_column].mean():.2f}**")

        with column_3:
            if st.button("Сколько всего брендов или производителей?"):
                brand_column = None
                for column in dataset.columns:
                    if 'brand' in column.lower() or 'manufacturer' in column.lower():
                        brand_column = column
                        break
                if brand_column:
                    st.success(f"**{dataset[brand_column].nunique()}** уникальных брендов")

        st.markdown("---")
        
        st.markdown("**1. Выберите бренд для просмотра статистики:**")
        brand_column = None
        brand_data = dataset
        for column in dataset.columns:
            if 'brand' in column.lower() or 'manufacturer' in column.lower():
                brand_column = column
                break

        if brand_column:
            top_brands = dataset[brand_column].value_counts().head(5).index.tolist()
            selected_brand = st.radio("Выбирете бренд:", top_brands, horizontal=True)

            if selected_brand:
                brand_data = dataset[dataset[brand_column] == selected_brand]
                column_1, column_2, column_3 = st.columns(3)
                with column_1:
                    st.metric("Моделей", len(brand_data))
                with column_2:
                    price_column = next((col for col in dataset.columns if 'price' in col.lower()), None)
                    if price_column:
                        st.metric("Средняя цена", f"${brand_data[price_column].mean():.2f}")

        st.markdown("**2. Отфильтруйте по цене:**")
        price_column = next((col for col in dataset.columns if 'price' in col.lower()), None)
        if price_column:
            min_price, max_price = float(dataset[price_column].min()), float(dataset[price_column].max())
            price_range = st.slider("Диапозон цен:", min_value=min_price, max_value=max_price, value=(min_price, max_price))

            filtered = brand_data[(brand_data[price_column] >= price_range[0]) & (brand_data[price_column] <= price_range[1])]
            st.info(f"Нашёл **{len(filtered)}** компьютеров в этом ценовом диапозоне")
            if len(filtered) > 0:
                st.dataframe(filtered.head(10))

        st.markdown("**3. Поиск конкретной модели:**")
        search_term = st.text_input("Введите модель или ключевое слово:")
        if search_term:
            model_column = next((column for column in dataset.columns if 'model' in column.lower() or 'name' in column.lower()), None)
            if model_column:
                results = dataset[dataset[model_column].astype(str).str.contains(search_term, case=False, na=False)]
                st.write(f"Нашёл {len(results)} совпадений. Вот топ 10:")
                if len(results) > 0:
                    st.dataframe(results.head(10))



elif page == "Карта производителей":
    st.title("Карта производителей")

    if dataset is None:
        st.error("Скачай датасет, всё упало")
    else:
        st.markdown("### Карта производителей")

        brand_column = None
        for column in dataset.columns:
            if 'brand' in column.lower() or 'manufacturer' in column.lower():
                brand_column = column
                break

        if brand_column:
            manufacturers = dataset[brand_column].unique()
            st.write(f"Обнаружено **{len(manufacturers)}** уникальных изготовителей и брендов")

            # Спёр у нейронки
            headquarters = {
                'Dell': {'city': 'Round Rock', 'country': 'USA', 'lat': 30.5083, 'lon': -97.6789},
                'HP': {'city': 'Palo Alto', 'country': 'USA', 'lat': 37.4419, 'lon': -122.1430},
                'Lenovo': {'city': 'Beijing', 'country': 'China', 'lat': 39.9042, 'lon': 116.4074},
                'Apple': {'city': 'Cupertino', 'country': 'USA', 'lat': 37.3318, 'lon': -122.0312},
                'Asus': {'city': 'Taipei', 'country': 'China', 'lat': 25.0330, 'lon': 121.5654},
                'Acer': {'city': 'New Taipei', 'country': 'China', 'lat': 25.0120, 'lon': 121.4655},
                'MSI': {'city': 'New Taipei', 'country': 'China', 'lat': 25.0120, 'lon': 121.4655},
                'Samsung': {'city': 'Seoul', 'country': 'South Korea', 'lat': 37.5665, 'lon': 126.9780},
                'Toshiba': {'city': 'Tokyo', 'country': 'Japan', 'lat': 35.6762, 'lon': 139.6503},
                'Sony': {'city': 'Tokyo', 'country': 'Japan', 'lat': 35.6762, 'lon': 139.6503},
                'Microsoft': {'city': 'Redmond', 'country': 'USA', 'lat': 47.6740, 'lon': -122.1215},
                'Huawei': {'city': 'Shenzhen', 'country': 'China', 'lat': 22.5431, 'lon': 114.0579},
                'Xiaomi': {'city': 'Beijing', 'country': 'China', 'lat': 39.9042, 'lon': 116.4074},
            }

            map_data = []
            for mfr in manufacturers:
                mfr_clean = str(mfr).strip()
                for key, value in headquarters.items():
                    if key.lower() in mfr_clean.lower() or mfr_clean.lower() in key.lower():
                        count = len(dataset[dataset[brand_column] == mfr])
                        map_data.append({
                            'manufacturer': mfr,
                            'city': value['city'],
                            'country': value['country'],
                            'lat': value['lat'],
                            'lon': value['lon'],
                            'Count': count
                        })
                        break

            if map_data:
                map_df = pd.DataFrame(map_data)
                fig = px.scatter_geo(map_df,
                                     lat='lat', 
                                     lon='lon', 
                                     hover_name='manufacturer', 
                                     hover_data={
                                         'city': True, 
                                         'country': True, 
                                         'Count': True, 
                                         'lat': False, 
                                         'lon': False
                                         }, 
                                     size='Count', 
                                     color='country', 
                                     title='Распределение производителей', 
                                     size_max=30)

                fig.update_layout(height=600)
                st.plotly_chart(fig, use_container_width=True)

                st.subheader("Подробности о производителе")
                display_df = map_df[['manufacturer', 'city', 'country', 'Count']].sort_values('Count', ascending=False)
                st.dataframe(display_df, use_container_width=True)
            else:
                st.warning("Что-то пошло не так")


elif page == "Предсказатель цены!":
    st.title("Предсказатель цены!")

    if dataset is None:
        st.error("Скачай датасет, всё упало")
    else:
        st.markdown("### Предсказатель цены!")

        model_path = 'price_model.pkl'
        if os.path.exists(model_path):
            with open(model_path, 'rb') as f:
                model_data = pickle.load(f)

            model = model_data['model']
            feature_names = model_data['features']
            label_encoders = model_data.get('encoders', {})

            st.success("Модель загружена, приступаю к построению плана уничтожения человечества...")

            st.subheader("Введите характеристики компьютера")
            user_input = {}
            column_1, column_2 = st.columns(2)

            with column_1:
                brand_column = next((column for column in dataset.columns if 'brand' in column.lower()), None)
                if brand_column and brand_column in label_encoders:
                    user_input[brand_column] = st.selectbox(f"{brand_column}", options=dataset[brand_column].unique())

                year_column = next((column for column in dataset.columns if 'year' in column.lower()), None)
                if year_column:
                    min_year = int(dataset[year_column].min())
                    max_year = int(dataset[year_column].max())
                    user_input[year_column] = st.number_input("Год", min_value=min_year, max_value=max_year, value=max_year)

            with column_2:
                data_numeric_columns = dataset.select_dtypes(include=[np.number]).columns.tolist()
                price_column = next((column for column in dataset.columns if 'price' in column.lower()), None)

                for column in data_numeric_columns[:3]:
                    if column != price_column and column != year_column:
                        min_value = int(dataset[column].min())
                        max_value = int(dataset[column].max())
                        user_input[column] = st.number_input(column, min_value=min_value, max_value=max_value, value=max_value)

            if st.button("Предсказать цену", type="primary"):
                try:
                    input_data = {}
                    for feature in feature_names:
                        if feature.endswith('_encoded'):
                            original_feature_name = feature.replace('_encoded', '')
                            if original_feature_name in user_input and original_feature_name in label_encoders:
                                encoded_value = label_encoders[original_feature_name].transform([str(user_input[original_feature_name])])[0]
                                input_data[feature] = encoded_value
                            else:
                                input_data[feature] = 0
                        else:
                            input_data[feature] = user_input.get(feature, 0)

                    input_dataframe = pd.DataFrame([input_data])[feature_names]
                    prediction = model.predict(input_dataframe)[0]

                    st.balloons()
                    st.success(f"### Предсказанная цена: ${prediction:.2f}")

                except Exception as e:
                    st.error(f"Ошибка при предсказании: {str(e)}")
        else:
            st.error("Не получилось натренировать или загрузить модель")
