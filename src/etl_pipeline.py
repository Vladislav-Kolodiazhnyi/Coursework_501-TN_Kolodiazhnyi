from pathlib import Path
import pandas as pd
import numpy as np
from sqlalchemy import create_engine, text
from config import RAW_DATA_PATH, DWH_URI


# Зчитування сирого CSV-датасету та первинний відбір релевантних стовпців
def extract_data(file_path: str | Path) -> pd.DataFrame:
    selected_columns = [
        # Локація
        'city_id_openweather', 'city_name_ascii', 'country_name', 'country_code',
        'continent', 'geo_lat', 'geo_lon', 'city_population', 'city_dem',
        # Погодні умови та час
        'weather_datetime_utc', 'weather_id', 'weather_main', 'weather_description',
        'weather_icon', 'has_rain', 'has_snow', 'is_daytime',
        # Метеорологічні показники
        'temp', 'feels_like', 'pressure', 'humidity', 'wind_speed',
        'wind_deg', 'clouds_all', 'visibility', 'rain_1h', 'snow_1h',
        # Показники якості повітря
        'aqi', 'aqi_label', 'pm2_5', 'pm10', 'co', 'no2', 'o3', 'so2'
    ]
    
    df = pd.read_csv(file_path, usecols=selected_columns, low_memory=False)
    print(f"Завантажено записів: {len(df)}, стовпців: {df.shape[1]}\n")

    print("Загальна інформація про структуру датасету:")
    df.info()

    print("\nПерші 5 записів сирого датасету:")
    print(df.head(5))
    
    nulls_before = df.isnull().sum()
    print("\nКількість пропусків по стовпцях до очищення:")
    print(nulls_before[nulls_before > 0] if nulls_before.sum() > 0 else "Пропусків не виявлено.")
    
    return df


def get_season(month: int) -> str:
    if month in (12, 1, 2):
        return 'Winter'
    elif month in (3, 4, 5):
        return 'Spring'
    elif month in (6, 7, 8):
        return 'Summer'
    return 'Autumn'


# Очищення даних, валідація фізичних діапазонів та розділення на таблиці
def transform_data(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    # Перейменування колонок під схему сховища
    df = df.rename(columns={
        'city_id_openweather': 'city_id',
        'city_name_ascii': 'city_name'
    })

    # Видалення критичних пропусків у ключах та парсинг часу
    df = df.dropna(subset=['city_id', 'weather_id', 'weather_datetime_utc']).copy()
    df['city_id'] = df['city_id'].astype(int)
    df['weather_id'] = df['weather_id'].astype(int)

    dt_utc = pd.to_datetime(df['weather_datetime_utc'], utc=True, errors='coerce')
    df = df[dt_utc.notnull()].copy()
    dt_utc = dt_utc[dt_utc.notnull()]

    df['full_date'] = dt_utc.dt.date
    df['date_id'] = dt_utc.dt.strftime('%Y%m%d').astype(int)

    # Видалення дублікатів на рівні добової гранулярності
    df = df.drop_duplicates(subset=['city_id', 'date_id'], keep='last')

    # Очищення опадів та булевих прапорців
    for col in ['rain_1h', 'snow_1h']:
        df[col] = df[col].fillna(0.0).clip(lower=0.0)

    for col in ['has_rain', 'has_snow', 'is_daytime']:
        df[col] = df[col].fillna(False).astype(bool)

    # Валідація фізичних діапазонів погодних параметрів
    df.loc[~df['temp'].between(-90, 60), 'temp'] = np.nan
    df.loc[~df['feels_like'].between(-100, 70), 'feels_like'] = np.nan
    df.loc[~df['pressure'].between(850, 1090), 'pressure'] = np.nan
    df.loc[~df['humidity'].between(0, 100), 'humidity'] = np.nan
    df.loc[~df['clouds_all'].between(0, 100), 'clouds_all'] = np.nan
    df.loc[~df['wind_deg'].between(0, 360), 'wind_deg'] = np.nan
    df.loc[df['wind_speed'] < 0, 'wind_speed'] = np.nan
    df.loc[df['visibility'] < 0, 'visibility'] = np.nan

    # Заповнення пропусків медіаною в межах конкретного міста
    weather_num_cols = ['temp', 'feels_like', 'pressure', 'humidity', 'wind_speed', 'clouds_all', 'visibility']
    for col in weather_num_cols:
        df[col] = df[col].fillna(df.groupby('city_id')[col].transform('median'))

    df[weather_num_cols] = df[weather_num_cols].fillna(df[weather_num_cols].median())
    df['wind_deg'] = df['wind_deg'].fillna(0)

    int_weather_cols = ['pressure', 'humidity', 'wind_deg', 'clouds_all', 'visibility']
    for col in int_weather_cols:
        df[col] = df[col].round().astype(int)

    # Валідація географічних координат
    df = df[df['geo_lat'].between(-90, 90) & df['geo_lon'].between(-180, 180)].copy()
    df['continent'] = df['continent'].fillna('NA')
    df['country_code'] = df['country_code'].fillna('NA')
    df['city_name'] = df['city_name'].fillna('Unknown')
    df['country_name'] = df['country_name'].fillna('Unknown')
    df['city_population'] = df['city_population'].fillna(0).clip(lower=0).astype('int64')
    df['city_dem'] = df['city_dem'].fillna(0).astype(int)
    
    # Очищення показників якості повітря
    pollutant_cols = ['pm2_5', 'pm10', 'co', 'no2', 'o3', 'so2']
    for col in pollutant_cols:
        df.loc[df[col] < 0, col] = np.nan
        df[col] = df[col].fillna(df.groupby('city_id')[col].transform('median')).fillna(df[col].median())

    df.loc[~df['aqi'].between(1, 5), 'aqi'] = np.nan
    df['aqi'] = df['aqi'].fillna(df['aqi'].mode()[0]).astype(int)

    aqi_mapping = {
        1: 'Good',
        2: 'Fair',
        3: 'Moderate',
        4: 'Poor',
        5: 'Very Poor'
    }
    df['aqi_label'] = df['aqi'].map(aqi_mapping)

    # Контрольний підрахунок пропусків після очищення
    nulls_after = df.isnull().sum()
    print("\nКількість пропусків по стовпцях після очищення:")
    print(nulls_after[nulls_after > 0] if nulls_after.sum() > 0 else "Пропуски відсутні (0 у всіх стовпцях).")

    # Декомпозиція на таблиці зіркоподібної схеми
    dim_locations = (
        df[['city_id', 'city_name', 'country_name', 'country_code',
            'continent', 'geo_lat', 'geo_lon', 'city_population', 'city_dem']]
        .drop_duplicates(subset=['city_id']).reset_index(drop=True)
    )

    dim_weather_conditions = (
        df[['weather_id', 'weather_main', 'weather_description',
            'weather_icon', 'has_rain', 'has_snow']]
        .drop_duplicates(subset=['weather_id']).reset_index(drop=True)
    )

    unique_dates = pd.to_datetime(df['full_date'].unique())
    dim_date = pd.DataFrame({
        'date_id': unique_dates.strftime('%Y%m%d').astype(int),
        'full_date': unique_dates.date,
        'year': unique_dates.year,
        'month': unique_dates.month,
        'day': unique_dates.day,
        'day_of_week': unique_dates.day_of_week,
        'is_weekend': unique_dates.day_of_week.isin([5, 6]),
        'season': [get_season(m) for m in unique_dates.month]
    }).sort_values('date_id').reset_index(drop=True)

    fact_weather = df[[
        'date_id', 'city_id', 'weather_id', 'temp', 'feels_like',
        'pressure', 'humidity', 'wind_speed', 'wind_deg',
        'clouds_all', 'visibility', 'rain_1h', 'snow_1h', 'is_daytime'
    ]].reset_index(drop=True)

    fact_air_quality = df[[
        'date_id', 'city_id', 'aqi', 'aqi_label',
        'pm2_5', 'pm10', 'co', 'no2', 'o3', 'so2'
    ]].reset_index(drop=True)

    result_tables = {
        'dim_locations': dim_locations,
        'dim_weather_conditions': dim_weather_conditions,
        'dim_date': dim_date,
        'fact_weather': fact_weather,
        'fact_air_quality': fact_air_quality
    }

    print("\nПідсумковий розмір сформованих таблиць DWH:")
    for name, table in result_tables.items():
        print(f"{name}: {table.shape[0]} рядків, {table.shape[1]} стовпців (пропусків: {table.isnull().sum().sum()})")

    return result_tables


# Завантаження таблиць у сховище даних та проведення тестів якості
def load_and_validate_dwh(tables: dict[str, pd.DataFrame], db_uri: str = DWH_URI) -> None:
    # Валідація перед завантаженням
    print("\nЗапуск перевірок якості даних...")

    # Перевірка на відсутність NULL після очищення
    for name, table_df in tables.items():
        null_count = table_df.isnull().sum().sum()
        assert null_count == 0, f"Помилка якості: у таблиці {name} виявлено {null_count} NULL-значень!"

    # Перевірка унікальності первинних ключів
    assert tables['dim_locations']['city_id'].is_unique, "Порушено унікальність PK у dim_locations!"
    assert tables['dim_weather_conditions']['weather_id'].is_unique, "Порушено унікальність PK у dim_weather_conditions!"
    assert tables['dim_date']['date_id'].is_unique, "Порушено унікальність PK у dim_date!"
    
    assert not tables['fact_weather'].duplicated(subset=['city_id', 'date_id']).any(), \
        "Виявлено дублікати складеного ключа (city_id, date_id) у fact_weather!"
    assert not tables['fact_air_quality'].duplicated(subset=['city_id', 'date_id']).any(), \
        "Виявлено дублікати складеного ключа (city_id, date_id) у fact_air_quality!"

    # Перевірка посилальної цілісності
    valid_cities = set(tables['dim_locations']['city_id'])
    valid_dates = set(tables['dim_date']['date_id'])
    valid_weather = set(tables['dim_weather_conditions']['weather_id'])

    assert set(tables['fact_weather']['city_id']).issubset(valid_cities), "Порушено FK city_id у fact_weather!"
    assert set(tables['fact_weather']['date_id']).issubset(valid_dates), "Порушено FK date_id у fact_weather!"
    assert set(tables['fact_weather']['weather_id']).issubset(valid_weather), "Порушено FK weather_id у fact_weather!"
    assert set(tables['fact_air_quality']['city_id']).issubset(valid_cities), "Порушено FK city_id у fact_air_quality!"
    assert set(tables['fact_air_quality']['date_id']).issubset(valid_dates), "Порушено FK date_id у fact_air_quality!"

    print("Усі перевірки цілісності та унікальності пройдено успішно.\n")

    # Завантаження у базу даних сховища
    engine = create_engine(db_uri)
    load_order = [
        'dim_locations',
        'dim_weather_conditions',
        'dim_date',
        'fact_weather',
        'fact_air_quality'
    ]

    with engine.begin() as conn:
        for table_name in load_order:
            tables[table_name].to_sql(
                name=table_name,
                con=conn,
                if_exists='replace',
                index=False,
                chunksize=5000
            )
            # Контрольний підрахунок завантажених рядків у БД
            db_count = conn.execute(text(f"SELECT COUNT(*) FROM {table_name}")).scalar()
            print(f"Таблиця '{table_name}': завантажено {db_count} записів.")


if __name__ == "__main__":
    raw_df = extract_data(RAW_DATA_PATH)
    dwh_tables = transform_data(raw_df)
    load_and_validate_dwh(dwh_tables, db_uri=DWH_URI)