from pathlib import Path
import sqlite3
import pandas as pd
from pyspark.sql import SparkSession, DataFrame
import pyspark.sql.types as T
import pyspark.sql.functions as F
from pyspark.sql.window import Window
from config import DWH_DB_PATH, ANALYTICS_DIR


# Ініціалізація локальної сесії Apache Spark
def get_spark_session(app_name: str = "Weather_DWH_Analytics") -> SparkSession:
    spark = (
        SparkSession.builder
        .appName(app_name)
        .master("local[*]")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    return spark


# Явне визначення схем таблиць сховища
schema_locations = T.StructType([
    T.StructField("city_id", T.IntegerType(), False),
    T.StructField("city_name", T.StringType(), False),
    T.StructField("country_name", T.StringType(), False),
    T.StructField("country_code", T.StringType(), False),
    T.StructField("continent", T.StringType(), False),
    T.StructField("geo_lat", T.DoubleType(), False),
    T.StructField("geo_lon", T.DoubleType(), False),
    T.StructField("city_population", T.LongType(), False),
    T.StructField("city_dem", T.IntegerType(), False)
])

schema_weather_conditions = T.StructType([
    T.StructField("weather_id", T.IntegerType(), False),
    T.StructField("weather_main", T.StringType(), False),
    T.StructField("weather_description", T.StringType(), False),
    T.StructField("weather_icon", T.StringType(), False),
    T.StructField("has_rain", T.BooleanType(), False),
    T.StructField("has_snow", T.BooleanType(), False)
])

schema_date = T.StructType([
    T.StructField("date_id", T.IntegerType(), False),
    T.StructField("full_date", T.DateType(), False),
    T.StructField("year", T.IntegerType(), False),
    T.StructField("month", T.IntegerType(), False),
    T.StructField("day", T.IntegerType(), False),
    T.StructField("day_of_week", T.IntegerType(), False),
    T.StructField("is_weekend", T.BooleanType(), False),
    T.StructField("season", T.StringType(), False)
])

schema_fact_weather = T.StructType([
    T.StructField("date_id", T.IntegerType(), False),
    T.StructField("city_id", T.IntegerType(), False),
    T.StructField("weather_id", T.IntegerType(), False),
    T.StructField("temp", T.DoubleType(), False),
    T.StructField("feels_like", T.DoubleType(), False),
    T.StructField("pressure", T.IntegerType(), False),
    T.StructField("humidity", T.IntegerType(), False),
    T.StructField("wind_speed", T.DoubleType(), False),
    T.StructField("wind_deg", T.IntegerType(), False),
    T.StructField("clouds_all", T.IntegerType(), False),
    T.StructField("visibility", T.IntegerType(), False),
    T.StructField("rain_1h", T.DoubleType(), False),
    T.StructField("snow_1h", T.DoubleType(), False),
    T.StructField("is_daytime", T.BooleanType(), False)
])

schema_fact_air_quality = T.StructType([
    T.StructField("date_id", T.IntegerType(), False),
    T.StructField("city_id", T.IntegerType(), False),
    T.StructField("aqi", T.IntegerType(), False),
    T.StructField("aqi_label", T.StringType(), False),
    T.StructField("pm2_5", T.DoubleType(), False),
    T.StructField("pm10", T.DoubleType(), False),
    T.StructField("co", T.DoubleType(), False),
    T.StructField("no2", T.DoubleType(), False),
    T.StructField("o3", T.DoubleType(), False),
    T.StructField("so2", T.DoubleType(), False)
])


# Зчитування таблиці з бази даних
def read_dwh_table(spark: SparkSession, db_path: str | Path, table_name: str, schema: T.StructType) -> DataFrame:
    with sqlite3.connect(db_path) as conn:
        pdf = pd.read_sql_query(f"SELECT * FROM {table_name}", conn)

    for field in schema.fields:
        if isinstance(field.dataType, T.BooleanType):
            pdf[field.name] = pdf[field.name].astype(bool)
        elif isinstance(field.dataType, T.DateType):
            pdf[field.name] = pd.to_datetime(pdf[field.name]).dt.date

    return spark.createDataFrame(pdf, schema=schema)


# Збереження результату аналітичної обробки
def write_data(df: DataFrame, output_name: str, output_dir: str | Path = ANALYTICS_DIR) -> None:
    target_path = str(Path(output_dir) / output_name)
    df.coalesce(1).write.mode("overwrite").option("header", True).csv(target_path)
    print(f"Результат збережено у директорію: {target_path}\n")


# Виконання комплексу аналітичних запитів до сховища даних
def run_analytics() -> None:
    spark = get_spark_session()

    # Завантаження таблиць сховища
    dim_locations = read_dwh_table(spark, DWH_DB_PATH, "dim_locations", schema_locations)
    dim_weather_conditions = read_dwh_table(spark, DWH_DB_PATH, "dim_weather_conditions", schema_weather_conditions)
    dim_date = read_dwh_table(spark, DWH_DB_PATH, "dim_date", schema_date)
    fact_weather = read_dwh_table(spark, DWH_DB_PATH, "fact_weather", schema_fact_weather)
    fact_air_quality = read_dwh_table(spark, DWH_DB_PATH, "fact_air_quality", schema_fact_air_quality)

    # Виявлення епізодів критичного забруднення повітря
    critical_pollution_df = (
        fact_air_quality
        .filter((F.col("aqi") >= 4) & (F.col("pm2_5") > 75.0))
        .select("city_id", "date_id", "aqi", "aqi_label", "pm2_5", "pm10", "no2")
        .orderBy(F.col("pm2_5").desc(), F.col("aqi").desc())
    )
    print("Завдання 1: Епізоди критичного забруднення повітря")
    critical_pollution_df.show(10, truncate=False)
    write_data(critical_pollution_df, "task1_critical_pollution")

    # Розрахунок базової кліматичної статистики за містами
    city_climate_stats_df = (
        fact_weather
        .groupBy("city_id")
        .agg(
            F.count("*").alias("observations_count"),
            F.round(F.min("temp"), 2).alias("min_temp_c"),
            F.round(F.avg("temp"), 2).alias("avg_temp_c"),
            F.round(F.max("temp"), 2).alias("max_temp_c"),
            F.round(F.avg("wind_speed"), 2).alias("avg_wind_speed_mps")
        )
        .orderBy(F.col("avg_temp_c").desc())
    )
    print("Завдання 2: Базова кліматична статистика міст")
    city_climate_stats_df.show(10, truncate=False)
    write_data(city_climate_stats_df, "task2_city_climate_stats")

    # Пошук міст і дат із екстремальними опадами
    extreme_rain_df = (
        fact_weather.alias("fw")
        .filter(F.col("fw.rain_1h") > 50.0)
        .join(dim_locations.alias("dl"), on="city_id", how="inner")
        .join(dim_date.alias("dd"), on="date_id", how="inner")
        .select(
            F.col("dl.city_name"),
            F.col("dl.country_name"),
            F.col("dd.full_date"),
            F.col("fw.rain_1h").alias("rain_mm")
        )
        .orderBy(F.col("rain_mm").desc())
    )
    print("Завдання 3: Екстремальні опади (> 50 мм)")
    extreme_rain_df.show(10, truncate=False)
    write_data(extreme_rain_df, "task3_extreme_rain")

    # Крос-фактовий аналіз якості повітря та опадів у мегаполісах
    megacities_air_rain_df = (
        fact_weather.alias("fw")
        .join(fact_air_quality.alias("faq"), on=["city_id", "date_id"], how="inner")
        .join(dim_locations.alias("dl"), on="city_id", how="inner")
        .join(dim_date.alias("dd"), on="date_id", how="inner")
        .join(dim_weather_conditions.alias("dwc"), on="weather_id", how="inner")
        .filter(F.col("dl.city_population") > 1_000_000)
        .groupBy("dd.season", "dwc.has_rain")
        .agg(
            F.count("*").alias("records_count"),
            F.round(F.avg("faq.pm2_5"), 2).alias("avg_pm2_5"),
            F.round(F.avg("faq.no2"), 2).alias("avg_no2"),
            F.round(F.avg("faq.aqi"), 2).alias("avg_aqi")
        )
        .orderBy("dd.season", "dwc.has_rain")
    )
    print("Завдання 4: Якість повітря та опади в мегаполісах (> 1 млн)")
    megacities_air_rain_df.show(truncate=False)
    write_data(megacities_air_rain_df, "task4_megacities_air_rain")

    # Ранжування температурних рекордів за континентами за допомогою віконної функції
    continent_window = Window.partitionBy("dl.continent").orderBy(F.col("fw.temp").desc())

    hottest_days_df = (
        fact_weather.alias("fw")
        .join(dim_locations.alias("dl"), on="city_id", how="inner")
        .join(dim_date.alias("dd"), on="date_id", how="inner")
        .withColumn("temp_rank", F.dense_rank().over(continent_window))
        .filter(F.col("temp_rank") <= 3)
        .select(
            F.col("dl.continent"),
            F.col("temp_rank"),
            F.col("dl.city_name"),
            F.col("dl.country_name"),
            F.col("dd.full_date"),
            F.col("fw.temp").alias("max_temp_c")
        )
        .orderBy("continent", "temp_rank", "city_name")
    )
    print("Завдання 5: Топ-3 найспекотніші дні за континентами")
    hottest_days_df.show(30, truncate=False)
    write_data(hottest_days_df, "task5_hottest_days_by_continent")

    spark.stop()


if __name__ == "__main__":
    run_analytics()