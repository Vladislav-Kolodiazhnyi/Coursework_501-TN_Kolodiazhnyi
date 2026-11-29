import sqlite3
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from config import DWH_DB_PATH, PLOTS_DIR


# Завантаження об'єднаної аналітичної вибірки зі сховища даних
def load_analytical_dataset() -> pd.DataFrame:
    query = """
    SELECT
        dd.full_date,
        dd.season,
        dl.continent,
        dwc.has_rain,
        fw.temp,
        fw.feels_like,
        fw.pressure,
        fw.humidity,
        fw.wind_speed,
        fw.clouds_all,
        faq.aqi,
        faq.aqi_label,
        faq.pm2_5,
        faq.pm10,
        faq.co,
        faq.no2,
        faq.o3,
        faq.so2
    FROM fact_weather fw
    JOIN fact_air_quality faq ON fw.city_id = faq.city_id AND fw.date_id = faq.date_id
    JOIN dim_locations dl ON fw.city_id = dl.city_id
    JOIN dim_date dd ON fw.date_id = dd.date_id
    JOIN dim_weather_conditions dwc ON fw.weather_id = dwc.weather_id
    """
    with sqlite3.connect(DWH_DB_PATH) as conn:
        df = pd.read_sql_query(query, conn)

    df["full_date"] = pd.to_datetime(df["full_date"])
    df["has_rain"] = df["has_rain"].astype(bool)
    return df


# Побудова графіка часових трендів середньомісячної температури за континентами
def plot_temperature_trends(df: pd.DataFrame, continent_order: list[str]) -> None:
    monthly_trends = (
        df.groupby(["continent", pd.Grouper(key="full_date", freq="MS")])["temp"]
        .mean()
        .reset_index()
        .sort_values("full_date")
    )
    monthly_trends["month_str"] = monthly_trends["full_date"].dt.strftime("%Y-%m")

    plt.figure(figsize=(11, 6))
    sns.lineplot(
        data=monthly_trends,
        x="month_str",
        y="temp",
        hue="continent",
        hue_order=continent_order,
        palette="Set2",
        marker="o",
        markersize=7,
        linewidth=2.2
    )
    plt.title("Динаміка середньомісячної температури повітря за континентами", fontsize=13, pad=12)
    plt.xlabel("Місяць спостереження", fontsize=11)
    plt.ylabel("Середня температура (°C)", fontsize=11)
    plt.legend(title="Континент", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "1_temperature_trends_by_continent.png", dpi=300)
    plt.close()


# Побудова графіка щільності розподілу температури за континентами
def plot_temperature_kde(df: pd.DataFrame, continent_order: list[str]) -> None:
    plt.figure(figsize=(11, 6))
    ax = sns.kdeplot(
        data=df,
        x="temp",
        hue="continent",
        hue_order=continent_order,
        fill=True,
        common_norm=False,
        alpha=0.25,
        linewidth=2,
        palette="Set2"
    )
    sns.move_legend(ax, "upper left", bbox_to_anchor=(1.02, 1), title="Континент")
    plt.title("Щільність розподілу температури повітря за континентами", fontsize=13, pad=12)
    plt.xlabel("Температура повітря (°C)", fontsize=11)
    plt.ylabel("Щільність імовірності", fontsize=11)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "2_temperature_kde_by_continent.png", dpi=300)
    plt.close()


# Побудова діаграми розсіювання залежності концентрації PM2.5 від швидкості вітру
def plot_wind_pollution_scatter(df: pd.DataFrame) -> None:
    aqi_order = ["Good", "Fair", "Moderate", "Poor", "Very Poor"]

    # Формування підвибірки та сортування за aqi
    sample_df = (
        df.sample(n=min(10000, len(df)), random_state=42)
        .sort_values("aqi")
    )

    plt.figure(figsize=(10, 6))
    sns.scatterplot(
        data=sample_df,
        x="wind_speed",
        y="pm2_5",
        hue="aqi_label",
        hue_order=aqi_order,
        palette="viridis",
        alpha=0.5,
        s=22,
        linewidth=0
    )
    plt.title("Залежність концентрації PM2.5 від швидкості вітру", fontsize=13, pad=12)
    plt.xlabel("Швидкість вітру (м/с)", fontsize=11)
    plt.ylabel("Концентрація PM2.5 (мкг/м³)", fontsize=11)
    plt.legend(title="Рівень AQI")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "3_wind_pm25_scatter.png", dpi=300)
    plt.close()


# Побудова теплової карти кореляцій метеопоказників та забруднювачів повітря
def plot_correlation_heatmap(df: pd.DataFrame) -> None:
    numeric_cols = [
        "temp", "feels_like", "pressure", "humidity", "wind_speed",
        "clouds_all", "aqi", "pm2_5", "pm10", "co", "no2", "o3", "so2"
    ]
    corr_matrix = df[numeric_cols].corr()

    plt.figure(figsize=(11, 9))
    sns.heatmap(
        corr_matrix,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        center=0,
        square=True,
        linewidths=0.5,
        cbar_kws={"shrink": 0.8}
    )
    plt.title("Матриця кореляцій метеорологічних показників та якості повітря", fontsize=13, pad=12)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "4_correlation_heatmap.png", dpi=300)
    plt.close()


# Візуалізація розподілу категорій AQI та впливу опадів на концентрацію PM2.5
def plot_air_quality_and_rain(df: pd.DataFrame) -> None:
    aqi_order = ["Good", "Fair", "Moderate", "Poor", "Very Poor"]
    season_order = [s for s in ["Spring", "Summer", "Autumn", "Winter"] if s in df["season"].unique()]

    plot_df = df[["aqi_label", "season", "has_rain", "pm2_5"]].copy()
    plot_df["rain_status"] = plot_df["has_rain"].map({False: "Без опадів", True: "З дощем"})

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    # Розподіл записів за категоріями якості повітря
    sns.countplot(
        data=plot_df,
        x="aqi_label",
        hue="aqi_label",
        order=aqi_order,
        palette="viridis",
        legend=False,
        ax=axes[0]
    )
    axes[0].set_title("Розподіл спостережень за рівнями якості повітря (AQI)", fontsize=12)
    axes[0].set_xlabel("Категорія якості повітря", fontsize=10)
    axes[0].set_ylabel("Кількість спостережень", fontsize=10)

    # Порівняння концентрації PM2.5 за наявності та відсутності дощу
    sns.barplot(
        data=plot_df,
        x="season",
        y="pm2_5",
        hue="rain_status",
        order=season_order,
        palette=["#E07A5F", "#3D5A80"],
        errorbar=None,
        ax=axes[1]
    )
    axes[1].set_title("Середня концентрація PM2.5 залежно від сезону та опадів", fontsize=12)
    axes[1].set_xlabel("Кліматичний сезон", fontsize=10)
    axes[1].set_ylabel("Середня концентрація PM2.5 (мкг/м³)", fontsize=10)
    axes[1].legend(title="Погодні умови")

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "5_air_quality_and_rain_effect.png", dpi=300)
    plt.close()


# Запуск повного циклу побудови графіків дослідницького аналізу
def run_eda() -> None:
    sns.set_theme(style="whitegrid")
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    df = load_analytical_dataset()
    continent_order = sorted(df["continent"].unique())

    plot_temperature_trends(df, continent_order)
    plot_temperature_kde(df, continent_order)
    plot_wind_pollution_scatter(df)
    plot_correlation_heatmap(df)
    plot_air_quality_and_rain(df)

    print(f"Усі графіки дослідницького аналізу успішно збережено у директорію: {PLOTS_DIR}")


if __name__ == "__main__":
    run_eda()