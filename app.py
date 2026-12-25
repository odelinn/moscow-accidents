from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Настройки страницы и константы

st.set_page_config(
    page_title="Анализ ДТП в Москве",
    page_icon="🚗",
    layout="wide",
)

DEFAULT_CSV_PATH = Path(__file__).resolve().parent / "accidents_clustered.csv"

# Доступные методы кластеризации и их столбцы в accidents_clustered.csv
CLUSTER_METHODS: dict[str, tuple[str, str]] = {
    "K-Means (25 зон)": (
        "cluster_kmeans",
        "Полное зонирование города на 25 сопоставимых районов (без выделения шума).",
    ),
    "DBSCAN (eps = 150 м)": (
        "cluster_dbscan",
        "Локальные высокоплотные очаги фиксированного радиуса; одиночные ДТП помечены как шум (-1).",
    ),
    "OPTICS (переменная плотность)": (
        "cluster_optics",
        "Очаги разной плотности (центр, магистрали, окраины); редкие ДТП помечены как шум (-1).",
    ),
}

# Цвета для категорий тяжести ДТП
SEVERITY_COLORS: dict[str, str] = {
    "С погибшими": "#d62728",
    "Тяжёлый": "#e67e22",
    "Легкий": "#2a9d8f",
    "Без пострадавших (нет данных)": "#7f8c8d",
}

SEASON_MAP: dict[int, str] = {
    12: "Зима", 1: "Зима", 2: "Зима",
    3: "Весна", 4: "Весна", 5: "Весна",
    6: "Лето", 7: "Лето", 8: "Лето",
    9: "Осень", 10: "Осень", 11: "Осень",
}
SEASON_ORDER = ["Зима", "Весна", "Лето", "Осень"]
WEEKDAY_RU = ["Пн", "Вт", "Ср", "Чт", "Пт", "Сб", "Вс"]

MAP_STYLES: dict[str, str] = {
    "carto-positron": "Светлая карта (Carto)",
    "carto-darkmatter": "Тёмная карта (Carto)",
    "open-street-map": "Улицы (OpenStreetMap)",
}

FATAL_LABEL = "С погибшими"
DEFAULT_CENTER_LAT = 55.7558
DEFAULT_CENTER_LON = 37.6173


# --- Вспомогательные функции ---


def fmt_int(value: int | float) -> str:
    """Форматирует целое число с пробелом между разрядами (например, 36 855)."""
    return f"{int(value):,}".replace(",", " ")


def _prepare_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Проверяет обязательные столбцы и подготавливает производные поля для фильтров."""
    required = {"longitude", "latitude", "severity"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"В CSV не хватает обязательных столбцов: {sorted(missing)}")

    present_methods = [col for col, _ in CLUSTER_METHODS.values() if col in df.columns]
    if not present_methods:
        raise ValueError(
            "В CSV нет ни одного столбца с метками кластеров "
            "(cluster_kmeans, cluster_dbscan, cluster_optics)."
        )

    out = df.copy()
    out["longitude"] = pd.to_numeric(out["longitude"], errors="coerce")
    out["latitude"] = pd.to_numeric(out["latitude"], errors="coerce")
    out = out.dropna(subset=["longitude", "latitude"]).copy()
    out["severity"] = out["severity"].fillna("Не указано").astype(str)

    # Приводим метки кластеров к целым числам (-1 используется для шума)
    for col in present_methods:
        out[col] = pd.to_numeric(out[col], errors="coerce").fillna(-1).astype(int)

    # Разбираем дату и время, если столбец присутствует
    if "datetime" in out.columns:
        dt = pd.to_datetime(out["datetime"], errors="coerce")
        out["datetime_parsed"] = dt
        out["hour"] = dt.dt.hour
        out["day_of_week"] = dt.dt.day_of_week
        out["season"] = dt.dt.month.map(SEASON_MAP)
        out["datetime_str"] = dt.dt.strftime("%d.%m.%Y %H:%M").fillna("—")
    else:
        out["datetime_str"] = "—"

    if "region" in out.columns:
        out["region"] = out["region"].fillna("Не указан").astype(str)

    if "dist_to_center_m" in out.columns:
        out["dist_to_center_m"] = pd.to_numeric(out["dist_to_center_m"], errors="coerce")

    return out


@st.cache_data(show_spinner="Загружаем данные...")
def load_csv_from_path(path_str: str, file_mtime: float) -> pd.DataFrame:
    """Читает локальный CSV. Параметр file_mtime нужен, чтобы сбросить кэш при обновлении файла."""
    _ = file_mtime
    raw = pd.read_csv(path_str, encoding="utf-8")
    return _prepare_dataframe(raw)


@st.cache_data(show_spinner="Обрабатываем загруженный файл...")
def load_csv_from_bytes(file_bytes: bytes) -> pd.DataFrame:
    """Читает CSV, загруженный пользователем напрямую через интерфейс Streamlit."""
    raw = pd.read_csv(io.BytesIO(file_bytes), encoding="utf-8")
    return _prepare_dataframe(raw)


def build_hover_texts(
    df: pd.DataFrame,
    cluster_col: str,
    is_kmeans: bool,
) -> list[str]:
    """Формирует компактные всплывающие подсказки при наведении на точку на карте."""
    has_region = "region" in df.columns
    has_dist = is_kmeans and "dist_to_center_m" in df.columns

    clusters = df[cluster_col].to_numpy()
    severities = df["severity"].to_numpy()
    dates = df["datetime_str"].to_numpy()
    regions = df["region"].to_numpy() if has_region else [None] * len(df)
    dists = df["dist_to_center_m"].to_numpy() if has_dist else [np.nan] * len(df)

    texts: list[str] = []
    for cid, sev, dt_str, reg, dist in zip(clusters, severities, dates, regions, dists):
        cluster_text = "Шум (-1)" if cid == -1 else f"Кластер №{cid}"
        lines = [f"{cluster_text}", f"Тяжесть: {sev}", f"Дата: {dt_str}"]
        if has_region and reg:
            lines.append(f"Район: {reg}")
        if has_dist and np.isfinite(dist):
            lines.append(f"До центра зоны: {dist:.0f} м")
        texts.append("<br>".join(lines))
    return texts


def build_map_figure(
    df: pd.DataFrame,
    cluster_col: str,
    map_style: str,
    max_points: int,
    single_cluster_selected: bool,
) -> tuple[go.Figure | None, bool, int]:
    """Строит интерактивную карту Plotly MapLibre (не требует токена Mapbox)."""
    if df.empty:
        return None, False, 0

    is_kmeans = cluster_col == "cluster_kmeans"

    # Ограничиваем число отрисовываемых точек для плавной работы в браузере
    if len(df) > max_points:
        plot_df = df.sample(n=max_points, random_state=42)
        is_sampled = True
    else:
        plot_df = df
        is_sampled = False

    center_lat = float(df["latitude"].mean()) if np.isfinite(df["latitude"].mean()) else DEFAULT_CENTER_LAT
    center_lon = float(df["longitude"].mean()) if np.isfinite(df["longitude"].mean()) else DEFAULT_CENTER_LON
    zoom_level = 11.4 if single_cluster_selected else 9.7

    fig = go.Figure()

    # Сначала рисуем шум (-1) серым слоем на заднем плане
    noise_df = plot_df[plot_df[cluster_col] == -1]
    if not noise_df.empty:
        fig.add_trace(
            go.Scattermap(
                lat=noise_df["latitude"],
                lon=noise_df["longitude"],
                mode="markers",
                name="Шум (-1)",
                marker=dict(size=4, color="#9aa5b1", opacity=0.35),
                text=build_hover_texts(noise_df, cluster_col, is_kmeans=False),
                hoverinfo="text",
            )
        )

    clustered_df = plot_df[plot_df[cluster_col] != -1]
    if not clustered_df.empty:
        if is_kmeans:
            # Для K-Means (до 25 зон) делаем отдельный слой на кластер, чтобы работала легенда
            palette = px.colors.qualitative.Alphabet
            for cid in sorted(clustered_df[cluster_col].unique()):
                sub = clustered_df[clustered_df[cluster_col] == cid]
                color = palette[int(cid) % len(palette)]
                fig.add_trace(
                    go.Scattermap(
                        lat=sub["latitude"],
                        lon=sub["longitude"],
                        mode="markers",
                        name=f"№{cid}",
                        marker=dict(size=5, color=color, opacity=0.75),
                        text=build_hover_texts(sub, cluster_col, is_kmeans=True),
                        hoverinfo="text",
                    )
                )

            # Подписываем центры кластеров K-Means по полной отфильтрованной выборке
            full_clustered = df[df[cluster_col] != -1]
            centers = (
                full_clustered.groupby(cluster_col)[["latitude", "longitude"]]
                .mean()
                .reset_index()
            )
            label_color = "#f8fafc" if map_style == "carto-darkmatter" else "#111827"
            fig.add_trace(
                go.Scattermap(
                    lat=centers["latitude"],
                    lon=centers["longitude"],
                    mode="markers+text",
                    name="Центры зон",
                    marker=dict(size=7, color=label_color),
                    text=[str(int(c)) for c in centers[cluster_col]],
                    textposition="top center",
                    textfont=dict(size=12, color=label_color),
                    hovertext=[f"Центр кластера №{int(c)}" for c in centers[cluster_col]],
                    hoverinfo="text",
                )
            )
        else:
            # Для DBSCAN/OPTICS (сотни очагов) рисуем один быстрый слой и разносим соседние цвета
            cluster_ids = clustered_df[cluster_col].to_numpy()
            color_codes = (cluster_ids * 7) % 23
            fig.add_trace(
                go.Scattermap(
                    lat=clustered_df["latitude"],
                    lon=clustered_df["longitude"],
                    mode="markers",
                    name="Очаги аварийности",
                    marker=dict(
                        size=5,
                        color=color_codes,
                        colorscale="Turbo",
                        showscale=False,
                        opacity=0.82,
                    ),
                    text=build_hover_texts(clustered_df, cluster_col, is_kmeans=False),
                    hoverinfo="text",
                )
            )

    fig.update_layout(
        map=dict(
            style=map_style,
            center=dict(lat=center_lat, lon=center_lon),
            zoom=zoom_level,
        ),
        height=580,
        margin=dict(l=0, r=0, t=0, b=0),
        legend=dict(
            title=dict(text="Слои" if not is_kmeans else "Кластеры"),
            bgcolor="rgba(255, 255, 255, 0.85)" if map_style != "carto-darkmatter" else "rgba(17, 24, 39, 0.8)",
        ),
    )
    return fig, is_sampled, len(plot_df)


def build_cluster_summary(df: pd.DataFrame, cluster_col: str) -> pd.DataFrame:
    """Строит сводную таблицу по кластерам/очагам (без шума -1)."""
    sub = df[df[cluster_col] != -1].copy()
    if sub.empty:
        return pd.DataFrame()

    counts = sub.groupby(cluster_col).size().rename("Число ДТП")
    pct_table = (
        pd.crosstab(sub[cluster_col], sub["severity"], normalize="index") * 100
    ).round(2)

    summary = pd.concat([counts], axis=1)
    summary["Доля с погибшими, %"] = pct_table.get(FATAL_LABEL, 0.0)
    summary["Тяжёлый, %"] = pct_table.get("Тяжёлый", 0.0)
    summary["Легкий, %"] = pct_table.get("Легкий", 0.0)

    if cluster_col == "cluster_kmeans" and "dist_to_center_m" in sub.columns:
        summary["Медианный радиус, м"] = (
            sub.groupby(cluster_col)["dist_to_center_m"].median().round(1)
        )

    summary = summary.reset_index().rename(columns={cluster_col: "Кластер"})
    return summary.sort_values(["Доля с погибшими, %", "Число ДТП"], ascending=False)


# --- Основной интерфейс приложения ---


def main() -> None:
    st.title("Анализ и пространственная кластеризация ДТП в Москве")
    st.caption(
        "Интерактивный обзор готовых результатов из accidents_clustered.csv "
        "(старая Москва, 5-летняя выборка 2021–2026). Алгоритмы на лету не пересчитываются."
    )

    # 1. Загрузка данных (локальный файл или загрузка через браузер)
    df: pd.DataFrame | None = None
    try:
        if DEFAULT_CSV_PATH.exists():
            df = load_csv_from_path(str(DEFAULT_CSV_PATH), DEFAULT_CSV_PATH.stat().st_mtime)
        else:
            st.info(
                "Файл `accidents_clustered.csv` пока не найден в папке проекта. "
                "Сгенерируйте его запуском `clustering.ipynb` или загрузите вручную ниже."
            )
            uploaded = st.file_uploader("Загрузить accidents_clustered.csv", type=["csv"])
            if uploaded is None:
                st.stop()
            df = load_csv_from_bytes(uploaded.getvalue())
    except Exception as exc:
        st.error(f"Не удалось загрузить данные: {exc}")
        st.stop()

    # 2. Боковая панель с фильтрами
    st.sidebar.header("Фильтры")

    available_methods = {
        label: meta
        for label, meta in CLUSTER_METHODS.items()
        if meta[0] in df.columns
    }
    method_label = st.sidebar.radio(
        "Метод кластеризации",
        options=list(available_methods.keys()),
    )
    cluster_col, method_desc = available_methods[method_label]
    is_kmeans = cluster_col == "cluster_kmeans"
    st.sidebar.caption(method_desc)

    hide_noise = False
    if not is_kmeans:
        hide_noise = st.sidebar.toggle("Скрыть шум (метка -1)", value=False)

    map_style = st.sidebar.selectbox(
        "Подложка карты",
        options=list(MAP_STYLES.keys()),
        format_func=lambda key: MAP_STYLES[key],
    )

    st.sidebar.divider()

    # Фильтр по тяжести ДТП
    severity_options = sorted(df["severity"].unique().tolist())
    selected_severities = st.sidebar.multiselect(
        "Тяжесть ДТП",
        options=severity_options,
        default=severity_options,
    )

    # Фильтр по сезонам и часам (если в файле есть datetime)
    selected_seasons: list[str] | None = None
    hour_range: tuple[int, int] | None = None
    if "season" in df.columns and df["season"].notna().any():
        available_seasons = [s for s in SEASON_ORDER if s in set(df["season"].dropna())]
        selected_seasons = st.sidebar.multiselect(
            "Сезон",
            options=available_seasons,
            default=available_seasons,
        )
    if "hour" in df.columns and df["hour"].notna().any():
        hour_range = st.sidebar.slider("Час суток", min_value=0, max_value=23, value=(0, 23))

    # Применяем базовые фильтры (до выбора отдельного кластера)
    mask = df["severity"].isin(selected_severities)
    if hide_noise:
        mask &= df[cluster_col] != -1
    if selected_seasons is not None:
        mask &= df["season"].isin(selected_seasons)
    if hour_range is not None:
        h_min, h_max = hour_range
        if (h_min, h_max) != (0, 23):
            mask &= df["hour"].between(h_min, h_max)

    filtered_base = df.loc[mask].copy()

    # Выбор отдельного кластера (список отсортирован по числу ДТП)
    cluster_counts = (
        filtered_base.loc[filtered_base[cluster_col] != -1, cluster_col]
        .value_counts()
    )
    cluster_options: list[str | int] = ["Все"] + [int(cid) for cid in cluster_counts.index.tolist()]

    def _format_cluster_option(opt: str | int) -> str:
        if opt == "Все":
            return "Все кластеры"
        return f"№{opt} ({fmt_int(cluster_counts[opt])} ДТП)"

    selected_cluster = st.sidebar.selectbox(
        "Отдельный кластер / очаг",
        options=cluster_options,
        format_func=_format_cluster_option,
    )

    single_cluster_selected = selected_cluster != "Все"
    if single_cluster_selected:
        filtered = filtered_base[filtered_base[cluster_col] == int(selected_cluster)].copy()
    else:
        filtered = filtered_base

    slider_max = max(2_000, int(len(df)))
    slider_default = min(15_000, slider_max)
    max_points = st.sidebar.slider(
        "Максимум точек на карте",
        min_value=2_000,
        max_value=slider_max,
        value=slider_default,
        step=1_000,
        help="При превышении лимита на карте рисуется случайная подвыборка. KPI, графики и таблицы всегда считаются по 100% отфильтрованных ДТП.",
    )

    with st.sidebar.expander("Памятка по методам"):
        st.write(
            "K-Means делит весь город на 25 зон и не отбрасывает шум. "
            "DBSCAN и OPTICS ищут плотные очаги и помечают одиночные аварии как шум (-1). "
            "Напрямую сравнивать их Silhouette нельзя, так как плотностные методы не учитывают шум."
        )

    # 3. Карточки с основными цифрами (KPI)
    if filtered.empty:
        st.warning("По выбранным фильтрам не найдено ни одного ДТП. Попробуйте расширить фильтры слева.")
        return

    n_total = len(df)
    n_filtered = len(filtered)
    n_clusters = int(filtered.loc[filtered[cluster_col] != -1, cluster_col].nunique())
    n_fatal = int((filtered["severity"] == FATAL_LABEL).sum())
    fatal_pct = n_fatal / n_filtered * 100

    col1, col2, col3, col4 = st.columns(4)
    col1.metric(
        "ДТП в фильтре",
        fmt_int(n_filtered),
        delta=f"{n_filtered / n_total * 100:.1f}% от всей выборки",
        delta_color="off",
        border=True,
    )
    col2.metric(
        "Кластеров / очагов",
        fmt_int(n_clusters),
        delta=method_label.split(" ")[0],
        delta_color="off",
        border=True,
    )
    col3.metric(
        "Доля с погибшими",
        f"{fatal_pct:.2f}%",
        delta=f"{fmt_int(n_fatal)} ДТП",
        delta_color="off",
        border=True,
    )

    if is_kmeans and "dist_to_center_m" in filtered.columns and filtered["dist_to_center_m"].notna().any():
        med_dist = float(filtered["dist_to_center_m"].median())
        col4.metric(
            "Медианный радиус зоны",
            f"{fmt_int(round(med_dist))} м",
            delta="EPSG:32637",
            delta_color="off",
            border=True,
        )
    else:
        n_noise = int((filtered[cluster_col] == -1).sum())
        noise_pct = n_noise / n_filtered * 100
        col4.metric(
            "Доля шума (-1)",
            f"{noise_pct:.1f}%",
            delta=f"{fmt_int(n_noise)} ДТП",
            delta_color="off",
            border=True,
        )

    # 4. Основные вкладки интерфейса
    tab_map, tab_charts, tab_table, tab_about = st.tabs(
        ["Карта", "Графики и профиль", "Таблица данных", "О проекте"]
    )

    summary_df = build_cluster_summary(filtered, cluster_col)

    # --- Вкладка 1: Интерактивная карта ---
    with tab_map:
        fig_map, is_sampled, shown_count = build_map_figure(
            filtered,
            cluster_col=cluster_col,
            map_style=map_style,
            max_points=max_points,
            single_cluster_selected=single_cluster_selected,
        )
        if fig_map is not None:
            st.plotly_chart(fig_map, width="stretch")
            if is_sampled:
                st.caption(
                    f"Для плавной работы показано {fmt_int(shown_count)} случайных точек из "
                    f"{fmt_int(n_filtered)}. Все показатели сверху, графики и таблицы рассчитаны "
                    f"по всем {fmt_int(n_filtered)} записям."
                )
            else:
                st.caption(f"На карте отображены все {fmt_int(shown_count)} отфильтрованных ДТП.")

    # --- Вкладка 2: Графики ---
    with tab_charts:
        row1_left, row1_right = st.columns(2)

        with row1_left:
            st.subheader("Распределение по тяжести ДТП")
            sev_df = (
                filtered["severity"]
                .value_counts()
                .rename_axis("Категория")
                .reset_index(name="Количество")
            )
            sev_df["Доля, %"] = (sev_df["Количество"] / n_filtered * 100).round(2)
            sev_df["Подпись"] = sev_df.apply(
                lambda r: f"{fmt_int(r['Количество'])} ({r['Доля, %']:.1f}%)",
                axis=1,
            )
            sev_df = sev_df.sort_values("Количество", ascending=True)
            fig_sev = px.bar(
                sev_df,
                x="Количество",
                y="Категория",
                orientation="h",
                text="Подпись",
                color="Категория",
                color_discrete_map=SEVERITY_COLORS,
            )
            fig_sev.update_traces(textposition="outside")
            fig_sev.update_layout(
                showlegend=False,
                height=380,
                xaxis_title="Количество ДТП",
                yaxis_title="",
                margin=dict(l=10, r=40, t=20, b=20),
                xaxis=dict(range=[0, sev_df["Количество"].max() * 1.28]),
            )
            st.plotly_chart(fig_sev, width="stretch")

        with row1_right:
            st.subheader("Топ-15 кластеров / очагов")
            if summary_df.empty:
                st.info("Нет кластеризованных точек (остался только шум -1).")
            else:
                top_mode = st.radio(
                    "Сортировать топ по:",
                    options=["Числу ДТП", "Доле с погибшими, %"],
                    horizontal=True,
                )
                if top_mode == "Числу ДТП":
                    top_df = summary_df.sort_values("Число ДТП", ascending=False).head(15).copy()
                    x_col = "Число ДТП"
                    text_fmt = [fmt_int(v) for v in top_df[x_col]]
                    bar_color = "#3b82f6"
                else:
                    top_df = summary_df.sort_values("Доля с погибшими, %", ascending=False).head(15).copy()
                    x_col = "Доля с погибшими, %"
                    text_fmt = [f"{v:.2f}%" for v in top_df[x_col]]
                    bar_color = "#d62728"

                top_df["Метка"] = "№" + top_df["Кластер"].astype(str)
                top_df = top_df.iloc[::-1]
                text_fmt = text_fmt[::-1]

                fig_top = px.bar(
                    top_df,
                    x=x_col,
                    y="Метка",
                    orientation="h",
                    text=text_fmt,
                    color_discrete_sequence=[bar_color],
                )
                fig_top.update_traces(textposition="outside")
                if top_mode == "Доле с погибшими, %":
                    fig_top.add_vline(
                        x=fatal_pct,
                        line_dash="dash",
                        line_color="#111827",
                        annotation_text=f"Среднее: {fatal_pct:.2f}%",
                        annotation_position="top right",
                    )
                fig_top.update_layout(
                    height=340,
                    xaxis_title=x_col,
                    yaxis_title="",
                    margin=dict(l=10, r=40, t=20, b=20),
                    xaxis=dict(range=[0, max(float(top_df[x_col].max()), fatal_pct) * 1.25 + 0.5]),
                )
                st.plotly_chart(fig_top, width="stretch")

        if "hour" in filtered.columns and filtered["hour"].notna().any():
            st.divider()
            row2_left, row2_right = st.columns(2)

            with row2_left:
                st.subheader("ДТП по часам суток")
                hour_counts = filtered["hour"].value_counts().reindex(range(24), fill_value=0)
                fig_hour = px.bar(
                    x=hour_counts.index,
                    y=hour_counts.values,
                    labels={"x": "Час суток", "y": "Количество ДТП"},
                    color_discrete_sequence=["#2b6cb0"],
                )
                fig_hour.update_layout(
                    height=320,
                    xaxis=dict(tickmode="linear", dtick=2),
                    margin=dict(l=10, r=10, t=20, b=20),
                )
                st.plotly_chart(fig_hour, width="stretch")

            with row2_right:
                period_mode = st.radio(
                    "Разбивка по времени:",
                    options=["Дни недели", "Сезоны"],
                    horizontal=True,
                )
                if period_mode == "Дни недели":
                    wd_counts = filtered["day_of_week"].value_counts().reindex(range(7), fill_value=0)
                    fig_period = px.bar(
                        x=WEEKDAY_RU,
                        y=wd_counts.values,
                        labels={"x": "День недели", "y": "Количество ДТП"},
                        color_discrete_sequence=["#0f766e"],
                    )
                else:
                    s_counts = filtered["season"].value_counts().reindex(SEASON_ORDER, fill_value=0)
                    fig_period = px.bar(
                        x=s_counts.index,
                        y=s_counts.values,
                        labels={"x": "Сезон", "y": "Количество ДТП"},
                        color_discrete_sequence=["#6366f1"],
                    )
                fig_period.update_layout(
                    height=285,
                    margin=dict(l=10, r=10, t=20, b=20),
                )
                st.plotly_chart(fig_period, width="stretch")

    # --- Вкладка 3: Таблицы и экспорт ---
    with tab_table:
        st.subheader(f"Сводка по кластерам: {method_label}")
        if summary_df.empty:
            st.info("В текущем фильтре нет кластеров (только шум -1).")
        else:
            st.dataframe(summary_df, width="stretch", hide_index=True)
            csv_bytes = summary_df.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")
            st.download_button(
                label="Скачать сводку кластеров (CSV)",
                data=csv_bytes,
                file_name=f"summary_{cluster_col}.csv",
                mime="text/csv",
            )

        st.divider()
        st.subheader("Превью отфильтрованных ДТП (первые 200 строк)")
        preview_cols = [
            c for c in ["datetime_str", "severity", "region", cluster_col, "dist_to_center_m", "longitude", "latitude"]
            if c in filtered.columns
        ]
        preview_df = filtered[preview_cols].head(200).rename(
            columns={
                "datetime_str": "Дата и время",
                "severity": "Тяжесть",
                "region": "Район",
                cluster_col: "Кластер",
                "dist_to_center_m": "До центра, м",
                "longitude": "Долгота",
                "latitude": "Широта",
            }
        )
        st.dataframe(preview_df, width="stretch", hide_index=True)

    # --- Вкладка 4: Краткая справка о проекте ---
    with tab_about:
        st.subheader("Результаты исследования (подтверждено ноутбуками и pytest)")
        st.markdown(
            """
| Метод | Число кластеров | Доля шума, % | Silhouette | Примечание |
| :--- | :---: | :---: | :---: | :--- |
| K-Means (k = 25) | 25 | 0.00 | 0.3729 | По всем 100% точек; медианный радиус 2 362.7 м; средний ARI = 0.7607 |
| DBSCAN (eps = 150 м, min_samples = 15) | 419 | 68.77 | 0.7052 | Расчёт Silhouette без шума (11 511 ДТП) |
| OPTICS (max_eps = 500 м, xi = 0.05) | 697 | 48.61 | 0.6551 | Расчёт Silhouette без шума (18 938 ДТП) |
"""
        )
        st.write("Ключевые факты из анализа 36 855 ДТП (2021-02-01 — 2026-01-31):")
        st.markdown(
            "- Исходный набор moskva.geojson: 94 786 записей (2015–2026), 0 дубликатов по id.\n"
            "- Тест хи-квадрат Пирсона (связь тяжести и кластера K-Means): проверено 36 852 ДТП (3 редкие записи исключены), chi2 = 2830.55, dof = 48, p << 0.001, V Крамера = 0.196, мин. ожидаемая частота = 17.29.\n"
            "- Устойчивость K-Means (5 запусков, 10 пар): средний ARI = 0.7607 (от 0.6770 до 0.9121).\n"
            "- Освещение: в темноте при включённом освещении доля ДТП с погибшими равна 4.96% против 2.34% днём (примерно в 2.1 раза выше).\n"
            "- Автотесты pytest: 19 passed, 3 expected warnings за 21.68 с."
        )
        st.write("Известные ограничения:")
        st.markdown(
            "- Прямоугольник координат охватывает «старую Москву» (без ТиНАО и Зеленограда).\n"
            "- Сравнивать Silhouette у K-Means и у DBSCAN/OPTICS напрямую некорректно: плотностные методы не включают шум в расчёт.\n"
            "- В восточных кластерах №18 и №11 доля категории «Легкий» сильно выше (45.87–46.44%), чем в большинстве остальных зон (4–16%), что может указывать на особенности кодирования тяжести."
        )


if __name__ == "__main__":
    main()