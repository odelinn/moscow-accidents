from __future__ import annotations

from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.cluster import DBSCAN, OPTICS, KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.neighbors import NearestNeighbors

REQUIRED_COLUMNS: set[str] = {"datetime", "severity", "geometry"}
GEO_CRS: str = "EPSG:4326"
METRIC_CRS: str = "EPSG:32637"
YEARS_WINDOW: int = 5
RANDOM_STATE: int = 42

# Контрольный прямоугольник в границах Мск (WGS84)
DEFAULT_BBOX: dict[str, float] = {
    "min_lon": 37.35,
    "max_lon": 37.85,
    "min_lat": 55.55,
    "max_lat": 55.95,
}

SEASON_MAP: dict[int, str] = {
    12: "Зима", 1: "Зима", 2: "Зима",
    3: "Весна", 4: "Весна", 5: "Весна",
    6: "Лето", 7: "Лето", 8: "Лето",
    9: "Осень", 10: "Осень", 11: "Осень",
}

def load_raw_data(path: str | Path) -> gpd.GeoDataFrame:
    data_path = Path(path)
    if not data_path.exists():
        raise FileNotFoundError(f"Файл с данными не найден: {data_path}")

    gdf = gpd.read_file(data_path)

    missing = REQUIRED_COLUMNS - set(gdf.columns)
    if missing:
        raise ValueError(f"В данных отсутствуют обязательные столбцы: {sorted(missing)}")

    if gdf.crs is None:
        raise ValueError("У загруженного GeoDataFrame не задана система координат (CRS)")

    return gdf

# Возвращение булевы маски корректных точечных геометрий
def _valid_point_mask(gdf: gpd.GeoDataFrame) -> pd.Series:
    return (
        gdf.geometry.notna()
        & ~gdf.geometry.is_empty
        & gdf.geometry.geom_type.eq("Point")
    )

def _in_bbox_mask(
    gdf_wgs84: gpd.GeoDataFrame,
    bbox: dict[str, float] = DEFAULT_BBOX,
) -> pd.Series:

    # Проверка попадания точечных геометрий в EPSG:4326 в заданный bounding box
    is_point = _valid_point_mask(gdf_wgs84)
    in_area = pd.Series(False, index=gdf_wgs84.index, dtype=bool)
    if is_point.any():
        pts = gdf_wgs84.loc[is_point]
        in_area.loc[is_point] = (
            pts.geometry.x.between(bbox["min_lon"], bbox["max_lon"])
            & pts.geometry.y.between(bbox["min_lat"], bbox["max_lat"])
        )
    return in_area


def audit_data_quality(
    gdf: gpd.GeoDataFrame,
    bbox: dict[str, float] = DEFAULT_BBOX,
) -> dict[str, Any]:
    # Аудит качества сырых данных и сводные таблицы и счётчики
    df = gdf.copy()
    df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce")

    missing_table = pd.DataFrame({
        "Пропусков": df.isna().sum(),
        "Доля пропусков, %": (df.isna().mean() * 100).round(2),
        "Тип данных": df.dtypes.astype(str),
    }).sort_values("Доля пропусков, %", ascending=False)

    df_wgs84 = df.to_crs(GEO_CRS)
    is_point = _valid_point_mask(df_wgs84)
    in_area = _in_bbox_mask(df_wgs84, bbox=bbox)

    duplicate_ids = int(df["id"].duplicated().sum()) if "id" in df.columns else None

    return {
        "n_rows": len(df),
        "n_cols": df.shape[1],
        "crs": str(df.crs),
        "missing_table": missing_table,
        "duplicate_ids": duplicate_ids,
        "invalid_dates": int(df["datetime"].isna().sum()),
        "empty_geometries": int(df.geometry.is_empty.sum()),
        "missing_geometries": int(df.geometry.isna().sum()),
        "valid_points": int(is_point.sum()),
        "points_in_study_area": int(in_area.sum()),
        "points_outside_or_invalid": int((~in_area).sum()),
        "severity_counts": df["severity"].value_counts(dropna=False).to_frame("Количество"),
    }

# Очищение и фильтрация набора ДТП
def preprocess_accidents(
    gdf: gpd.GeoDataFrame,
    years: int = YEARS_WINDOW,
    bbox: dict[str, float] = DEFAULT_BBOX,
    drop_duplicates: bool = True,
) -> tuple[gpd.GeoDataFrame, dict[str, Any]]:

    if years <= 0:
        raise ValueError("Параметр years должен быть положительным числом")

    df = gdf.copy()
    stats: dict[str, Any] = {"raw_rows": len(df)}

    df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce")
    valid_dates = df["datetime"].dropna()
    if valid_dates.empty:
        raise ValueError("В столбце datetime нет ни одной корректной даты")

    min_date = valid_dates.min()
    max_date = valid_dates.max()
    cutoff_date = max_date - pd.DateOffset(years=years)
    stats["raw_min_date"] = min_date
    stats["raw_max_date"] = max_date
    stats["cutoff_date"] = cutoff_date

    # Удаление дубликатов по id (если столбец присутствует)
    if drop_duplicates and "id" in df.columns:
        before_dedup = len(df)
        df = df.drop_duplicates(subset=["id"], keep="first").copy()
        stats["dropped_duplicates"] = before_dedup - len(df)
    else:
        stats["dropped_duplicates"] = 0

    # Перевод в WGS84 до проверки границ координат
    df = df.to_crs(GEO_CRS)

    # Фильтрация по периоду
    in_period = df["datetime"].between(cutoff_date, max_date)
    df = df.loc[in_period].copy()
    stats["after_period_filter"] = len(df)

    # Фильтрация валидных точек в пределах области исследования
    in_area = _in_bbox_mask(df, bbox=bbox)
    df = df.loc[in_area].copy()
    stats["after_geo_filter"] = len(df)

    # Удаление пропусков в severity
    before_severity = len(df)
    df = df.dropna(subset=["severity"]).copy()
    stats["dropped_missing_severity"] = before_severity - len(df)
    stats["final_rows"] = len(df)

    # Явные столбцы координат для удобства анализа и экспорта
    df["longitude"] = df.geometry.x
    df["latitude"] = df.geometry.y

    return df.reset_index(drop=True), stats

def add_temporal_features(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    df = gdf.copy()
    df["date"] = df["datetime"].dt.date
    df["year"] = df["datetime"].dt.year
    df["month"] = df["datetime"].dt.month
    df["month_name"] = df["datetime"].dt.month_name()
    df["hour"] = df["datetime"].dt.hour
    df["day_of_week"] = df["datetime"].dt.day_of_week
    df["day_name"] = df["datetime"].dt.day_name()
    df["is_weekend"] = df["day_of_week"].isin([5, 6])
    df["season"] = df["month"].map(SEASON_MAP)
    return df

# Приведение категориальных значений (включая списки/массивы из GeoJSON) к единой строке
def normalize_category(value: Any) -> Any:
    if value is None:
        return np.nan
    if isinstance(value, float) and np.isnan(value):
        return np.nan
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, (list, tuple, set)):
        parts = [str(v).strip() for v in value if v is not None and str(v).strip()]
        return ", ".join(parts) if parts else np.nan
    text = str(value).strip()
    return text if text and text.lower() not in {"nan", "none"} else np.nan


def add_normalized_categories(
    gdf: gpd.GeoDataFrame,
    columns: list[str] | None = None,
) -> tuple[gpd.GeoDataFrame, list[str]]:
    
    # Создание нормализованных версий категориальных столбцов с _eda
    candidates = columns or [
        "weather", "light", "road_conditions", "category",
        "region", "parent_region", "scheme",
    ]
    df = gdf.copy()
    available = [c for c in candidates if c in df.columns]
    for col in available:
        df[f"{col}_eda"] = df[col].map(normalize_category)
    return df, available


def to_metric_coordinates(
    gdf: gpd.GeoDataFrame,
    metric_crs: str = METRIC_CRS,
) -> tuple[gpd.GeoDataFrame, np.ndarray]:
    # Проецирование точки в метрическую CRS
    gdf_metric = gdf.to_crs(metric_crs).copy()
    coords = np.column_stack([
        gdf_metric.geometry.x.to_numpy(),
        gdf_metric.geometry.y.to_numpy(),
    ])
    # Возвращение GeoDataFrame и матрицы координат (N, 2)
    return gdf_metric, coords


def evaluate_kmeans_range(
    coords: np.ndarray,
    k_values: list[int] | range,
    random_state: int = RANDOM_STATE,
    silhouette_sample_size: int | None = 10_000,
) -> pd.DataFrame:
    
    # Оценка качества K-Means для диапазона значений k по четырём метрикам:
    # Inertia (метод локтя), Silhouette, Davies-Bouldin и Calinski-Harabasz

    if len(coords) < 3:
        raise ValueError("Для подбора k требуется минимум 3 точки")

    results: list[dict[str, float | int]] = []
    for k in k_values:
        if k < 2 or k >= len(coords):
            raise ValueError(f"Некорректное число кластеров k={k} для выборки размера {len(coords)}")

        model = KMeans(n_clusters=k, random_state=random_state, n_init=10)
        labels = model.fit_predict(coords)

        sample_n = (
            min(silhouette_sample_size, len(coords))
            if silhouette_sample_size is not None
            else None
        )
        sil = float(
            silhouette_score(
                coords,
                labels,
                sample_size=sample_n,
                random_state=random_state,
            )
        )
        dbi = float(davies_bouldin_score(coords, labels))
        chi = float(calinski_harabasz_score(coords, labels))

        results.append({
            "k": int(k),
            "inertia": float(model.inertia_),
            "silhouette": round(sil, 4),
            "davies_bouldin": round(dbi, 4),
            "calinski_harabasz": round(chi, 1),
        })

    return pd.DataFrame(results)


def run_kmeans(
    coords: np.ndarray,
    n_clusters: int = 25,
    random_state: int = RANDOM_STATE,
) -> tuple[np.ndarray, np.ndarray, KMeans]:
    
    # Обучение K-Means на метрических координатах
    if n_clusters < 2 or n_clusters > len(coords):
        raise ValueError(
            f"Параметр n_clusters={n_clusters} должен быть в диапазоне [2, {len(coords)}]"
        )

    model = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    labels = model.fit_predict(coords)
    return labels, model.cluster_centers_, model


def compute_cluster_compactness(
    coords: np.ndarray,
    labels: np.ndarray,
    centers: np.ndarray,
) -> tuple[np.ndarray, pd.DataFrame]:

    # Вычисление расстояния каждой точки до центра её кластера (в метрах)
    # и сводная таблица компактности по каждому кластеру

    assigned_centers = centers[labels]
    distances_m = np.linalg.norm(coords - assigned_centers, axis=1)

    tmp = pd.DataFrame({"cluster": labels, "distance_m": distances_m})
    summary = (
        tmp.groupby("cluster")["distance_m"]
        .agg(
            n_accidents="count",
            median_dist_m="median",
            p90_dist_m=lambda s: float(np.percentile(s, 90)),
            max_dist_m="max",
        )
        .reset_index()
    )
    for col in ["median_dist_m", "p90_dist_m", "max_dist_m"]:
        summary[col] = summary[col].round(1)

    return distances_m, summary


def evaluate_kmeans_stability(
    coords: np.ndarray,
    n_clusters: int = 25,
    seeds: tuple[int, ...] = (0, 7, 13, 21, 42),
) -> dict[str, Any]:

    # Оценка устойчивости K-Means к случайной инициализации с помощью
    # попарного ARI (Adjusted Rand Index) между запусками с разными random_state

    if len(seeds) < 2:
        raise ValueError("Для оценки устойчивости требуется минимум 2 значения random_state")

    label_runs = [run_kmeans(coords, n_clusters=n_clusters, random_state=s)[0] for s in seeds]

    pairwise_scores: list[float] = []
    for i in range(len(label_runs)):
        for j in range(i + 1, len(label_runs)):
            score = float(adjusted_rand_score(label_runs[i], label_runs[j]))
            pairwise_scores.append(score)

    return {
        "seeds": list(seeds),
        "n_pairs": len(pairwise_scores),
        "mean_ari": round(float(np.mean(pairwise_scores)), 4),
        "min_ari": round(float(np.min(pairwise_scores)), 4),
        "max_ari": round(float(np.max(pairwise_scores)), 4),
        "pairwise_scores": [round(s, 4) for s in pairwise_scores],
    }


def compute_k_distance(coords: np.ndarray, k: int = 15) -> np.ndarray:
    # Возвращение отсортированных расстояний до k-го ближайшего соседа (для подбора eps в DBSCAN)
    if k < 1 or k >= len(coords):
        raise ValueError(f"Параметр k={k} должен быть в диапазоне [1, {len(coords) - 1}]")

    nn = NearestNeighbors(n_neighbors=k, metric="euclidean")
    nn.fit(coords)
    distances, _ = nn.kneighbors(coords)
    return np.sort(distances[:, k - 1])


def run_dbscan(
    coords: np.ndarray,
    eps: float = 150.0,
    min_samples: int = 15,
    silhouette_sample_size: int | None = 10_000,
    random_state: int = RANDOM_STATE,
) -> tuple[np.ndarray, dict[str, Any]]:

    # Плотностная кластеризация DBSCAN в метрических координатах (eps в метрах)
    if eps <= 0 or min_samples < 2:
        raise ValueError("Параметры eps (> 0) и min_samples (>= 2) заданы некорректно")

    model = DBSCAN(eps=eps, min_samples=min_samples, metric="euclidean", n_jobs=-1)
    labels = model.fit_predict(coords)

    # labels - метка, где -1 — шум
    noise_mask = labels == -1
    n_noise = int(noise_mask.sum())
    unique_clusters = [c for c in np.unique(labels) if c != -1]
    n_clusters = len(unique_clusters)

    sil_non_noise: float | None = None
    if n_clusters >= 2:
        valid_coords = coords[~noise_mask]
        valid_labels = labels[~noise_mask]
        sample_n = (
            min(silhouette_sample_size, len(valid_coords))
            if silhouette_sample_size is not None
            else None
        )
        sil_non_noise = round(
            float(
                silhouette_score(
                    valid_coords,
                    valid_labels,
                    sample_size=sample_n,
                    random_state=random_state,
                )
            ),
            4,
        )

    # Словарь сводных метрик
    summary = {
        "eps_m": float(eps),
        "min_samples": int(min_samples),
        "n_clusters": n_clusters,
        "n_noise": n_noise,
        "noise_share_pct": round(n_noise / len(coords) * 100, 2),
        "clustered_share_pct": round((1 - n_noise / len(coords)) * 100, 2),
        "silhouette_non_noise": sil_non_noise,
    }
    return labels, summary


def run_optics(
    coords: np.ndarray,
    min_samples: int = 15,
    max_eps: float = 500.0,
    xi: float = 0.05,
    min_cluster_size: int = 15,
    silhouette_sample_size: int | None = 10_000,
    random_state: int = RANDOM_STATE,
) -> tuple[np.ndarray, dict[str, Any]]:

    # Плотностная кластеризация OPTICS в метрических координатах
    if min_samples < 2 or max_eps <= 0:
        raise ValueError("Параметры min_samples (>= 2) и max_eps (> 0) заданы некорректно")

    model = OPTICS(
        min_samples=min_samples,
        max_eps=max_eps,
        metric="euclidean",
        cluster_method="xi",
        xi=xi,
        min_cluster_size=min_cluster_size,
        n_jobs=-1,
    )
    labels = model.fit_predict(coords)

    noise_mask = labels == -1
    n_noise = int(noise_mask.sum())
    unique_clusters = [c for c in np.unique(labels) if c != -1]
    n_clusters = len(unique_clusters)

    sil_non_noise: float | None = None
    if n_clusters >= 2:
        valid_coords = coords[~noise_mask]
        valid_labels = labels[~noise_mask]
        sample_n = (
            min(silhouette_sample_size, len(valid_coords))
            if silhouette_sample_size is not None
            else None
        )
        sil_non_noise = round(
            float(
                silhouette_score(
                    valid_coords,
                    valid_labels,
                    sample_size=sample_n,
                    random_state=random_state,
                )
            ),
            4,
        )

    summary = {
        "max_eps_m": float(max_eps),
        "min_samples": int(min_samples),
        "xi": float(xi),
        "min_cluster_size": int(min_cluster_size),
        "n_clusters": n_clusters,
        "n_noise": n_noise,
        "noise_share_pct": round(n_noise / len(coords) * 100, 2),
        "clustered_share_pct": round((1 - n_noise / len(coords)) * 100, 2),
        "silhouette_non_noise": sil_non_noise,
    }
    return labels, summary


def test_severity_cluster_independence(
    df: pd.DataFrame,
    cluster_col: str = "cluster",
    severity_col: str = "severity",
    min_category_count: int = 10,
) -> dict[str, Any]:

    # Проверка статистической значимости различий тяжести ДТП между кластерами
    # с помощью критерия хи-квадрат Пирсона и коэффициента V Крамера
    # Редкие категории тяжести (< min_category_count) явно исключаются, чтобы не нарушать условия теста

    if cluster_col not in df.columns or severity_col not in df.columns:
        raise ValueError(f"В DataFrame должны присутствовать столбцы {cluster_col!r} и {severity_col!r}")

    sub = df[[cluster_col, severity_col]].dropna().copy()
    sub[severity_col] = sub[severity_col].astype(str)

    cat_counts = sub[severity_col].value_counts()
    excluded = cat_counts[cat_counts < min_category_count].to_dict()
    valid_cats = cat_counts[cat_counts >= min_category_count].index
    sub = sub[sub[severity_col].isin(valid_cats)]

    contingency = pd.crosstab(sub[cluster_col], sub[severity_col])
    percents = (
        pd.crosstab(sub[cluster_col], sub[severity_col], normalize="index") * 100
    ).round(2)

    chi2_stat, p_value, dof, expected = chi2_contingency(contingency)
    n_total = int(contingency.to_numpy().sum())
    min_dim = min(contingency.shape) - 1
    cramers_v = float(np.sqrt(chi2_stat / (n_total * min_dim))) if min_dim > 0 and n_total > 0 else 0.0

    return {
        "counts": contingency,
        "percents": percents,
        "excluded_categories": excluded,
        "n_tested": n_total,
        "chi2": round(float(chi2_stat), 2),
        "p_value": float(p_value),
        "dof": int(dof),
        "cramers_v": round(cramers_v, 4),
        "min_expected_freq": round(float(expected.min()), 2),
    }


def export_clustered_csv(
    gdf: gpd.GeoDataFrame,
    output_path: str | Path,
) -> Path:

    out = Path(output_path)
    df_export = pd.DataFrame(gdf.drop(columns=["geometry"], errors="ignore"))
    df_export.to_csv(out, index=False, encoding="utf-8")
    return out