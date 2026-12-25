from __future__ import annotations

import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import LineString, Point

# Гарантируем импорт pipeline.py из корня проекта независимо от способа запуска pytest
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pipeline import (
    DEFAULT_BBOX,
    GEO_CRS,
    METRIC_CRS,
    add_normalized_categories,
    add_temporal_features,
    audit_data_quality,
    compute_cluster_compactness,
    compute_k_distance,
    evaluate_kmeans_range,
    evaluate_kmeans_stability,
    export_clustered_csv,
    load_raw_data,
    normalize_category,
    preprocess_accidents,
    run_dbscan,
    run_kmeans,
    run_optics,
    # Переименовываем при импорте, чтобы pytest не принял функцию пайплайна за тест
    test_severity_cluster_independence as run_chi2_test,
    to_metric_coordinates,
)


def _make_sample_gdf(crs: str = GEO_CRS) -> gpd.GeoDataFrame:
    # Формирует небольшой синтетический набор ДТП для проверки очистки и аудита
    data = {
        "id": [1, 1, 2, 3, 4, 5, 6, 7],
        "datetime": [
            "2025-05-10 18:30:00",  # Валидная запись
            "2025-05-10 18:30:00",  # Дубликат по id=1
            "2024-01-15 08:00:00",  # Валидная запись (суббота/понедельник)
            "2018-03-01 12:00:00",  # Старше 5-летнего окна
            "2025-06-01 14:00:00",  # Вне bbox Москвы
            "2025-07-01 15:00:00",  # Пропуск severity
            "2025-08-01 16:00:00",  # Некорректная геометрия (LineString)
            "invalid-date",         # Некорректная дата
        ],
        "severity": [
            "Тяжёлый",
            "Тяжёлый",
            "Легкий",
            "Легкий",
            "Тяжёлый",
            None,
            "Тяжёлый",
            "С погибшими",
        ],
        "light": [
            ["Светлое время суток"],
            ["Светлое время суток"],
            "В темное время суток, освещение включено",
            None,
            "Сумерки",
            "Сумерки",
            "Ясно",
            "Сумерки",
        ],
        "geometry": [
            Point(37.62, 55.75),
            Point(37.62, 55.75),
            Point(37.55, 55.78),
            Point(37.60, 55.75),
            Point(39.00, 55.75),
            Point(37.61, 55.74),
            LineString([(37.60, 55.75), (37.62, 55.76)]),
            Point(37.63, 55.76),
        ],
    }
    return gpd.GeoDataFrame(data, crs=crs)


def _make_two_blobs(n_per_blob: int = 20, seed: int = 42) -> np.ndarray:
    # Генерирует два хорошо разделимых плотных облака точек в метрах
    rng = np.random.default_rng(seed)
    blob_a = rng.normal(loc=[0.0, 0.0], scale=10.0, size=(n_per_blob, 2))
    blob_b = rng.normal(loc=[1000.0, 1000.0], scale=10.0, size=(n_per_blob, 2))
    return np.vstack([blob_a, blob_b])


# 1. ОСНОВНОЙ СЦЕНАРИЙ (HAPPY PATH)

def test_load_raw_data_valid_geojson(tmp_path: Path) -> None:
    """Корректный GeoJSON загружается с сохранением строк, столбцов и CRS."""
    geojson_path = tmp_path / "sample.geojson"
    src = _make_sample_gdf()
    src.to_file(geojson_path, driver="GeoJSON")

    loaded = load_raw_data(geojson_path)
    assert len(loaded) == len(src)
    assert loaded.crs is not None
    assert {"datetime", "severity", "geometry"}.issubset(loaded.columns)


def test_audit_data_quality_counts() -> None:
    # Аудит точно подсчитывает дубликаты, некорректные даты, геометрии и точки в области
    gdf = _make_sample_gdf()
    # Добавляем строку с отсутствующей геометрией
    gdf_extra = gpd.GeoDataFrame(
        {
            "id": [8],
            "datetime": ["2025-09-01 10:00:00"],
            "severity": ["Легкий"],
            "light": ["Сумерки"],
            "geometry": [None],
        },
        crs=GEO_CRS,
    )
    combined = pd.concat([gdf, gdf_extra], ignore_index=True)

    audit = audit_data_quality(combined, bbox=DEFAULT_BBOX)
    assert audit["n_rows"] == 9
    assert audit["duplicate_ids"] == 1
    assert audit["invalid_dates"] == 1
    assert audit["missing_geometries"] == 1
    assert audit["empty_geometries"] == 0
    assert audit["valid_points"] == 7
    # Внутри bbox: id=1 (2 раза), id=2, id=3, id=5, id=7 -> 6 точек
    assert audit["points_in_study_area"] == 6
    assert audit["points_outside_or_invalid"] == 3


def test_preprocess_accidents_filters_and_reprojects() -> None:
    # Предобработка удаляет дубли, старые даты, выбросы и корректно работает с не-WGS84 CRS
    gdf_metric = _make_sample_gdf(crs=GEO_CRS).to_crs(METRIC_CRS)
    cleaned, stats = preprocess_accidents(gdf_metric, years=5, bbox=DEFAULT_BBOX, drop_duplicates=True)

    assert cleaned.crs.to_string() == GEO_CRS
    assert stats["raw_rows"] == 8
    assert stats["dropped_duplicates"] == 1
    assert stats["dropped_missing_severity"] == 1
    # Остаются только id=1 и id=2
    assert stats["final_rows"] == 2
    assert set(cleaned["id"]) == {1, 2}
    assert {"longitude", "latitude"}.issubset(cleaned.columns)
    assert cleaned["longitude"].between(DEFAULT_BBOX["min_lon"], DEFAULT_BBOX["max_lon"]).all()
    assert cleaned["latitude"].between(DEFAULT_BBOX["min_lat"], DEFAULT_BBOX["max_lat"]).all()


def test_temporal_and_category_helpers() -> None:
    """Проверяет генерацию временных признаков и нормализацию разнородных категорий."""
    gdf = _make_sample_gdf().iloc[[0, 2]].copy()
    gdf["datetime"] = pd.to_datetime(gdf["datetime"])
    gdf_temp = add_temporal_features(gdf)

    assert {"date", "year", "month", "hour", "day_of_week", "is_weekend", "season"}.issubset(
        gdf_temp.columns
    )
    assert gdf_temp.iloc[0]["season"] == "Весна"
    assert gdf_temp.iloc[1]["season"] == "Зима"
    assert bool(gdf_temp.iloc[0]["is_weekend"]) is True  # 2025-05-10 — суббота

    assert normalize_category(None) is np.nan
    assert normalize_category(float("nan")) is np.nan
    assert normalize_category("  nan  ") is np.nan
    assert normalize_category("None") is np.nan
    assert normalize_category(["Дождь", " Туман ", None, ""]) == "Дождь, Туман"
    assert normalize_category(np.array(["Ясно", "Сухо"])) == "Ясно, Сухо"
    assert normalize_category([]) is np.nan

    gdf_cats, available = add_normalized_categories(gdf, columns=["light", "missing_col"])
    assert available == ["light"]
    assert "light_eda" in gdf_cats.columns
    assert gdf_cats.iloc[0]["light_eda"] == "Светлое время суток"


def test_to_metric_coordinates_returns_projected_array() -> None:
    """Проекция в EPSG:32637 возвращает валидную матрицу координат формы (N, 2)."""
    gdf = _make_sample_gdf().iloc[[0, 2]].copy()
    gdf_m, coords = to_metric_coordinates(gdf, metric_crs=METRIC_CRS)

    assert gdf_m.crs.to_string() == METRIC_CRS
    assert coords.shape == (2, 2)
    assert np.isfinite(coords).all()
    # Расстояние между точками центра Москвы — несколько километров (в метрах)
    dist_m = float(np.linalg.norm(coords[0] - coords[1]))
    assert 3_000.0 < dist_m < 10_000.0


def test_kmeans_invariants_reproducibility_and_compactness() -> None:
    # K-Means воспроизводим, без NaN, сумма размеров равна N, расстояния неотрицательны
    coords = _make_two_blobs(n_per_blob=25, seed=7)
    labels_1, centers_1, _ = run_kmeans(coords, n_clusters=2, random_state=42)
    labels_2, centers_2, _ = run_kmeans(coords, n_clusters=2, random_state=42)

    assert not np.isnan(labels_1).any()
    assert np.array_equal(labels_1, labels_2)
    assert np.allclose(centers_1, centers_2)

    dists, compactness = compute_cluster_compactness(coords, labels_1, centers_1)
    assert len(dists) == len(coords)
    assert (dists >= 0).all()
    assert int(compactness["n_accidents"].sum()) == len(coords)
    assert {"cluster", "n_accidents", "median_dist_m", "p90_dist_m", "max_dist_m"}.issubset(
        compactness.columns
    )


def test_evaluate_kmeans_range_and_stability() -> None:
    # Перебор k даёт убывающую инерцию, а хорошо разделимые кластеры дают ARI близкий к 1
    coords = _make_two_blobs(n_per_blob=25, seed=42)
    metrics = evaluate_kmeans_range(coords, k_values=[2, 3, 4], random_state=42)

    assert list(metrics["k"]) == [2, 3, 4]
    assert {"inertia", "silhouette", "davies_bouldin", "calinski_harabasz"}.issubset(metrics.columns)
    assert metrics["inertia"].is_monotonic_decreasing
    assert metrics["silhouette"].between(-1.0, 1.0).all()

    stability = evaluate_kmeans_stability(coords, n_clusters=2, seeds=(0, 7, 13))
    assert stability["n_pairs"] == 3
    assert stability["mean_ari"] >= 0.99
    assert stability["min_ari"] >= 0.99


def test_k_distance_dbscan_and_optics_on_blobs_with_noise() -> None:
    # DBSCAN и OPTICS находят оба плотных очага и выделяют удалённые точки как шум (-1)
    blobs = _make_two_blobs(n_per_blob=20, seed=1)
    outliers = np.array([[5000.0, 5000.0], [-4000.0, 3000.0]])
    coords = np.vstack([blobs, outliers])

    k_dists = compute_k_distance(coords, k=5)
    assert len(k_dists) == len(coords)
    assert (np.diff(k_dists) >= 0).all()

    db_labels, db_summary = run_dbscan(coords, eps=60.0, min_samples=5, random_state=42)
    assert db_summary["n_clusters"] == 2
    assert db_summary["n_noise"] == 2
    assert db_labels[-1] == -1 and db_labels[-2] == -1
    assert np.isclose(db_summary["noise_share_pct"] + db_summary["clustered_share_pct"], 100.0)
    assert db_summary["silhouette_non_noise"] is not None and db_summary["silhouette_non_noise"] > 0.8

    op_labels, op_summary = run_optics(
        coords,
        min_samples=5,
        max_eps=200.0,
        xi=0.05,
        min_cluster_size=10,
        random_state=42,
    )
    assert op_summary["n_clusters"] == 2
    assert op_labels[-1] == -1 and op_labels[-2] == -1
    assert op_summary["silhouette_non_noise"] is not None and op_summary["silhouette_non_noise"] > 0.8


def test_chi2_detects_dependent_severity_and_excludes_rare() -> None:
    #Тест хи-квадрат выявляет зависимость тяжести от кластера и отсеивает редкую категорию
    rows = (
        [{"cluster": 0, "severity": "Легкий"}] * 90
        + [{"cluster": 0, "severity": "Тяжёлый"}] * 10
        + [{"cluster": 1, "severity": "Легкий"}] * 20
        + [{"cluster": 1, "severity": "Тяжёлый"}] * 80
        + [{"cluster": 0, "severity": "Без пострадавших (нет данных)"}] * 3
    )
    df = pd.DataFrame(rows)
    res = run_chi2_test(df, cluster_col="cluster", severity_col="severity", min_category_count=10)

    assert res["excluded_categories"] == {"Без пострадавших (нет данных)": 3}
    assert res["n_tested"] == 200
    assert res["p_value"] < 0.001
    assert 0.0 < res["cramers_v"] <= 1.0
    assert res["min_expected_freq"] >= 5.0


def test_export_clustered_csv_drops_geometry(tmp_path: Path) -> None:
    # Экспорт в CSV удаляет столбец geometry и сохраняет longitude/latitude в UTF-8
    gdf = _make_sample_gdf().iloc[[0, 2]].copy()
    gdf["longitude"] = gdf.geometry.x
    gdf["latitude"] = gdf.geometry.y
    gdf["cluster_kmeans"] = [0, 1]

    out_path = export_clustered_csv(gdf, tmp_path / "out.csv")
    assert out_path.exists()

    reloaded = pd.read_csv(out_path, encoding="utf-8")
    assert "geometry" not in reloaded.columns
    assert {"longitude", "latitude", "cluster_kmeans"}.issubset(reloaded.columns)
    assert len(reloaded) == 2


# 2. ГРАНИЧНЫЕ СЛУЧАИ (BOUNDARY CASES)

def test_bbox_boundary_inclusion() -> None:
    # Точка ровно на границе bbox сохраняется, точка чуть за границей — отфильтровывается
    gdf = gpd.GeoDataFrame(
        {
            "datetime": ["2025-05-01 12:00:00", "2025-05-01 12:05:00", "2025-05-01 12:10:00"],
            "severity": ["Легкий", "Легкий", "Тяжёлый"],
            "geometry": [
                Point(DEFAULT_BBOX["min_lon"], DEFAULT_BBOX["max_lat"]),         # На границе
                Point(DEFAULT_BBOX["max_lon"], DEFAULT_BBOX["min_lat"]),         # На границе
                Point(DEFAULT_BBOX["max_lon"] + 1e-5, DEFAULT_BBOX["min_lat"]),  # Вне границы
            ],
        },
        crs=GEO_CRS,
    )
    cleaned, stats = preprocess_accidents(gdf, years=5, bbox=DEFAULT_BBOX, drop_duplicates=False)
    assert stats["dropped_duplicates"] == 0
    assert stats["final_rows"] == 2


def test_preprocess_all_points_outside_bbox_returns_empty() -> None:
    # Если все точки вне области исследования, возвращается пустой GeoDataFrame со столбцами
    gdf = gpd.GeoDataFrame(
        {
            "datetime": ["2025-05-01 12:00:00"],
            "severity": ["Легкий"],
            "geometry": [Point(30.31, 59.93)],  # Санкт-Петербург
        },
        crs=GEO_CRS,
    )
    cleaned, stats = preprocess_accidents(gdf, years=5, bbox=DEFAULT_BBOX)
    assert cleaned.empty
    assert stats["final_rows"] == 0
    assert {"longitude", "latitude"}.issubset(cleaned.columns)


def test_dbscan_and_optics_all_noise_and_single_cluster() -> None:
    # При одном кластере или сплошном шуме silhouette_non_noise корректно равен None
    # Все точки далеко друг от друга -> 100% шум
    sparse = np.column_stack([np.arange(20) * 1000.0, np.zeros(20)])

    _, db_noise = run_dbscan(sparse, eps=50.0, min_samples=5)
    assert db_noise["n_clusters"] == 0
    assert db_noise["noise_share_pct"] == 100.0
    assert db_noise["silhouette_non_noise"] is None

    _, op_noise = run_optics(sparse, min_samples=5, max_eps=500.0, min_cluster_size=5)
    assert op_noise["n_clusters"] == 0
    assert op_noise["noise_share_pct"] == 100.0
    assert op_noise["silhouette_non_noise"] is None

    # Все точки вплотную -> ровно 1 кластер
    tight = np.zeros((20, 2))
    _, db_single = run_dbscan(tight, eps=50.0, min_samples=5)
    assert db_single["n_clusters"] == 1
    assert db_single["n_noise"] == 0
    assert db_single["silhouette_non_noise"] is None


def test_kmeans_edge_n_clusters_equals_n_samples() -> None:
    # K-Means допускает граничный случай n_clusters == len(coords)
    coords = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0]])
    labels, centers, _ = run_kmeans(coords, n_clusters=3, random_state=42)
    assert len(set(labels)) == 3
    assert centers.shape == (3, 2)


def test_chi2_uniform_table_zero_effect() -> None:
    # На полностью однородном распределении критерий хи-квадрат даёт p=1.0 и V=0.0
    rows = (
        [{"cluster": 0, "severity": "Легкий"}] * 20
        + [{"cluster": 0, "severity": "Тяжёлый"}] * 20
        + [{"cluster": 1, "severity": "Легкий"}] * 20
        + [{"cluster": 1, "severity": "Тяжёлый"}] * 20
    )
    res = run_chi2_test(pd.DataFrame(rows), cluster_col="cluster", severity_col="severity")
    assert res["chi2"] == 0.0
    assert res["p_value"] == 1.0
    assert res["cramers_v"] == 0.0


# 3. СУЩЕСТВЕННЫЕ ОТКАЗЫ (FAILURE / VALIDATION CASES)

def test_load_raw_data_failures(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Ошибки загрузки: нет файла, нет обязательной колонки, отсутствует CRS."""
    with pytest.raises(FileNotFoundError):
        load_raw_data(tmp_path / "does_not_exist.geojson")

    # GeoJSON без обязательного столбца severity
    broken_path = tmp_path / "missing_col.geojson"
    broken = gpd.GeoDataFrame(
        {"datetime": ["2025-01-01"], "geometry": [Point(37.6, 55.75)]},
        crs=GEO_CRS,
    )
    broken.to_file(broken_path, driver="GeoJSON")
    with pytest.raises(ValueError, match="severity"):
        load_raw_data(broken_path)

    # GeoDataFrame без CRS (подменяем read_file, т.к. GeoJSON по стандарту ставит EPSG:4326)
    no_crs_path = tmp_path / "no_crs.geojson"
    no_crs_path.write_text("{}", encoding="utf-8")
    no_crs_gdf = gpd.GeoDataFrame(
        {
            "datetime": ["2025-01-01"],
            "severity": ["Легкий"],
            "geometry": [Point(37.6, 55.75)],
        },
        crs=None,
    )
    monkeypatch.setattr(gpd, "read_file", lambda _path: no_crs_gdf)
    with pytest.raises(ValueError, match="CRS"):
        load_raw_data(no_crs_path)


def test_preprocess_accidents_invalid_inputs() -> None:
    # Некорректное окно years или отсутствие валидных дат вызывают ValueError
    gdf = _make_sample_gdf()
    with pytest.raises(ValueError, match="years"):
        preprocess_accidents(gdf, years=0)

    bad_dates = gdf.copy()
    bad_dates["datetime"] = "not-a-date"
    with pytest.raises(ValueError, match="datetime"):
        preprocess_accidents(bad_dates, years=5)


def test_clustering_and_stats_invalid_parameters() -> None:
    # Недопустимые гиперпараметры алгоритмов и отсутствующие столбцы вызывают ValueError
    coords = _make_two_blobs(n_per_blob=10)

    with pytest.raises(ValueError):
        evaluate_kmeans_range(coords[:2], k_values=[2])
    with pytest.raises(ValueError):
        evaluate_kmeans_range(coords, k_values=[1])
    with pytest.raises(ValueError):
        run_kmeans(coords, n_clusters=1)
    with pytest.raises(ValueError):
        run_kmeans(coords, n_clusters=len(coords) + 1)
    with pytest.raises(ValueError):
        evaluate_kmeans_stability(coords, n_clusters=2, seeds=(42,))
    with pytest.raises(ValueError):
        compute_k_distance(coords, k=0)
    with pytest.raises(ValueError):
        compute_k_distance(coords, k=len(coords))
    with pytest.raises(ValueError):
        run_dbscan(coords, eps=0.0, min_samples=5)
    with pytest.raises(ValueError):
        run_dbscan(coords, eps=50.0, min_samples=1)
    with pytest.raises(ValueError):
        run_optics(coords, min_samples=5, max_eps=-10.0)
    with pytest.raises(ValueError):
        run_optics(coords, min_samples=1, max_eps=500.0)
    with pytest.raises(ValueError):
        run_chi2_test(pd.DataFrame({"cluster": [0, 1]}), cluster_col="cluster", severity_col="severity")


# 4. ИНТЕГРАЦИОННАЯ ПРОВЕРКА ЭКСПОРТА (ЕСЛИ CSV УЖЕ СГЕНЕРИРОВАН)

@pytest.mark.skipif(
    not (PROJECT_ROOT / "accidents_clustered.csv").exists(),
    reason="Файл accidents_clustered.csv ещё не сгенерирован локально",
)
# Проверяет целостность реального файла результатов кластеризации
def test_exported_accidents_csv_invariants() -> None:
    df = pd.read_csv(PROJECT_ROOT / "accidents_clustered.csv", encoding="utf-8")
    required = {"longitude", "latitude", "severity", "cluster_kmeans", "cluster_dbscan", "cluster_optics"}
    assert required.issubset(df.columns)
    assert "geometry" not in df.columns
    assert len(df) > 0
    assert not df[["cluster_kmeans", "cluster_dbscan", "cluster_optics"]].isna().any().any()
    assert df["cluster_kmeans"].nunique() == 25
    assert df["longitude"].between(DEFAULT_BBOX["min_lon"], DEFAULT_BBOX["max_lon"]).all()
    assert df["latitude"].between(DEFAULT_BBOX["min_lat"], DEFAULT_BBOX["max_lat"]).all()