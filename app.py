from pathlib import Path
from statistics import NormalDist
import warnings

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import EstimationWarning, SARIMAX


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "Historical Product Demand.csv"
MONTHLY_TEST_SIZE = 6
RF_FEATURES = [
    "year",
    "month",
    "lag1",
    "lag2",
    "lag3",
    "lag6",
    "roll3",
    "roll6",
]


@st.cache_data(show_spinner=False)
def load_data():
    """CSV dosyasını okuyup tarih ve talep sütunlarını sayısal hale getirir."""
    data = pd.read_csv(
        DATA_PATH,
        dtype={"Order_Demand": "string"},
    )

    data["Date"] = pd.to_datetime(data["Date"], errors="coerce")
    data["Order_Demand_Raw"] = data["Order_Demand"]

    demand_text = data["Order_Demand"].astype("string").str.strip()
    parenthesized = demand_text.str.match(r"^\(.*\)$", na=False)
    number_text = demand_text.str.replace(r"^\(|\)$", "", regex=True)
    parsed_demand = pd.to_numeric(number_text, errors="coerce")

    # Parantezli kayıtlar, veri setindeki muhasebe biçimiyle negatif sayıdır.
    # Bu kod satış/iadeyi otomatik olarak adlandırmaz; sadece işaretli miktarı tutar.
    data["Order_Demand"] = parsed_demand.mask(parenthesized, -parsed_demand.abs())
    data["Parenthesized"] = parenthesized
    data["Date_Valid"] = data["Date"].notna()
    data["Demand_Valid"] = data["Order_Demand"].notna()
    return data


def get_data_quality(data):
    """Veri kalitesi raporunu gerçek kayıtlar üzerinden hesaplar."""
    return {
        "missing_date": int((~data["Date_Valid"]).sum()),
        "missing_demand": int((~data["Demand_Valid"]).sum()),
        "duplicates": int(data.duplicated().sum()),
        "parenthesized": int(data["Parenthesized"].sum()),
        "zero_demand": int((data["Order_Demand"] == 0).sum()),
        "negative_demand": int((data["Order_Demand"] < 0).sum()),
    }


def get_monthly_series(data, warehouse, product):
    """Seçilen depo ve ürünün aylık toplam talep serisini oluşturur."""
    selected = data[
        (data["Warehouse"] == warehouse)
        & (data["Product_Code"] == product)
        & data["Date_Valid"]
        & data["Demand_Valid"]
    ].copy()

    monthly = selected.set_index("Date")["Order_Demand"].resample("MS").sum()
    monthly = monthly.asfreq("MS", fill_value=0)
    monthly.name = "Order_Demand"
    return monthly


def split_train_test(series, test_size=MONTHLY_TEST_SIZE):
    """Zaman sırasını koruyarak eğitim ve test ayrımı yapar."""
    if len(series) <= test_size:
        raise ValueError("Eğitim ve test ayrımı için yeterli aylık veri yok.")
    train = series.iloc[:-test_size]
    test = series.iloc[-test_size:]
    return train, test


def calculate_metrics(y_true, y_pred):
    """MAE, RMSE ve sıfır gerçek talepler hariç MAPE hesaplar."""
    true_values = np.asarray(y_true, dtype=float)
    pred_values = np.asarray(y_pred, dtype=float)

    mae = float(np.mean(np.abs(true_values - pred_values)))
    rmse = float(np.sqrt(np.mean((true_values - pred_values) ** 2)))

    nonzero = true_values != 0
    if nonzero.any():
        mape = float(
            np.mean(
                np.abs(
                    (true_values[nonzero] - pred_values[nonzero])
                    / true_values[nonzero]
                )
            )
            * 100
        )
    else:
        mape = None

    return {"MAE": mae, "RMSE": rmse, "MAPE": mape}


def fit_hw_model(series, params):
    """Verilen Holt-Winters parametreleriyle modeli eğitir."""
    model = ExponentialSmoothing(
        series,
        trend=params["trend"],
        seasonal=params["seasonal"],
        seasonal_periods=params["seasonal_periods"],
        initialization_method="estimated",
    )
    return model.fit(optimized=True)


def fit_hw(train, test, full_series):
    """Holt-Winters için küçük bir zaman serisi parametre araması yapar."""
    candidate_params = [
        {"trend": "add", "seasonal": "add", "seasonal_periods": 12},
        {"trend": "add", "seasonal": None, "seasonal_periods": None},
        {"trend": None, "seasonal": "add", "seasonal_periods": 12},
        {"trend": None, "seasonal": None, "seasonal_periods": None},
    ]
    tscv = TimeSeriesSplit(n_splits=3)
    best_params = None
    best_score = float("inf")

    for params in candidate_params:
        fold_scores = []
        for train_idx, validation_idx in tscv.split(train):
            train_fold = train.iloc[train_idx]
            validation_fold = train.iloc[validation_idx]

            if params["seasonal"] is not None and len(train_fold) < 24:
                continue

            try:
                fitted = fit_hw_model(train_fold, params)
                prediction = fitted.forecast(len(validation_fold))
                fold_scores.append(
                    float(np.mean(np.abs(validation_fold.to_numpy() - prediction)))
                )
            except (ValueError, TypeError, RuntimeError, np.linalg.LinAlgError):
                continue

        if fold_scores:
            score = float(np.mean(fold_scores))
            if score < best_score:
                best_score = score
                best_params = params

    if best_params is None:
        return {
            "name": "Holt-Winters",
            "status": "Çalışmadı",
            "error": "Uygun Holt-Winters parametresi bulunamadı.",
        }

    try:
        test_fit = fit_hw_model(train, best_params)
        test_pred = pd.Series(
            test_fit.forecast(len(test)).to_numpy(),
            index=test.index,
        )
        full_fit = fit_hw_model(full_series, best_params)
        future = pd.Series(
            full_fit.forecast(3).to_numpy(),
            index=pd.date_range(
                full_series.index[-1] + pd.offsets.MonthBegin(1),
                periods=3,
                freq="MS",
            ),
        )
        return {
            "name": "Holt-Winters",
            "status": "Çalıştı",
            "params": best_params,
            "prediction": test_pred,
            "future": future,
            "metrics": calculate_metrics(test, test_pred),
        }
    except (ValueError, TypeError, RuntimeError, np.linalg.LinAlgError) as exc:
        return {
            "name": "Holt-Winters",
            "status": "Çalışmadı",
            "error": str(exc),
        }


def fit_sarima_model(series, order, seasonal_order):
    """Verilen SARIMA parametreleriyle modeli eğitir."""
    model = SARIMAX(
        series,
        order=order,
        seasonal_order=seasonal_order,
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        warnings.simplefilter("ignore", EstimationWarning)
        return model.fit(disp=False, maxiter=50)


def fit_sarima(train, test, full_series):
    """SARIMA için kompakt order ve seasonal_order araması yapar."""
    candidates = [
        ((1, 1, 1), (0, 1, 1, 12)),
        ((0, 1, 1), (0, 1, 1, 12)),
        ((1, 1, 0), (1, 1, 0, 12)),
        ((1, 1, 1), (1, 1, 0, 12)),
        ((1, 1, 1), (0, 0, 0, 0)),
        ((0, 1, 1), (0, 0, 0, 0)),
    ]
    tscv = TimeSeriesSplit(n_splits=3)
    best_params = None
    best_score = float("inf")

    for order, seasonal_order in candidates:
        fold_scores = []
        for train_idx, validation_idx in tscv.split(train):
            train_fold = train.iloc[train_idx]
            validation_fold = train.iloc[validation_idx]

            if seasonal_order[-1] > 0 and len(train_fold) < 24:
                continue

            try:
                fitted = fit_sarima_model(
                    train_fold,
                    order,
                    seasonal_order,
                )
                prediction = fitted.forecast(len(validation_fold))
                fold_scores.append(
                    float(np.mean(np.abs(validation_fold.to_numpy() - prediction)))
                )
            except (ValueError, RuntimeError, np.linalg.LinAlgError):
                continue

        if fold_scores:
            score = float(np.mean(fold_scores))
            if score < best_score:
                best_score = score
                best_params = (order, seasonal_order)

    if best_params is None:
        return {
            "name": "SARIMA",
            "status": "Çalışmadı",
            "error": "Uygun SARIMA parametresi bulunamadı.",
        }

    order, seasonal_order = best_params
    try:
        test_fit = fit_sarima_model(train, order, seasonal_order)
        test_pred = pd.Series(
            test_fit.forecast(len(test)).to_numpy(),
            index=test.index,
        )
        full_fit = fit_sarima_model(full_series, order, seasonal_order)
        future = pd.Series(
            full_fit.forecast(3).to_numpy(),
            index=pd.date_range(
                full_series.index[-1] + pd.offsets.MonthBegin(1),
                periods=3,
                freq="MS",
            ),
        )
        return {
            "name": "SARIMA",
            "status": "Çalıştı",
            "params": {
                "order": order,
                "seasonal_order": seasonal_order,
            },
            "prediction": test_pred,
            "future": future,
            "metrics": calculate_metrics(test, test_pred),
        }
    except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
        return {
            "name": "SARIMA",
            "status": "Çalışmadı",
            "error": str(exc),
        }


def build_rf_features(series):
    """Geçmiş talep bilgisini kullanan zaman serisi özellikleri oluşturur."""
    feature_data = series.to_frame("demand").copy()
    feature_data["year"] = feature_data.index.year
    feature_data["month"] = feature_data.index.month
    feature_data["lag1"] = feature_data["demand"].shift(1)
    feature_data["lag2"] = feature_data["demand"].shift(2)
    feature_data["lag3"] = feature_data["demand"].shift(3)
    feature_data["lag6"] = feature_data["demand"].shift(6)
    feature_data["roll3"] = feature_data["demand"].shift(1).rolling(3).mean()
    feature_data["roll6"] = feature_data["demand"].shift(1).rolling(6).mean()
    feature_data = feature_data.dropna()
    return feature_data


def make_future_rf_row(history, date):
    """Gelecek ay için yalnızca geçmiş aylardan özellik üretir."""
    return {
        "year": date.year,
        "month": date.month,
        "lag1": history.iloc[-1],
        "lag2": history.iloc[-2],
        "lag3": history.iloc[-3],
        "lag6": history.iloc[-6],
        "roll3": history.iloc[-3:].mean(),
        "roll6": history.iloc[-6:].mean(),
    }


def fit_rf(train, test, full_series):
    """Random Forest için TimeSeriesSplit ve GridSearchCV uygular."""
    feature_data = build_rf_features(full_series)
    if len(feature_data) <= MONTHLY_TEST_SIZE + 3:
        return {
            "name": "Random Forest",
            "status": "Yetersiz veri",
            "error": "Random Forest özellikleri için yeterli aylık veri yok.",
        }

    train_size = len(feature_data) - MONTHLY_TEST_SIZE
    X_train = feature_data.iloc[:train_size][RF_FEATURES]
    y_train = feature_data.iloc[:train_size]["demand"]
    X_test = feature_data.iloc[train_size:][RF_FEATURES]
    y_test = feature_data.iloc[train_size:]["demand"]

    param_grid = [
        {
            "n_estimators": [100],
            "max_depth": [None],
            "max_features": [1.0],
            "min_samples_split": [2],
            "min_samples_leaf": [1],
        },
        {
            "n_estimators": [200],
            "max_depth": [None],
            "max_features": [0.8],
            "min_samples_split": [2],
            "min_samples_leaf": [1],
        },
        {
            "n_estimators": [100],
            "max_depth": [10],
            "max_features": [1.0],
            "min_samples_split": [5],
            "min_samples_leaf": [1],
        },
        {
            "n_estimators": [200],
            "max_depth": [10],
            "max_features": [0.8],
            "min_samples_split": [5],
            "min_samples_leaf": [2],
        },
        {
            "n_estimators": [100],
            "max_depth": [6],
            "max_features": [0.8],
            "min_samples_split": [2],
            "min_samples_leaf": [2],
        },
        {
            "n_estimators": [200],
            "max_depth": [6],
            "max_features": [1.0],
            "min_samples_split": [5],
            "min_samples_leaf": [1],
        },
    ]

    tscv = TimeSeriesSplit(n_splits=3)
    grid = GridSearchCV(
        RandomForestRegressor(random_state=42),
        param_grid,
        cv=tscv,
        scoring="neg_mean_absolute_error",
        n_jobs=1,
    )

    try:
        grid.fit(X_train, y_train)
        test_pred = pd.Series(
            grid.predict(X_test),
            index=y_test.index,
        )

        full_model = RandomForestRegressor(
            random_state=42,
            **grid.best_params_,
        )
        full_model.fit(
            feature_data[RF_FEATURES],
            feature_data["demand"],
        )

        history = full_series.astype(float).copy()
        future_values = []
        future_dates = pd.date_range(
            full_series.index[-1] + pd.offsets.MonthBegin(1),
            periods=3,
            freq="MS",
        )
        for future_date in future_dates:
            row = make_future_rf_row(history, future_date)
            row_df = pd.DataFrame([row], columns=RF_FEATURES)
            prediction = float(full_model.predict(row_df)[0])
            future_values.append(prediction)
            history.loc[future_date] = prediction

        future = pd.Series(future_values, index=future_dates)
        return {
            "name": "Random Forest",
            "status": "Çalıştı",
            "params": grid.best_params_,
            "prediction": test_pred,
            "future": future,
            "metrics": calculate_metrics(y_test, test_pred),
        }
    except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
        return {
            "name": "Random Forest",
            "status": "Çalışmadı",
            "error": str(exc),
        }


@st.cache_data(show_spinner=False)
def run_models(series):
    """Üç modeli aynı eğitim/test ayrımı üzerinde çalıştırır."""
    if len(series) < 30:
        error = "Aylık seri en az 30 gözlem içermeli."
        return {
            "Holt-Winters": {
                "name": "Holt-Winters",
                "status": "Yetersiz veri",
                "error": error,
            },
            "SARIMA": {
                "name": "SARIMA",
                "status": "Yetersiz veri",
                "error": error,
            },
            "Random Forest": {
                "name": "Random Forest",
                "status": "Yetersiz veri",
                "error": error,
            },
        }

    train, test = split_train_test(series)
    return {
        "Holt-Winters": fit_hw(train, test, series),
        "SARIMA": fit_sarima(train, test, series),
        "Random Forest": fit_rf(train, test, series),
    }


def find_best_model(model_results):
    """Geçerli sonuçlar içinden en düşük RMSE değerini seçer."""
    valid = [
        result
        for result in model_results.values()
        if result.get("status") == "Çalıştı"
        and result.get("metrics", {}).get("RMSE") is not None
    ]
    if not valid:
        return None
    return min(valid, key=lambda item: item["metrics"]["RMSE"])


def format_metric(value):
    """Metrik değerini tablo için biçimlendirir."""
    if value is None:
        return "N/A"
    return f"{value:,.2f}"


def build_performance_table(model_results):
    """Üç modelin performans tablosunu oluşturur."""
    rows = []
    for result in model_results.values():
        metrics = result.get("metrics", {})
        rows.append(
            {
                "Model Adı": result["name"],
                "RMSE": format_metric(metrics.get("RMSE")),
                "MAE": format_metric(metrics.get("MAE")),
                "MAPE (%)": format_metric(metrics.get("MAPE")),
                "Durum": result.get("status", "Çalışmadı"),
            }
        )
    return pd.DataFrame(rows)


def build_scenario_comparison_table(previous_plan, current_plan):
    """Önceki ve yeni stok senaryolarının temel çıktılarını karşılaştırır."""
    fields = [
        ("Güvenlik stoğu", "safety_stock"),
        ("Yeniden sipariş noktası", "reorder_point"),
        ("Önerilen sipariş", "order_quantity"),
        ("Stok tükenme riski (%)", "stockout_risk"),
        ("Stok karşılama süresi (gün)", "inventory_days"),
    ]
    rows = []
    for label, key in fields:
        previous = previous_plan[key]
        current = current_plan[key]
        if previous is None or current is None:
            delta = "N/A"
        else:
            delta = current - previous
            delta = f"{delta:+,.2f}"
        rows.append(
            {
                "KPI": label,
                "Önceki senaryo": (
                    "N/A" if previous is None else f"{previous:,.2f}"
                ),
                "Yeni senaryo": (
                    "N/A" if current is None else f"{current:,.2f}"
                ),
                "Değişim": delta,
            }
        )
    rows.append(
        {
            "KPI": "Stok durumu",
            "Önceki senaryo": previous_plan["status"],
            "Yeni senaryo": current_plan["status"],
            "Değişim": (
                "Değişti"
                if previous_plan["status"] != current_plan["status"]
                else "Aynı"
            ),
        }
    )
    return pd.DataFrame(rows)


def build_forecast_chart(series, future):
    """Geçmiş ve tahmin edilen taleplerin aynı grafikte gösterir."""
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=series.index,
            y=series.to_numpy(),
            mode="lines+markers",
            name="Gerçekleşen talep",
            line={"color": "#2563eb", "width": 3},
        )
    )
    figure.add_trace(
        go.Scatter(
            x=future.index,
            y=future.to_numpy(),
            mode="lines+markers",
            name="Tahmin",
            line={"color": "#f97316", "width": 3},
        )
    )
    figure.update_layout(
        title="Gerçekleşen ve Tahmini Aylık Talep",
        xaxis_title="Ay",
        yaxis_title="Talep",
        hovermode="x unified",
        template="plotly_white",
    )
    return figure


def build_stock_comparison_chart(stock_plan):
    """Mevcut stok, güvenlik stoğu ve yeniden sipariş noktasını karşılaştırır."""
    figure = go.Figure()
    figure.add_trace(
        go.Bar(
            x=["Mevcut + bekleyen stok", "Güvenlik stoğu", "Yeniden sipariş noktası"],
            y=[
                stock_plan["available_inventory"],
                stock_plan["safety_stock"],
                stock_plan["reorder_point"],
            ],
            marker_color=["#2563eb", "#0d9488", "#f97316"],
            text=[
                f"{stock_plan['available_inventory']:,.2f}",
                f"{stock_plan['safety_stock']:,.2f}",
                f"{stock_plan['reorder_point']:,.2f}",
            ],
            textposition="auto",
        )
    )
    figure.update_layout(
        title="Stok Seviyeleri Karşılaştırması",
        yaxis_title="Birim",
        template="plotly_white",
        showlegend=False,
    )
    return figure


def build_inventory_projection_chart(stock_plan, future_forecast):
    """Tahmini stok seviyesinin gelecekteki değişimini çizdirir."""
    projected = []
    available = stock_plan["available_inventory"]
    for forecast_value in future_forecast:
        available -= max(0.0, float(forecast_value))
        projected.append(available)

    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=future_forecast.index,
            y=projected,
            mode="lines+markers",
            name="Tahmini stok",
            line={"color": "#2563eb", "width": 3},
        )
    )
    figure.add_hline(
        y=stock_plan["available_inventory"],
        line_dash="longdash",
        line_color="#2563eb",
        annotation_text="Mevcut + bekleyen stok",
    )
    figure.add_hline(
        y=stock_plan["reorder_point"],
        line_dash="dash",
        line_color="#f97316",
        annotation_text="Yeniden sipariş noktası",
    )
    figure.add_hline(
        y=stock_plan["safety_stock"],
        line_dash="dot",
        line_color="#0d9488",
        annotation_text="Güvenlik stoğu",
    )
    figure.add_hline(
        y=0,
        line_color="#dc2626",
        annotation_text="Stok tükenme sınırı",
    )
    figure.update_layout(
        title="Zaman İçinde Tahmini Stok Seviyesi",
        xaxis_title="Ay",
        yaxis_title="Stok",
        hovermode="x unified",
        template="plotly_white",
    )
    return figure


def build_order_quantity_chart(stock_plan):
    """Gerekli sipariş miktarı ile EOQ karşılaştırmasını çizdirir."""
    figure = go.Figure(
        data=[
            go.Bar(
                x=["Gerekli sipariş", "EOQ"],
                y=[stock_plan["order_quantity"], stock_plan["eoq"]],
                marker_color=["#2563eb", "#0d9488"],
                text=[
                    f"{stock_plan['order_quantity']:,.2f}",
                    f"{stock_plan['eoq']:,.2f}",
                ],
                textposition="auto",
            )
        ]
    )
    figure.update_layout(
        title="Önerilen Sipariş ve Ekonomik Sipariş Miktarı",
        yaxis_title="Birim",
        template="plotly_white",
        showlegend=False,
    )
    return figure


def calculate_stock_values(
    current_stock,
    lead_time,
    service_level,
    monthly_series,
    forecast_3_month,
):
    """Eski çağrılar için stok hesaplamasını yeni motorla uyumlu sağlar."""
    plan = calculate_stock_plan(
        current_stock=current_stock,
        lead_time=lead_time,
        service_level=service_level,
        monthly_series=monthly_series,
        forecast_3_month=forecast_3_month,
    )
    if plan is None:
        return None
    return {
        "demand_std": plan["demand_std"],
        "z_score": plan["z_score"],
        "safety_stock": plan["safety_stock"],
        "reorder_point": plan["reorder_point"],
        "order_quantity": plan["order_quantity"],
    }


def calculate_stock_plan(
    current_stock,
    lead_time,
    service_level,
    monthly_series,
    forecast_3_month,
    pending_orders=0.0,
    order_cost=500.0,
    holding_cost_per_unit_per_month=2.0,
    future_forecast=None,
):
    """Talep, tedarik süresi ve servis seviyesine göre stok planı üretir."""
    if len(monthly_series) < 2:
        return None

    numeric_inputs = {
        "Mevcut stok": current_stock,
        "Tedarik süresi": lead_time,
        "Servis seviyesi": service_level,
        "Bekleyen sipariş": pending_orders,
        "Sipariş maliyeti": order_cost,
        "Elde bulundurma maliyeti": holding_cost_per_unit_per_month,
        "3 aylık tahmin": forecast_3_month,
    }
    for label, value in numeric_inputs.items():
        if not np.isfinite(value):
            raise ValueError(f"{label} geçerli bir sayı olmalı.")

    if current_stock < 0:
        raise ValueError("Mevcut stok negatif olamaz.")
    if pending_orders < 0:
        raise ValueError("Bekleyen sipariş negatif olamaz.")
    if lead_time <= 0:
        raise ValueError("Tedarik süresi sıfırdan büyük olmalı.")
    if not 50 <= service_level <= 99.9:
        raise ValueError("Servis seviyesi %50 ile %99.9 arasında olmalı.")
    if order_cost <= 0:
        raise ValueError("Sipariş maliyeti sıfırdan büyük olmalı.")
    if holding_cost_per_unit_per_month <= 0:
        raise ValueError("Elde bulundurma maliyeti sıfırdan büyük olmalı.")
    if forecast_3_month < 0:
        raise ValueError("3 aylık tahmin negatif olamaz.")

    demand_values = np.asarray(monthly_series, dtype=float)
    if not np.all(np.isfinite(demand_values)):
        raise ValueError("Aylık talep serisi sonlu sayılar içermeli.")

    demand_std = float(np.std(demand_values, ddof=1))
    average_demand = float(np.mean(demand_values))
    if not np.isfinite(demand_std) or not np.isfinite(average_demand):
        return None

    warnings_list = []
    if np.any(demand_values < 0):
        warnings_list.append(
            "Seride negatif talep bulundu; stok formülleri ham aylık talep "
            "ortalaması ve standart sapmasını kullanır."
        )

    z_score = NormalDist().inv_cdf(service_level / 100)
    lead_time_demand = max(0.0, average_demand * lead_time)
    lead_time_demand_std = demand_std * np.sqrt(lead_time)
    safety_stock = z_score * lead_time_demand_std
    reorder_point = lead_time_demand + safety_stock
    available_inventory = current_stock + pending_orders
    target_stock = max(reorder_point, forecast_3_month + safety_stock)
    shortage = max(0.0, target_stock - available_inventory)
    surplus = max(0.0, available_inventory - target_stock)
    order_quantity = shortage

    if demand_std == 0:
        stockout_risk = (
            100.0 if available_inventory < lead_time_demand else 0.0
        )
    else:
        lead_time_distribution = NormalDist(
            mu=lead_time_demand,
            sigma=lead_time_demand_std,
        )
        stockout_risk = (
            1 - lead_time_distribution.cdf(available_inventory)
        ) * 100
    stockout_risk = float(np.clip(stockout_risk, 0.0, 100.0))

    if average_demand > 0:
        inventory_days = available_inventory / average_demand * 30
        days_to_reorder = max(
            0.0,
            (available_inventory - reorder_point) / average_demand * 30,
        )
        lead_time_shortage = max(
            0.0,
            lead_time_demand - available_inventory,
        )
    else:
        inventory_days = None
        days_to_reorder = None
        lead_time_shortage = lead_time_demand

    annual_demand = max(0.0, average_demand * 12)
    annual_holding_cost = holding_cost_per_unit_per_month * 12
    eoq = (
        np.sqrt(
            (2 * annual_demand * order_cost)
            / annual_holding_cost
        )
        if annual_demand > 0
        else 0.0
    )
    eoq = float(eoq)
    eoq_rounded_order = (
        float(np.ceil(order_quantity / eoq) * eoq)
        if order_quantity > 0 and eoq > 0
        else 0.0
    )

    if available_inventory > target_stock:
        status = "Aşırı stok mevcut"
        status_message = (
            "Mevcut ve bekleyen stok, hedef stok seviyesini aşıyor."
        )
    elif available_inventory >= target_stock:
        status = "Sipariş gerekmiyor"
        status_message = (
            "Kullanılabilir stok hedef stok seviyesini karşılıyor."
        )
    elif available_inventory <= lead_time_demand:
        status = "Acil sipariş gerekli"
        status_message = (
            "Kullanılabilir stok, tedarik süresi talebini karşılamıyor."
        )
    elif available_inventory < reorder_point:
        status = "Stok kritik seviyede"
        status_message = (
            "Kullanılabilir stok yeniden sipariş noktasının altında."
        )
    else:
        status = "Stok yeterli"
        status_message = (
            "Kullanılabilir stok yeniden sipariş noktasının üzerinde."
        )

    projected_inventory = []
    if future_forecast is not None:
        projected = available_inventory
        for forecast_value in np.asarray(future_forecast, dtype=float):
            projected -= max(0.0, float(forecast_value))
            projected_inventory.append(projected)

    return {
        "average_demand": average_demand,
        "demand_std": demand_std,
        "z_score": z_score,
        "lead_time_demand": lead_time_demand,
        "lead_time_demand_std": lead_time_demand_std,
        "safety_stock": safety_stock,
        "reorder_point": reorder_point,
        "available_inventory": available_inventory,
        "target_stock": target_stock,
        "shortage": shortage,
        "surplus": surplus,
        "order_quantity": order_quantity,
        "stockout_risk": stockout_risk,
        "inventory_days": inventory_days,
        "days_to_reorder": days_to_reorder,
        "lead_time_shortage": lead_time_shortage,
        "eoq": eoq,
        "eoq_rounded_order": eoq_rounded_order,
        "status": status,
        "status_message": status_message,
        "projected_inventory": projected_inventory,
        "warnings": warnings_list,
    }


def main():
    st.set_page_config(
        page_title="Talep Tahmini ve Stok Karar Sistemi",
        page_icon="📦",
        layout="wide",
    )

    st.title("Yapay Zekâ Destekli Talep Tahmini ve Stok Karar Sistemi")
    st.caption(
        "Historical Product Demand veri seti ile aylık talep tahmini ve stok kararları"
    )

    data = load_data()
    quality = get_data_quality(data)
    model_data = data.dropna(subset=["Date", "Order_Demand"])

    st.sidebar.header("Seçimler")
    warehouse_list = sorted(model_data["Warehouse"].dropna().unique())
    if (
        "selected_warehouse" not in st.session_state
        or st.session_state["selected_warehouse"] not in warehouse_list
    ):
        st.session_state["selected_warehouse"] = warehouse_list[0]
    selected_warehouse = st.sidebar.selectbox(
        "Depo",
        warehouse_list,
        key="selected_warehouse",
    )

    warehouse_products = sorted(
        model_data.loc[
            model_data["Warehouse"] == selected_warehouse,
            "Product_Code",
        ].dropna().unique()
    )
    if (
        "selected_product" not in st.session_state
        or st.session_state["selected_product"] not in warehouse_products
    ):
        st.session_state["selected_product"] = warehouse_products[0]
    selected_product = st.sidebar.selectbox(
        "Ürün",
        warehouse_products,
        key="selected_product",
    )

    model_choice = st.sidebar.selectbox(
        "Tahmin modeli",
        ["Önerilen model", "Holt-Winters", "SARIMA", "Random Forest"],
        key="model_choice",
    )

    st.sidebar.subheader("Stok girdileri")
    current_stock = st.sidebar.number_input(
        "Mevcut stok",
        min_value=0.0,
        value=0.0,
        step=100.0,
        key="current_stock",
        help=(
            "Mevcut stok arttıkça önerilen sipariş miktarı azalır. "
            "Emniyet stoğu ve yeniden sipariş noktası değişmez."
        ),
    )
    lead_time = st.sidebar.number_input(
        "Tedarik süresi (ay)",
        min_value=0.25,
        max_value=24.0,
        value=1.0,
        step=0.25,
        key="lead_time",
        help=(
            "Tedarik süresi arttıkça emniyet stoğu ve yeniden sipariş "
            "noktası artar; sipariş miktarı da güvenlik stoğu üzerinden değişebilir."
        ),
    )
    service_level = st.sidebar.slider(
        "Servis seviyesi (%)",
        min_value=50.0,
        max_value=99.9,
        value=95.0,
        step=0.1,
        key="service_level",
        help=(
            "Servis seviyesi arttıkça z değeri ve emniyet stoğu artar; "
            "yeniden sipariş noktası ve sipariş miktarı da değişebilir."
        ),
    )
    pending_orders = st.sidebar.number_input(
        "Bekleyen sipariş",
        min_value=0.0,
        value=0.0,
        step=100.0,
        key="pending_orders",
        help=(
            "Tedarik sürecinde bekleyen sipariş miktarı kullanılabilir "
            "stok hesabına eklenir."
        ),
    )

    with st.sidebar.expander("EOQ maliyet varsayımları"):
        order_cost = st.number_input(
            "Sipariş maliyeti (bir sipariş)",
            min_value=0.01,
            value=500.0,
            step=50.0,
            key="order_cost",
            help="Veri setinde gerçek sipariş maliyeti bulunmadığı için varsayımsal değer.",
        )
        holding_cost = st.number_input(
            "Elde bulundurma maliyeti (birim/ay)",
            min_value=0.01,
            value=2.0,
            step=0.5,
            key="holding_cost",
            help="Veri setinde gerçek maliyet bulunmadığı için varsayımsal değer.",
        )
        st.caption(
            "EOQ yalnızca bu varsayımsal maliyet girdileriyle hesaplanır."
        )

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Satır sayısı", f"{len(data):,}")
    col2.metric("Depo sayısı", data["Warehouse"].nunique())
    col3.metric("Ürün sayısı", data["Product_Code"].nunique())
    col4.metric("Kategori sayısı", data["Product_Category"].nunique())

    with st.expander("Veri kalitesi raporu"):
        st.write(
            {
                "Eksik tarih": quality["missing_date"],
                "Eksik talep": quality["missing_demand"],
                "Tekrarlanan kayıt": quality["duplicates"],
                "Parantezli talep": quality["parenthesized"],
                "Sıfır talep": quality["zero_demand"],
                "Negatif talep": quality["negative_demand"],
            }
        )
        st.caption(
            "Parantezli değerler veri setindeki işaretli miktar biçimi olarak "
            "negatif sayıya çevrilir. Satış veya iade olarak adlandırılmaz."
        )

    monthly = get_monthly_series(
        model_data,
        selected_warehouse,
        selected_product,
    )

    if monthly.empty:
        st.warning("Seçilen depo ve ürün için modelleme verisi bulunamadı.")
        return

    st.subheader("Seçilen ürünün aylık talep serisi")
    st.write(
        f"Depo: **{selected_warehouse}** | Ürün: **{selected_product}** "
        f"| Dönem: **{monthly.index.min():%Y-%m} - {monthly.index.max():%Y-%m}**"
    )
    st.write(
        f"Aylık gözlem sayısı: **{len(monthly)}** | "
        f"Sıfır talep ayı: **{int((monthly == 0).sum())}**"
    )

    if len(monthly) < 30:
        st.warning(
            "Bu seçimde 30 aylık gözlem yok. Model çalıştırılmadı; "
            "başka bir depo veya ürün seçin."
        )
        return

    with st.spinner("Üç model eğitiliyor ve test dönemi üzerinde karşılaştırılıyor..."):
        model_results = run_models(monthly)

    best = find_best_model(model_results)
    performance_table = build_performance_table(model_results)
    st.subheader("Model Performans Karşılaştırması")
    st.dataframe(performance_table, width="stretch", hide_index=True)

    if best is None:
        st.error("Hiçbir model geçerli test sonucu üretemedi.")
        for result in model_results.values():
            if result.get("error"):
                st.caption(f"{result['name']}: {result['error']}")
        return

    st.success(f"Önerilen Model: **{best['name']}** (en düşük RMSE)")

    if model_choice == "Önerilen model":
        selected_result = best
    else:
        selected_result = model_results[model_choice]

    if selected_result.get("status") != "Çalıştı":
        st.warning(
            f"{selected_result['name']} bu veri için çalışmadı: "
            f"{selected_result.get('error', 'Yetersiz veri')}"
        )
        return

    future_raw = selected_result["future"]
    future_decision = future_raw.clip(lower=0)
    future_table = pd.DataFrame(
        {
            "Ay": future_decision.index.strftime("%Y-%m"),
            "Ham tahmin": future_raw.to_numpy(),
            "Stok kararında kullanılan": future_decision.to_numpy(),
        }
    )

    st.subheader("Geçmiş 3 Ayın Gerçekleşen Talebi")
    history_table = pd.DataFrame(
        {
            "Ay": monthly.tail(3).index.strftime("%Y-%m"),
            "Talep": monthly.tail(3).to_numpy(),
        }
    )
    st.dataframe(history_table, width="stretch", hide_index=True)

    st.subheader("Gelecek 3 Ayın Tahmini Talebi")
    st.dataframe(future_table, width="stretch", hide_index=True)
    st.plotly_chart(
        build_forecast_chart(monthly.tail(24), future_raw),
        width="stretch",
    )

    forecast_3_month = float(future_decision.sum())
    st.metric(
        "Tahmini toplam 3 aylık talep",
        f"{forecast_3_month:,.2f}",
    )

    current_scenario = {
        "current_stock": current_stock,
        "lead_time": lead_time,
        "service_level": service_level,
        "pending_orders": pending_orders,
        "order_cost": order_cost,
        "holding_cost": holding_cost,
    }
    scenario_context = (
        selected_warehouse,
        selected_product,
        selected_result["name"],
        round(forecast_3_month, 6),
    )
    last_scenario = st.session_state.get("last_stock_scenario")
    last_context = st.session_state.get("last_stock_context")

    if last_context != scenario_context:
        previous_scenario = None
    elif last_scenario != current_scenario:
        previous_scenario = last_scenario
    else:
        previous_scenario = st.session_state.get("previous_stock_scenario")

    st.session_state["previous_stock_scenario"] = previous_scenario
    st.session_state["last_stock_scenario"] = current_scenario
    st.session_state["last_stock_context"] = scenario_context

    try:
        stock_plan = calculate_stock_plan(
            current_stock=current_stock,
            lead_time=lead_time,
            service_level=service_level,
            monthly_series=monthly,
            forecast_3_month=forecast_3_month,
            pending_orders=pending_orders,
            order_cost=order_cost,
            holding_cost_per_unit_per_month=holding_cost,
            future_forecast=future_decision,
        )
    except ValueError as exc:
        st.error(str(exc))
        return

    if stock_plan is None:
        st.warning(
            "Talep değişkenliği hesaplanamadı. Emniyet stoğu ve "
            "yeniden sipariş noktası gösterilemiyor."
        )
    else:
        st.subheader("Dinamik stok kararları")
        if stock_plan["status"] == "Acil sipariş gerekli":
            st.error(
                f"**{stock_plan['status']}** — "
                f"{stock_plan['status_message']}"
            )
        elif stock_plan["status"] in {
            "Stok kritik seviyede",
            "Aşırı stok mevcut",
        }:
            st.warning(
                f"**{stock_plan['status']}** — "
                f"{stock_plan['status_message']}"
            )
        else:
            st.success(
                f"**{stock_plan['status']}** — "
                f"{stock_plan['status_message']}"
            )

        kpi_row1 = st.columns(4)
        kpi_row1[0].metric(
            "Tahmin Edilen Aylık Talep",
            f"{forecast_3_month / 3:,.2f}",
        )
        kpi_row1[1].metric(
            "Mevcut Stok",
            f"{current_stock:,.2f}",
        )
        kpi_row1[2].metric(
            "Güvenlik Stoğu",
            f"{stock_plan['safety_stock']:,.2f}",
        )
        kpi_row1[3].metric(
            "Yeniden Sipariş Noktası",
            f"{stock_plan['reorder_point']:,.2f}",
        )

        kpi_row2 = st.columns(4)
        kpi_row2[0].metric(
            "Önerilen Sipariş Miktarı",
            f"{stock_plan['order_quantity']:,.2f}",
        )
        kpi_row2[1].metric(
            "Stok Karşılama Süresi",
            (
                "N/A"
                if stock_plan["inventory_days"] is None
                else f"{stock_plan['inventory_days']:,.1f} gün"
            ),
        )
        kpi_row2[2].metric(
            "Stok Tükenme Riski",
            f"{stock_plan['stockout_risk']:,.1f}%",
        )
        kpi_row2[3].metric(
            "Stok Durumu",
            stock_plan["status"],
        )

        detail_row = st.columns(4)
        detail_row[0].metric(
            "Tedarik Süresi Talebi",
            f"{stock_plan['lead_time_demand']:,.2f}",
        )
        detail_row[1].metric(
            "Tedarik Süresi Açığı",
            f"{stock_plan['lead_time_shortage']:,.2f}",
        )
        detail_row[2].metric(
            "Stok Fazlası",
            f"{stock_plan['surplus']:,.2f}",
        )
        detail_row[3].metric(
            "Hedef Stok",
            f"{stock_plan['target_stock']:,.2f}",
        )

        order_time = (
            "Hemen sipariş ver"
            if stock_plan["days_to_reorder"] == 0
            else (
                f"{stock_plan['days_to_reorder']:,.1f} gün sonra"
                if stock_plan["days_to_reorder"] is not None
                else "N/A"
            )
        )
        st.caption(
            f"Bekleyen sipariş: **{pending_orders:,.2f}** | "
            f"Kullanılabilir stok: **{stock_plan['available_inventory']:,.2f}** | "
            f"Önerilen sipariş zamanı: **{order_time}**"
        )

        chart_col1, chart_col2 = st.columns(2)
        with chart_col1:
            st.plotly_chart(
                build_stock_comparison_chart(stock_plan),
                width="stretch",
            )
        with chart_col2:
            st.plotly_chart(
                build_inventory_projection_chart(
                    stock_plan,
                    future_decision,
                ),
                width="stretch",
            )

        order_chart_col1, order_chart_col2 = st.columns([2, 1])
        with order_chart_col1:
            st.plotly_chart(
                build_order_quantity_chart(stock_plan),
                width="stretch",
            )
        with order_chart_col2:
            st.metric("EOQ", f"{stock_plan['eoq']:,.2f}")
            st.metric(
                "EOQ'ya Yuvarlanmış Sipariş",
                f"{stock_plan['eoq_rounded_order']:,.2f}",
            )
            st.caption(
                "EOQ, varsayımsal sipariş ve elde bulundurma maliyetleriyle "
                "hesaplanır."
            )

        with st.expander("Kullanılan stok formülleri"):
            st.write(
                f"Talep standart sapması (σ): **{stock_plan['demand_std']:,.2f}**"
            )
            st.write(
                f"Servis seviyesi için z değeri: **{stock_plan['z_score']:,.2f}**"
            )
            st.latex(
                r"\text{Emniyet stoğu} = z \times \sigma \times \sqrt{\text{tedarik süresi}}"
            )
            st.latex(
                r"\text{Yeniden sipariş noktası} = "
                r"\text{ortalama aylık talep} \times \text{tedarik süresi}"
                r" + \text{emniyet stoğu}"
            )
            st.latex(
                r"\text{Önerilen sipariş miktarı} = "
                r"\max(0,\text{Hedef stok} - "
                r"( \text{mevcut stok} + \text{bekleyen sipariş} ))"
            )
            st.latex(
                r"\text{EOQ} = "
                r"\sqrt{\frac{2 \times \text{yıllık talep} "
                r"\times \text{sipariş maliyeti}}"
                r"{\text{yıllık elde bulundurma maliyeti}}}"
            )

        if stock_plan["warnings"]:
            for warning in stock_plan["warnings"]:
                st.warning(warning)

        st.subheader("Senaryo karşılaştırması")
        if previous_scenario is not None:
            previous_plan = calculate_stock_plan(
                current_stock=previous_scenario["current_stock"],
                lead_time=previous_scenario["lead_time"],
                service_level=previous_scenario["service_level"],
                monthly_series=monthly,
                forecast_3_month=forecast_3_month,
                pending_orders=previous_scenario["pending_orders"],
                order_cost=previous_scenario["order_cost"],
                holding_cost_per_unit_per_month=previous_scenario[
                    "holding_cost"
                ],
                future_forecast=future_decision,
            )
            st.dataframe(
                build_scenario_comparison_table(previous_plan, stock_plan),
                width="stretch",
                hide_index=True,
            )
            previous_values = pd.DataFrame(
                [
                    {
                        "Senaryo": "Önceki",
                        **previous_scenario,
                    },
                    {
                        "Senaryo": "Yeni",
                        **current_scenario,
                    },
                ]
            )
            st.dataframe(
                previous_values,
                width="stretch",
                hide_index=True,
            )
        else:
            st.info(
                "Bir stok girdisini değiştirdiğinizde önceki senaryo burada "
                "otomatik olarak karşılaştırılır."
            )

    with st.expander("Negatif tahminlerin ele alınması"):
        st.write(
            "Model negatif tahmin üretebilir. Bu durumda stok kararı için "
            "tahmin 0 ile sınırlanır. Ham tahmin tablodaki ayrı sütunda "
            "korunur; stok kararında negatif talep kullanılmaz."
        )


if __name__ == "__main__":
    main()
