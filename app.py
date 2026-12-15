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


def calculate_stock_values(
    current_stock,
    lead_time,
    service_level,
    monthly_series,
    forecast_3_month,
):
    """Emniyet stoğu, yeniden sipariş noktası ve sipariş miktarını hesaplar."""
    if len(monthly_series) < 2:
        return None

    demand_std = float(monthly_series.std(ddof=1))
    if np.isnan(demand_std):
        return None

    z_score = NormalDist().inv_cdf(service_level / 100)
    safety_stock = z_score * demand_std * np.sqrt(lead_time)
    average_demand = float(monthly_series.mean())
    reorder_point = average_demand * lead_time + safety_stock
    order_quantity = max(0, forecast_3_month + safety_stock - current_stock)

    return {
        "demand_std": demand_std,
        "z_score": z_score,
        "safety_stock": safety_stock,
        "reorder_point": reorder_point,
        "order_quantity": order_quantity,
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
    selected_warehouse = st.sidebar.selectbox("Depo", warehouse_list)

    warehouse_products = sorted(
        model_data.loc[
            model_data["Warehouse"] == selected_warehouse,
            "Product_Code",
        ].dropna().unique()
    )
    selected_product = st.sidebar.selectbox("Ürün", warehouse_products)

    model_choice = st.sidebar.selectbox(
        "Tahmin modeli",
        ["Önerilen model", "Holt-Winters", "SARIMA", "Random Forest"],
    )

    st.sidebar.subheader("Stok girdileri")
    current_stock = st.sidebar.number_input(
        "Mevcut stok",
        min_value=0.0,
        value=0.0,
        step=100.0,
    )
    lead_time = st.sidebar.number_input(
        "Tedarik süresi (ay)",
        min_value=0.25,
        max_value=24.0,
        value=1.0,
        step=0.25,
    )
    service_level = st.sidebar.slider(
        "Servis seviyesi (%)",
        min_value=50.0,
        max_value=99.9,
        value=95.0,
        step=0.1,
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

    stock_values = calculate_stock_values(
        current_stock,
        lead_time,
        service_level,
        monthly,
        forecast_3_month,
    )

    if stock_values is None:
        st.warning(
            "Talep değişkenliği hesaplanamadı. Emniyet stoğu ve "
            "yeniden sipariş noktası gösterilemiyor."
        )
    else:
        stock_col1, stock_col2, stock_col3 = st.columns(3)
        stock_col1.metric(
            "Emniyet stoğu",
            f"{stock_values['safety_stock']:,.2f}",
        )
        stock_col2.metric(
            "Yeniden sipariş noktası",
            f"{stock_values['reorder_point']:,.2f}",
        )
        stock_col3.metric(
            "Önerilen sipariş miktarı",
            f"{stock_values['order_quantity']:,.2f}",
        )

        with st.expander("Kullanılan stok formülleri"):
            st.write(
                f"Talep standart sapması (σ): **{stock_values['demand_std']:,.2f}**"
            )
            st.write(
                f"Servis seviyesi için z değeri: **{stock_values['z_score']:,.2f}**"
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
                r"\max(0,\text{3 aylık tahmin} + \text{emniyet stoğu}"
                r" - \text{mevcut stok})"
            )

    with st.expander("Negatif tahminlerin ele alınması"):
        st.write(
            "Model negatif tahmin üretebilir. Bu durumda stok kararı için "
            "tahmin 0 ile sınırlanır. Ham tahmin tablodaki ayrı sütunda "
            "korunur; stok kararında negatif talep kullanılmaz."
        )


if __name__ == "__main__":
    main()
