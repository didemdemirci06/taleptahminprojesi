# Yapay Zekâ Destekli Talep Tahmini ve Stok Karar Sistemi

Bu proje, Endüstri Mühendisliği Yapay Zekâ dersi için `Historical Product Demand.csv`
veri setini kullanarak depo ve ürün bazında aylık talep tahmini yapar. Üç modelin
performansı aynı test dönemi üzerinde karşılaştırılır ve seçilen modelin 3 aylık
Tahmini stok kararlarına dönüştürülür.

## Klasör yapısı

```text
Demand_Forecasting_Project/
├── data/
│   └── Historical Product Demand.csv
├── notebooks/
│   └── demand_forecasting.ipynb
├── models/
├── app.py
├── requirements.txt
└── README.md
```

## Kurulum

```powershell
cd Demand_Forecasting_Project
python -m pip install -r requirements.txt
```

## Çalıştırma

```powershell
streamlit run app.py
```

Notebook'u açmak için:

```powershell
jupyter notebook notebooks/demand_forecasting.ipynb
```

## Veri seti

Veri seti tek ana veri kaynağıdır. Sütunlar:

- `Product_Code`
- `Warehouse`
- `Product_Category`
- `Date`
- `Order_Demand`

CSV'deki `Order_Demand` değeri metin biçimindedir. Parantezli kayıtlar
veri setindeki muhasebe işaretleme biçimi olarak negatif sayıya çevrilir.
Bu işlem satış veya iade varsayımı yapmaz; yalnızca işaretli miktarı sayısal
hale getirir. Negatif ve sıfır talepler gerekçe olmadan silinmez.

## Veri ön işleme

- Tarihler `datetime` formatına çevrilir.
- Geçersiz tarihler raporlanır.
- Parantezli talep değerleri işaretli sayıya çevrilir.
- Eksik tarih veya talep kayıtları modelleme serisinden ayrıştırılır.
- Seçilen depo ve ürün için aylık toplam hesaplanır.
- Eksik aylar sıfır talep olarak eklenir.
- Tarih sırası korunur.

## Modeller

Üç model aynı eğitim/test ayrımını kullanır:

1. **Holt-Winters**: trend ve mevsimsellik seçenekleri zaman serisi ayrımı
   üzerinde değerlendirilir.
2. **SARIMA**: kompakt `order` ve `seasonal_order` adayları zaman serisi ayrımı
   üzerinde değerlendirilir.
3. **Random Forest**: yıl, ay, lag 1/2/3/6, son 3 ve son 6 ay ortalaması
   özellikleri kullanılır. `TimeSeriesSplit` ile `GridSearchCV` uygulanır.

Test verisi hiperparametre optimizasyonunda kullanılmaz. Model performansı
yalnızca son 6 aylık test dönemiyle ölçülür. MAPE hesaplanırken gerçek değeri
sıfır olan gözlemler dışlanır.

## Stok kararları

Kullanıcı mevcut stok, tedarik süresi ve servis seviyesi girer. Veri setinde
stok, tedarik süresi ve servis seviyesi bulunmadığı için bunlar kullanıcı girdisi
olarak alınır.

Emniyet stoğu:

```text
Emniyet stoğu = z × aylık talep standart sapması × sqrt(tedarik süresi)
```

Yeniden sipariş noktası:

```text
Yeniden sipariş noktası =
ortalama aylık talep × tedarik süresi + emniyet stoğu
```

Önerilen sipariş miktarı:

```text
Önerilen sipariş miktarı =
max(0, 3 aylık tahmin + emniyet stoğu - mevcut stok)
```

Model negatif tahmin üretebiliyorsa ham tahmin korunur; stok kararında negatif
değer 0 ile sınırlanır.

## Sınırlamalar

- Seçilen ürünün aylık veri sayısı 30'dan azsa model çalıştırılmaz.
- Mevsimsel model için 12 aylık periyot ve yeterli geçmiş gerekir.
- Talep değişkenliği hesaplanamıyorsa stok formülleri gösterilmez.
- Bu proje gerçek stok maliyetini veya sipariş maliyetini tahmin etmez.
