# US Inflation Forecasting 📈

Time-series forecasting of **monthly US inflation** (year-over-year CPI) with seasonal ARIMA (SARIMA), built to be honest about accuracy.

## What it does
1. Loads a monthly series from CSV - either an inflation rate or a price index such as **CPI-U**, converted to year-over-year % with --yoy
2. **Grid-searches SARIMA orders** and picks the lowest AIC
3. Runs a **rolling one-step backtest** over the last 12 months and compares the error with a **naive baseline** (last value) - a model is only useful if it beats naive
4. Forecasts the next N months with **80% prediction intervals**
5. Saves forecast.csv and a chart (forecast.png)

## Data
Download CPI for All Urban Consumers (series **CPIAUCSL**) from FRED as CSV (Federal Reserve Bank of St. Louis, sourced from the US Bureau of Labor Statistics).

## Run
```bash
pip install -r requirements.txt
python forecast.py CPIAUCSL.csv --date-col observation_date --value-col CPIAUCSL --yoy --horizon 12
```

If your file already contains an inflation rate, drop --yoy and point --value-col at that column.

## Roadmap
- [ ] Exogenous drivers (oil prices, unemployment, Fed funds rate) with SARIMAX
- [ ] Compare with Prophet and gradient-boosted lag models
- [ ] Core vs headline inflation
