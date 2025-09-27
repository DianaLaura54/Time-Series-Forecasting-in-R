# Time Series Forecasting in R
# A comprehensive project for time series analysis and forecasting


library(forecast)
library(tseries)
library(ggplot2)
library(dplyr)
library(lubridate)
library(xts)
# library(prophet)  # Uncomment if using Facebook Prophet

# Set working directory and create project structure
# setwd("your/project/path")
# dir.create("data", showWarnings = FALSE)
# dir.create("plots", showWarnings = FALSE)
# dir.create("models", showWarnings = FALSE)

# ================================
# 1. DATA PREPARATION
# ================================

set.seed(123)
dates <- seq(as.Date("2020-01-01"), as.Date("2023-12-31"), by = "month")
trend <- 1:length(dates) * 2
seasonal <- 10 * sin(2 * pi * (1:length(dates)) / 12)
noise <- rnorm(length(dates), 0, 5)
values <- 100 + trend + seasonal + noise

# create time series object
ts_data <- ts(values, start = c(2020, 1), frequency = 12)


print("Data Summary:")
print(summary(ts_data))

# ================================
# 2. EXPLORATORY DATA ANALYSIS
# ================================


plot_ts <- function(ts_obj, title = "Time Series Plot") {
  autoplot(ts_obj) +
    ggtitle(title) +
    xlab("Time") +
    ylab("Value") +
    theme_minimal()
}

print("Creating time series visualization...")
ts_plot <- plot_ts(ts_data, "Original Time Series")
print(ts_plot)

# decomposition
decomp <- decompose(ts_data)
plot(decomp)

# check for stationarity
print("\n=== Stationarity Tests ===")

#non-stationary
adf_test <- adf.test(ts_data)
print(paste("ADF Test p-value:", round(adf_test$p.value, 4)))

#stationary
kpss_test <- kpss.test(ts_data)
print(paste("KPSS Test p-value:", round(kpss_test$p.value, 4)))

# ACF and PACF plots
par(mfrow = c(2, 1))
acf(ts_data, main = "Autocorrelation Function")
pacf(ts_data, main = "Partial Autocorrelation Function")
par(mfrow = c(1, 1))

# ================================
# 3. DATA PREPROCESSING
# ================================


if (adf_test$p.value > 0.05) {
  print("Series is not stationary. Applying differencing...")
  ts_diff <- diff(ts_data)
  
  
  adf_test_diff <- adf.test(ts_diff, alternative = "stationary")
  print(paste("Differenced series ADF p-value:", round(adf_test_diff$p.value, 4)))
  
  
  ts_model_data <- ts_diff
} else {
  print("Series is stationary.")
  ts_model_data <- ts_data
}

# ================================
# 4. TRAIN-TEST SPLIT
# ================================


train_size <- round(0.8 * length(ts_data))
ts_train <- window(ts_data, end = time(ts_data)[train_size])
ts_test <- window(ts_data, start = time(ts_data)[train_size + 1])

print(paste("Training set size:", length(ts_train)))
print(paste("Test set size:", length(ts_test)))

# ================================
# 5. FORECASTING MODELS
# ================================


print("\n=== ARIMA Model ===")
arima_model <- auto.arima(ts_train, 
                          seasonal = TRUE,
                          stepwise = FALSE,
                          approximation = FALSE)
print(arima_model)


arima_forecast <- forecast(arima_model, h = length(ts_test))
print("ARIMA forecast completed.")


print("\n=== ETS Model ===")
ets_model <- ets(ts_train)
print(ets_model)

ets_forecast <- forecast(ets_model, h = length(ts_test))
print("ETS forecast completed.")


print("\n=== Seasonal Naive Model ===")
snaive_forecast <- snaive(ts_train, h = length(ts_test))
print("Seasonal Naive forecast completed.")

print("\n=== Simple Moving Average ===")
ma_model <- ma(ts_train, order = 3) 
ma_forecast <- forecast(ma_model, h = length(ts_test))

# ================================
# 6. MODEL EVALUATION
# ================================


calculate_accuracy <- function(actual, predicted, model_name) {
  mae <- mean(abs(actual - predicted), na.rm = TRUE)
  mse <- mean((actual - predicted)^2, na.rm = TRUE)
  rmse <- sqrt(mse)
  mape <- mean(abs((actual - predicted) / actual) * 100, na.rm = TRUE)
  
  return(data.frame(
    Model = model_name,
    MAE = round(mae, 2),
    RMSE = round(rmse, 2),
    MAPE = round(mape, 2)
  ))
}


accuracy_results <- rbind(
  calculate_accuracy(as.numeric(ts_test), as.numeric(arima_forecast$mean), "ARIMA"),
  calculate_accuracy(as.numeric(ts_test), as.numeric(ets_forecast$mean), "ETS"),
  calculate_accuracy(as.numeric(ts_test), as.numeric(snaive_forecast$mean), "Seasonal Naive")
)

print("\n=== Model Accuracy Comparison ===")
print(accuracy_results)


best_model <- accuracy_results[which.min(accuracy_results$RMSE), "Model"]
print(paste("Best model based on RMSE:", best_model))

# ================================
# 7. VISUALIZATION OF RESULTS
# ================================


plot_forecasts <- function() {
  plot(ts_data, main = "Time Series Forecasting Results", 
       ylab = "Value", xlab = "Time", col = "black", lwd = 2)
  
  
  abline(v = time(ts_data)[train_size], col = "red", lty = 2)
  
  
  lines(arima_forecast$mean, col = "blue", lwd = 2)
  lines(ets_forecast$mean, col = "green", lwd = 2)
  lines(snaive_forecast$mean, col = "orange", lwd = 2)
  
 
  if (best_model == "ARIMA") {
    lines(arima_forecast$upper[,2], col = "blue", lty = 3)
    lines(arima_forecast$lower[,2], col = "blue", lty = 3)
  } else if (best_model == "ETS") {
    lines(ets_forecast$upper[,2], col = "green", lty = 3)
    lines(ets_forecast$lower[,2], col = "green", lty = 3)
  }
  
  legend("topleft", 
         legend = c("Actual", "ARIMA", "ETS", "Seasonal Naive", "Train/Test Split"),
         col = c("black", "blue", "green", "orange", "red"),
         lty = c(1, 1, 1, 1, 2),
         lwd = c(2, 2, 2, 2, 1))
}

plot_forecasts()

# ================================
# 8. FUTURE FORECASTING
# ================================


print(paste("\n=== Future Forecasting with", best_model, "==="))

if (best_model == "ARIMA") {
  final_model <- auto.arima(ts_data)
  future_forecast <- forecast(final_model, h = 12)  # 12 periods ahead
} else if (best_model == "ETS") {
  final_model <- ets(ts_data)
  future_forecast <- forecast(final_model, h = 12)
} else {
  future_forecast <- snaive(ts_data, h = 12)
}

print("Future forecast:")
print(future_forecast)


plot(future_forecast, main = paste("Future Forecast using", best_model))

# ================================
# 9. RESIDUAL ANALYSIS
# ================================

print("\n=== Residual Analysis ===")


if (best_model == "ARIMA") {
  residuals_analysis <- residuals(arima_model)
  best_forecast <- arima_forecast
} else if (best_model == "ETS") {
  residuals_analysis <- residuals(ets_model)
  best_forecast <- ets_forecast
} else {
  residuals_analysis <- residuals(snaive_forecast)
  best_forecast <- snaive_forecast
}


par(mfrow = c(2, 2))
plot(residuals_analysis, main = "Residuals")
hist(residuals_analysis, main = "Histogram of Residuals", breaks = 20)
acf(residuals_analysis, main = "ACF of Residuals")
qqnorm(residuals_analysis)
qqline(residuals_analysis)
par(mfrow = c(1, 1))


ljung_box <- Box.test(residuals_analysis, lag = 20, type = "Ljung-Box")
print(paste("Ljung-Box test p-value:", round(ljung_box$p.value, 4)))

# ================================
# 10. SAVE RESULTS
# ================================


print("\n=== Saving Results ===")


write.csv(accuracy_results, "model_accuracy.csv", row.names = FALSE)


forecast_results <- data.frame(
  Date = time(ts_test),
  Actual = as.numeric(ts_test),
  ARIMA = as.numeric(arima_forecast$mean),
  ETS = as.numeric(ets_forecast$mean),
  Seasonal_Naive = as.numeric(snaive_forecast$mean)
)
write.csv(forecast_results, "forecast_results.csv", row.names = FALSE)


future_results <- data.frame(
  Period = 1:length(future_forecast$mean),
  Forecast = as.numeric(future_forecast$mean),
  Lower_CI = as.numeric(future_forecast$lower[,2]),
  Upper_CI = as.numeric(future_forecast$upper[,2])
)
write.csv(future_results, "future_forecast.csv", row.names = FALSE)

print("Analysis complete! Results saved to CSV files.")
print("Check the plots for visual analysis of your forecasting results.")

time_series_cv <- function(ts_data, h = 1, initial = 10) {
  cv_results <- tsCV(ts_data, forecastfunction = auto.arima, h = h, initial = initial)
  return(cv_results)
}

compare_models <- function(ts_train, ts_test) {
  models <- list(
    "ARIMA" = auto.arima(ts_train),
    "ETS" = ets(ts_train),
    "SNAIVE" = snaive
  )
  
  results <- data.frame()
  for (name in names(models)) {
    if (name == "SNAIVE") {
      fcst <- snaive(ts_train, h = length(ts_test))
    } else {
      fcst <- forecast(models[[name]], h = length(ts_test))
    }
    acc <- accuracy(fcst, ts_test)
    results <- rbind(results, data.frame(Model = name, acc[2, c("RMSE", "MAE", "MAPE")]))
  }
  return(results)
}

print("\nTime series forecasting project setup complete!")
print("You can now customize this code with your own data and requirements.")