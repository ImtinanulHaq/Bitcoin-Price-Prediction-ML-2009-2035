import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler, PowerTransformer, PolynomialFeatures
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import seaborn as sns
import statsmodels.api as sm

def main(file_path):
    # Load dataset
    df = pd.read_csv(file_path)

    # Combine Year & Month into datetime
    df['Date'] = pd.to_datetime(dict(year=df['Year'], month=df['Month'], day=1))
    df = df.sort_values('Date').reset_index(drop=True)

    # Remove prices less than 1 USD
    df = df[df['Closing Price (USD)'] >= 1].reset_index(drop=True)

    # Target & features
    target_col = 'Closing Price (USD)'
    numeric_cols = ['Year', 'Month']

    # Outlier handling
    Q1 = df[numeric_cols + [target_col]].quantile(0.25)
    Q3 = df[numeric_cols + [target_col]].quantile(0.75)
    IQR = Q3 - Q1
    mask = ~((df[numeric_cols + [target_col]] < (Q1 - 1.5 * IQR)) |
             (df[numeric_cols + [target_col]] > (Q3 + 1.5 * IQR))).any(axis=1)
    df = df[mask].reset_index(drop=True)

    X = df[numeric_cols]
    y = df[target_col]

    # Target transformation
    pt_yj = PowerTransformer(method='yeo-johnson')
    y_trans = pt_yj.fit_transform(y.values.reshape(-1, 1)).ravel()
    best_target_transform = 'yeo-johnson'

    # Preprocessing pipeline
    preprocessor = ColumnTransformer([
        ('scaler', StandardScaler(), X.columns),
        ('minmax', MinMaxScaler(), X.columns)
    ], remainder='drop')

    # Model pipeline (Quadratic Regression)
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('poly', PolynomialFeatures(degree=2)),
        ('model', LinearRegression())
    ])

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_trans, test_size=0.2, random_state=42
    )

    # Train model
    pipeline.fit(X_train, y_train)

    # Predictions on test set
    y_pred = pipeline.predict(X_test)

    # Metrics
    print(f"R² Score: {r2_score(y_test, y_pred) * 100:.3f}%")
    print(f"MAE: {mean_absolute_error(y_test, y_pred):.3f}")
    print(f"RMSE: {np.sqrt(mean_squared_error(y_test, y_pred)):.3f}")
    print(f"Transformation Used: {best_target_transform}")
    print(f"Final Dataset Size: {df.shape[0]} rows")
    r2_adjusted = 1 - ((1 - r2_score(y_test, y_pred)) * (33 - 1) / (33 - 1 - 2))
    print("R2 Adjusted Error",r2_adjusted)
    # Inverse transform
    def inverse_transform(y_val):
        return pt_yj.inverse_transform(y_val.reshape(-1, 1)).ravel()

    # Predictions for whole dataset
    y_full_pred_inv = inverse_transform(pipeline.predict(X))

    # Future data until Dec 2035
    last_date = df['Date'].max()
    future_dates = pd.date_range(start=last_date + pd.DateOffset(months=1),
                                 end="2035-12-01", freq='MS')
    future_df = pd.DataFrame({
        'Year': future_dates.year,
        'Month': future_dates.month,
        'Date': future_dates
    })

    # Future predictions (actual USD prices)
    future_pred_inv = inverse_transform(pipeline.predict(future_df[['Year', 'Month']]))
    future_pred_inv = np.round(future_pred_inv, 2)  # Round to cents

    # Dataframes for plotting
    pred_df = pd.DataFrame({
        'Date': df['Date'],
        'Actual Price': df[target_col],
        'Predicted Price': y_full_pred_inv
    })

    future_plot_df = pd.DataFrame({
        'Date': future_df['Date'],
        'Future Price': future_pred_inv
    })

    # ---------------- Plot 1: QQ Plot ----------------
    residuals = y_test - y_pred
    sm.qqplot(residuals, line='45', fit=True)
    plt.title("QQ Plot of Residuals")
    plt.grid(True)
    plt.show()

    # ---------------- Plot 2: Actual vs Predicted up to 2025 ----------------
    plt.figure(figsize=(12, 6))
    sns.lineplot(x="Date", y="Actual Price", data=pred_df, label="Actual Price", color="blue", marker="o")
    sns.lineplot(x="Date", y="Predicted Price", data=pred_df, label="Predicted Price", color="orange", marker="o")
    plt.title("Bitcoin Price Prediction (Historical Data up to 2025)", fontsize=14)
    plt.xlabel("Year")
    plt.ylabel("Closing Price (USD)")
    plt.grid(True)
    plt.legend()
    plt.show()

    # ---------------- Plot 3: Future Predictions 2026–2035 ----------------
    plt.figure(figsize=(12, 6))
    sns.lineplot(x="Date", y="Future Price", data=future_plot_df, label="Future Prediction", color="red", markers="o")

    plt.title("Bitcoin Price Forecast (2026–2035)", fontsize=14)
    plt.xlabel("Year")
    plt.ylabel("Closing Price (USD)")

    # Format y-axis as USD with commas and no decimals
    formatter = mtick.StrMethodFormatter('${x:,.0f}')
    plt.gca().yaxis.set_major_formatter(formatter)

    plt.grid(True)
    plt.legend()
    plt.show()


if __name__ == "__main__":
    main("bitcoin_prices_2009_2025.csv")
