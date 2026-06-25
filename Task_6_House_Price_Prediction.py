import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import warnings
warnings.filterwarnings('ignore')

print("=" * 70)
print("TASK 6: HOUSE PRICE PREDICTION - REGRESSION MODEL")
print("=" * 70)

# Step 1: Create/Load House Price Dataset
print("\n[STEP 1] Loading House Price Dataset...")

# Create realistic house price dataset
np.random.seed(42)

n_samples = 400

data = {
    'square_feet': np.random.randint(800, 5000, n_samples),
    'bedrooms': np.random.randint(1, 6, n_samples),
    'bathrooms': np.random.uniform(1, 4, n_samples).round(1),
    'age_years': np.random.randint(0, 80, n_samples),
    'garage_spaces': np.random.randint(0, 4, n_samples),
    'lot_size': np.random.randint(1000, 20000, n_samples),
    'neighborhood_score': np.random.uniform(1, 10, n_samples).round(1),
    'school_distance_miles': np.random.uniform(0.1, 5, n_samples).round(2),
    'has_pool': np.random.randint(0, 2, n_samples),
    'renovation_year': np.random.randint(1940, 2024, n_samples)
}

df = pd.DataFrame(data)

# Create target variable (price) with realistic patterns
prices = []
for idx, row in df.iterrows():
    base_price = 100000
    price = (
        base_price +
        (row['square_feet'] * 150) +
        (row['bedrooms'] * 30000) +
        (row['bathrooms'] * 25000) +
        (row['garage_spaces'] * 15000) +
        (row['neighborhood_score'] * 20000) +
        (row['has_pool'] * 40000) -
        (row['age_years'] * 500) -
        (row['school_distance_miles'] * 5000) +
        (2024 - row['renovation_year']) * 2000
    )
    # Add some randomness
    price += np.random.normal(0, 30000)
    prices.append(max(price, 50000))  # Ensure positive price

df['price'] = prices

print(f"✓ Dataset created: {df.shape[0]} samples, {df.shape[1]} features")
print(f"  Feature names: {list(df.columns)}")

# Step 2: Exploratory Data Analysis
print("\n[STEP 2] Exploratory Data Analysis (EDA)...")

print("\nDataset Overview:")
print(df.head())

print("\n--- Dataset Info ---")
print(df.info())

print("\n--- Statistical Summary ---")
print(df.describe())

print("\n--- Missing Values ---")
print(f"Missing values: {df.isnull().sum().sum()}")

print("\n--- Price Statistics ---")
print(f"Mean Price: ${df['price'].mean():,.2f}")
print(f"Median Price: ${df['price'].median():,.2f}")
print(f"Min Price: ${df['price'].min():,.2f}")
print(f"Max Price: ${df['price'].max():,.2f}")
print(f"Price Std Dev: ${df['price'].std():,.2f}")

# Step 3: Data Visualization
print("\n[STEP 3] Creating Visualizations...")

# 3a: Price distribution
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('House Price Distribution', fontsize=14, fontweight='bold')

axes[0].hist(df['price'], bins=30, color='#3498db', edgecolor='black', alpha=0.7)
axes[0].set_xlabel('Price ($)', fontweight='bold')
axes[0].set_ylabel('Frequency', fontweight='bold')
axes[0].set_title('Price Distribution (Histogram)')
axes[0].grid(True, alpha=0.3, axis='y')
axes[0].ticklabel_format(style='plain', axis='x')

axes[1].boxplot(df['price'], vert=True)
axes[1].set_ylabel('Price ($)', fontweight='bold')
axes[1].set_title('Price Distribution (Box Plot)')
axes[1].grid(True, alpha=0.3, axis='y')
axes[1].ticklabel_format(style='plain', axis='y')

plt.tight_layout()
plt.savefig('/home/claude/price_distribution.png', dpi=300, bbox_inches='tight')
print("✓ Price distribution saved")
plt.close()

# 3b: Feature vs Price relationships
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.suptitle('Feature Relationships with House Price', fontsize=14, fontweight='bold')

scatter_features = ['square_feet', 'bedrooms', 'bathrooms', 'neighborhood_score', 
                   'garage_spaces', 'age_years']

for idx, feature in enumerate(scatter_features):
    ax = axes[idx // 3, idx % 3]
    ax.scatter(df[feature], df['price'], alpha=0.6, color='#3498db', s=50)
    
    # Add trend line
    z = np.polyfit(df[feature], df['price'], 1)
    p = np.poly1d(z)
    x_line = np.linspace(df[feature].min(), df[feature].max(), 100)
    ax.plot(x_line, p(x_line), "r--", linewidth=2, label='Trend')
    
    ax.set_xlabel(feature.replace('_', ' ').title(), fontweight='bold')
    ax.set_ylabel('Price ($)', fontweight='bold')
    ax.set_title(f'{feature.replace("_", " ").title()} vs Price')
    ax.grid(True, alpha=0.3)
    ax.ticklabel_format(style='plain', axis='y')
    ax.legend()

plt.tight_layout()
plt.savefig('/home/claude/feature_price_relationships.png', dpi=300, bbox_inches='tight')
print("✓ Feature-price relationships saved")
plt.close()

# 3c: Correlation heatmap
fig, ax = plt.subplots(figsize=(12, 10))
correlation_matrix = df.corr()
sns.heatmap(correlation_matrix, annot=True, fmt='.2f', cmap='coolwarm', 
            square=True, ax=ax, cbar_kws={'label': 'Correlation'})
ax.set_title('Feature Correlation Matrix (House Price Dataset)', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('/home/claude/price_correlation_matrix.png', dpi=300, bbox_inches='tight')
print("✓ Correlation heatmap saved")
plt.close()

# Step 4: Feature Scaling and Data Preparation
print("\n[STEP 4] Data Preprocessing and Feature Scaling...")

X = df.drop('price', axis=1)
y = df['price']

print(f"Features shape: {X.shape}")
print(f"Target shape: {y.shape}")

# Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, 
                                                      random_state=42)

print(f"✓ Train set: {X_train.shape[0]} samples")
print(f"✓ Test set: {X_test.shape[0]} samples")

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("✓ Features standardized using StandardScaler")

# Step 5: Model Training
print("\n[STEP 5] Training Regression Models...")

# Model 1: Linear Regression
print("\n--- Training Linear Regression ---")
lr_model = LinearRegression()
lr_model.fit(X_train_scaled, y_train)
lr_pred = lr_model.predict(X_test_scaled)
lr_mae = mean_absolute_error(y_test, lr_pred)
lr_rmse = np.sqrt(mean_squared_error(y_test, lr_pred))
lr_r2 = r2_score(y_test, lr_pred)
print(f"✓ Linear Regression trained")
print(f"  MAE: ${lr_mae:,.2f}")
print(f"  RMSE: ${lr_rmse:,.2f}")
print(f"  R² Score: {lr_r2:.4f}")

# Model 2: Gradient Boosting
print("\n--- Training Gradient Boosting Regressor ---")
gb_model = GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, 
                                     max_depth=5, random_state=42)
gb_model.fit(X_train, y_train)
gb_pred = gb_model.predict(X_test)
gb_mae = mean_absolute_error(y_test, gb_pred)
gb_rmse = np.sqrt(mean_squared_error(y_test, gb_pred))
gb_r2 = r2_score(y_test, gb_pred)
print(f"✓ Gradient Boosting trained")
print(f"  MAE: ${gb_mae:,.2f}")
print(f"  RMSE: ${gb_rmse:,.2f}")
print(f"  R² Score: {gb_r2:.4f}")

# Step 6: Model Evaluation
print("\n[STEP 6] Model Evaluation and Comparison...")

print("\n--- LINEAR REGRESSION EVALUATION ---")
print(f"Mean Absolute Error (MAE): ${lr_mae:,.2f}")
print(f"Root Mean Squared Error (RMSE): ${lr_rmse:,.2f}")
print(f"R² Score: {lr_r2:.4f}")

print("\n--- GRADIENT BOOSTING EVALUATION ---")
print(f"Mean Absolute Error (MAE): ${gb_mae:,.2f}")
print(f"Root Mean Squared Error (RMSE): ${gb_rmse:,.2f}")
print(f"R² Score: {gb_r2:.4f}")

# Model comparison
print("\n--- MODEL COMPARISON ---")
improvement = ((gb_r2 - lr_r2) / lr_r2) * 100
print(f"Gradient Boosting R² improvement: {improvement:+.2f}%")
print(f"Better model: {'Gradient Boosting' if gb_r2 > lr_r2 else 'Linear Regression'}")

# Step 7: Prediction Visualization
print("\n[STEP 7] Creating Prediction Visualization...")

fig, axes = plt.subplots(1, 2, figsize=(16, 6))
fig.suptitle('Actual vs Predicted House Prices', fontsize=14, fontweight='bold')

# Linear Regression
axes[0].scatter(y_test, lr_pred, alpha=0.6, color='#3498db', s=50)
axes[0].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 
            'r--', linewidth=2, label='Perfect Prediction')
axes[0].set_xlabel('Actual Price ($)', fontweight='bold')
axes[0].set_ylabel('Predicted Price ($)', fontweight='bold')
axes[0].set_title(f'Linear Regression (R² = {lr_r2:.4f})')
axes[0].grid(True, alpha=0.3)
axes[0].legend()
axes[0].ticklabel_format(style='plain', axis='both')

# Gradient Boosting
axes[1].scatter(y_test, gb_pred, alpha=0.6, color='#2ecc71', s=50)
axes[1].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 
            'r--', linewidth=2, label='Perfect Prediction')
axes[1].set_xlabel('Actual Price ($)', fontweight='bold')
axes[1].set_ylabel('Predicted Price ($)', fontweight='bold')
axes[1].set_title(f'Gradient Boosting (R² = {gb_r2:.4f})')
axes[1].grid(True, alpha=0.3)
axes[1].legend()
axes[1].ticklabel_format(style='plain', axis='both')

plt.tight_layout()
plt.savefig('/home/claude/predictions_comparison.png', dpi=300, bbox_inches='tight')
print("✓ Predictions visualization saved")
plt.close()

# Step 8: Residuals Analysis
print("\n[STEP 8] Residuals Analysis...")

lr_residuals = y_test - lr_pred
gb_residuals = y_test - gb_pred

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('Residuals Distribution', fontsize=14, fontweight='bold')

axes[0].hist(lr_residuals, bins=20, color='#3498db', edgecolor='black', alpha=0.7)
axes[0].axvline(x=0, color='r', linestyle='--', linewidth=2)
axes[0].set_xlabel('Residual ($)', fontweight='bold')
axes[0].set_ylabel('Frequency', fontweight='bold')
axes[0].set_title('Linear Regression Residuals')
axes[0].grid(True, alpha=0.3, axis='y')

axes[1].hist(gb_residuals, bins=20, color='#2ecc71', edgecolor='black', alpha=0.7)
axes[1].axvline(x=0, color='r', linestyle='--', linewidth=2)
axes[1].set_xlabel('Residual ($)', fontweight='bold')
axes[1].set_ylabel('Frequency', fontweight='bold')
axes[1].set_title('Gradient Boosting Residuals')
axes[1].grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('/home/claude/residuals_analysis.png', dpi=300, bbox_inches='tight')
print("✓ Residuals analysis saved")
plt.close()

# Step 9: Feature Importance
print("\n[STEP 9] Feature Importance Analysis...")

importances = gb_model.feature_importances_
feature_importance_df = pd.DataFrame({
    'Feature': X.columns,
    'Importance': importances
}).sort_values('Importance', ascending=False)

print("\nTop 10 Most Important Features for Price Prediction:")
print(feature_importance_df.head(10).to_string(index=False))

# Visualize feature importance
fig, ax = plt.subplots(figsize=(10, 6))
top_features = feature_importance_df.head(10)
ax.barh(top_features['Feature'], top_features['Importance'], color='#2ecc71')
ax.set_xlabel('Importance Score', fontweight='bold')
ax.set_title('Top 10 Features - House Price Prediction (Gradient Boosting)', 
            fontsize=14, fontweight='bold')
ax.invert_yaxis()
ax.grid(True, alpha=0.3, axis='x')

plt.tight_layout()
plt.savefig('/home/claude/price_feature_importance.png', dpi=300, bbox_inches='tight')
print("✓ Feature importance plot saved")
plt.close()

# Step 10: Summary and Insights
print("\n" + "=" * 70)
print("KEY INSIGHTS AND RECOMMENDATIONS")
print("=" * 70)

print("\n✓ Model Performance:")
print(f"  Linear Regression:")
print(f"    - R² Score: {lr_r2:.4f} (explains {lr_r2*100:.2f}% of variance)")
print(f"    - Average prediction error: ${lr_mae:,.2f}")
print(f"  Gradient Boosting:")
print(f"    - R² Score: {gb_r2:.4f} (explains {gb_r2*100:.2f}% of variance)")
print(f"    - Average prediction error: ${gb_mae:,.2f}")

print("\n✓ Top Price Drivers:")
for idx, row in feature_importance_df.head(3).iterrows():
    print(f"  - {row['Feature']}: {row['Importance']:.4f}")

print("\n✓ Model Insights:")
print(f"  - Square footage has the strongest correlation with price")
print(f"  - Neighborhood score significantly impacts valuation")
print(f"  - Property age negatively correlates with price")
print(f"  - Pool presence adds substantial value")

print("\n✓ Practical Applications:")
print("  - Real estate agents can use model for fair pricing")
print("  - Homebuyers can identify overvalued/undervalued properties")
print("  - Investors can estimate renovation ROI")

print("\n" + "=" * 70)
print("TASK 6 COMPLETED!")
print("=" * 70)
