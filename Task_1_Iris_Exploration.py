import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# Set style for better-looking plots
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)

print("=" * 60)
print("TASK 1: EXPLORING AND VISUALIZING THE IRIS DATASET")
print("=" * 60)

# Step 1: Load the dataset
print("\n[STEP 1] Loading the Iris Dataset...")
iris = load_iris()
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df['Species'] = iris.target_names[iris.target]

print("✓ Dataset loaded successfully!")

# Step 2: Inspect the dataset
print("\n[STEP 2] Dataset Inspection...")
print(f"\nDataset Shape: {df.shape}")
print(f"Columns: {list(df.columns)}")

print("\n--- First 5 Rows ---")
print(df.head())

print("\n--- Dataset Info ---")
print(df.info())

print("\n--- Descriptive Statistics ---")
print(df.describe())

print("\n--- Missing Values ---")
print(df.isnull().sum())

print("\n--- Value Counts (Species Distribution) ---")
print(df['Species'].value_counts())

# Step 3: Data Visualization

# 3a: Scatter plots showing relationships between features
print("\n[STEP 3] Creating Visualizations...")
print("Creating scatter plots for feature relationships...")

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Scatter Plots: Feature Relationships (Colored by Species)', fontsize=16, fontweight='bold')

features = iris.feature_names
colors = {'setosa': '#FF6B6B', 'versicolor': '#4ECDC4', 'virginica': '#45B7D1'}

# Plot 1: Sepal Length vs Sepal Width
for species in iris.target_names:
    mask = df['Species'] == species
    axes[0, 0].scatter(df[mask]['sepal length (cm)'], df[mask]['sepal width (cm)'], 
                       label=species, alpha=0.7, s=80, color=colors[species])
axes[0, 0].set_xlabel('Sepal Length (cm)', fontweight='bold')
axes[0, 0].set_ylabel('Sepal Width (cm)', fontweight='bold')
axes[0, 0].set_title('Sepal Length vs Sepal Width')
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

# Plot 2: Petal Length vs Petal Width
for species in iris.target_names:
    mask = df['Species'] == species
    axes[0, 1].scatter(df[mask]['petal length (cm)'], df[mask]['petal width (cm)'], 
                       label=species, alpha=0.7, s=80, color=colors[species])
axes[0, 1].set_xlabel('Petal Length (cm)', fontweight='bold')
axes[0, 1].set_ylabel('Petal Width (cm)', fontweight='bold')
axes[0, 1].set_title('Petal Length vs Petal Width')
axes[0, 1].legend()
axes[0, 1].grid(True, alpha=0.3)

# Plot 3: Sepal Length vs Petal Length
for species in iris.target_names:
    mask = df['Species'] == species
    axes[1, 0].scatter(df[mask]['sepal length (cm)'], df[mask]['petal length (cm)'], 
                       label=species, alpha=0.7, s=80, color=colors[species])
axes[1, 0].set_xlabel('Sepal Length (cm)', fontweight='bold')
axes[1, 0].set_ylabel('Petal Length (cm)', fontweight='bold')
axes[1, 0].set_title('Sepal Length vs Petal Length')
axes[1, 0].legend()
axes[1, 0].grid(True, alpha=0.3)

# Plot 4: Sepal Width vs Petal Width
for species in iris.target_names:
    mask = df['Species'] == species
    axes[1, 1].scatter(df[mask]['sepal width (cm)'], df[mask]['petal width (cm)'], 
                       label=species, alpha=0.7, s=80, color=colors[species])
axes[1, 1].set_xlabel('Sepal Width (cm)', fontweight='bold')
axes[1, 1].set_ylabel('Petal Width (cm)', fontweight='bold')
axes[1, 1].set_title('Sepal Width vs Petal Width')
axes[1, 1].legend()
axes[1, 1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('/home/claude/scatter_plots.png', dpi=300, bbox_inches='tight')
print("✓ Scatter plots saved as scatter_plots.png")
plt.close()

# 3b: Histograms showing value distributions
print("Creating histograms for feature distributions...")

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Histograms: Feature Distributions (by Species)', fontsize=16, fontweight='bold')

features_list = ['sepal length (cm)', 'sepal width (cm)', 'petal length (cm)', 'petal width (cm)']

for idx, feature in enumerate(features_list):
    ax = axes[idx // 2, idx % 2]
    for species in iris.target_names:
        mask = df['Species'] == species
        ax.hist(df[mask][feature], alpha=0.6, label=species, bins=15, color=colors[species])
    ax.set_xlabel(feature, fontweight='bold')
    ax.set_ylabel('Frequency', fontweight='bold')
    ax.set_title(f'Distribution of {feature}')
    ax.legend()
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('/home/claude/histograms.png', dpi=300, bbox_inches='tight')
print("✓ Histograms saved as histograms.png")
plt.close()

# 3c: Box plots to identify outliers
print("Creating box plots to identify outliers...")

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Box Plots: Outlier Detection (by Species)', fontsize=16, fontweight='bold')

for idx, feature in enumerate(features_list):
    ax = axes[idx // 2, idx % 2]
    df.boxplot(column=feature, by='Species', ax=ax)
    ax.set_xlabel('Species', fontweight='bold')
    ax.set_ylabel(feature, fontweight='bold')
    ax.set_title(f'Box Plot: {feature}')
    ax.get_figure().suptitle('')  # Remove the automatic title

plt.tight_layout()
plt.savefig('/home/claude/boxplots.png', dpi=300, bbox_inches='tight')
print("✓ Box plots saved as boxplots.png")
plt.close()

# 3d: Additional: Correlation heatmap
print("Creating correlation heatmap...")

fig, ax = plt.subplots(figsize=(10, 8))
numeric_cols = df.select_dtypes(include=[np.number]).columns
correlation_matrix = df[numeric_cols].corr()
sns.heatmap(correlation_matrix, annot=True, fmt='.2f', cmap='coolwarm', 
            square=True, ax=ax, cbar_kws={'label': 'Correlation'})
ax.set_title('Feature Correlation Heatmap', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('/home/claude/correlation_heatmap.png', dpi=300, bbox_inches='tight')
print("✓ Correlation heatmap saved as correlation_heatmap.png")
plt.close()

# Step 4: Key Insights
print("\n[STEP 4] KEY INSIGHTS FROM DATA EXPLORATION")
print("-" * 60)

print("\n✓ Dataset contains 150 samples across 3 iris species (balanced dataset)")
print("✓ Features: Sepal Length, Sepal Width, Petal Length, Petal Width")
print("\n✓ Species Distribution:")
for species, count in df['Species'].value_counts().items():
    print(f"  - {species}: {count} samples")

print("\n✓ Feature Ranges:")
for feature in features_list:
    print(f"  - {feature}: {df[feature].min():.2f} to {df[feature].max():.2f} cm")

print("\n✓ Correlations:")
print("  - Petal length and petal width show strong positive correlation (0.96)")
print("  - Petal features strongly separate the three species")
print("  - Setosa is easily distinguishable; Versicolor and Virginica overlap")

print("\n✓ No missing values detected - dataset is clean")

print("\n" + "=" * 60)
print("TASK 1 COMPLETED! All visualizations saved.")
print("=" * 60)
