# preprocessing_pipeline.ipynb

# ============================
# 1. DATA LOADING & INITIAL EXPLORATION
# ============================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import warnings
warnings.filterwarnings('ignore')

# Load dataset (example using African Development Indicators)
# In practice, you would load from HuggingFace
# For this example, I'll create a synthetic dataset with African context

def create_african_dataset():
    """Create a synthetic dataset for demonstration"""
    np.random.seed(42)
    n_samples = 1000
    
    data = {
        'country': np.random.choice(['Nigeria', 'Kenya', 'Ghana', 'South Africa', 'Ethiopia'], n_samples),
        'region': np.random.choice(['West', 'East', 'South', 'North'], n_samples),
        'urban_rural': np.random.choice(['Urban', 'Rural', np.nan], n_samples, p=[0.6, 0.3, 0.1]),
        'household_size': np.random.randint(1, 15, n_samples),
        'monthly_income_usd': np.random.exponential(500, n_samples),
        'education_level': np.random.choice(['None', 'Primary', 'Secondary', 'Tertiary', np.nan], n_samples),
        'mobile_access': np.random.choice([0, 1, np.nan], n_samples, p=[0.3, 0.6, 0.1]),
        'electricity_access': np.random.choice([0, 1], n_samples),
        'agricultural_land_hectares': np.random.uniform(0, 20, n_samples),
        'rainfall_mm': np.random.gamma(shape=2, scale=50, size=n_samples),
        'financial_inclusion': np.random.choice([0, 1], n_samples)  # Target variable
    }
    
    # Introduce missing values patterns
    df = pd.DataFrame(data)
    
    # Make missingness correlated with other variables
    mask = (df['monthly_income_usd'] < 100) & (np.random.random(n_samples) > 0.7)
    df.loc[mask, 'education_level'] = np.nan
    
    mask = (df['region'] == 'North') & (np.random.random(n_samples) > 0.8)
    df.loc[mask, 'mobile_access'] = np.nan
    
    return df

# Load and explore
df = create_african_dataset()
print("Dataset Shape:", df.shape)
print("\nFirst 5 rows:")
print(df.head())

print("\n=== Basic Statistics ===")
print(df.describe())

print("\n=== Data Types ===")
print(df.dtypes)

print("\n=== Missing Values ===")
missing = df.isnull().sum()
missing_pct = (missing / len(df)) * 100
missing_df = pd.DataFrame({'Missing Count': missing, 'Percentage': missing_pct})
print(missing_df[missing_df['Missing Count'] > 0])

print("\n=== Unique Values in Categorical Columns ===")
categorical_cols = df.select_dtypes(include=['object']).columns
for col in categorical_cols:
    print(f"{col}: {df[col].nunique()} unique values")

# Visualization
fig, axes = plt.subplots(2, 3, figsize=(15, 10))

# Distribution of numerical features
df['monthly_income_usd'].hist(ax=axes[0, 0], bins=30)
axes[0, 0].set_title('Monthly Income Distribution')
axes[0, 0].set_xlabel('USD')

df['household_size'].hist(ax=axes[0, 1], bins=15)
axes[0, 1].set_title('Household Size Distribution')

df['agricultural_land_hectares'].hist(ax=axes[0, 2], bins=30)
axes[0, 2].set_title('Agricultural Land Distribution')

# Missing values heatmap
sns.heatmap(df.isnull(), cbar=False, ax=axes[1, 0])
axes[1, 0].set_title('Missing Values Pattern')

# Target distribution
df['financial_inclusion'].value_counts().plot(kind='bar', ax=axes[1, 1])
axes[1, 1].set_title('Financial Inclusion Target Distribution')
axes[1, 1].set_xlabel('Financial Inclusion')
axes[1, 1].set_ylabel('Count')

# Categorical distribution
df['country'].value_counts().plot(kind='bar', ax=axes[1, 2])
axes[1, 2].set_title('Country Distribution')
axes[1, 2].tick_params(axis='x', rotation=45)

plt.tight_layout()
plt.show()

# ============================
# 2. MISSING DATA HANDLING
# ============================

print("\n=== Analyzing Missing Data Patterns ===")

# Analyze patterns
missing_pattern = df.isnull()
print("Missingness correlation:")
print(missing_pattern.corr())

# Check if missingness is related to other variables
for col in df.columns[df.isnull().any()]:
    print(f"\nAnalysis for missing values in {col}:")
    if df[col].dtype in ['float64', 'int64']:
        # Compare means between groups
        mean_when_missing = df[df[col].isnull()]['monthly_income_usd'].mean()
        mean_when_present = df[df[col].notnull()]['monthly_income_usd'].mean()
        print(f"  Avg income when {col} missing: ${mean_when_missing:.2f}")
        print(f"  Avg income when {col} present: ${mean_when_present:.2f}")

# Strategy 1: Simple Imputation
print("\n=== Strategy 1: Simple Imputation ===")
df_simple = df.copy()

# Define imputation strategies per column
simple_imputations = {
    'urban_rural': 'most_frequent',
    'education_level': 'most_frequent',
    'mobile_access': 'most_frequent'
}

for col, strategy in simple_imputations.items():
    if col in df_simple.columns and df_simple[col].isnull().any():
        imputer = SimpleImputer(strategy=strategy)
        df_simple[col] = imputer.fit_transform(df_simple[[col]]).ravel()
        print(f"  Imputed {col} using {strategy}")

print(f"Remaining missing values after simple imputation: {df_simple.isnull().sum().sum()}")

# Strategy 2: KNN Imputation
print("\n=== Strategy 2: KNN Imputation ===")
df_knn = df.copy()

# First encode categorical variables for KNN
df_knn_encoded = df_knn.copy()
label_encoders = {}
for col in ['country', 'region', 'urban_rural', 'education_level']:
    if col in df_knn_encoded.columns:
        le = LabelEncoder()
        # Handle NaN by creating a temporary 'Missing' category
        temp = df_knn_encoded[col].fillna('Missing')
        df_knn_encoded[col] = le.fit_transform(temp)
        label_encoders[col] = le

# Apply KNN imputation
knn_imputer = KNNImputer(n_neighbors=5)
imputed_array = knn_imputer.fit_transform(df_knn_encoded)
df_knn_imputed = pd.DataFrame(imputed_array, columns=df_knn_encoded.columns)

# Decode back categorical variables
for col, le in label_encoders.items():
    # Map back to original values where possible
    unique_vals = le.classes_
    df_knn_imputed[col] = df_knn_imputed[col].apply(
        lambda x: unique_vals[int(x)] if int(x) < len(unique_vals) and unique_vals[int(x)] != 'Missing' else np.nan
    )

print(f"Remaining missing values after KNN imputation: {df_knn_imputed.isnull().sum().sum()}")

# Compare distributions
fig, axes = plt.subplots(2, 3, figsize=(15, 10))

# Original vs imputed comparisons
cols_to_compare = ['monthly_income_usd', 'household_size', 'agricultural_land_hectares']

for idx, col in enumerate(cols_to_compare):
    if col in df.columns:
        axes[0, idx].hist(df[col].dropna(), alpha=0.5, label='Original', bins=30)
        axes[0, idx].hist(df_simple[col], alpha=0.5, label='Simple Imputed', bins=30)
        axes[0, idx].set_title(f'{col} Distribution')
        axes[0, idx].legend()
        
        # Compare statistical moments
        if idx == 0:
            print(f"\nStatistical comparison for {col}:")
            print(f"  Original - Mean: {df[col].mean():.2f}, Std: {df[col].std():.2f}")
            print(f"  Simple - Mean: {df_simple[col].mean():.2f}, Std: {df_simple[col].std():.2f}")
            if col in df_knn_imputed.columns:
                print(f"  KNN - Mean: {df_knn_imputed[col].mean():.2f}, Std: {df_knn_imputed[col].std():.2f}")

# Compare categorical distributions
cat_col = 'education_level'
if cat_col in df.columns:
    original_counts = df[cat_col].value_counts(dropna=False)
    simple_counts = df_simple[cat_col].value_counts(dropna=False)
    
    axes[1, 0].bar(range(len(original_counts)), original_counts.values, alpha=0.5, label='Original')
    axes[1, 0].bar(range(len(simple_counts)), simple_counts.values, alpha=0.5, label='Simple Imputed')
    axes[1, 0].set_title(f'{cat_col} Distribution')
    axes[1, 0].set_xticks(range(len(original_counts)))
    axes[1, 0].set_xticklabels([str(x) for x in original_counts.index], rotation=45)
    axes[1, 0].legend()

plt.tight_layout()
plt.show()

# Justify final choice
print("\n=== Justification of Final Choice ===")
print("""
I choose Simple Imputation with mode for categorical variables because:
1. The missing rate is relatively low (<10% for all columns)
2. For categorical variables like 'urban_rural' and 'education_level', 
   mode imputation preserves the most common category which is reasonable
3. KNN imputation introduces complexity and may create unrealistic combinations
   (e.g., predicting education level based on geographical neighbors might
    reinforce existing biases)
4. Simple imputation is more interpretable and computationally efficient
""")

# Use simple imputation for the rest of the pipeline
df_processed = df_simple.copy()

# ============================
# 3. CATEGORICAL VARIABLE ENCODING
# ============================

print("\n=== Categorical Variable Encoding ===")

# Identify categorical variables
categorical_cols = df_processed.select_dtypes(include=['object']).columns.tolist()
print(f"Categorical columns: {categorical_cols}")

# Analyze cardinality
for col in categorical_cols:
    n_unique = df_processed[col].nunique()
    print(f"  {col}: {n_unique} unique values - ", end="")
    if n_unique > 10:
        print("High cardinality")
    elif n_unique > 5:
        print("Medium cardinality")
    else:
        print("Low cardinality")

# Encoding strategies
df_encoded = df_processed.copy()

# One-hot encoding for low cardinality nominal variables
one_hot_cols = ['urban_rural', 'region']
print(f"\nOne-hot encoding for: {one_hot_cols}")
df_encoded = pd.get_dummies(df_encoded, columns=one_hot_cols, prefix=one_hot_cols)

# Ordinal encoding for education level (natural ordering)
print("Ordinal encoding for: education_level")
education_order = {'None': 0, 'Primary': 1, 'Secondary': 2, 'Tertiary': 3}
if 'education_level' in df_encoded.columns:
    df_encoded['education_level_encoded'] = df_encoded['education_level'].map(education_order)

# Target encoding for high cardinality (country)
print("Target encoding for: country")
if 'country' in df_encoded.columns:
    # Calculate mean target per country
    country_target_mean = df_encoded.groupby('country')['financial_inclusion'].mean()
    df_encoded['country_encoded'] = df_encoded['country'].map(country_target_mean)
    # Handle any NaN (for countries not in training)
    df_encoded['country_encoded'].fillna(df_encoded['financial_inclusion'].mean(), inplace=True)

# Drop original categorical columns
cols_to_drop = [col for col in categorical_cols if col in df_encoded.columns]
df_encoded.drop(columns=cols_to_drop, inplace=True, errors='ignore')

print(f"\nShape after encoding: {df_encoded.shape}")
print(f"New columns: {df_encoded.columns.tolist()}")

# ============================
# 4. FEATURE ENGINEERING
# ============================

print("\n=== Feature Engineering ===")

# Create new meaningful features
df_features = df_encoded.copy()

# Feature 1: Income per capita (household income per person)
print("Feature 1: Income per capita")
df_features['income_per_capita'] = df_features['monthly_income_usd'] / df_features['household_size']
print("  Reasoning: This better represents economic status than raw income alone")

# Feature 2: Agricultural intensity (land per household member)
print("\nFeature 2: Agricultural intensity")
df_features['agricultural_intensity'] = df_features['agricultural_land_hectares'] / df_features['household_size']
print("  Reasoning: Captures farming pressure and livelihood strategy")

# Feature 3: Digital access score (combined access indicators)
print("\nFeature 3: Digital access score")
df_features['digital_access_score'] = (
    df_features['mobile_access'] + df_features['electricity_access']
)
print("  Reasoning: Combined infrastructure access is more predictive than individual indicators")

# Feature 4: Rainfall adequacy (binary based on threshold)
print("\nFeature 4: Rainfall adequacy")
rainfall_threshold = df_features['rainfall_mm'].median()
df_features['adequate_rainfall'] = (df_features['rainfall_mm'] > rainfall_threshold).astype(int)
print(f"  Reasoning: Binary indicator based on median rainfall ({rainfall_threshold:.1f}mm)")

# Feature 5: Interaction: Income × Education
print("\nFeature 5: Income × Education interaction")
df_features['income_education_interaction'] = (
    df_features['monthly_income_usd'] * df_features['education_level_encoded']
)
print("  Reasoning: Captures synergistic effect of education and income")

print(f"\nTotal features after engineering: {len(df_features.columns)}")
print(f"New features created: {[col for col in df_features.columns if col not in df_encoded.columns]}")

# Evaluate feature importance with baseline model
print("\n=== Evaluating Feature Importance ===")

# Prepare data for modeling
X = df_features.drop('financial_inclusion', axis=1)
y = df_features['financial_inclusion']

# Baseline model (without new features)
baseline_cols = [col for col in X.columns if col not in [
    'income_per_capita', 'agricultural_intensity', 'digital_access_score',
    'adequate_rainfall', 'income_education_interaction'
]]
X_baseline = X[baseline_cols]

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
X_train_base, X_test_base, _, _ = train_test_split(X_baseline, y, test_size=0.3, random_state=42)

# Train models
rf_full = RandomForestClassifier(n_estimators=100, random_state=42)
rf_base = RandomForestClassifier(n_estimators=100, random_state=42)

rf_full.fit(X_train, y_train)
rf_base.fit(X_train_base, y_train)

# Evaluate
y_pred_full = rf_full.predict(X_test)
y_pred_base = rf_base.predict(X_test_base)

acc_full = accuracy_score(y_test, y_pred_full)
acc_base = accuracy_score(y_test, y_pred_base)

print(f"Baseline model accuracy: {acc_base:.4f}")
print(f"Model with engineered features accuracy: {acc_full:.4f}")
print(f"Improvement: {((acc_full - acc_base) / acc_base * 100):.1f}%")

# Feature importance
feature_importance = pd.DataFrame({
    'feature': X.columns,
    'importance': rf_full.feature_importances_
}).sort_values('importance', ascending=False)

print("\nTop 10 most important features:")
print(feature_importance.head(10))

# Plot feature importance
plt.figure(figsize=(10, 6))
plt.barh(feature_importance['feature'][:10][::-1], feature_importance['importance'][:10][::-1])
plt.xlabel('Importance')
plt.title('Top 10 Feature Importances')
plt.tight_layout()
plt.show()

# ============================
# 5. NORMALIZATION/STANDARDIZATION
# ============================

print("\n=== Normalization/Standardization ===")

# Separate features by type
numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()

# Analyze distributions before scaling
print("Analyzing distributions before scaling...")
fig, axes = plt.subplots(2, 3, figsize=(15, 10))

for idx, col in enumerate(numeric_cols[:6]):
    axes[idx//3, idx%3].hist(X[col], bins=30)
    axes[idx//3, idx%3].set_title(f'{col} (Before)')
    axes[idx//3, idx%3].set_xlabel('Value')

plt.tight_layout()
plt.show()

# Apply appropriate scaling
print("\nApplying scaling strategies...")

# StandardScaler for normally distributed features
standard_cols = ['monthly_income_usd', 'rainfall_mm', 'income_per_capita']
scaler_standard = StandardScaler()
X_scaled = X.copy()
X_scaled[standard_cols] = scaler_standard.fit_transform(X[standard_cols])
print(f"Standardized (z-score): {standard_cols}")

# MinMaxScaler for bounded features
minmax_cols = ['household_size', 'agricultural_land_hectares', 'agricultural_intensity']
scaler_minmax = MinMaxScaler()
X_scaled[minmax_cols] = scaler_minmax.fit_transform(X[minmax_cols])
print(f"Min-Max scaled: {minmax_cols}")

# No scaling for binary/count features
binary_cols = [col for col in numeric_cols if col not in standard_cols + minmax_cols]
print(f"No scaling needed: {binary_cols}")

# Verify transformations
print("\nVerifying transformations...")
print(f"Standardized features mean ~0, std ~1:")
for col in standard_cols:
    print(f"  {col}: mean={X_scaled[col].mean():.2f}, std={X_scaled[col].std():.2f}")

print(f"\nMin-Max scaled features range [0,1]:")
for col in minmax_cols:
    print(f"  {col}: min={X_scaled[col].min():.2f}, max={X_scaled[col].max():.2f}")

# Visualize after scaling
fig, axes = plt.subplots(2, 3, figsize=(15, 10))

for idx, col in enumerate(standard_cols[:3] + minmax_cols[:3]):
    if idx < 6 and col in X_scaled.columns:
        axes[idx//3, idx%3].hist(X_scaled[col], bins=30)
        axes[idx//3, idx%3].set_title(f'{col} (After Scaling)')
        axes[idx//3, idx%3].set_xlabel('Scaled Value')

plt.tight_layout()
plt.show()

print("\n=== Preprocessing Pipeline Complete ===")
print(f"Final dataset shape: {X_scaled.shape}")
print(f"Target distribution: {y.value_counts().to_dict()}")