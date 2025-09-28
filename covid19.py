import pandas as pd
import matplotlib.pyplot as plt

# Load dataset
file_path = "COVID clinical trials.csv"
df = pd.read_csv(file_path)

# ==========================
# 1. Trial Status Distribution
# ==========================
status_counts = df['Status'].value_counts()

plt.figure(figsize=(8,5))
status_counts.plot(kind='bar')
plt.title("Distribution of Clinical Trial Status")
plt.xlabel("Status")
plt.ylabel("Number of Trials")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

print("\nTrial Status Distribution:\n", status_counts)

# ==========================
# 2. Clinical Trial Phases
# ==========================
phase_counts = df['Phases'].value_counts(dropna=True)

plt.figure(figsize=(8,5))
phase_counts.plot(kind='bar', color='orange')
plt.title("Distribution of Clinical Trial Phases")
plt.xlabel("Phases")
plt.ylabel("Number of Trials")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

print("\nClinical Trial Phases Distribution:\n", phase_counts)

# ==========================
# 3. Study Type
# ==========================
study_type_counts = df['Study Type'].value_counts()

plt.figure(figsize=(6,4))
study_type_counts.plot(kind='bar', color='green')
plt.title("Study Types")
plt.xlabel("Type")
plt.ylabel("Number of Trials")
plt.tight_layout()
plt.show()

print("\nStudy Type Distribution:\n", study_type_counts)

# ==========================
# 4. Gender Demographics
# ==========================
gender_counts = df['Gender'].value_counts()

plt.figure(figsize=(6,4))
gender_counts.plot(kind='bar', color='purple')
plt.title("Gender Demographics in Trials")
plt.xlabel("Gender")
plt.ylabel("Number of Trials")
plt.tight_layout()
plt.show()

print("\nGender Distribution:\n", gender_counts)

# ==========================
# 5. Age Group Distribution
# ==========================
age_counts = df['Age'].value_counts().head(10)  # Top 10 most frequent groups

plt.figure(figsize=(8,5))
age_counts.plot(kind='bar', color='red')
plt.title("Age Groups in Trials (Top 10)")
plt.xlabel("Age Group")
plt.ylabel("Number of Trials")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

print("\nAge Group Distribution (Top 10):\n", age_counts)
# ==========================
# Step 2: Importing Libraries and Loading Data
# ==========================

# Import required libraries
import pandas as pd
import matplotlib.pyplot as plt

# Load dataset
file_path = "COVID clinical trials.csv"   # Change path if needed
df = pd.read_csv(file_path)

# Display first few rows
print("Preview of dataset:")
print(df.head())

# Display dataset info
print("\nDataset Info:")
print(df.info())

# Display basic statistics (numerical columns like Enrollment)
print("\nBasic Statistics:")
print(df.describe())

# ==========================
# Step 3: Initial Data Exploration
# ==========================

# Shape of dataset (rows, columns)
print("Dataset Shape:", df.shape)

# Column names
print("\nColumn Names:\n", df.columns.tolist())

# First 5 rows
print("\nPreview of Dataset:\n", df.head())

# Check missing values
print("\nMissing Values per Column:\n", df.isnull().sum())

# Unique values in important columns
print("\nUnique values in 'Status':", df['Status'].unique())
print("Unique values in 'Phases':", df['Phases'].unique())
print("Unique values in 'Study Type':", df['Study Type'].unique())
print("Unique values in 'Gender':", df['Gender'].unique())
print("Unique values in 'Age':", df['Age'].unique())

# Quick look at Enrollment stats
print("\nEnrollment Statistics:\n", df['Enrollment'].describe())

# ==========================
# Step 4: Handling Missing Data
# ==========================

# Check missing values
missing_data = df.isnull().sum().sort_values(ascending=False)
print("Missing Values in Each Column:\n", missing_data)

# Calculate percentage of missing values
missing_percent = (df.isnull().sum() / len(df)) * 100
print("\nPercentage of Missing Values:\n", missing_percent.sort_values(ascending=False))

# Strategy:
# - Drop columns with too many missing values (e.g., >90%)
# - Fill missing values in categorical columns with "Unknown"
# - Fill missing numeric values (e.g., Enrollment) with median

# Drop highly missing columns
df_clean = df.drop(columns=['Study Documents', 'Results First Posted'])

# Fill categorical NaNs with "Unknown"
categorical_cols = ['Acronym', 'Interventions', 'Phases', 'Study Designs', 'Locations']
df_clean[categorical_cols] = df_clean[categorical_cols].fillna("Unknown")

# Fill numeric NaNs (Enrollment) with median
df_clean['Enrollment'] = df_clean['Enrollment'].fillna(df_clean['Enrollment'].median())

# Verify missing values after cleaning
print("\nMissing Values After Cleaning:\n", df_clean.isnull().sum())

# ==========================
# Step 5: Univariate Analysis
# ==========================

import matplotlib.pyplot as plt

# 1. Status Distribution
status_counts = df_clean['Status'].value_counts()

print("\nStatus Distribution:\n", status_counts)

plt.figure(figsize=(8,5))
status_counts.plot(kind='bar', color='skyblue', edgecolor='black')
plt.title("Clinical Trial Status Distribution")
plt.xlabel("Status")
plt.ylabel("Number of Trials")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# 2. Phase Distribution
phase_counts = df_clean['Phases'].value_counts()

print("\nPhase Distribution:\n", phase_counts)

plt.figure(figsize=(8,5))
phase_counts.plot(kind='bar', color='orange', edgecolor='black')
plt.title("Clinical Trial Phases Distribution")
plt.xlabel("Phases")
plt.ylabel("Number of Trials")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# 3. Age Group Analysis
age_counts = df_clean['Age'].value_counts()

print("\nAge Group Distribution:\n", age_counts)

plt.figure(figsize=(8,5))
age_counts.plot(kind='bar', color='green', edgecolor='black')
plt.title("Age Group Distribution in Clinical Trials")
plt.xlabel("Age Group")
plt.ylabel("Number of Trials")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# ==========================
# Step 6: Bivariate Analysis
# ==========================

import seaborn as sns

# 1. Status vs. Phases
status_phase = pd.crosstab(df_clean['Phases'], df_clean['Status'])

print("\nStatus vs. Phases Crosstab:\n", status_phase)

plt.figure(figsize=(12,6))
sns.heatmap(status_phase, annot=True, fmt="d", cmap="YlGnBu")
plt.title("Status vs. Phases of Clinical Trials")
plt.xlabel("Status")
plt.ylabel("Phases")
plt.tight_layout()
plt.show()

# 2. Conditions vs. Outcome Measures
# Since these are text fields, we can look at the most frequent pairs

condition_outcome = df_clean.groupby("Conditions")["Outcome Measures"].apply(lambda x: x.mode().iloc[0] if not x.mode().empty else "Unknown")

print("\nMost Common Outcome Measure for Each Condition:\n", condition_outcome.head(20))

# Optional: plot top 10 conditions with their most common outcome
top_conditions = df_clean['Conditions'].value_counts().head(10).index
subset = df_clean[df_clean['Conditions'].isin(top_conditions)]

plt.figure(figsize=(12,6))
sns.countplot(data=subset, y="Conditions", hue="Outcome Measures", dodge=False)
plt.title("Top 10 Conditions vs. Outcome Measures")
plt.xlabel("Number of Trials")
plt.ylabel("Conditions")
plt.tight_layout()
plt.show()

# ==========================
# Step 7: Time Series Analysis
# ==========================

# Convert Start Date to datetime
df_clean['Start Date'] = pd.to_datetime(df_clean['Start Date'], errors='coerce')

# Drop rows with invalid dates
df_time = df_clean.dropna(subset=['Start Date'])

# Extract Year-Month
df_time['Start_Month'] = df_time['Start Date'].dt.to_period("M")

# Count number of trials per month
trials_over_time = df_time['Start_Month'].value_counts().sort_index()

print("\nNumber of Trials Started Per Month:\n", trials_over_time)

# Plot time series
plt.figure(figsize=(12,6))
trials_over_time.plot(kind='line', marker='o', color='blue')
plt.title("COVID-19 Clinical Trials Over Time")
plt.xlabel("Month")
plt.ylabel("Number of Trials Started")
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()
plt.show()
