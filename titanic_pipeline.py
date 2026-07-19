# %% [markdown]
# ## 1. Environment Setup & Library Imports
#
# **ELI10:** Before we can do anything, we need to bring in our toolbox.
# Think of it like opening a big toolbox before building something — each tool
# (library) does a specific job. `pandas` reads spreadsheets, `sklearn` trains
# our prediction models, and `xgboost` / `lightgbm` are our heavy-duty power tools.

# %%
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import re

# Visualization
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for script execution
import matplotlib.pyplot as plt
import seaborn as sns

# Scikit-learn: preprocessing, models, validation, tuning
from sklearn.model_selection import StratifiedKFold, GridSearchCV, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    VotingClassifier,
    StackingClassifier
)
from sklearn.metrics import (
    accuracy_score,
    log_loss,
    classification_report,
    confusion_matrix
)

# Gradient Boosting frameworks
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

# Display settings
pd.set_option('display.max_columns', 50)
pd.set_option('display.max_rows', 100)
pd.set_option('display.width', 200)
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['font.size'] = 12

print("✅ All libraries loaded successfully.")

# %% [markdown]
# ## 2. Data Ingestion & Initial Inspection
#
# **ELI10:** We're loading two spreadsheets. The "train" file has answers
# (who survived and who didn't) — that's what our model learns from. The "test"
# file has no answers — that's the exam our model has to pass. We also peek at
# the data to understand what we're working with: how many rows, what columns
# exist, and where information is missing.

# %%
# Load datasets
train_df = pd.read_csv('train.csv')
test_df  = pd.read_csv('test.csv')

# Preserve test PassengerIds for final submission
test_passenger_ids = test_df['PassengerId'].copy()

print(f"Training set: {train_df.shape[0]} passengers, {train_df.shape[1]} columns")
print(f"Test set:     {test_df.shape[0]} passengers, {test_df.shape[1]} columns")
print()

# Combine for uniform feature engineering (we'll split them back later)
# Tag each row so we know which dataset it belongs to
train_df['Dataset'] = 'train'
test_df['Dataset']  = 'test'
combined = pd.concat([train_df, test_df], sort=False).reset_index(drop=True)

print(f"Combined set: {combined.shape[0]} passengers")

# %%
# Quick look at the training data
print("=" * 70)
print("TRAINING DATA — FIRST 5 ROWS")
print("=" * 70)
train_df.head()

# %%
# Data types and missing value audit
print("=" * 70)
print("DATA TYPES & MISSING VALUES")
print("=" * 70)
missing = combined.isnull().sum()
missing_pct = (missing / len(combined) * 100).round(1)
dtype_info = combined.dtypes

audit = pd.DataFrame({
    'Data Type': dtype_info,
    'Missing Count': missing,
    'Missing %': missing_pct
})
print(audit[audit['Missing Count'] > 0].sort_values('Missing %', ascending=False))

# %%
# Descriptive statistics for numerical features
print("=" * 70)
print("NUMERICAL SUMMARY STATISTICS")
print("=" * 70)
combined.describe()

# %% [markdown]
# ## 3. Advanced Feature Engineering
#
# **ELI10:** Raw data is messy and incomplete. This section is where we clean it
# up and create brand-new, smarter columns that help the model spot patterns.
# For example, instead of just knowing someone's name, we extract their *title*
# (Mr., Mrs., Master) because titles reveal age, gender, and social status all at once.

# %% [markdown]
# ### 3.1 Title Extraction from Passenger Names
#
# **ELI10:** Every passenger's name contains a title like "Mr.", "Mrs.", or "Miss."
# These titles tell us a lot: "Master" means a young boy, "Mrs." means a married
# woman, and rare titles like "Dr." or "Rev." signal specific social positions.
# We pull out these titles and group uncommon ones together so the model doesn't
# get confused by titles it only sees once or twice.

# %%
def extract_title(name):
    """Pull the title (Mr, Mrs, Miss, etc.) from a passenger name string."""
    match = re.search(r',\s*([^\.]+)\.', name)
    return match.group(1).strip() if match else 'Unknown'

combined['Title'] = combined['Name'].apply(extract_title)

print("Raw title distribution:")
print(combined['Title'].value_counts())

# %%
# Group rare and equivalent titles
title_mapping = {
    'Mr':           'Mr',
    'Miss':         'Miss',
    'Mrs':          'Mrs',
    'Master':       'Master',
    'Dr':           'Officer',
    'Rev':          'Officer',
    'Col':          'Officer',
    'Major':        'Officer',
    'Capt':         'Officer',
    'Don':          'Royalty',
    'Dona':         'Royalty',
    'Sir':          'Royalty',
    'Lady':         'Royalty',
    'the Countess': 'Royalty',
    'Jonkheer':     'Royalty',
    'Mlle':         'Miss',     # French for Miss
    'Ms':           'Miss',
    'Mme':          'Mrs',      # French for Mrs
}

combined['Title'] = combined['Title'].map(title_mapping).fillna('Other')

print("\nGrouped title distribution:")
print(combined['Title'].value_counts())

# %% [markdown]
# ### 3.2 Family Size & Solo Traveler Flag
#
# **ELI10:** We already know how many siblings/spouses (SibSp) and parents/children
# (Parch) each passenger had aboard. By adding those together (plus the passenger
# themselves), we get the total family size. We also flag passengers who were
# completely alone — historically, solo travelers had a harder time during the
# evacuation because they lacked a group advocating for their spot in a lifeboat.

# %%
combined['FamilySize'] = combined['SibSp'] + combined['Parch'] + 1
combined['IsAlone']    = (combined['FamilySize'] == 1).astype(int)

# Create bucketed family categories
def family_category(size):
    if size == 1:
        return 'Solo'
    elif size <= 4:
        return 'Small'
    else:
        return 'Large'

combined['FamilyCategory'] = combined['FamilySize'].apply(family_category)

print("Family size distribution:")
print(combined['FamilyCategory'].value_counts())
print(f"\nSolo travelers: {combined['IsAlone'].sum()} ({combined['IsAlone'].mean()*100:.1f}%)")

# %% [markdown]
# ### 3.3 Deck Extraction from Cabin Numbers
#
# **ELI10:** The Cabin column (like "C85" or "B58") starts with a letter that
# tells us which deck the passenger was on. Higher decks (A, B, C) were closer
# to the top of the ship and tended to be first-class cabins — closer to the
# lifeboats. Most passengers don't have a cabin listed, so we label those "U"
# for Unknown. Even "unknown" itself is informative: it usually means a lower-class
# ticket without an assigned cabin.

# %%
combined['Deck'] = combined['Cabin'].apply(
    lambda x: str(x)[0] if pd.notna(x) else 'U'
)

# Some decks appear very rarely; collapse T and G into U
combined['Deck'] = combined['Deck'].replace({'T': 'U', 'G': 'U'})

print("Deck distribution:")
print(combined['Deck'].value_counts().sort_index())

# %% [markdown]
# ### 3.4 Ticket Frequency
#
# **ELI10:** Some ticket numbers appear more than once because families or
# traveling companions shared the same ticket. The number of people on a ticket
# gives us another angle on group size — distinct from the SibSp/Parch family
# count, because unrelated companions also shared tickets.

# %%
ticket_counts = combined['Ticket'].value_counts()
combined['TicketFreq'] = combined['Ticket'].map(ticket_counts)

print("Ticket frequency stats:")
print(combined['TicketFreq'].describe())

# %% [markdown]
# ### 3.5 Fare Per Person
#
# **ELI10:** A single fare might have covered an entire family. Dividing the
# fare by the number of people on that ticket gives us a better picture of
# each individual's economic standing — which correlates directly with cabin
# quality and proximity to lifeboats.

# %%
combined['FarePerPerson'] = combined['Fare'] / combined['TicketFreq']
combined['FarePerPerson'] = combined['FarePerPerson'].fillna(combined['FarePerPerson'].median())

print("Fare per person stats:")
print(combined['FarePerPerson'].describe())

# %% [markdown]
# ### 3.6 Intelligent Missing Value Imputation
#
# **ELI10:** Some passenger records are incomplete — missing age, fare, or
# embarkation port. Instead of just plugging in the overall average (which
# ignores differences between, say, a first-class "Mrs." and a third-class "Mr."),
# we fill in ages using the median age of passengers with the *same ticket class
# and title*. This gives us much more accurate estimates.

# %%
# --- Age imputation: median by Pclass × Title ---
print("Missing Age values BEFORE imputation:", combined['Age'].isnull().sum())

age_medians = combined.groupby(['Pclass', 'Title'])['Age'].median()
print("\nMedian ages by Pclass × Title:")
print(age_medians.unstack().round(1))

def impute_age(row):
    if pd.isnull(row['Age']):
        try:
            return age_medians[row['Pclass'], row['Title']]
        except KeyError:
            return combined['Age'].median()
    return row['Age']

combined['Age'] = combined.apply(impute_age, axis=1)
print(f"\nMissing Age values AFTER imputation: {combined['Age'].isnull().sum()}")

# %%
# --- Fare imputation: median by Pclass ---
print(f"Missing Fare values: {combined['Fare'].isnull().sum()}")
combined['Fare'] = combined.groupby('Pclass')['Fare'].transform(
    lambda x: x.fillna(x.median())
)
print(f"After imputation:    {combined['Fare'].isnull().sum()}")

# %%
# --- Embarked imputation: mode (most common port) ---
print(f"Missing Embarked values: {combined['Embarked'].isnull().sum()}")
combined['Embarked'] = combined['Embarked'].fillna(combined['Embarked'].mode()[0])
print(f"After imputation:        {combined['Embarked'].isnull().sum()}")

# %% [markdown]
# ### 3.7 Age Binning & Fare Binning
#
# **ELI10:** Instead of feeding raw age numbers (like 22.5 or 38) into our
# model, we group passengers into age brackets: Child, Teenager, Young Adult,
# Adult, and Senior. This reduces noise and helps the model learn patterns like
# "children were prioritized for lifeboats." We do the same for fares.

# %%
# Age bins
combined['AgeBin'] = pd.cut(
    combined['Age'],
    bins=[0, 12, 18, 35, 55, 100],
    labels=['Child', 'Teenager', 'YoungAdult', 'Adult', 'Senior']
)

print("Age bin distribution:")
print(combined['AgeBin'].value_counts().sort_index())

# %%
# Fare bins (quantile-based for even distribution)
combined['FareBin'] = pd.qcut(
    combined['Fare'],
    q=5,
    labels=['VeryLow', 'Low', 'Medium', 'High', 'VeryHigh'],
    duplicates='drop'
)

print("Fare bin distribution:")
print(combined['FareBin'].value_counts().sort_index())

# %% [markdown]
# ### 3.8 Interaction Features
#
# **ELI10:** Sometimes the *combination* of two things matters more than either
# one alone. A young boy (Age) in first class (Pclass) had a very different
# survival chance than an adult man in third class. We create a few of these
# "combination" features so the model can pick up on these joint effects.

# %%
# Sex × Pclass interaction
combined['Sex_Pclass'] = combined['Sex'] + '_' + combined['Pclass'].astype(str)

# Age × Class interaction (numeric)
combined['Age_Pclass'] = combined['Age'] * combined['Pclass']

print("Sex × Pclass distribution:")
print(combined['Sex_Pclass'].value_counts())

# %% [markdown]
# ### 3.9 Encoding Categorical Variables
#
# **ELI10:** Models only understand numbers, not words like "male" or "Southampton."
# So we convert every text-based column into numbers. For columns with only two
# categories (like Sex), we assign 0 and 1. For columns with more categories,
# we create separate yes/no columns for each option (one-hot encoding).

# %%
# Label encoding for binary/ordinal features
label_cols = ['Sex', 'Title', 'Deck', 'FamilyCategory', 'AgeBin', 'FareBin', 'Sex_Pclass']
le_dict = {}

for col in label_cols:
    le = LabelEncoder()
    combined[col + '_enc'] = le.fit_transform(combined[col].astype(str))
    le_dict[col] = le
    print(f"Encoded {col}: {dict(zip(le.classes_, le.transform(le.classes_)))}")

# %%
# One-hot encoding for Embarked
embarked_dummies = pd.get_dummies(combined['Embarked'], prefix='Embarked', dtype=int)
combined = pd.concat([combined, embarked_dummies], axis=1)

print("Embarked one-hot columns added:", list(embarked_dummies.columns))

# %% [markdown]
# ### 3.10 Final Feature Selection & Train/Test Split
#
# **ELI10:** We've built a lot of new columns. Now we pick the best ones and
# drop the rest (names, raw text, IDs). Then we split our combined data back
# into the training set (with answers) and the test set (without answers).

# %%
# Features to use in modeling
feature_columns = [
    'Pclass',
    'Age',
    'SibSp',
    'Parch',
    'Fare',
    'FamilySize',
    'IsAlone',
    'TicketFreq',
    'FarePerPerson',
    'Age_Pclass',
    'Sex_enc',
    'Title_enc',
    'Deck_enc',
    'FamilyCategory_enc',
    'AgeBin_enc',
    'FareBin_enc',
    'Sex_Pclass_enc',
    'Embarked_C',
    'Embarked_Q',
    'Embarked_S',
]

# Split back into train / test
train = combined[combined['Dataset'] == 'train'].copy()
test  = combined[combined['Dataset'] == 'test'].copy()

X_train = train[feature_columns]
y_train = train['Survived'].astype(int)
X_test  = test[feature_columns]

print(f"Training features shape: {X_train.shape}")
print(f"Test features shape:     {X_test.shape}")
print(f"\nSurvival rate in training set: {y_train.mean()*100:.1f}%")

# %%
# Scale features for models that benefit from normalization (LogReg, SVM)
scaler = StandardScaler()
X_train_scaled = pd.DataFrame(
    scaler.fit_transform(X_train),
    columns=feature_columns,
    index=X_train.index
)
X_test_scaled = pd.DataFrame(
    scaler.transform(X_test),
    columns=feature_columns,
    index=X_test.index
)

print("✅ Feature scaling complete.")

# %% [markdown]
# ## 4. Exploratory Visualizations
#
# **ELI10:** Before we train models, we look at pictures of the data.
# Charts and graphs help us confirm that the features we built actually
# relate to survival. If a feature shows no difference between survivors
# and non-survivors, it probably won't help the model.

# %%
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle('Survival Patterns Across Key Features', fontsize=16, fontweight='bold')

# 1. Survival by Sex
sns.countplot(data=train, x='Sex', hue='Survived', ax=axes[0, 0], palette='Set2')
axes[0, 0].set_title('Survival by Sex')

# 2. Survival by Pclass
sns.countplot(data=train, x='Pclass', hue='Survived', ax=axes[0, 1], palette='Set2')
axes[0, 1].set_title('Survival by Ticket Class')

# 3. Age distribution by survival
sns.histplot(data=train, x='Age', hue='Survived', kde=True, ax=axes[0, 2], palette='Set2')
axes[0, 2].set_title('Age Distribution by Survival')

# 4. Survival by Family Size
sns.countplot(data=train, x='FamilySize', hue='Survived', ax=axes[1, 0], palette='Set2')
axes[1, 0].set_title('Survival by Family Size')

# 5. Survival by Title
sns.countplot(data=train, x='Title', hue='Survived', ax=axes[1, 1], palette='Set2',
              order=['Mr', 'Miss', 'Mrs', 'Master', 'Officer', 'Royalty'])
axes[1, 1].set_title('Survival by Title')

# 6. Fare distribution by survival
sns.boxplot(data=train, x='Survived', y='Fare', ax=axes[1, 2], palette='Set2')
axes[1, 2].set_title('Fare Distribution by Survival')

plt.tight_layout()
plt.savefig('survival_patterns.png', dpi=150, bbox_inches='tight')
plt.close()
print("📊 Visualization saved as survival_patterns.png")

# %%
# Correlation heatmap for engineered features
fig, ax = plt.subplots(figsize=(14, 10))
corr_matrix = X_train.corr()
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
sns.heatmap(
    corr_matrix, mask=mask, annot=True, fmt='.2f',
    cmap='RdBu_r', center=0, linewidths=0.5, ax=ax,
    cbar_kws={'shrink': 0.8}
)
ax.set_title('Feature Correlation Matrix', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('correlation_matrix.png', dpi=150, bbox_inches='tight')
plt.close()
print("📊 Correlation matrix saved as correlation_matrix.png")

# %% [markdown]
# ## 5. Model Training with Stratified K-Fold Cross-Validation
#
# **ELI10:** We test multiple prediction methods (models) to see which one
# is best. To make sure our results are trustworthy and not just lucky, we
# use a technique called "Stratified K-Fold" — it splits the training data
# into 10 equal slices, trains on 9 of them, tests on the remaining 1, and
# repeats this 10 times so every slice gets a turn being the test. This
# guarantees each split has the same ratio of survivors to non-survivors.

# %%
# Define cross-validation strategy
cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

# %%
# Define baseline and advanced models
models = {
    # ── Baseline Models ──
    'Logistic Regression': LogisticRegression(
        max_iter=2000, random_state=42, C=1.0, solver='lbfgs'
    ),
    'Decision Tree': DecisionTreeClassifier(
        max_depth=5, random_state=42
    ),
    'SVM (RBF Kernel)': SVC(
        kernel='rbf', probability=True, random_state=42, C=1.0
    ),

    # ── Advanced Ensemble / Boosting Models ──
    'Random Forest': RandomForestClassifier(
        n_estimators=300, max_depth=7, min_samples_split=4,
        min_samples_leaf=2, random_state=42, n_jobs=-1
    ),
    'Gradient Boosting': GradientBoostingClassifier(
        n_estimators=200, max_depth=4, learning_rate=0.1,
        subsample=0.8, random_state=42
    ),
    'XGBoost': XGBClassifier(
        n_estimators=300, max_depth=4, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        reg_alpha=0.1, reg_lambda=1.0,
        random_state=42, eval_metric='logloss',
        use_label_encoder=False, verbosity=0
    ),
    'LightGBM': LGBMClassifier(
        n_estimators=300, max_depth=5, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        reg_alpha=0.1, reg_lambda=1.0,
        random_state=42, verbose=-1
    ),
}

# %%
# Evaluate all models
results = {}

print("=" * 75)
print(f"{'Model':<25} {'CV Accuracy':>14} {'Std Dev':>10} {'Log Loss':>12}")
print("=" * 75)

for name, model in models.items():
    # Use scaled data for linear/SVM models, raw for tree-based
    if name in ['Logistic Regression', 'SVM (RBF Kernel)']:
        X_cv = X_train_scaled
    else:
        X_cv = X_train

    # Cross-validated accuracy
    acc_scores = cross_val_score(model, X_cv, y_train, cv=cv, scoring='accuracy')

    # Cross-validated log loss (negative log loss in sklearn)
    ll_scores = cross_val_score(model, X_cv, y_train, cv=cv, scoring='neg_log_loss')

    mean_acc = acc_scores.mean() * 100
    std_acc  = acc_scores.std() * 100
    mean_ll  = -ll_scores.mean()

    results[name] = {
        'accuracy': mean_acc,
        'std': std_acc,
        'log_loss': mean_ll,
        'acc_scores': acc_scores
    }

    print(f"{name:<25} {mean_acc:>12.2f}% {std_acc:>9.2f}% {mean_ll:>11.4f}")

print("=" * 75)

# %% [markdown]
# ## 6. Hyperparameter Tuning — Optimizing the Top Performers
#
# **ELI10:** The models above used reasonable default settings, but we can
# often squeeze out better performance by fine-tuning their knobs (called
# "hyperparameters"). We try many combinations systematically using
# GridSearchCV, which tests every combination and picks the winner based
# on cross-validated accuracy.

# %%
print("🔧 Tuning XGBoost...")

xgb_param_grid = {
    'n_estimators':     [200, 300, 500],
    'max_depth':        [3, 4, 5],
    'learning_rate':    [0.03, 0.05, 0.1],
    'subsample':        [0.8],
    'colsample_bytree': [0.8],
    'reg_alpha':        [0.1],
    'reg_lambda':       [1.0],
}

xgb_grid = GridSearchCV(
    XGBClassifier(
        random_state=42, eval_metric='logloss',
        use_label_encoder=False, verbosity=0
    ),
    param_grid=xgb_param_grid,
    cv=cv,
    scoring='accuracy',
    n_jobs=-1,
    verbose=0
)

xgb_grid.fit(X_train, y_train)

print(f"   Best CV Accuracy: {xgb_grid.best_score_*100:.2f}%")
print(f"   Best Parameters:  {xgb_grid.best_params_}")

best_xgb = xgb_grid.best_estimator_

# %%
print("\n🔧 Tuning LightGBM...")

lgbm_param_grid = {
    'n_estimators':     [200, 300, 500],
    'max_depth':        [4, 5, 6],
    'learning_rate':    [0.03, 0.05, 0.1],
    'subsample':        [0.8],
    'colsample_bytree': [0.8],
    'reg_alpha':        [0.1],
    'reg_lambda':       [1.0],
}

lgbm_grid = GridSearchCV(
    LGBMClassifier(random_state=42, verbose=-1),
    param_grid=lgbm_param_grid,
    cv=cv,
    scoring='accuracy',
    n_jobs=-1,
    verbose=0
)

lgbm_grid.fit(X_train, y_train)

print(f"   Best CV Accuracy: {lgbm_grid.best_score_*100:.2f}%")
print(f"   Best Parameters:  {lgbm_grid.best_params_}")

best_lgbm = lgbm_grid.best_estimator_

# %%
print("\n🔧 Tuning Gradient Boosting...")

gb_param_grid = {
    'n_estimators':    [150, 200, 300],
    'max_depth':       [3, 4, 5],
    'learning_rate':   [0.03, 0.05, 0.1],
    'subsample':       [0.8],
    'min_samples_split': [4],
}

gb_grid = GridSearchCV(
    GradientBoostingClassifier(random_state=42),
    param_grid=gb_param_grid,
    cv=cv,
    scoring='accuracy',
    n_jobs=-1,
    verbose=0
)

gb_grid.fit(X_train, y_train)

print(f"   Best CV Accuracy: {gb_grid.best_score_*100:.2f}%")
print(f"   Best Parameters:  {gb_grid.best_params_}")

best_gb = gb_grid.best_estimator_

# %% [markdown]
# ## 7. Ensemble Architecture — Stacking & Voting
#
# **ELI10:** Instead of trusting a single model, we let our best models
# "vote" on each passenger's fate. Some models are better at spotting certain
# patterns than others, so combining them usually gives more accurate predictions
# than any individual model alone. We use two ensemble strategies:
# - **Soft Voting:** Each model gives a probability, and we average them.
# - **Stacking:** A "meta-model" learns how to best combine the base models' outputs.

# %%
# Soft Voting Ensemble
voting_clf = VotingClassifier(
    estimators=[
        ('xgb',  best_xgb),
        ('lgbm', best_lgbm),
        ('gb',   best_gb),
        ('rf',   RandomForestClassifier(
            n_estimators=300, max_depth=7, min_samples_split=4,
            min_samples_leaf=2, random_state=42, n_jobs=-1
        )),
    ],
    voting='soft',
    n_jobs=-1
)

voting_scores = cross_val_score(voting_clf, X_train, y_train, cv=cv, scoring='accuracy')
voting_ll     = cross_val_score(voting_clf, X_train, y_train, cv=cv, scoring='neg_log_loss')

print(f"Soft Voting Ensemble — CV Accuracy: {voting_scores.mean()*100:.2f}% "
      f"(±{voting_scores.std()*100:.2f}%), Log Loss: {-voting_ll.mean():.4f}")

# %%
# Stacking Ensemble (meta-learner: Logistic Regression)
stacking_clf = StackingClassifier(
    estimators=[
        ('xgb',  best_xgb),
        ('lgbm', best_lgbm),
        ('gb',   best_gb),
        ('rf',   RandomForestClassifier(
            n_estimators=300, max_depth=7, min_samples_split=4,
            min_samples_leaf=2, random_state=42, n_jobs=-1
        )),
    ],
    final_estimator=LogisticRegression(max_iter=2000, random_state=42),
    cv=cv,
    n_jobs=-1,
    passthrough=False
)

stacking_scores = cross_val_score(stacking_clf, X_train, y_train, cv=cv, scoring='accuracy')
stacking_ll     = cross_val_score(stacking_clf, X_train, y_train, cv=cv, scoring='neg_log_loss')

print(f"Stacking Ensemble   — CV Accuracy: {stacking_scores.mean()*100:.2f}% "
      f"(±{stacking_scores.std()*100:.2f}%), Log Loss: {-stacking_ll.mean():.4f}")

# %% [markdown]
# ## 8. Consolidated Results & Best Model Selection
#
# **ELI10:** We line up all the models side by side — baselines, tuned models,
# and ensembles — and pick the overall winner based on the highest cross-validated
# accuracy with the lowest variance.

# %%
# Add tuned and ensemble results
results['XGBoost (Tuned)'] = {
    'accuracy': xgb_grid.best_score_ * 100,
    'std': cross_val_score(best_xgb, X_train, y_train, cv=cv, scoring='accuracy').std() * 100,
    'log_loss': -cross_val_score(best_xgb, X_train, y_train, cv=cv, scoring='neg_log_loss').mean(),
}
results['LightGBM (Tuned)'] = {
    'accuracy': lgbm_grid.best_score_ * 100,
    'std': cross_val_score(best_lgbm, X_train, y_train, cv=cv, scoring='accuracy').std() * 100,
    'log_loss': -cross_val_score(best_lgbm, X_train, y_train, cv=cv, scoring='neg_log_loss').mean(),
}
results['Gradient Boosting (Tuned)'] = {
    'accuracy': gb_grid.best_score_ * 100,
    'std': cross_val_score(best_gb, X_train, y_train, cv=cv, scoring='accuracy').std() * 100,
    'log_loss': -cross_val_score(best_gb, X_train, y_train, cv=cv, scoring='neg_log_loss').mean(),
}
results['Soft Voting Ensemble'] = {
    'accuracy': voting_scores.mean() * 100,
    'std': voting_scores.std() * 100,
    'log_loss': -voting_ll.mean(),
}
results['Stacking Ensemble'] = {
    'accuracy': stacking_scores.mean() * 100,
    'std': stacking_scores.std() * 100,
    'log_loss': -stacking_ll.mean(),
}

# Build comparison table
comparison_df = pd.DataFrame({
    'Model': results.keys(),
    'CV Accuracy (%)': [r['accuracy'] for r in results.values()],
    'Std Dev (%)': [r['std'] for r in results.values()],
    'Log Loss': [r['log_loss'] for r in results.values()],
}).sort_values('CV Accuracy (%)', ascending=False).reset_index(drop=True)

comparison_df.index += 1
comparison_df.index.name = 'Rank'

print("=" * 80)
print("FULL MODEL PERFORMANCE COMPARISON")
print("=" * 80)
print(comparison_df.to_string())

# %%
# Identify the winning model
best_model_name = comparison_df.iloc[0]['Model']
print(f"\n🏆 Best performing model: {best_model_name}")
print(f"   Accuracy: {comparison_df.iloc[0]['CV Accuracy (%)']:.2f}%")
print(f"   Log Loss: {comparison_df.iloc[0]['Log Loss']:.4f}")

# %% [markdown]
# ## 9. Feature Importance Analysis
#
# **ELI10:** Which features mattered most to the winning model? This chart
# shows us the answer. The longer the bar, the more that feature helped the
# model make correct predictions. This validates our feature engineering work —
# if the features we carefully constructed rank high, our engineering paid off.

# %%
# Train the best tuned XGBoost on full training data for feature importance
best_xgb.fit(X_train, y_train)

importances = pd.Series(best_xgb.feature_importances_, index=feature_columns)
importances = importances.sort_values(ascending=True)

fig, ax = plt.subplots(figsize=(10, 8))
importances.plot(kind='barh', ax=ax, color=sns.color_palette('viridis', len(importances)))
ax.set_title('XGBoost Feature Importance (Tuned Model)', fontsize=14, fontweight='bold')
ax.set_xlabel('Importance Score')
plt.tight_layout()
plt.savefig('feature_importance.png', dpi=150, bbox_inches='tight')
plt.close()
print("📊 Feature importance chart saved as feature_importance.png")

# %% [markdown]
# ## 10. Final Submission Generation
#
# **ELI10:** Time for the real exam. We use our best model (trained on all
# the training data) to predict survival for the 418 test passengers, then
# format the results exactly the way Kaggle expects: a CSV file with two
# columns — PassengerId and Survived (0 or 1).

# %%
# Select the final model — use the ensemble or best single model
# We'll use the Soft Voting Ensemble as our final submission model
final_model = voting_clf
final_model.fit(X_train, y_train)

# Generate predictions
test_predictions = final_model.predict(X_test)

# Create submission file
submission = pd.DataFrame({
    'PassengerId': test_passenger_ids,
    'Survived': test_predictions.astype(int)
})

# Validate format against gender_submission.csv template
template = pd.read_csv('gender_submission.csv')
assert list(submission.columns) == list(template.columns), "Column mismatch!"
assert len(submission) == len(template), "Row count mismatch!"
assert submission['Survived'].isin([0, 1]).all(), "Invalid survival values!"

submission.to_csv('submission.csv', index=False)

print("✅ Submission file generated: submission.csv")
print(f"   Passengers: {len(submission)}")
print(f"   Predicted survivors: {submission['Survived'].sum()} ({submission['Survived'].mean()*100:.1f}%)")
print(f"   Predicted non-survivors: {(1 - submission['Survived']).sum()} ({(1 - submission['Survived']).mean()*100:.1f}%)")

# %%
# Quick sanity check — preview
print("\nSubmission preview (first 10 rows):")
print(submission.head(10).to_string(index=False))

# %%
# Also generate a submission using the best single model (XGBoost Tuned) for comparison
best_xgb.fit(X_train, y_train)
xgb_predictions = best_xgb.predict(X_test)

submission_xgb = pd.DataFrame({
    'PassengerId': test_passenger_ids,
    'Survived': xgb_predictions.astype(int)
})
submission_xgb.to_csv('submission_xgboost.csv', index=False)

# Agreement analysis
agreement = (test_predictions == xgb_predictions).mean() * 100
print(f"\n📋 Ensemble vs XGBoost agreement: {agreement:.1f}%")
print(f"   Ensemble survivors:  {submission['Survived'].sum()}")
print(f"   XGBoost survivors:   {submission_xgb['Survived'].sum()}")
