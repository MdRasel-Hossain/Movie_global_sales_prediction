# Importing necessary libraries

import pandas as pd
import numpy as np

import pandas as pd
from scipy.stats import randint
# Sklearn preprocessing

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

# Regression

from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.ensemble import VotingRegressor, StackingRegressor
from sklearn.model_selection import RandomizedSearchCV
#Metrics

from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.model_selection import KFold, cross_val_score, GridSearchCV

import warnings
warnings.filterwarnings ('ignore')

#LOADING DATASET

df = pd.read_csv('C:\\Users\\HP\\Desktop\\ML_project\\vgsales.csv')

#Handling Missing Values
df['Year'] = df['Year'].fillna(df['Year'].median())
df['Year'] = df['Year'].round().astype(int)
df['Publisher'] = df['Publisher'].fillna('Unknown')
# Feature Engineering
#=========================
current_year = 2025
df['Game_Age'] = current_year - df['Year']

# Feature drop and target variable

X = df.drop(['Global_Sales', 'Rank', 'Name'], axis=1)
y = df['Global_Sales']

#Feature Selection

num_features = ['NA_Sales', 'EU_Sales', 'JP_Sales', 'Other_Sales', 'Game_Age']
cat_features = ['Platform', 'Genre', 'Publisher']

# Numerical and Categorical Transormation

num_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

cat_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='constant', fill_value='Unknown')),
    ('Encoder', OneHotEncoder(handle_unknown='ignore'))
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', num_transformer, num_features),
        ('cat', cat_transformer, cat_features)
    ])


model = LinearRegression()
final_pipe = Pipeline(steps=[('preprocess', preprocessor), ('model', model)])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
final_pipe.fit(X_train, y_train)
y_pred = final_pipe.predict(X_test)

# Evaluate the model
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print(f"RMSE: {rmse:.4f}")
print(f"R2 Score: {r2:.4f}")

# Save the model
import pickle
with open("global_sales_prediction.pkl", "wb") as f:
    pickle.dump(final_pipe, f)

print("✅ Linear Regression pipeline saved as global_sales_prediction.pkl")