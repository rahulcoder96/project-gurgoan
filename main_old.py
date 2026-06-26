import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit,cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import root_mean_squared_error
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor


# 1.load the dataset
housing=pd.read_csv("housing.csv")

# 2. Create a stratified test set
housing["income_cat"]=pd.cut(housing["median_income"],
                              bins=[0., 1.5, 3.0, 4.5, 6., np.inf],
                              labels=[1, 2, 3, 4, 5])


split=StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)

for train_index,test_index in split.split(housing, housing["income_cat"]):
    strat_train_set=housing.loc[train_index].drop("income_cat", axis=1) #we will work on this data
    strat_test_set=housing.loc[test_index].drop("income_cat", axis=1) # set aside the test data

# we will work on the copy of training data
housing=strat_train_set.copy()

# 3.seperate featueres and labels
housing_labels = housing["median_house_value"].copy()
housing = housing.drop("median_house_value", axis=1)

print(housing,housing_labels)

# 4. list the numerical and categorical columns
num_attrbs = housing.drop("ocean_proximity", axis=1).columns.tolist()
cat_attribs = ["ocean_proximity"]

# 5.create a pipeline for numerical attributes

# for numerical columns
num_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# for categorical columns
cat_pipeline = Pipeline([
    ("onehot",OneHotEncoder(handle_unknown="ignore"))
])

# Construct the full pipeline
full_pipeline = ColumnTransformer([
    ("num", num_pipeline, num_attrbs),
    ("cat", cat_pipeline, cat_attribs)
])

# transform the data
housing_prepared = full_pipeline.fit_transform(housing)
print(housing_prepared)

# 7. Train a model

# Linear regresion Model
lin_reg = LinearRegression()
lin_reg.fit(housing_prepared, housing_labels)
lin_preds=lin_reg.predict(housing_prepared)
# lin_rmse=root_mean_squared_error(housing_labels, lin_preds)
lin_rmses=-cross_val_score(lin_reg, housing_prepared, housing_labels, scoring="neg_root_mean_squared_error", cv=10)

# print(f"the root mean squred error for linear regression model is {lin_rmse}")
print(pd.Series(lin_rmses).describe())

# Random Forest Model
random_forest_reg = RandomForestRegressor(n_estimators=100, random_state=42)
random_forest_reg.fit(housing_prepared, housing_labels)
random_forest_preds=random_forest_reg.predict(housing_prepared)
# random_forest_rmse=root_mean_squared_error(housing_labels, random_forest_preds)
random_forest_rmses=-cross_val_score(random_forest_reg, housing_prepared, housing_labels, scoring="neg_root_mean_squared_error", cv=10)

# print(f"the root mean squared error for random forest model is {random_forest_rmse}")
print(pd.Series(random_forest_rmses).describe())


# Decision Tree Model
dec_reg = DecisionTreeRegressor(random_state=42)
dec_reg.fit(housing_prepared, housing_labels)
dec_preds=dec_reg.predict(housing_prepared)
# dec_rmse=root_mean_squared_error(housing_labels, dec_preds)
dec_rmses=-cross_val_score(dec_reg, housing_prepared, housing_labels, scoring="neg_root_mean_squared_error", cv=10)

# print(f"the root mean squared error for Decision Tree model is {dec_rmse}")
print(pd.Series(dec_rmses).describe())
