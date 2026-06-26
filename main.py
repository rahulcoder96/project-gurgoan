import os
import joblib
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

MODEL_FILE="model.pkl"
PIPELINE_FILE="pipeline.pkl"

def bulid_pipeline(num_attribs, cat_attribs):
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
        ("num", num_pipeline, num_attribs),
        ("cat", cat_pipeline, cat_attribs)
    ])
    
    return full_pipeline

if not os.path.exists(MODEL_FILE) or not os.path.exists(PIPELINE_FILE):
    # 1.load the dataset
    housing=pd.read_csv("housing.csv")

    # 2. Create a stratified test set
    housing["income_cat"]=pd.cut(housing["median_income"],
                                  bins=[0., 1.5, 3.0, 4.5, 6., np.inf],
                                  labels=[1, 2, 3, 4, 5])


    split=StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)

    for train_index,test_index in split.split(housing, housing["income_cat"]):
        housing.loc[test_index].drop("income_cat", axis=1).to_csv("input_data.csv",index=False)
        housing=housing.loc[train_index].drop("income_cat", axis=1) #we will work on this data
        

    housing_labels = housing["median_house_value"].copy()
    housing_featues= housing.drop("median_house_value", axis=1)

    num_attrbs = housing_featues.drop("ocean_proximity", axis=1).columns.tolist()
    cat_attribs = ["ocean_proximity"]

    pipeline = bulid_pipeline(num_attrbs, cat_attribs)

    housing_prepared = pipeline.fit_transform(housing)
    print(housing_prepared)


    model=RandomForestRegressor()
    model.fit(housing_prepared, housing_labels)

    joblib.dump(model, MODEL_FILE)
    joblib.dump(pipeline, PIPELINE_FILE)

    print("MODEL IS TRAINED CONGRATS!!")

else:
    # let's do inference
    model=joblib.load(MODEL_FILE)
    pipeline=joblib.load(PIPELINE_FILE)

    input_data=pd.read_csv("input_data.csv")
    transformed_input=pipeline.transform(input_data)
    predictions=model.predict(transformed_input)
    input_data["median_house_value"]=predictions

    input_data.to_csv("output.csv", index=False)
    print("Inference is done, check output.csv for results")