from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.neighbors import KNeighborsRegressor
from xgboost import XGBRegressor

LINEAR = {"LinearRegression", "Ridge", "Lasso", "ElasticNet"}


def make_model(name, params):
    """Rebuild a model from the name and params stored in the experiment log."""
    p = dict(params)
    if name == "LinearRegression":
        return LinearRegression()
    if name == "Ridge":
        return Ridge(**p)
    if name == "Lasso":
        return Lasso(max_iter=50000, **p)
    if name == "ElasticNet":
        return ElasticNet(max_iter=50000, **p)
    if name == "KNeighborsRegressor":
        return KNeighborsRegressor(**p)
    if name == "RandomForestRegressor":
        return RandomForestRegressor(**p)
    if name == "XGBRegressor":
        return XGBRegressor(**p)
    raise ValueError(f"unknown model {name}")