from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.feature_selection import VarianceThreshold
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

RANDOM_SEED = 42

def create_ridge() -> TransformedTargetRegressor:
    return TransformedTargetRegressor(
        regressor=make_pipeline(
            StandardScaler(),
            Ridge(alpha=1.0),
        ),
        transformer=StandardScaler(),
    )

def create_mlp() -> TransformedTargetRegressor:
    # One small, strongly regularized hidden layer: there are only a few hundred runs.
    mlp_regressor = MLPRegressor(
        hidden_layer_sizes=(4,),
        alpha=0.1,
        solver="lbfgs",
        max_iter=3000,
        random_state=RANDOM_SEED,
    )
    return TransformedTargetRegressor(
        regressor=make_pipeline(VarianceThreshold(), StandardScaler(), mlp_regressor),
        transformer=StandardScaler(),
    )

def create_random_forest() -> RandomForestRegressor:
    return RandomForestRegressor(
        n_estimators=200,
        min_samples_leaf=2,
        random_state=RANDOM_SEED,
    )

def create_extra_trees() -> ExtraTreesRegressor:
    return ExtraTreesRegressor(
        n_estimators=200,
        min_samples_leaf=2,
        random_state=RANDOM_SEED,
    )

MODEL_FACTORIES = {
    "dummy": lambda: DummyRegressor(strategy="mean"),
    "ridge": create_ridge,
    "mlp": create_mlp,
    "random_forest": create_random_forest,
    "extra_trees": create_extra_trees,
}
