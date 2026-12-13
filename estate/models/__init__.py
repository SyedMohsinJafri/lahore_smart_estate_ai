"""Registry of the three independent regression algorithms (dropdown order = this order)."""
from . import decision_tree, linear_regression, random_forest

REGISTRY = {
    decision_tree.KEY: decision_tree,
    linear_regression.KEY: linear_regression,
    random_forest.KEY: random_forest,
}
NAME_TO_KEY = {m.NAME: k for k, m in REGISTRY.items()}
MODEL_NAMES = [m.NAME for m in REGISTRY.values()]
