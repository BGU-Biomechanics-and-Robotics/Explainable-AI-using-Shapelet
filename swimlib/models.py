"""Training, saving and loading the learning-shapelets models."""
from tslearn.shapelets import LearningShapelets

from .config import MODELS_DIR


def fit_shapelets(X_train, y_train, n_shapelets_per_size, max_iter, random_state):
    """n_shapelets_per_size = {shapelet length (timestamps): number of shapelets}."""
    model = LearningShapelets(n_shapelets_per_size=n_shapelets_per_size, max_iter=max_iter,
                              random_state=random_state, verbose=0)
    return model.fit(X_train, y_train)


def save_model(model, angle):
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model.to_pickle(str(MODELS_DIR / f'{angle}.pkl'))


def load_model(angle):
    return LearningShapelets.from_pickle(str(MODELS_DIR / f'{angle}.pkl'))
