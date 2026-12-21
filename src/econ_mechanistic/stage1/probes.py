"""Nested grouped ridge probes. All results are correlational."""
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold, GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def fit_probe(train_x, train_y, train_groups, validation_x, validation_y, validation_groups, settings):
    x, y = np.asarray(train_x), np.asarray(train_y)
    vx, vy = np.asarray(validation_x), np.asarray(validation_y)
    groups = np.asarray(train_groups)
    if set(groups) & set(validation_groups):
        raise ValueError('Probe dependency clusters cross train/validation')
    if len(x) != len(y) or len(x) != len(groups) or len(vx) != len(vy) or len(vx) != len(validation_groups):
        raise ValueError('Probe arrays must preserve row alignment')
    if not all(np.isfinite(a).all() for a in (x, y, vx, vy)):
        raise ValueError('Probe inputs must be finite')
    outer = GroupKFold(n_splits=settings['outer_folds'])
    predicted = np.full(y.shape, np.nan, dtype=float)
    records = []
    def search():
        return GridSearchCV(make_pipeline(StandardScaler(), Ridge()),
                            {'ridge__alpha': settings['alpha_grid']},
                            cv=GroupKFold(n_splits=settings['inner_folds']), scoring='r2', error_score='raise')
    for train, held in outer.split(x, y, groups):
        estimator = search().fit(x[train], y[train], groups=groups[train])
        predicted[held] = estimator.predict(x[held])
        records.append({'train_clusters': sorted(set(groups[train].tolist())),
                        'held_clusters': sorted(set(groups[held].tolist())),
                        'alpha': estimator.best_params_['ridge__alpha']})
    final = search().fit(x, y, groups=groups)
    validation = final.predict(vx)
    return final.best_estimator_, {'interpretation': 'correlational', 'outer_predictions': predicted.tolist(),
                                 'outer_r2': float(r2_score(y, predicted)), 'folds': records,
                                 'validation_predictions': validation.tolist(),
                                 'validation_r2': float(r2_score(vy, validation)),
                                 'alpha': final.best_params_['ridge__alpha'],
                                 'training_clusters': len(set(groups)), 'validation_clusters': len(set(validation_groups))}
