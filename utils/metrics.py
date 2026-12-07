import numpy as np
from sklearn.metrics import confusion_matrix


def specificity(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """ Calculates the specifity of a model

    :param y_true: The true lables
    :param y_pred: The prediction labels
    :return: The specificity of the model
    """
    cm = confusion_matrix(y_true, y_pred)

    return cm[0, 0] / (cm[0, 0] + cm[0, 1])
