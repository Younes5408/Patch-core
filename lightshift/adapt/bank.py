"""Deux vues par image normale pour B1 ; l'ombrage est la famille tenue à l'écart."""
from lightshift.data.shifts import Condition, REFERENCE, VALIDATION_PARAMS, apply_shift, image_seed


def bank_views(seed):
    conditions = [Condition(family, value) for family in ('gamma', 'brightness', 'contrast', 'color_temp')
                  for value in VALIDATION_PARAMS[family]]

    def augment(image, image_id):
        condition = conditions[image_seed(seed, REFERENCE, image_id) % len(conditions)]
        return [image, apply_shift(image, condition, image_seed(seed, condition, image_id))]
    return augment
