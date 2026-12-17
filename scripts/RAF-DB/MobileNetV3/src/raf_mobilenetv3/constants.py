CLASS_NAMES = [
    "surprise",
    "fear",
    "disgust",
    "happiness",
    "sadness",
    "anger",
    "neutral",
]

LABEL_TO_NAME = {index + 1: name for index, name in enumerate(CLASS_NAMES)}
NAME_TO_INDEX = {name: index for index, name in enumerate(CLASS_NAMES)}
NUM_CLASSES = len(CLASS_NAMES)
