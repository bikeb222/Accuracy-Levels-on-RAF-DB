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

RAF_MEAN = [0.57535914, 0.44928582, 0.40079932]
RAF_STD = [0.20735591, 0.18981615, 0.18132027]
