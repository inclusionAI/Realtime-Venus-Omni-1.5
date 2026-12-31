"""Keep the ViSpeak smoke sample separate from the full 800 predictions."""

SAMPLE = ("Gesture_Understanding", 0)


def prediction(root, label):
    task, index = SAMPLE
    path = root / label / task / f"{index:04d}.json"
    if list((root / label).glob("*/????.json")) != [path] or not path.is_file():
        raise ValueError("Expected exactly the ViSpeak smoke prediction")
    return task, index, path
