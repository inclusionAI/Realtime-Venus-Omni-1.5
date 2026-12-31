"""Full-split checks for the four public Full-Duplex-Bench v1.5 archives."""

import hashlib


# https://drive.google.com/drive/folders/1ReqGkU-oGC1CCm_U9boPqH5jRt0PNJAs
# Each ZIP has consecutive decimal IDs starting at 1. user_backchannel.zip ends at 98.
# The digest covers the raw SHA-256 digests of each WAV, ordered by ID then variant.
RELEASE = {
    "user_interruption": (200, "bf53d5d2954aa14dd14d8cfd030b2f92575c35dfb5ea5533e279407f7cf96b47"),
    "user_backchannel": (98, "c771c86bf10aeac5d4e3f090ae9b02ee59cd62610180ca5d6ab6174b15c3024b"),
    "talking_to_other": (100, "fc4dc688b135ef15df0985791fc2fdf2b66274ab21340f865d7d809b7c41844c"),
    "background_speech": (100, "f75f6a6e23d430bc8ffe5f71c489075d66d3d49e53d066f5d5df48c1a476c593"),
}


def validate_full_split(data, tasks):
    """Check coverage before reading audio and return the required prediction IDs."""
    required = {}
    for task in tasks:
        count, _ = RELEASE[task]
        expected = {str(i) for i in range(1, count + 1)}
        folder = data / task
        if not folder.is_dir():
            raise ValueError(f"Incomplete full split for {task}: missing task directory")
        actual = {p.name for p in folder.iterdir() if p.name.isdecimal() and p.is_dir()}
        if actual != expected:
            missing = sorted(expected - actual, key=int)[:5]
            extra = sorted(actual - expected, key=int)[:5]
            raise ValueError(f"Incomplete full split for {task}: expected IDs 1–{count}, "
                             f"found {len(actual)}. First missing IDs: {missing}, unexpected: {extra}")
        required[task] = expected

    for task, ids in required.items():
        digest = hashlib.sha256()
        for case in sorted(ids, key=int):
            for name in ("input.wav", "clean_input.wav"):
                path = data / task / case / name
                with path.open("rb") as stream:
                    digest.update(hashlib.file_digest(stream, "sha256").digest())
        if digest.hexdigest() != RELEASE[task][1]:
            raise ValueError(f"Full split audio mismatch for {task}. Restore the original WAVs from {task}.zip")
    return required
