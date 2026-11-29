"""Source compatibility for consuming retained research artifacts."""

from collections.abc import Mapping

# Match both digests for changes that leave the frozen research inputs and
# inference intact. New executions still hash their actual code.
_COMPATIBLE_SOURCE_HASHES: dict[str, tuple[str, str]] = {
    # Issue #293 extends only the public methodology metadata projection.
    "src/gippyrank/methodology.py": (
        "290ecea0bcae13b3da1f6323256a1fc8fd7eaf4c7acef0ca4f9398755ca2ab6e",
        "39b280fd27f260a99f9ee5951cbd0ec4bbe70a29745a980f7832432b48375d64",
    ),
    # Issue #290 changes game pairs outside the frozen research cutoffs.
    "src/gippyrank/data/game_evidence.py": (
        "ca6bde8a2759e833cf7f5af898ba5f00a758254fbb39219c3ab056c1e0a945a3",
        "abb8cae4121d90bc80b53043b2662403090bcf9f5eee2d43c9a334ca893ff292",
    ),
    "src/gippyrank/research/issue_263_real_season_design.py": (
        "74937040fe55009ed9eff204dadf8b2fbbebe14c21a9c5498b994454131796db",
        "577a2d4199218d0beb703c093192332797720ed5197ab89bb5ae392f60ebb555",
    ),
    "src/gippyrank/research/issue_265_real_seasons.py": (
        "d5e02b75ae7bbe0925dae1cffaf0f693fd407314a5822f92b92be5ae5ede334d",
        "eba67f2a6653cd851de0463e857169ca941db35221e9d59180accb861a9eee70",
    ),
    "src/gippyrank/research/issue_267_analysis.py": (
        "68b1760775c68dc2c8fda053266d08cf5d7e13f449b4feaad7395d3431547e05",
        "53684c498b276a365410335ce85ae30a406dac8a5e2a46b7459911599073b79f",
    ),
    "src/gippyrank/research/issue_267_diagnostics.py": (
        "ff184063674d13a40ac93a070f23309c6645029f69df77b7ba4f3ecb3dbd25ef",
        "89cfd6388052f64d320d72733d269c15f5ff0cbd85acd0de8ead976ae1787f07",
    ),
    "src/gippyrank/research/issue_269_candidate.py": (
        "4976152fb82fcdb369dbde196f684e12bb340cf5975a542c4586debda4d29204",
        "8a0bfee2864b10830a17bf0f76bf195bcef952e123b7396bc9d452c4b8ef5264",
    ),
}


def source_hash_matches(path: str, recorded: str, current: str) -> bool:
    return recorded == current or _COMPATIBLE_SOURCE_HASHES.get(path) == (
        recorded,
        current,
    )


def source_hashes_match(
    recorded: Mapping[str, str], current: Mapping[str, str]
) -> bool:
    return recorded.keys() == current.keys() and all(
        source_hash_matches(path, digest, current[path])
        for path, digest in recorded.items()
    )
