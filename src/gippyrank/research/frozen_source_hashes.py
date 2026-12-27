"""Source compatibility for consuming retained research artifacts."""

from collections.abc import Mapping

# Each entry pins a path, a recorded digest, and its reviewed current digest.
# New executions still hash their actual code.
_COMPATIBLE_SOURCE_HASHES: set[tuple[str, str, str]] = {
    # Frozen studies load retained teams and evidence. They never call the
    # current schedule's future FCS opponent lookup extended for postseason.
    (
        "src/gippyrank/posterior/snapshots.py",
        "796ab3d2fecefe2672a6edf5e1ad61aa86284c362b0427e9224fe9abe40d94f8",
        "a8934e54b846b7fe9104503ea67d9923c056ac42558bb5ede077dd72d8709269",
    ),
    # Issue #293 extends only the public methodology metadata projection.
    (
        "src/gippyrank/methodology.py",
        "290ecea0bcae13b3da1f6323256a1fc8fd7eaf4c7acef0ca4f9398755ca2ab6e",
        "39b280fd27f260a99f9ee5951cbd0ec4bbe70a29745a980f7832432b48375d64",
    ),
    # The 2026 Flex Week and title rematches fall after the frozen research cutoffs.
    # The archived evidence projection has neither status field. Both 2025
    # cutoffs reproduce the retained rows exactly with the shared status parser.
    (
        "src/gippyrank/data/game_evidence.py",
        "ca6bde8a2759e833cf7f5af898ba5f00a758254fbb39219c3ab056c1e0a945a3",
        "7d8c00eed7461ab7da6c199b23ee92f0a7bdd28588105585e148aa564c66b067",
    ),
    (
        "src/gippyrank/data/game_evidence.py",
        "abb8cae4121d90bc80b53043b2662403090bcf9f5eee2d43c9a334ca893ff292",
        "7d8c00eed7461ab7da6c199b23ee92f0a7bdd28588105585e148aa564c66b067",
    ),
    (
        "src/gippyrank/data/game_evidence.py",
        "20bbd52dbbfe610e608c4453620a1397696547e2dbfd4d62a6b450eafbbd575d",
        "7d8c00eed7461ab7da6c199b23ee92f0a7bdd28588105585e148aa564c66b067",
    ),
    (
        "src/gippyrank/data/game_evidence.py",
        "ca6bde8a2759e833cf7f5af898ba5f00a758254fbb39219c3ab056c1e0a945a3",
        "20bbd52dbbfe610e608c4453620a1397696547e2dbfd4d62a6b450eafbbd575d",
    ),
    (
        "src/gippyrank/data/game_evidence.py",
        "ca6bde8a2759e833cf7f5af898ba5f00a758254fbb39219c3ab056c1e0a945a3",
        "abb8cae4121d90bc80b53043b2662403090bcf9f5eee2d43c9a334ca893ff292",
    ),
    (
        "src/gippyrank/data/game_evidence.py",
        "abb8cae4121d90bc80b53043b2662403090bcf9f5eee2d43c9a334ca893ff292",
        "20bbd52dbbfe610e608c4453620a1397696547e2dbfd4d62a6b450eafbbd575d",
    ),
    (
        "src/gippyrank/research/issue_263_real_season_design.py",
        "74937040fe55009ed9eff204dadf8b2fbbebe14c21a9c5498b994454131796db",
        "577a2d4199218d0beb703c093192332797720ed5197ab89bb5ae392f60ebb555",
    ),
    (
        "src/gippyrank/research/issue_265_real_seasons.py",
        "d5e02b75ae7bbe0925dae1cffaf0f693fd407314a5822f92b92be5ae5ede334d",
        "9e6cd2db947e88bfa42e46502d1b07aa140b8c0c7eab7696e5e542f4fe6889e6",
    ),
    (
        "src/gippyrank/research/issue_267_analysis.py",
        "68b1760775c68dc2c8fda053266d08cf5d7e13f449b4feaad7395d3431547e05",
        "53684c498b276a365410335ce85ae30a406dac8a5e2a46b7459911599073b79f",
    ),
    (
        "src/gippyrank/research/issue_267_diagnostics.py",
        "ff184063674d13a40ac93a070f23309c6645029f69df77b7ba4f3ecb3dbd25ef",
        "89cfd6388052f64d320d72733d269c15f5ff0cbd85acd0de8ead976ae1787f07",
    ),
    (
        "src/gippyrank/research/issue_269_candidate.py",
        "4976152fb82fcdb369dbde196f684e12bb340cf5975a542c4586debda4d29204",
        "8a0bfee2864b10830a17bf0f76bf195bcef952e123b7396bc9d452c4b8ef5264",
    ),
    # Issue #297 moves unchanged validation and PMF calculations into shared code.
    (
        "src/gippyrank/performance_snapshot.py",
        "9433f64aebf7f1348b410d3050712ab276dda5a336f5bb3504a09ed6f3958e60",
        "36446abc88de965a6e867131e9d4cd211dd134c05b1f3e799d7f89907ac6906a",
    ),
    # Retained Record artifacts also pass the binary convergence check.
    (
        "src/gippyrank/quality_of_record_snapshot.py",
        "50350315b9adb348013be3430950cedd3854f0d0513d2151dd58c044ef87d555",
        "4b547fc8bee04fa510692f4bde9e7035445036da35defeac844b186b8b56134a",
    ),
}

# The retained executions predating the extraction did not list these modules.
# Require their audited bytes along with the compatible predecessor source.
EXTRACTED_SOURCE_HASHES = {
    "src/gippyrank/posterior/parity.py": "64e5cb843276e1f173f98888c89ab8f269f50280d3b254d8806e516cdfda9c90",
    "src/gippyrank/snapshot_artifacts.py": "fdabd26d11747a61c16179ab71f8ef489c51cc77ed5d27e8f92cf031dbb8bd58",
}
_EXTRACTED_FROM = {
    "src/gippyrank/posterior/parity.py": "src/gippyrank/research/issue_265_real_seasons.py",
    "src/gippyrank/snapshot_artifacts.py": "src/gippyrank/performance_snapshot.py",
}


def source_hash_matches(path: str, recorded: str, current: str) -> bool:
    return recorded == current or (path, recorded, current) in _COMPATIBLE_SOURCE_HASHES


def source_hashes_match(
    recorded: Mapping[str, str], current: Mapping[str, str]
) -> bool:
    return (
        recorded.keys() <= current.keys()
        and all(
            source_hash_matches(path, digest, current[path])
            for path, digest in recorded.items()
        )
        and all(
            _EXTRACTED_FROM.get(path) in recorded
            and current[path] == EXTRACTED_SOURCE_HASHES[path]
            for path in current.keys() - recorded.keys()
        )
    )
