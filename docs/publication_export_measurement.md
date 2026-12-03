# Publication export deployment measurements

Issue #299 compares the production publication build at `b8d9759`, the
merge of PR #298, with the lightweight export. Both builds used the same
106 retained ranking snapshots. They cover 13 complete Official slots across
all eight methodologies, plus the two Predictive preseason snapshots.

| Metric | Comprehensive V1 | Lightweight export |
| --- | ---: | ---: |
| Generated machine-readable bytes | 749,760,874 | 18,070,543 |
| Generated machine-readable files | 84,660 | 503 |
| Export generation time | 51.490 s | 21.279 s |
| Uncompressed staged Pages tar bytes | 922,408,960 | 80,496,640 |
| Estimated deployment growth per complete Official slot | 27,974,304 bytes | 6,050,464 bytes |

Generated export size fell **97.59%**, and the staged Pages archive fell
**91.27%**. The export is under 25 MB and the staged tar is under 300 MB
(decimal units). The staged browser-data files account for 61,097,223 bytes
before tar overhead, with publication data carried losslessly. The hard
1,000,000,000-byte Pages limit still applies.

| Generated resource | V1 bytes | V1 files | Lightweight bytes | Lightweight files |
| --- | ---: | ---: | ---: | ---: |
| Index | 382 | 1 | | |
| Publication inventory | 214,067 | 1 | 123,707 | 1 |
| Ranking tables | 10,028,130 | 106 | 6,496,451 | 106 |
| Weekly game tables | 85,485,598 | 948 | 11,450,385 | 396 |
| Week indexes | 328,554 | 67 | | |
| Individual games | 234,634,683 | 59,596 | | |
| Individual team rankings | 92,599,085 | 14,628 | | |
| Individual team seasons | 304,973,182 | 9,246 | | |
| Season outlooks | 21,497,193 | 67 | | |

Each build was run in a separate fresh output tree on the same WSL host using
the repository's pinned Python 3.13. Export time is one wall-clock run per
revision, including validation of the generated browser artifacts, JSON
serialization, and writing the machine-facing files. It excludes the
upstream browser-data build and Pages staging.

Archive size and growth use each revision's production
`scripts/package_pages.py` staging and size check. The archive size comes
from GNU tar and includes headers, long filenames, and padding. The growth
estimate uses the latest Official weekly slot with all eight methodologies,
November 29, 2026, as a proxy. The staging script sums the staged resource
contributions for that slot and adds 100,000 bytes for inventory growth,
padding, and filename variation. The estimate excludes transfer compression
and will vary with each slot's schedule and season state. The archive size
limit applies even when the inventory has no complete Official weekly slot.
