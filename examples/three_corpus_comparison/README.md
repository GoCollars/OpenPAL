# Three-Corpus Canine Audio Comparison

The line counts in Section 5.1 and Appendix D.1 refer to the [scripts before formatting](https://github.com/GoCollars/OpenPAL/tree/dd45e249e13c0bbcfaa33ec8db52601b08036c52/examples/three_corpus_comparison). Ruff formatting changed physical line counts without changing either script’s logic.

- [`without_openpal.py`](without_openpal.py) (145 executable lines): parses the raw Barkopedia, DogSpeak, and EmotionalCanines archives directly, computes file and decoded-signal hashes, and reports duplicate groups, cross-corpus overlaps, split overlaps, differing labels, and differing commercial-use statuses.
- [`with_openpal.py`](with_openpal.py) (37 executable lines): produces the identical JSON output over OpenPAL v0.1.1 packages using `openpal.merge()`.

Both scripts share the same 14-line JSON summary structure; removing the shared reporting block leaves 131 vs. 23 lines of core logic (74.5% total and 82.4% core code reduction).

## Usage

Acquire the three public datasets separately under their original terms, convert them once with `openpal build`, and run:

```bash
python examples/three_corpus_comparison/without_openpal.py /path/to/raw_audio_root > out_raw.json
python examples/three_corpus_comparison/with_openpal.py /path/to/openpal_packages_root > out_openpal.json
diff -u out_raw.json out_openpal.json
```
