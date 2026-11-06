"""Downloads the post's per-problem results, the JSON files listed in want.txt, from its public logs.

Each file is saved under its path with exp8_math/eval/ removed. Files already there are skipped.

    cd post_logs && python3 ../claude_edit/fetch_post_logs.py
"""
import concurrent.futures, os, urllib.request
base = "https://raw.githubusercontent.com/RikiyaT/lm_understand-logs/main/"
paths = [l.strip() for l in open("want.txt") if l.strip()]


def get(p) -> int:
    """Saves one file and returns 1, or returns 0 when it is already there or three tries fail."""
    out = p.replace("exp8_math/eval/", "")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    if os.path.exists(out):
        return 0
    for attempt in range(3):
        try:
            data = urllib.request.urlopen(base + p, timeout=60).read()
            open(out, "wb").write(data)
            return 1
        except OSError as e:  # network errors and timeouts; the next try may work
            err = e
    print("failed", p, err)
    return 0


with concurrent.futures.ThreadPoolExecutor(16) as pool:
    print(sum(pool.map(get, paths)), "files")
