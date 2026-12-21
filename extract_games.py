import argparse
import csv
import gzip
import io
import os
import re
import sys
from collections import Counter

TEST_MONTH = "2015-05"  # kilitli test seti

RESULT_MAP = {"1-0": 1, "1/2-1/2": 0, "0-1": -1}
TAG_RE = re.compile(r'^\[(\w+)\s+"(.*)"\]\s*$')
SPEED_RE = re.compile(r"Rated (\w+)")


def open_text(path):
    if path.endswith(".zst"):
        try:
            import zstandard
        except ImportError:
            sys.exit("zstandard yok.")
        raw = open(path, "rb")
        reader = zstandard.ZstdDecompressor().stream_reader(raw)
        return io.TextIOWrapper(reader, encoding="utf-8", errors="replace")
    return open(path, "r", encoding="utf-8", errors="replace")


def iter_games(f):
    tags = {}
    done = False 
    for line in f:
        if line.startswith("["):
            if done:  
                tags, done = {}, False
            m = TAG_RE.match(line)
            if m:
                tags[m.group(1)] = m.group(2)
        elif line.strip() and not done:
            done = True
            yield tags


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--out-dir", default="data")
    ap.add_argument("--max-games", type=int, default=0, help="deneme icin ilk N oyun (0 = hepsi)")
    ap.add_argument("--final", action="store_true", help="kilitli test ayini acmak icin")
    args = ap.parse_args()

    if TEST_MONTH in os.path.basename(args.path) and not args.final:
        sys.exit(f"DUR: {TEST_MONTH} kilitli test ayi. ")

    os.makedirs(args.out_dir, exist_ok=True)
    base = os.path.basename(args.path).replace(".pgn.zst", "").replace(".pgn", "")
    out_path = os.path.join(args.out_dir, base + ".csv.gz")

    seen = 0
    kept = Counter()
    dropped = Counter()

    with open_text(args.path) as f, gzip.open(out_path, "wt", newline="") as out:
        w = csv.writer(out)
        w.writerow(["white_elo", "black_elo", "result", "speed", "termination"])
        for tags in iter_games(f):
            seen += 1
            if args.max_games and seen > args.max_games:
                seen -= 1
                break
            if seen % 500_000 == 0:
                print(f"  {seen:,} oyun okundu...", file=sys.stderr)

            if tags.get("Variant", "Standard") != "Standard":
                dropped["varyant"] += 1
                continue
            res = RESULT_MAP.get(tags.get("Result"))
            if res is None:
                dropped["sonuc_yok_veya_bitmemis"] += 1
                continue
            try:
                we, be = int(tags["WhiteElo"]), int(tags["BlackElo"])
            except (KeyError, ValueError):
                dropped["reyting_yok_veya_gecici"] += 1
                continue
            term = tags.get("Termination", "Unknown")
            if term in ("Abandoned", "Rules infraction"):
                dropped["terk_edilmis"] += 1
                continue
            m = SPEED_RE.search(tags.get("Event", ""))
            speed = m.group(1).lower() if m else "unknown"

            w.writerow([we, be, res, speed, term.replace(" ", "_")])
            kept["toplam"] += 1
            kept[f"speed:{speed}"] += 1
            kept[f"sonuc:{res}"] += 1
            lo = min(we, be)
            for thr in (1800, 2000, 2200, 2400):
                if lo >= thr:
                    kept[f"iki_oyuncu_da_>={thr}"] += 1

    print(f"\nOkunan oyun: {seen:,}")
    print("Elenenler:")
    for k, v in dropped.most_common():
        print(f"  {k}: {v:,}")
    print("Tutulanlar:")
    for k in sorted(kept):
        print(f"  {k}: {kept[k]:,}")
    print(f"\nYazildi: {out_path}")


if __name__ == "__main__":
    main()