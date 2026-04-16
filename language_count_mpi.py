import json
import sys
from collections import Counter
from mpi4py import MPI


def normalize_lang_code(code):
    # clean data
    if not isinstance(code, str):
        return None

    # remove spaces, replace underscores, and make lowercase
    code = code.strip().replace("_", "-").lower()
    if not code:
        return None

    parts = code.split("-")
    if not parts or not parts[0].isalpha():
        return None

    for part in parts:
        if not part or not part.isalnum() or len(part) > 8:
            return None

    return "-".join(parts)


def extract_languages(record):
    # find the language tag in different possible locations
    values = []

    for key in ("langs", "language", "lang"):
        if key in record:
            values.append(record[key])

    doc = record.get("doc")
    if isinstance(doc, dict):
        for key in ("langs", "language", "lang"):
            if key in doc:
                values.append(doc[key])

    nested = record.get("record")
    if isinstance(nested, dict):
        for key in ("langs", "language", "lang"):
            if key in nested:
                values.append(nested[key])

    langs = []
    for value in values:
        if isinstance(value, str):
            code = normalize_lang_code(value)
            if code:
                langs.append(code)
        elif isinstance(value, list):
            for item in value:
                code = normalize_lang_code(item)
                if code:
                    langs.append(code)
    return langs


def process_file(path, comm):
    # get MPI rank and size for parallel processing
    rank = comm.Get_rank()
    size = comm.Get_size()

    local_counts = Counter()
    local_lines = 0
    local_bad = 0
    local_missing = 0

    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i % size != rank:
                continue

            local_lines += 1
            line = line.strip()
            if not line:
                continue

            # count it as bad if it fails
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                local_bad += 1
                continue

            langs = extract_languages(record)
            if not langs:
                local_missing += 1
                continue

            for lang in langs:
                local_counts[lang] += 1

    # sum up all the stats to rank 0
    total_lines = comm.reduce(local_lines, op=MPI.SUM, root=0)
    bad_json = comm.reduce(local_bad, op=MPI.SUM, root=0)
    missing_lang = comm.reduce(local_missing, op=MPI.SUM, root=0)
    gathered = comm.gather(local_counts, root=0)

    if rank != 0:
        return None, None, None, None

    # rank 0 merges all the dictionaries together
    final_counts = Counter()
    for part in gathered:
        final_counts.update(part)

    return final_counts, total_lines, bad_json, missing_lang


def sort_key(item):
    # sort by frequency
    code, freq = item
    return (-freq, code)


def print_results(title, counts, total_lines, bad_json, missing_lang):
    print("=" * 70)
    print(title)
    print("=" * 70)
    print(f"Total lines read: {total_lines}")
    print(f"Bad JSON lines skipped: {bad_json}")
    print(f"Posts with no usable language: {missing_lang}")
    print()
    print("Top 10 languages:")
    print("-" * 70)

    # get the top 10
    for code, freq in sorted(counts.items(), key=sort_key)[:10]:
        print(f"{code:<12} {freq}")
    print()


def main():
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()

    if len(sys.argv) != 3:
        if rank == 0:
            print("Usage: python3 language_count_mpi.py <mastodon_file> <bluesky_file>")
        sys.exit(1)

    mastodon_file, bluesky_file = sys.argv[1], sys.argv[2]

    comm.Barrier()
    start = MPI.Wtime()

    mastodon = process_file(mastodon_file, comm)
    bluesky = process_file(bluesky_file, comm)

    comm.Barrier()
    end = MPI.Wtime()

    if rank == 0:
        print(f"MPI ranks used: {comm.Get_size()}")
        print(f"Total execution time: {end - start:.6f} seconds")
        print()

        print_results("Mastodon Language Counts", *mastodon)
        print_results("BlueSky Language Counts", *bluesky)


if __name__ == "__main__":
    main()
