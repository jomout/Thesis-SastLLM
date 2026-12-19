"""Select Table 8 examples from saved metadata, using the original minimum-ID rule."""
import argparse
import sqlite3
from pathlib import Path

import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('metadata', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    frames = []
    with sqlite3.connect(args.metadata.resolve().as_uri() + '?mode=ro', uri=True) as db:
        for cluster in (215, 1403, 1719):
            frame = pd.read_sql_query("""WITH ranked AS (
           SELECT fn.cluster_id,fn.functionality_id,s.snippet_id,f.file_id,r.repository_id,
             r.name AS repository_name,r.split,r.label,f.language,fn.description,fn.tag,
             ROW_NUMBER() OVER(PARTITION BY f.language ORDER BY fn.functionality_id) AS language_rank
           FROM functionalities fn JOIN snippets s USING(snippet_id) JOIN files f USING(file_id)
             JOIN repositories r USING(repository_id)
           WHERE fn.cluster_id=? AND r.split='train' AND r.label='benign')
           SELECT * FROM ranked WHERE language_rank=1 ORDER BY language""", db, params=(cluster,))
            frames.append(frame)
    result = pd.concat(frames, ignore_index=True)
    assert len(result) == 18
    result.to_csv(args.output, index=False)


if __name__ == '__main__':
    main()
