"""
Parquet-backed IO for the pipeline's large row-level tables.

The ensemble row files (`ensemble_rows_all_scenarios_*`) ran to ~8.5-8.9 GB
each as CSV and were the dominant consumer of disk on this machine -- four of
them plus intermediates filled a 900 GB volume to 98%. Written as snappy
parquet they are typically 6-10x smaller, and column-subset reads (every
consumer of these files uses `usecols`) get much faster because parquet only
touches the requested columns.

Call sites pass the LOGICAL path, which is still spelled `....csv`. The
resolver prefers a `.parquet` sibling when one exists and silently falls back
to the `.csv`, so:

  - existing CSV files produced by earlier runs keep working unchanged;
  - new runs write parquet and readers pick it up automatically;
  - no call site needs to know which format is on disk.

Only the big row-level tables move to parquet. Small aggregates stay CSV so
they remain greppable and openable in Excel.
"""
from pathlib import Path

import pandas as pd

__all__ = ['parquet_path', 'resolve', 'write_big', 'read_chunks', 'read_big']


def parquet_path(path):
    """The .parquet sibling of a logical .csv path."""
    return str(Path(path).with_suffix('.parquet'))


def resolve(path):
    """Return the file that actually exists, preferring parquet over csv."""
    pq = parquet_path(path)
    if Path(pq).exists():
        return pq
    return str(path)


def write_big(df, path, index=False):
    """Write a large table as snappy parquet, at the .parquet sibling of `path`.

    Returns the path written. Any stale .csv of the same stem is left alone --
    deleting the user's older outputs is not this function's job.
    """
    out = parquet_path(path)
    df.to_parquet(out, engine='pyarrow', compression='snappy', index=index)
    return out


def read_big(path, usecols=None):
    """Read a whole large table from parquet or csv."""
    src = resolve(path)
    if src.endswith('.parquet'):
        return pd.read_parquet(src, engine='pyarrow', columns=usecols)
    return pd.read_csv(src, usecols=usecols, low_memory=False)


def read_chunks(path, usecols=None, chunksize=2_000_000):
    """Yield the table in chunks, from parquet or csv.

    Mirrors `pd.read_csv(..., chunksize=...)` so call sites only change which
    function they call. For parquet, batches come from pyarrow's own row-group
    reader, so memory stays bounded the same way.
    """
    src = resolve(path)
    if src.endswith('.parquet'):
        import pyarrow.parquet as pq
        f = pq.ParquetFile(src)
        for batch in f.iter_batches(batch_size=chunksize, columns=usecols):
            yield batch.to_pandas()
    else:
        for chunk in pd.read_csv(src, usecols=usecols, chunksize=chunksize,
                                 low_memory=False):
            yield chunk
