# Data

Download these files into `data/raw/` (names must match). Raw data is not
committed to GitHub (see `.gitignore`).

| File | Source |
|---|---|
| `seeds_dataset.txt` | UCI ML Repository, *Seeds* — https://archive.ics.uci.edu/dataset/236/seeds |
| `Wholesale customers data.csv` | UCI ML Repository, *Wholesale customers* — https://archive.ics.uci.edu/dataset/292/wholesale+customers |
| `yellow_tripdata_2026-06.parquet` | NYC TLC Trip Record Data — https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page |

The taxi file is large (about 65 MB). `preprocess.load_taxi` cleans it
and draws a fixed random subsample of 5,000 trips (seed 4330). Reading
`.parquet` needs `pyarrow`.

Note: a few rows of `seeds_dataset.txt` from UCI contain extra tab characters;
`load_seeds` splits on any whitespace, so this is handled.
