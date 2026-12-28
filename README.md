# Asset Correlation Tool

Correlation analysis of financial instruments from CSV price files: forex pairs, commodities, indices or
anything else with a closing price. It prints the correlation matrix, draws the figures you ask for and exports
the results to Excel. This is a learning project.

![Pearson correlation matrix of EURUSD, GBPUSD, USDCAD, USDCHF and USDJPY](docs/images/correlation_matrix.png)

*Daily closes of five major forex pairs, January 2020 to October 2025.*

## Install

```sh
git clone https://github.com/clementchamalet/asset-correlation-tool.git
cd asset-correlation-tool
pip install -r requirements.txt
```

## Usage

```sh
python main.py data/                                   # every CSV file of a folder
python main.py EURUSD.csv GBPUSD.csv --method spearman
python main.py data/ --pair EURUSD GBPUSD --window 60  # adds the rolling correlation of a pair
python main.py data/ --plots clustered network --format svg
```

Figures and `correlation.xlsx` are written to `output/`. Run `python main.py --help` for all the options.

| Plot | Content |
|---|---|
| `matrix` | Correlation matrix (Pearson, Spearman or Kendall) |
| `clustered`, `dendrogram` | Instruments grouped by Ward clustering |
| `partial` | Correlation of each pair with the effect of the others removed |
| `distribution` | Histogram of the pair correlations |
| `network` | Graph of the pairs above `--threshold` |
| `average` | Average pair correlation over time |
| `dashboard` | Matrix, distribution, average over time and least stable pairs |

![60-day rolling correlation between EURUSD and GBPUSD](docs/images/rolling_eurusd_gbpusd.png)

## Data format

One file per instrument, named after it (`EURUSD.csv`), with at least a time and a `Close` column:

```csv
Time,Open,High,Low,Close,Volume
2025-08-13 17:00:00,147.345,147.423,147.316,147.391,3539
2025-08-13 18:00:00,147.390,147.511,147.388,147.433,2751
```

Tab-separated MetaTrader exports work as they are, including those with an unnamed spread column. Files
without a header are read in the order above.

## Method

- Correlations are computed on log returns, using only the timestamps shared by all the files. Missing prices are
  never filled in.
- P-values in the Excel file match the chosen method. They assume independent returns, so they are optimistic
  on financial data.
- Rolling correlations are always Pearson. The stability of a pair is the standard deviation of its rolling correlation.
- Tail dependence is the share of the 5% most extreme moves of the first instrument that are also extreme for
  the second.

## Tests

```sh
pip install pytest
pytest
```

## License

[MIT](LICENSE). For research only: past correlations do not guarantee future ones.
