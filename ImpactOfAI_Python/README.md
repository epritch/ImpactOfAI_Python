# Impact of AI – Python Analysis

This project analyzes `ImpactofAI.csv` using **Python**, **pandas**, and **matplotlib**.  
It pairs with the interactive JavaScript data lab on my portfolio site.

## What this project does

- Loads `ImpactofAI.csv`
- Detects numeric columns automatically
- Generates:
  - Summary statistics (count, mean, std, min, max, quartiles)
  - A correlation matrix between numeric variables
- Creates plots in the `plots/` folder:
  - Line charts of each numeric metric vs. the first column (often a year or category)
  - A correlation heatmap (if there are at least two numeric columns)
- Writes a human-readable summary to `report.txt`

## Project structure

```text
ImpactOfAI_Python/
├── ImpactofAI.csv       # dataset (not included here if it's private)
├── impact_ai.py         # main analysis script
├── report.txt           # generated summary report
└── plots/               # generated PNG charts
    ├── <metric>_vs_<x>.png
    └── correlation_heatmap.png
