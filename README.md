# Protein-Protein Interaction Network Analysis

A modular Python software for the retrieval, construction, analysis and biological interpretation of Protein-Protein Interaction (PPI) networks.

## Objectives

The software aims to:

- Retrieve protein-protein interaction data from STRING.
- Construct and analyze undirected PPI networks.
- Calculate network metrics and identify candidate hub proteins.
- Perform protein-to-gene identifier mapping.
- Conduct GO, pathway and pre-ranked GSEA enrichment analyses.
- Generate interactive visualizations and HTML reports.

## Project structure

```text
PPI_network_analysis/
├── src/
│   └── ppi_analysis/
├── tests/
├── data/
│   └── example/
├── docs/
├── examples/
├── pyproject.toml
├── README.md
└── .gitignore
```

## Requirements

- Python >= 3.11

## Installation

Clone or download the repository, then install the package:

```bash
python -m pip install -e ".[dev]"
```

## Development status

Project under development.

## License

To be defined.