# PPI Analysis Examples

This directory contains instructions and resources to demonstrate the Protein-Protein Interaction (PPI) Network Analysis software.

## Example dataset

### ERBB2-related protein network

File: `data/examples/proteins_erbb2.csv`

A biologically relevant protein list used to demonstrate the complete analysis workflow.

The dataset contains proteins associated with ERBB2-related signaling and is used by the example execution script.

## Requirements

- Python >= 3.11
- Project dependencies installed.
- The `ppi_analysis` package installed in editable mode.
- Internet connection to retrieve PPI data from STRING and perform identifier mapping and functional enrichment.
- Required local MSigDB GMT files for GSEA.

## Installation

From the project root, activate the project environment and run:

```powershell
python -m pip install -e ".[dev]"
```

## Run the complete example

From the project root, execute:

```powershell
.\examples\run_example.ps1
```

The script runs the complete analysis using:

- Organism: Homo sapiens (9606)
- STRING network type: functional
- Minimum confidence score: 700
- Additional interactors: 0

## Expected output

The directory `expected_output/` contains the results of a complete execution of the analysis pipeline using the ERBB2 example dataset.

It includes:

- `report.html`: complete HTML analysis report.
- `visualization/network.html`: interactive PPI network.
- `network/`: network representation, topology statistics and node-level metrics.
- `hubs/`: degree- and betweenness-based hub rankings.
- `mapping/`: protein-to-gene identifier mapping results.
- `enrichment/`: ORA and GSEA results.
- `input/`: input proteins and STRING mapping results.
- `preprocessing/`: preprocessing summary.
- `analysis_metadata.json`: analysis parameters and metadata.

These files are provided as reference results and can be inspected without running the pipeline.

## Generated output

When the example script is executed, a new timestamped directory is created inside `results/`.

Each execution generates its own results, including the HTML report, interactive network visualization, network metrics, hub rankings and functional enrichment results.