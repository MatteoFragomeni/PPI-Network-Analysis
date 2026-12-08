# Protein-Protein Interaction (PPI) Network Analysis

A modular Python software for retrieving, constructing, analyzing and interpreting Protein-Protein Interaction (PPI) networks using STRING.

The software provides an integrated workflow for network construction, topological analysis, hub identification, protein-to-gene mapping and functional enrichment. Results are exported as structured tables, an interactive network visualization and an automatically generated HTML report.

## Features

- **PPI data retrieval:** retrieve protein interaction data from STRING.
- **Network construction:** build undirected protein interaction networks using NetworkX.
- **Interaction filtering:** select interactions according to a configurable STRING confidence threshold.
- **Network analysis:** calculate node-level and global network metrics.
- **Hub identification:** rank candidate hub proteins using degree and betweenness centrality.
- **Identifier mapping:** map network proteins to gene identifiers using MyGene.info.
- **Functional enrichment:** perform Gene Ontology (GO) and pathway Over-Representation Analysis (ORA) using g:Profiler.
- **Gene Set Enrichment Analysis:** perform pre-ranked GSEA using GSEApy and local MSigDB gene sets.
- **Interactive visualization:** generate interactive PPI network visualizations using PyVis and interactive network metric plots using Plotly.
- **Automated reporting:** export analysis results and generate an HTML report.

## Project structure

```text
PPI_network_analysis/
│
├── docs/
│   └── architecture.md
├── src/
│   └── ppi_analysis/
│       ├── __init__.py
│       ├── __main__.py
│       ├── cli.py
│       ├── data_retrieval.py
│       ├── preprocessing.py
│       ├── pipeline.py
│       ├── network.py
│       ├── metrics.py
│       ├── hubs.py
│       ├── mapping.py
│       ├── enrichment.py
│       ├── gsea.py
│       ├── visualization.py
│       └── reporting.py
│
├── data/
│   ├── examples/
│   │   └── proteins_erbb2.csv
│   └── gene_sets/
│       └── msigdb/
│
├── examples/
│   ├── README.md
│   ├── run_example.ps1
│   └── expected_output/
│
├── tests/
├── results/
├── pyproject.toml
├── README.md
└── .gitignore
```

## Requirements

- Python >= 3.11
- Internet connection for external data retrieval and functional enrichment.
- Local MSigDB GMT files for GSEA.

### Main dependencies

| Package | Purpose |
|---|---|
| pandas | Data manipulation |
| requests | HTTP requests and API communication |
| NetworkX | Network construction and analysis |
| SciPy | Statistical operations |
| GSEApy | Pre-ranked Gene Set Enrichment Analysis |
| PyVis | Interactive network visualization |
| Plotly | Interactive network metric plots |
| pytest | Automated testing |

## Installation

Clone or download the repository and navigate to its root directory.

Create and activate a Python environment:

```bash
conda create -n ppi_analysis python=3.11
conda activate ppi_analysis
```

Install the project and development dependencies:

```bash
python -m pip install -e ".[dev]"
```

## Input data

The software accepts CSV or TSV files containing a protein list.

The input file must include a column named `protein_id`.

Example:

| protein_id |
|---|
| TP53 |
| MDM2 |
| EGFR |
| BRCA1 |

Protein identifiers are used to retrieve interaction data from STRING.

The example dataset is available at:

`data/examples/proteins_erbb2.csv`

It contains an ERBB2-related protein list used to demonstrate the complete analysis workflow.

## Usage

The analysis can be executed from the command line:

```bash
python -m ppi_analysis --input data/examples/proteins_erbb2.csv
```

### Command-line arguments

| Argument | Description | Default |
|---|---|---|
| `--input` | Input CSV or TSV protein list | Required |
| `--organism` | NCBI taxonomy identifier | 9606 |
| `--network-type` | STRING network type: `functional` or `physical` | functional |
| `--confidence` | Minimum STRING combined score (0–1000) | 700 |
| `--add-nodes` | Number of additional interactors | 0 |
| `--timeout` | HTTP request timeout in seconds | 30 |
| `--output-dir` | Parent directory for analysis results | results |

For example, to retrieve a physical interaction network using a confidence threshold of 900:

```bash
python -m ppi_analysis \
    --input data/examples/proteins_erbb2.csv \
    --organism 9606 \
    --network-type physical \
    --confidence 900 \
    --add-nodes 0 \
    --output-dir results
```

To display all available arguments:

```bash
python -m ppi_analysis --help
```

## Analysis workflow

The software executes the following steps.

### 1. Data retrieval and preprocessing

- Read and validate the input protein list.
- Map input proteins to STRING identifiers.
- Retrieve protein interaction data.
- Clean interaction records and remove duplicates.
- Filter interactions according to the selected confidence threshold.
- Preserve available interaction evidence and protein metadata.

### 2. Network construction

An undirected graph is constructed using NetworkX.

- Nodes represent proteins.
- Edges represent interactions.
- Seed proteins and additional interactors are distinguished through node attributes.
- STRING confidence and evidence scores are preserved as edge attributes.

The resulting graph can be exported in GraphML format.

### 3. Network analysis

The software calculates the following node-level metrics:

| Metric | Description |
|---|---|
| Degree | Number of direct connections of a protein |
| Degree centrality | Normalized degree |
| Betweenness centrality | Fraction of shortest paths passing through a protein |
| Clustering coefficient | Local connectivity among a protein's neighbors |

Global network statistics include:

- Number of nodes and edges.
- Network density.
- Average degree.
- Average clustering coefficient.
- Number and sizes of connected components.
- Largest connected component.
- Number of isolated proteins.

### 4. Hub identification

Candidate hub proteins are identified using two independent ranking strategies:

- Degree-based ranking.
- Betweenness-based ranking.

The default selection is the top 10 proteins for each ranking.

### 5. Protein-to-gene mapping

All proteins in the network are mapped to gene identifiers using MyGene.info.

The mapping results distinguish successfully mapped, unmapped and ambiguous identifiers.

### 6. Functional enrichment analysis

Over-Representation Analysis (ORA) is performed using g:Profiler.

The analyses include:

- Gene Ontology Biological Process (GO BP).
- Gene Ontology Molecular Function (GO MF).
- Gene Ontology Cellular Component (GO CC).
- Supported pathway databases, including Reactome, KEGG and WikiPathways where available.

Degree-based and betweenness-based hub lists are analyzed independently.

The background consists of all eligible mapped genes in the analyzed network. Multiple testing correction uses the Benjamini-Hochberg procedure, with a default significance threshold of FDR < 0.05.

### 7. Pre-ranked Gene Set Enrichment Analysis

GSEA is performed using GSEApy.

Two independent rankings are generated:

- All eligible mapped proteins ranked by degree.
- All eligible mapped proteins ranked by betweenness.

The analysis uses local human MSigDB gene sets:

- C5: Gene Ontology.
- C2: Canonical Pathways.

Results include normalized enrichment scores (NES), nominal p-values, FDR values, gene set sizes and leading-edge genes.

GSEA rankings are based on network centrality, not gene expression. Therefore, the results describe functional associations with network topology rather than differential gene expression.

### 8. Visualization and reporting

The software generates interactive visualizations and an automatically generated HTML report.

**Interactive visualizations include:**

- PPI network visualization using PyVis.
- Degree distribution using Plotly.
- Betweenness centrality distribution using Plotly.
- Clustering coefficient distribution using Plotly.
- Degree-based hub ranking using Plotly.
- Betweenness-based hub ranking using Plotly.

The HTML report integrates the visualizations into their corresponding analytical sections and provides a navigable side index.

All visualizations are exported as standalone HTML files. Plotly JavaScript assets are shared within the visualization directory to reduce file duplication and support local viewing.

Additional outputs include structured CSV and JSON files and a GraphML representation of the network.
## Output

Each execution creates a separate timestamped directory inside the selected output directory.

The generated results include:

| Directory / file | Contents |
|---|---|
| `input/` | Input proteins, STRING mapping and unmapped proteins |
| `preprocessing/` | Data preprocessing summary |
| `network/` | GraphML network, edge data, node metrics and network statistics |
| `hubs/` | Degree- and betweenness-based hub rankings |
| `mapping/` | Protein-to-gene mapping results |
| `enrichment/` | ORA, GSEA and enrichment statistics |
| `visualization/` | Interactive PPI network, Plotly metric distributions, hub ranking plots and shared Plotly JavaScript assets |
| `analysis_metadata.json` | Analysis parameters and metadata |
| `report.html` | Main HTML analysis report |

The HTML report includes a side navigation index for accessing the main analytical sections. Interactive plots are embedded in their corresponding sections and can also be opened independently from the visualization directory.

## Examples

The `examples/` directory contains:

- `README.md`: instructions for running the example.
- `run_example.ps1`: PowerShell script for executing the complete analysis.
- `expected_output/`: reference results generated using the ERBB2 example dataset.

To run the example from the project root on Windows:

```powershell
.\examples\run_example.ps1
```

The expected output can be inspected without running the analysis.

## Testing

The project includes unit tests and integration tests implemented with pytest.

Run the complete test suite from the project root:

```bash
pytest
```

The tests cover input validation, preprocessing, network construction, metrics, hub identification, mapping, enrichment, visualization, reporting and pipeline integration.

## Scientific considerations and limitations

- STRING functional associations do not necessarily represent direct physical protein-protein interactions.
- STRING combined scores represent confidence in an association, not interaction affinity or a direct probability of physical binding.
- Network centrality identifies topologically important candidate hubs but does not demonstrate biological essentiality or causality.
- Primary network metrics are calculated on an unweighted graph; interaction scores are retained as metadata.
- Identifier mapping and enrichment depend on external resources and their availability.
- GSEA results depend on the selected gene set collections and the ranking strategy. Tied ranking values are handled deterministically and their potential influence is a methodological limitation.

## Data sources

The project uses the following resources:

- **STRING:** protein association networks — https://string-db.org/
- **MyGene.info:** gene annotation and identifier mapping — https://mygene.info/
- **g:Profiler:** functional enrichment analysis — https://biit.cs.ut.ee/gprofiler/
- **MSigDB:** molecular signatures and gene set collections — https://www.gsea-msigdb.org/

The MSigDB GMT files required for GSEA must be obtained separately and placed in:

`data/gene_sets/msigdb/`

The project expects the four human GMT files corresponding to C5 GO BP, GO MF, GO CC and C2:CP for the configured MSigDB release. See the examples documentation for additional execution details.