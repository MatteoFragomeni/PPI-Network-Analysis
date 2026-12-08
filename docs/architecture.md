# Software Architecture

## 1. Package Structure

The software is organized as a modular Python package located in `src/ppi_analysis/`. Each module is responsible for a specific part of the analysis workflow.

| Module | Responsibility |
|---|---|
| `cli.py`, `__main__.py` | Command-line interface and application entry point |
| `data_retrieval.py` | Protein mapping and PPI data retrieval from STRING |
| `preprocessing.py` | Input validation, interaction cleaning and filtering |
| `network.py` | Construction of the undirected PPI graph |
| `metrics.py` | Calculation of network metrics and statistics |
| `hubs.py` | Hub ranking and selection |
| `mapping.py` | Mapping network proteins to gene identifiers |
| `enrichment.py` | Over-representation analysis (ORA) |
| `gsea.py` | Pre-ranked Gene Set Enrichment Analysis |
| `visualization.py` | Interactive network and metric visualizations |
| `reporting.py` | Results export and HTML report generation |
| `pipeline.py` | Coordination of the complete analysis workflow |

## 2. Execution Workflow

The analysis is coordinated by `pipeline.py`, which provides two main functions:

- `run_data_pipeline()`: handles input reading, protein mapping, interaction retrieval and preprocessing.
- `run_analysis_pipeline()`: executes the complete analysis, including graph construction, network metrics, hub identification and functional enrichment.

The command-line interface, implemented in `cli.py`, provides access to the analysis pipeline. Results are subsequently exported through the reporting and visualization components.

## 3. Architecture Diagram

```mermaid
flowchart TD
    A["Input protein list"] --> B["Data retrieval and preprocessing"]
    B --> C["PPI graph construction"]
    C --> D["Network metrics"]
    C --> E["Gene identifier mapping"]
    D --> F["Hub identification"]
    D --> G["GSEA rankings"]
    E --> H["Functional enrichment"]
    F --> H
    G --> I["GSEA"]
    D --> J["Results and visualizations"]
    E --> J
    H --> J
    I --> J
```

The modular design separates individual computational tasks, making the software easier to maintain, test and extend.