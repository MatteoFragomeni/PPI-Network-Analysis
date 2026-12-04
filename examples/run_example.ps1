
# Run the complete PPI analysis using the ERBB2 example dataset.

$ErrorActionPreference = "Stop"

# Resolve project paths independently of the current working directory.
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$InputFile = Join-Path $ProjectRoot "data\examples\proteins_erbb2.csv"
$OutputDirectory = Join-Path $ProjectRoot "results"

# Validate the input file.
if (-not (Test-Path $InputFile)) {
    throw "Example input file not found: $InputFile"
}

Write-Host "Starting PPI network analysis..."
Write-Host "Input: $InputFile"
Write-Host "Output directory: $OutputDirectory"

# Execute the complete analysis pipeline.
Push-Location $ProjectRoot

try {
    python -m ppi_analysis `
        --input $InputFile `
        --organism 9606 `
        --network-type functional `
        --confidence 700 `
        --add-nodes 0 `
        --timeout 30 `
        --output-dir $OutputDirectory

    if ($LASTEXITCODE -ne 0) {
        throw "PPI analysis failed with exit code $LASTEXITCODE."
    }

    Write-Host "`nPPI analysis completed successfully."
}
finally {
    Pop-Location
}
