#!/bin/bash

set -e

declare -A files
files=(
    ["results/01-sherwood-ps1d.pdf"]="fig-sec3-ps1d-sherwood.pdf"
    ["results/02-contaminations.pdf"]="fig-sec4-contaminants-combined.pdf"
    ["results/02-mock-ps1d.pdf"]="fig-sec5-mock-ps1d.pdf"
    ["results/02-mock-corr.pdf"]="fig-sec5-baseline-correlation.pdf"
    ["results/05-delta-profile.pdf"]="fig-sec5-delta-profile.pdf"
    ["results/05-delta-profile-compare-shapes.pdf"]="fig-sec5-delta-profile-compare-shapes.pdf"
    ["results/05-delta-profile-forecast.pdf"]="fig-sec5-delta-profile-forecast.pdf"
    ["results/05-example-ps-suppression.pdf"]="fig-sec2-alphabetagammadelta-example.pdf"
    ["results/06-pairplot-primordial-run-run.pdf"]="fig-sec5-corner-runrun.pdf"
    ["results/06-pairplot-primordial-compressed-comparison.pdf"]="fig-sec5-corner-runrun-primordial-compressed-comparison.pdf"
    ["results/06-pairplot-compressed.pdf"]="fig-sec5-compressed-forecast.pdf"
    ["results/06-run-run-corr.pdf"]="fig-sec5-corr-runrun.pdf"
    ["results/06-run-run-pca.pdf"]="fig-sec5-pca-runrun.pdf"
    ["results/06-pairplot-compressed-fullrange-comparison.pdf"]="fig-app-cornerplot-compressed-fullrange-comparison.pdf"
    ["results/06-pairplot-compressed-fullrange.pdf"]="fig-app-cornerplot-compressed-validation.pdf"
    ["results/06-pairplot-primordial-compressed-comparison.pdf"]="fig-app-cornerplot-primordial-compressed-runrun.pdf"
    ["results/06-pairplot-primordial-compressed-comparison-running-only.pdf"]="fig-app-cornerplot-primordial-compressed-run.pdf"
    ["results/07-delta-profile-compressed-comparison.pdf"]="fig-sec5-delta-profile-compressed-comparison.pdf"
    ["results/08-dm-mock-scan-combined-δ=0.7.pdf"]="fig-sec5-discovery-forecast.pdf"
)

for src in "${!files[@]}"; do
    dest="${files[$src]}"
    echo "Copying $src to $1/$dest"
    cp "$src" "$1/$dest"
done
