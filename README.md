<div align="center">
  <img src="logo.png" alt="SCP-Analyst Logo" width="200">
  
  # SCP-Analyst
  **Single Cell Proteomics Data Analysis Platform**
  
  [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
</div>

<br>

An interactive, end-to-end dashboard designed to streamline single-cell proteomics workflows from raw data assessment to advanced feature extraction. It seamlessly integrates critical processing steps including kNN imputation, TIC normalization, multi-group UMAP/PCA projections, and PLS-DA into a single, researcher-friendly platform.

🚀 **Access the live web application here:** [SCP-Analyst v1.0](https://deepbiswas-scp-analyst-v1.hf.space/)

---

## 📖 Overview

Single-cell transcriptomics has revolutionized the study of biological systems at cellular resolution, providing unprecedented insights into cellular heterogeneity and function. However, transcriptomic data offer only a partial view of cellular biology. Single-cell proteomics (SCP) has emerged as a powerful complementary approach, enabling the direct measurement of proteins—the primary functional molecules within cells. Despite its immense potential, SCP data analysis remains challenging due to the need for streamlined, high-throughput, and user-friendly analytical workflows.

**SCP-Analyst** is a robust and rapid analysis platform designed to simplify this bottleneck. It accepts minimally modified output files from standard search engines (like DIA-NN and FragPipe), allowing researchers to seamlessly perform complex bioinformatics data analytics without writing a single line of code. By integrating essential analytical steps into a unified framework, SCP-Analyst accelerates the transition from raw proteomics data to meaningful biological insights.

## ✨ Key Features

- 📊 **Data QC & Assessment:** Instantly calculate global dataset missingness, visualize raw vs. processed data distributions, and determine the optimal *k* for imputation using a diagnostic kNN Elbow Plot.
- ⚙️ **Robust Preprocessing Pipeline:** Flexibly toggle k-Nearest Neighbors (kNN) imputation, Total Ion Current (TIC) normalization, and Log2 transformations to correct technical MS variability.
- 🗺️ **Multi-Group UMAPs:** Generate up to 4 independent UMAP projections simultaneously to explore complex local structures across different clinical/experimental metadata groups using customizable color palettes.
- 📉 **PCA Scatter Matrices:** Visualize global variance across the top 5 Principal Components (PC1–PC5) using comprehensive pairplots with KDE diagonal distributions.
- 🎯 **PLS-DA & VIP Feature Extraction:** Perform Partial Least Squares Discriminant Analysis (PLS-DA) and dynamically extract the top driving features (mapped to Gene names) using Variable Importance in Projection (VIP) scores.
- 📦 **Comprehensive Export:** Download a structured `.zip` archive containing your fully processed datasets, UMAP/PCA coordinates, high-resolution PNGs, and interactive HTML plots for immediate use in publications.

<div align="center">
  <img src="SCP_Analyst_Data.jpg" alt="SCP-Analyst Interface" width="1000">
</div>

**Figure 1: The SCP-Analyst graphical user interface and analytical workflow.** The platform provides a streamlined, interactive environment for single-cell proteomics data analysis. The interface is divided into a centralized configuration sidebar (left) for seamless data ingestion and parameter tuning, and a primary visualization workspace (right) for dynamic data assessment, dimensionality reduction (UMAP, PCA), and feature extraction (PLS-DA).
<br>

## 📥 Data Requirements

SCP-Analyst requires two standard `.csv` files to function:

1. **Dataset File (`dataset.csv`)**
   * Must contain a `Protein.Group` column.
   * Must contain a `Genes` column.
   * Remaining columns should be the quantitative intensity data for each single-cell sample. *(Note: Missing values should be left blank or as `NA`, do not fill them with zeros).*
2. **Metadata File (`metadata.csv`)**
   * Must contain an `Experiment_Name` column *(This must exactly match the sample column headers in your dataset file).*
   * Must contain a `Sample_ID` column *(A shorter name used for plot labeling).*
   * Any additional columns will automatically be detected as grouping variables (e.g., Batch, Cell Type, Day, Treatment) to be used in dimensionality reduction and PLS-DA.

## 👨‍🔬 Authors & Acknowledgements

**SCP-Analyst** has been developed and is maintained by **Dr. Deeptarup Biswas**, Steen2 Lab, Boston Children's Hospital, USA. This work is supported by the NextGen Accelerator Grants 2025, issued by the Cell Discovery Network.
* **Contact:** [Deeptarup.Biswas@childrens.harvard.edu](mailto:Deeptarup.Biswas@childrens.harvard.edu)
* **Dataset & More Info:** [View on GitHub](https://github.com/DeepHMS/SCP-Analyst)
