# 🧬 SCP-Analyst: Single Cell Proteomics Data Analysis Platform

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://scp-analyst.streamlit.app/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)

🚀 **Access the live web application here:** [https://scp-analyst.streamlit.app/](https://scp-analyst.streamlit.app/)

---

## 📖 Overview

Single-cell transcriptomics has revolutionized the study of biological systems at cellular resolution, providing unprecedented insights into cellular heterogeneity and function. However, transcriptomic data offer only a partial view of cellular biology. Single-cell proteomics (SCP) has emerged as a powerful complementary approach, enabling the direct measurement of proteins—the primary functional molecules within cells. Despite its immense potential, SCP data analysis remains challenging due to the need for streamlined, high-throughput, and user-friendly analytical workflows.

**SCP-Analyst** is a robust and rapid analysis platform designed to simplify single-cell proteomics data processing. It accepts minimally modified output files from standard search engines like DIA-NN and FragPipe, allowing researchers to seamlessly perform complex data analytics without requiring deep bioinformatics expertise.

By integrating essential analytical steps into a single framework, SCP-Analyst accelerates the transition from raw proteomics data to meaningful biological insights.

## ✨ Key Features

* **📂 Easy Data Ingestion:** Validates and matches quantitative proteomics datasets against custom sample metadata seamlessly.
* **📊 Comprehensive Quality Assessment:** View instant summary metrics, missingness percentages, and group-wise average intensities.
* **📉 PCA & Interactive Outlier Detection:** * Visualize global variance using Principal Component Analysis.
    * Dynamically map primary (border) and secondary (fill) group categories.
    * Filter out low-quality cells or manually specific IDs with a built-in **"Undo"** safety feature.
* **🧩 Smart Missing Value Imputation:** * Filter features based on user-defined valid value thresholds.
    * Utilize **k-Nearest Neighbors (kNN)** imputation.
    * Automatically calculate the optimal *k* via an interactive **Diagnostic Elbow Plot**.
* **⚖️ Data Normalization:** Perform robust Total Ion Current (TIC) normalization to correct for technical variabilities across mass spectrometry runs.
* **🗺️ Advanced Dimensionality Reduction (UMAP):** * Explore complex local structures with a **Side-by-Side Dual UMAP View**.
    * Dynamically color UMAP clusters by discrete clinical/experimental metadata.
    * Overlay continuous protein expression gradients across single cells by searching for specific genes or averaging multiple target markers.
* **📦 One-Click Export:** Download a complete `.zip` archive containing your meticulously filtered, imputed, and normalized datasets along with the curated metadata.

## 📥 Data Requirements

SCP-Analyst requires two `.csv` files to function:

1.  **Dataset File (`dataset.csv`)**
    * Must contain a `Protein.Group` column.
    * Must contain a `Genes` column.
    * Remaining columns should be the quantitative intensity data for each single-cell sample. (Note: Missing values should be left blank or as `NA`, do *not* fill them with zeros).
2.  **Metadata File (`metadata.csv`)**
    * Must contain an `Experiment_Name` column (This *must* exactly match the sample column headers in your dataset file).
    * Must contain a `Sample_ID` column (A shorter name used for plot labeling).
    * Any additional columns will automatically be detected as grouping variables (e.g., Batch, Cell Type, Day, Treatment) and can be configured as Continuous or Discrete data types.

## 💻 Local Installation

If you prefer to run SCP-Analyst locally rather than using the hosted cloud version, follow these steps:

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/yourusername/scp-analyst.git](https://github.com/yourusername/scp-analyst.git)
   cd scp-analyst
