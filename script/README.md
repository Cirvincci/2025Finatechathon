# Script Directory

This directory contains three Python scripts for analyzing financial product diffusion using social network data from Karnataka microfinance villages and projecting adoption patterns to Twitter networks.

## Scripts Overview

### 1. load_credit_network.py
**Purpose:** Data loading module for Karnataka credit product diffusion dataset.

**Key Functions:**
- Loads adjacency matrices for 75 villages (IDs 1-77, excluding 13 and 22)
- Handles multiple relationship types (borrowmoney, lendmoney, giveadvice, etc.)
- Loads household and individual demographic data
- Provides network statistics (nodes, edges, density, degree distributions)

**Main Class:** `CreditNetworkLoader`

### 2. real_data_dc_analysis.py
**Purpose:** Analyzes real microfinance adoption data using diffusion centrality (DC) method.

**Key Functions:**
- Calculates diffusion centrality scores for village social networks
- Analyzes correlation between DC and actual microfinance participation
- Compares DC performance against k-core/k-shell methods
- Generates quartile-based adoption analysis
- Performs statistical analysis (Pearson and Spearman correlations)

**Main Class:** `RealDataDCAnalyzer`

**Output:** Produces correlation statistics, quartile adoption patterns, and method comparisons for multiple relationship network types.

### 3. twitter_projection_real_data.py
**Purpose:** Projects financial product adoption to Twitter networks based on real microfinance adoption patterns.

**Key Functions:**
- Loads real adoption patterns by diffusion centrality quartiles from village data
- Calculates diffusion centrality for large-scale Twitter networks (mention/reply networks)
- Projects adoption rates from villages to Twitter users based on DC quartiles
- Runs multiple scenarios (conservative, moderate, optimistic)
- Analyzes targeting strategies and ROI

**Main Class:** `TwitterProjectionRealData`

**Output:** Generates adoption projections for Twitter networks, targeting strategy recommendations, and scenario comparisons.

## Workflow

1. **load_credit_network.py** - Load and prepare village network data
2. **real_data_dc_analysis.py** - Analyze diffusion centrality and real adoption patterns
3. **twitter_projection_real_data.py** - Project adoption patterns to Twitter networks

## Data Sources

- Karnataka microfinance social network data (75 villages)
- Household and individual demographics with microfinance participation
- Twitter (Higgs) network datasets (mention and reply networks)

## Dependencies

- pandas
- numpy
- networkx
- scipy
- pathlib
