# Financial Product Diffusion: From Village Networks to Twitter Projections
2025.10 微众银行x深圳大学商业数据分析大赛
## 1. 项目概述

本项目旨在分析金融产品在社交网络中的扩散模式。我们首先使用来自印度卡纳塔克邦 75 个村庄的小额信贷网络数据集，验证了**扩散中心性（Diffusion Centrality, DC）**作为识别关键影响者的有效性。接着，我们将经过真实数据验证的采纳模式，投射到大规模的**Twitter社交网络**上，以预测产品采纳情况并制定高效的目标营销策略。

整个分析流程证明，基于网络中心性的方法可以显著提升金融产品推广的效率和投资回报率（ROI）。

## 2. 核心发现

分析报告（`K-core&DC_Comparison_of_credit_product.txt` 和 `TWITTER_PROJECTION_REPORT.txt`）揭示了以下关键结论：

*   **扩散中心性（DC）真实有效**：与之前使用模拟数据的结论相反，在使用**真实**的小额信贷采纳数据时，扩散中心性与产品采纳率存在**显著的正相关关系** (Spearman's r ≈ 0.06-0.08, p < 10⁻⁹)。
*   **优于 K-Core 方法**：在所有网络关系类型中，扩散中心性预测产品采纳的准确性均**显著优于** K-Shell/K-Core 方法。
*   **显著的采纳率差异**：网络中扩散中心性最高的 **前25%** 的家庭，其产品采纳率比最低的 **后25%** 的家庭**高出约 50%**。
*   **高效的 Twitter 营销策略**：将此模型应用于 Twitter 网络，结果表明，仅针对扩散中心性排名前 25% 的“核心用户”进行营销，其**效率**比无差别营销**高出 1.31 至 1.39 倍**。

## 3. 分析工作流

本项目遵循一个三步走的分析流程，每个步骤都由一个专用脚本完成：

1.  **加载和准备数据 (`load_credit_network.py`)**
    *   加载卡纳塔克邦 75 个村庄的社交网络邻接矩阵（包括借贷、建议、亲属关系等多种网络）。
    *   加载家庭和个人的详细信息，包括真实的 BSS 小额信贷项目参与情况。

2.  **实证分析与方法验证 (`real_data_dc_analysis.py`)**
    *   计算村庄网络中每个家庭的扩散中心性分数。
    *   分析扩散中心性与**真实**小额信贷采纳率之间的相关性。
    *   将扩散中心性的预测效果与 K-Core 方法进行比较，证明其优越性。

3.  **Twitter 采纳预测与策略分析 (`twitter_projection_real_data.py`)**
    *   加载 Higgs Twitter 数据集（提及和回复网络）。
    *   计算 Twitter 用户的扩散中心性，并根据村庄数据分析得出的采纳模式（按 DC 四分位）进行映射。
    *   在“保守”、“中性”、“乐观”三种情景下，预测 Twitter 网络上的产品采纳率。
    *   分析不同营销策略（如核心用户营销、半数用户营销、无差别营销）的 ROI 和效率。

## 4. 脚本说明

### `load_credit_network.py`
*   **目的**: 数据加载模块，负责处理哈佛大学提供的小额信贷扩散数据集。
*   **核心功能**:
    *   加载 75 个村庄（ID 1-77，排除 13 和 22）的邻接矩阵。
    *   支持多种关系类型（`borrowmoney`, `giveadvice`, `allVillageRelationships` 等）。
    *   加载家庭和个人的人口统计与小额信贷参与数据。
    *   提供计算网络基本统计数据（节点、边、密度等）的函数。

### `real_data_dc_analysis.py`
*   **目的**: 使用**真实**的小额信贷采纳数据，分析扩散中心性（DC）方法的有效性。
*   **核心功能**:
    *   加载 `MF*.csv` 文件中的真实采纳数据。
    *   计算并分析扩散中心性分数与真实采纳行为之间的相关性（Pearson 和 Spearman）。
    *   按 DC 分数进行四分位分析，揭示不同影响力层级的用户采纳率差异。
    *   将 DC 的预测性能与 K-Core 方法进行正面比较。
*   **输出**: 生成相关性统计、四分位采纳模式以及方法比较的 `.csv` 文件。

### `twitter_projection_real_data.py`
*   **目的**: 基于从村庄真实数据中学到的采纳模式，将金融产品的扩散情况投射到 Twitter 网络。
*   **核心功能**:
    *   加载 `real_data_dc_analysis.py` 生成的按 DC 四分位划分的真实采纳率。
    *   为大规模 Twitter 网络（提及/回复网络）计算扩散中心性。
    *   根据 DC 四分位，将村庄的采纳率模式映射到 Twitter 用户。
    *   在保守、中性、乐观三种情景下运行预测，并分析不同营销策略的 ROI。
*   **输出**: 生成 Twitter 网络的采纳预测、目标策略建议和情景比较的 `.csv` 文件。

## 5. 如何运行

#### a. 环境准备

确保已安装所有必需的 Python 库。

```bash
pip install pandas numpy networkx scipy
```

#### b. 数据准备

请确保数据集存放在正确的路径下。脚本中的默认路径如下，如果您的路径不同，请在脚本内修改 `base_path`, `twitter_data_dir` 等变量：
*   小额信贷数据集: `D:\finatech\dataset_of_credit_product\小额信贷扩散数据（Harvard）`
*   Twitter 数据集: `D:\finatech\dataset_of_Higgs_Twitter\Higgs Twitter数据集（Stanford）`
*   输出目录: `D:\finatech\output\credit_product`

#### c. 运行脚本

按以下顺序执行脚本以完成整个分析流程：

1.  **测试数据加载器 (可选)**:
    ```bash
    python load_credit_network.py
    ```

2.  **分析真实村庄数据**:
    *此步骤会计算扩散中心性与真实采纳率的相关性，并生成结果文件。*
    ```bash
    python real_data_dc_analysis.py
    ```

3.  **运行 Twitter 投射分析**:
    *此步骤会利用上一步的结果，在 Twitter 网络上进行采纳预测。*
    ```bash
    python twitter_projection_real_data.py
    ```

## 6. 数据源

*   **卡纳塔克邦小额信贷网络数据**: 由哈佛大学发布，包含 75 个印度村庄的详细社交网络和经济数据。
*   **Higgs Twitter 数据集**: 由斯坦福大学发布，包含在希格斯玻色子发现期间，围绕该主题的 Twitter 提及、回复和转发网络。

## 7. 依赖库

*   `pandas`
*   `numpy`
*   `networkx`
*   `scipy`
*   `pathlib`