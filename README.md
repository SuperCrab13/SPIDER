# SPIDER: SPatial Integration with Disentangled Embedding Representation
![](SPIDER.png)
## Overview
Effectively leveraging the interaction relationships and complementary information of different modalities is crucial for integrating multimodal data and illustrating the complex regulaory landscape. Here, we present SPIDER (SPatial Integration with Disentangled Embedding Representation), a disentangled graph neural network model with disentangled learning for spatial transcriptomic and epigenomic integration.
## Environment setup
1) Create and activate a conda environment with Python 3.9.13
```
conda create -n spider python==3.9.13
conda activate spider
```
2) Install SPIDER
```bash
git clone https://github.com/SuperCrab13/SPIDER.git
cd SPIDER
‌pip install -r requirements.txt
```

3) Install PyTorch Geometric companion packages
```bash
# Example for PyTorch 2.7.0 + CUDA 11.8 
pip install pyg_lib torch_scatter torch_sparse -f https://data.pyg.org/whl/torch-2.7.0+cu118.html
pip install torch_geometric
```
## Quick Start
```bash
python run_MISAR-seq.py
```
## Data
Preprocessed datasets used in this project are publicly available:  
[https://zenodo.org/records/16436314 ](https://zenodo.org/records/25010332) 

## License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
