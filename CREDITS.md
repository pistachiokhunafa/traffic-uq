# Credits and licences

This project reuses code and data from the projects below. Any file copied or adapted
from them keeps the original licence header plus a note naming the source file and the
commit it came from. Entries are marked **planned** until code is actually copied in.

| Project | What we use | Licence | Status |
|---|---|---|---|
| [LargeST](https://github.com/liuxu77/LargeST) (Liu et al., NeurIPS 2023 D&B) | Dataset; data-processing logic (`process_ca_his.ipynb`, `generate_data_for_training.py`), SD/GBA subset definitions | Code: MIT. Data: CC BY-NC 4.0 | Data downloaded; processing logic re-implemented (`scripts/build_sd_dataset.py`), verified identical on 2019; GWNet SD hyperparameters taken from `experiments/gwnet/main.py` |
| [Graph-WaveNet](https://github.com/nnzhan/Graph-WaveNet) (Wu et al., IJCAI 2019) | GWNet model, adapted to a quantile head: `src/trafficuq/models/gwnet.py` (from `model.py`, `util.asym_adj` at commit 6b162e8) | MIT | copied, licence header kept |
| [BasicTS](https://github.com/GestaltCogTeam/BasicTS) / STID (Shao et al., CIKM 2022) | STID architecture + ResMLPLayer: `src/trafficuq/models/stid.py` (at commit af71025); masked-metric conventions | Apache-2.0 | copied, licence notice and change list kept |
| [MAPIE](https://github.com/scikit-learn-contrib/MAPIE) | Cross-check of ACI/EnbPI on single nodes (used as a library, not copied) | BSD-3-Clause | planned |
| [LightGBM](https://github.com/microsoft/LightGBM) | Quantile objective (used as a library) | MIT | planned |

## Data citation
Liu, X., Xia, Y., Liang, Y., Hu, J., Wang, Y., Bai, L., Huang, C., Liu, Z., Hooi, B.,
Zimmermann, R. *LargeST: A Benchmark Dataset for Large-Scale Traffic Forecasting.*
NeurIPS 2023 Datasets and Benchmarks Track. Data originally from Caltrans PeMS.
LargeST data is licensed CC BY-NC 4.0: non-commercial use only.
