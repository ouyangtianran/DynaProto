# DynaProto

Official code for **DynaProto: Dynamic Prototypical Contrast for Temporally Consistent Object-Centric Learning** (NeurIPS 2026).

**Environment**

```bash
conda env create -f environment.yml
conda activate dynaproto
pip install -e ".[coco,tensorflow]"
```

**Data**

Follow the [dataset preparation instructions](https://github.com/martius-lab/slotcontrast/tree/main/data). Place the processed video datasets under `data/ytvis2021`, `data/movi_c`, and `data/movi_e`; COCO 2017 images and instance annotations under `data/COCO2017`; and the DINOv2 ViT-B/14 weights at `data/vit_base_patch14_dinov2.lvd142m/pytorch_model.bin`.

**Run**

```bash
bash train_ytvis2021.sh
bash train_movic.sh
bash train_movie.sh
```

**Set Prediction**

We train an MLP probe on frozen DynaProto slots to predict COCO object categories and centroids.

```bash
bash set_prediction/train.sh /path/to/run
```

For questions about set prediction experiments, please contact [theqianwang (Priqin Xu)](https://github.com/theqianwang).

**Acknowledgments**

Our code and dataset download/preparation are based on [SlotContrast](https://github.com/martius-lab/slotcontrast). We thank the authors for making their work available.
