# BayesAdapter: enhanced uncertainty estimation in CLIP few-shot adaptation

This is the code for our 2026 IJCV work: 

Morales-Álvarez, P., Christodoulidis, S., Vakalopoulou, M. et al. BayesAdapter: Enhanced Uncertainty Estimation in CLIP Few-Shot Adaptation. International Journal of Computer Vision 134, 51 (2026). https://doi.org/10.1007/s11263-025-02630-0.

<p align="center">
  <img src="images/BayesAdapter_figure.png" alt="BayesAdapter overview" width="600"/>
</p>

## Installating requirements

* Install Pytorch: https://pytorch.org/get-started/locally/
* Install CLIP: https://github.com/openai/CLIP
* Only if you want to use the rest of datasets (beyond the Caltech101 with 1 shot provided here), you need to install the `dassl` package, which is widely used in the CLIP adaptation community to handle the construction of the few-shot splits: https://github.com/KaiyangZhou/Dassl.pytorch

## Quick usage

We have incorporated a sample of data to quickly run the proposed method on one particular seting (Caltech-101 dataset, using 1 shot per class). This data is in the folder `features_RN50`.

To run the code using this data, simply do:

`python train.py --dataset Caltech101 --num_shots 1 --seed 1 --output_folder results`

The results are then saved to the file `results/Caltech101/1/seed1/results_test.json`

## Evaluating on the rest of datasets

You need to download each dataset following the instructions in `feature_extraction/DATASETS.md`. To avoid modifying the source code, these datasets should be placed under the `feature_extraction/data` folder.

CLIP features can then be extracted by moving to the `feature_extraction` folder and running:

`python main.py --dataset DATASET_NAME --num_shots NUMBER_OF_SHOTS --seed SEED`

This will create a subfolder inside `features_RN50` or `features_ViT16`, depending on the backbone used for feature extraction (check the options in `feature_extraction/main.py`).

The features extracted there can then be used just as in the case explained above (Caltech101 with 1 shot).

## Citation 

If you find this work useful, please consider citing it:

```bibtex
@article{morales2026bayesadapter,
  title={BayesAdapter: enhanced uncertainty estimation in CLIP few-shot adaptation},
  author={Morales-{\'A}lvarez, Pablo and Christodoulidis, Stergios and Vakalopoulou, Maria and Piantanida, Pablo and Dolz, Jose},
  journal={International Journal of Computer Vision},
  volume={134},
  number={51},
  year={2026},
  publisher={Springer},
  doi={10.1007/s11263-025-02630-0},
  url={https://doi.org/10.1007/s11263-025-02630-0}
}