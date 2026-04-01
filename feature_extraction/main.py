import time
import argparse
import torch
import clip
import os

from torch.utils.data import DataLoader
from dassl.data import DataManager
from dassl.utils import set_random_seed
from yacs.config import CfgNode

import datasets.oxford_pets
import datasets.oxford_flowers
import datasets.fgvc_aircraft
import datasets.dtd
import datasets.eurosat
import datasets.stanford_cars
import datasets.food101
import datasets.sun397
import datasets.caltech101
import datasets.ucf101
import datasets.imagenet



def get_dataset(dataset, num_shots, seed):
    # Output
    # traindataset: dassl.data.data_manager.DatasetWrapper (subclass of torch.utils.data.Dataset)
    # testdataset: dassl.data.data_manager.DatasetWrapper (subclass of torch.utils.data.Dataset)
    # classnames: list of strings
    
    cfg = CfgNode.load_cfg(open("dm_cgf.yaml"))
    cfg.defrost() 
    cfg.DATASET.NAME = dataset
    cfg.DATASET.NUM_SHOTS = num_shots
    cfg.SEED = seed
    cfg.DATALOADER.NUM_WORKERS = 15
    cfg.OUTPUT_DIR = "fromTrainInBayesAdapter"
    dm = DataManager(cfg)

    traindataset = dm.train_loader_x.dataset
    testdataset = dm.test_loader.dataset
    classnames = dm.dataset.classnames
    return traindataset, testdataset, classnames

def feature_extraction(data_loader, clip_model, device, repeats):
    features_list = []
    labels_list = []
    print("Extracting feats")
    with torch.no_grad():
        features_all = []
        for reps in range(repeats):
            features_per_rep = []
            labels_list = []
            for _, batch in enumerate(data_loader):
                images, labels = batch['img'], batch['label']  # images: (batch_size, 3, 224, 224), labels: (batch_size,)
                features_per_rep.append(clip_model.encode_image(images.to(device)).to('cpu'))  # shape: [ (batch_size, clip_latent_dim), ...]
                labels_list.append(labels.to('cpu'))                             # shape: [ (batch_size,), ...]
            features_all.append(features_per_rep)
        if len(features_all) == 1:
            features_list = features_all[0]
        else:
            features_list = [torch.stack([feats[i] for feats in features_all]) for i in range(len(features_per_rep))] 
    print("Done")
    return features_list, labels_list

if __name__ == "__main__":
    
    tt = time.time()

    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="Caltech101")
    parser.add_argument("--num_shots", type=int, default=1)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--base_folder", type=str, default="features")
    parser.add_argument("--feats", type=str, default="RN50", choices=["RN50", "ViT16"])
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_random_seed(args.seed)

    train_data, test_data, classnames = get_dataset(args.dataset, args.num_shots, args.seed)
    if args.feats == "RN50":
        clip_model, _ = clip.load("RN50", device=device)
    elif args.feats == "ViT16":
        clip_model, _ = clip.load("ViT-B/16", device=device)
    else:
        raise ValueError("Invalid feature extractor")
    clip_model.to(torch.float32)
    clip_model.eval()
    
    # Freeze the CLIP model
    for param in clip_model.parameters():
        param.requires_grad_(False)

    train_loader = DataLoader(dataset=train_data,
                             batch_size=256,
                             num_workers=15,
                             shuffle=False,
                             drop_last=False,
                             pin_memory=(torch.cuda.is_available() and device!='cpu'))
    
    test_loader = DataLoader(dataset=test_data,
                             batch_size=500,
                             num_workers=15,
                             shuffle=False,
                             drop_last=False,
                             pin_memory=(torch.cuda.is_available() and device!='cpu'))
    
    base_folder = f"{args.base_folder}_{args.feats}"
    save_folder_train = os.path.join(base_folder, args.dataset, str(args.num_shots), f"seed{args.seed}")
    save_folder_test = os.path.join(base_folder, args.dataset)
    os.makedirs(save_folder_train, exist_ok=True)
    os.makedirs(save_folder_test, exist_ok=True)
    if not os.path.exists(os.path.join(save_folder_train, "train_features.pt")):
        train_features_list, train_labels_list = feature_extraction(train_loader, clip_model, device, repeats=20)  # [[repeats, batch_size, clip_latent_dim], ...]
        torch.save(train_features_list, os.path.join(save_folder_train, "train_features.pt"))
    if not os.path.exists(os.path.join(save_folder_train, "train_labels.pt")):
        torch.save(train_labels_list, os.path.join(save_folder_train, "train_labels.pt"))
    if not os.path.exists(os.path.join(save_folder_test, "test_features.pt")):
        test_features_list, test_labels_list = feature_extraction(test_loader, clip_model, device, repeats=1)   # [[batch_size, clip_latent_dim], ...]
        torch.save(test_features_list, os.path.join(save_folder_test, "test_features.pt"))
    if not os.path.exists(os.path.join(save_folder_test, "test_labels.pt")):
        torch.save(test_labels_list, os.path.join(save_folder_test, "test_labels.pt"))

    print("Total time: {:.1f} minutes".format((time.time()-tt)/60))



