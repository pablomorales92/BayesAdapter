import torch
import os
import random
import numpy as np

def set_random_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def compute_risk_score(score_type, probs, relu_model=None):
    if score_type == 'msp':
        score = 1-probs.max(dim=1)[0]
        score_min = 0.0
        score_max = 1.0
    elif score_type == 'gini':
        score = 1-(probs**2).sum(dim=1)
        score_min = 0.0
        score_max = 1.0-1/probs.shape[1]
    else:
        raise NotImplementedError(f"Score {score_type} not implemented")
    return score, score_min, score_max

def calculate_ECE(confidence, is_misclassif, n_bins=10):
    # confidence: (n,) Must be 0-1
    # is_misclassif: (n,) 1: Yes (missclasif), 0: No (correct classif)
    bin_boundaries = torch.linspace(0, 1, n_bins + 1)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]

    ECE = 0.0
    accuracies = 1-is_misclassif

    avg_confidence_bins, avg_accuracy_bins, count_bins = [], [], []
    for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
        # Calculated |confidence - accuracy| in each bin
        in_bin = confidence.gt(bin_lower.item()) * confidence.le(bin_upper.item())
        prop_in_bin = in_bin.float().mean()
        if prop_in_bin.item() > 0:
            accuracy_in_bin = accuracies[in_bin].float().mean()
            avg_confidence_in_bin = confidence[in_bin].mean()
            ECE += torch.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin
            avg_confidence_bins.append(avg_confidence_in_bin.item())
            avg_accuracy_bins.append(accuracy_in_bin.item())
            count_bins.append(in_bin.sum().item())
        else:
            avg_confidence_bins.append(0.0)
            avg_accuracy_bins.append(0.0)
            count_bins.append(0.0)
        artifacts = {'bin_boundaries': bin_boundaries,
                     'avg_confidence_bins': torch.tensor(avg_confidence_bins),
                     'avg_accuracy_bins': torch.tensor(avg_accuracy_bins),
                     'count_bins': torch.tensor(count_bins),
                     'prop_bins': torch.tensor(count_bins, dtype=torch.float)/sum(count_bins)}
        artifacts["avg_acc"] = accuracies.to(torch.float).mean().item()
        artifacts["avg_conf"] = confidence.mean().item()
    return ECE.item(), artifacts

def calculate_AECE(confidence, is_misclassif, n_bins=10):
    # confidence: (n,) Must be 0-1
    # is_misclassif: (n,) 1: Yes (missclasif), 0: No (correct classif)
    
    percentiles = torch.tensor([i/n_bins for i in range(n_bins+1)])
    bin_boundaries = torch.quantile(confidence, percentiles)

    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]

    AECE = 0.0
    accuracies = 1-is_misclassif

    avg_confidence_bins, avg_accuracy_bins, count_bins = [], [], []
    for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
        # Calculated |confidence - accuracy| in each bin
        in_bin = confidence.gt(bin_lower.item()) * confidence.le(bin_upper.item())
        prop_in_bin = in_bin.float().mean()
        if prop_in_bin.item() > 0:
            accuracy_in_bin = accuracies[in_bin].float().mean()
            avg_confidence_in_bin = confidence[in_bin].mean()
            AECE += torch.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin
            avg_confidence_bins.append(avg_confidence_in_bin.item())
            avg_accuracy_bins.append(accuracy_in_bin.item())
            count_bins.append(in_bin.sum().item())
        else:
            avg_confidence_bins.append(0.0)
            avg_accuracy_bins.append(0.0)
            count_bins.append(0.0)
        artifacts = {'bin_boundaries': bin_boundaries,
                     'avg_confidence_bins': torch.tensor(avg_confidence_bins),
                     'avg_accuracy_bins': torch.tensor(avg_accuracy_bins),
                     'count_bins': torch.tensor(count_bins)}
        artifacts["avg_acc"] = accuracies.to(torch.float).mean().item()
        artifacts["avg_conf"] = confidence.mean().item()
    return AECE.item(), artifacts

def get_results(logits, labels, relu=None, folder_to_save = None):
    # logits: torch tensor (n_samples, n_classes)
    # labels: torch tensor (n_samples,)
    # returns: dict of results
    logits, labels = logits.detach().cpu(), labels.detach().cpu()

    dict_of_results = {}
    probs = logits.softmax(dim=1)

    # Classification: accuracy
    preds = logits.argmax(axis=-1)
    accuracy = (preds == labels).type(torch.float).mean()
    dict_of_results["classif.accuracy"] = accuracy.item()
    torch.save(preds, os.path.join(folder_to_save, 'preds.pt'))

    # Calibration and SC
    is_misclassif = (logits.argmax(axis=-1) != labels).type(torch.int) # shape: (n_samples,)
    score_type_grid = ['msp'] if relu is None else ['msp', 'relU']
    for score_type in score_type_grid:
        risk_score, score_min, score_max = compute_risk_score(score_type = score_type, probs = probs, relu_model = relu)
        risk_score = risk_score.cpu()
        torch.save(risk_score, os.path.join(folder_to_save, f'risk_score_{score_type}.pt'))
        # Calibration metrics
        ECE, artifacts = calculate_ECE(confidence=1-(risk_score-score_min)/(score_max-score_min), is_misclassif=is_misclassif)
        dict_of_results[f"test.calib.{score_type}.ECE"] = ECE
        dict_of_results[f"test.calib.{score_type}.avg_conf"] = artifacts["avg_conf"]
        AECE, _ = calculate_AECE(confidence=1-(risk_score-score_min)/(score_max-score_min), is_misclassif=is_misclassif)
        dict_of_results[f"test.calib.{score_type}.AECE"] = AECE
        # Selective classification metrics
        for threshold in [0.95, 0.9, 0.85, 0.8, 0.75, 0.70, 0.99]:
            conf_score_msp = 1-risk_score
            coverage = (conf_score_msp > threshold).type(torch.float).mean()
            accuracy = ((preds == labels)[conf_score_msp > threshold]).type(torch.float).mean()
            dict_of_results[f"test.selectClassif.{score_type}.above{threshold}conf_acc"] = accuracy.item()
            dict_of_results[f"test.selectClassif.{score_type}.above{threshold}conf_cov"] = coverage.item()
    
    return dict_of_results