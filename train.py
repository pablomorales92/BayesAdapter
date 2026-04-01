import time
import argparse
import torch
import clip
import tqdm
import os
import json
from torch.nn import functional as F

from utils import get_results, set_random_seed

IMAGENET_TEMPLATES = [
    "itap of a {}.",
    "a bad photo of the {}.",
    "a origami {}.",
    "a photo of the large {}.",
    "a {} in a video game.",
    "art of the {}.",
    "a photo of the small {}.",
]

CUSTOM_TEMPLATES = {
    "OxfordPets": "a photo of a {}, a type of pet.",
    "OxfordFlowers": "a photo of a {}, a type of flower.",
    "FGVCAircraft": "a photo of a {}, a type of aircraft.",
    "DescribableTextures": "{} texture.",
    "EuroSAT": "a centered satellite photo of {}.",
    "StanfordCars": "a photo of a {}.",
    "Food101": "a photo of {}, a type of food.",
    "SUN397": "a photo of a {}.",
    "Caltech101": "a photo of a {}.",
    "UCF101": "a photo of a person doing {}.",
    "ImageNet": "a photo of a {}."
}

def get_templates(dataset):
    if dataset == "ImageNet":
        TEMPLATES = IMAGENET_TEMPLATES
    else:
        TEMPLATES = []
    TEMPLATES += [CUSTOM_TEMPLATES[dataset]]
    return TEMPLATES


class BayesAdapter(torch.nn.Module):
    def __init__(self, classnames, clip_model, device, templates):
        """
        Initialize the BayesAdapter model

        Arguments:
        classnames: list of strings. The names of each class (in order to initialize the mean of W)
        clip_model: CLIP model
        device: torch.device
        templates: list of strings. The templates to use for each class
        """
        super(BayesAdapter, self).__init__()
        self.classnames = classnames
        self.device = device
        self.clip_model = clip_model
        text_features_unnorm = torch.stack([clip_model.encode_text(clip.tokenize([template.format(classname) for template in templates]).to(device)) for classname in classnames], dim=0) # Shape: (num_classes, num_templates, clip_latent_dim)
        text_features_unnorm = text_features_unnorm.mean(dim=1) # Shape: (num_classes, clip_latent_dim)
        self.num_classes = len(classnames)
        self.clip_latent_dim = text_features_unnorm.shape[1]

        self.prior_mean = text_features_unnorm       # Shape: (num_classes, clip_latent_dim)
        self.text_features_unnorm_mean = torch.nn.Parameter(text_features_unnorm.clone())  # Shape: (num_classes, clip_latent_dim)
        self.prior_logstd = (-torch.log(torch.tensor(100.0))*torch.ones(self.num_classes)).to(device)  # Shape: (num_classes,)
        self.text_features_unnorm_logstd = torch.nn.Parameter(self.prior_logstd.clone())  # Shape: (num_classes,)

    def forward(self, image_features, num_samples, do_deterministic=False):
        """
        Forward pass of BayesAdapter

        Arguments:
        image_features: torch.Tensor. The features of the input images
        num_samples: int. The number of samples to use for the Monte Carlo approximation
        do_deterministic: bool. If True, the model will be run in deterministic mode (num_samples must be 1)
        """
        image_features = image_features.to(self.device)    # shape: (batch_size, clip_latent_dim)
        if do_deterministic:
            if num_samples != 1:
                raise ValueError("num_samples must be 1 for deterministic mode")
            text_features_unnorm = self.text_features_unnorm_mean[None,:,:]  # shape: (1, num_classes, clip_latent_dim)
        else:
            text_features_unnorm = self.sample_text_features_unnorm(num_samples)  # shape: (num_samples, num_classes, clip_latent_dim)

        # normalized features
        image_features = image_features / image_features.norm(dim=1, keepdim=True)  # shape: (batch_size, clip_latent_dim)
        text_features = text_features_unnorm / text_features_unnorm.norm(dim=-1, keepdim=True)     # shape: (num_samples, num_classes, clip_latent_dim)
        
        logit_scale = self.clip_model.logit_scale.exp()                                       # shape: scalar
        logits = logit_scale * image_features @ text_features.permute(0,2,1)                  # shape: (num_samples, batch_size, num_classes)
        return logits   # shape: (num_samples, batch_size, num_classes)                                                                       
    
    def get_loss(self, input, labels, num_samples, kl_weight, do_deterministic=False):
        """
        Compute the loss of the model for input and labels
        
        Arguments:
        input: torch.Tensor. The features of the input images
        labels: torch.Tensor. The labels of the input images
        num_samples: int. The number of samples to use for the Monte Carlo approximation
        kl_weight: float. The weight of the KL term in the loss
        do_deterministic: bool. If True, the model will be run in deterministic mode (num_samples must be 1)
        """
        if do_deterministic:
            assert num_samples == 1
            logits = self(input, num_samples=1, do_deterministic=True)
        else:
            logits = self(input, num_samples)                       # shape: (num_samples, batch_size, num_classes)   
        negloglik = F.cross_entropy(logits.permute(1,2,0), labels.unsqueeze(1).repeat(1,num_samples), reduction='none').mean()
        # The kl terms are implemented in this order: trace + sq diff of means + log-det
        kl_trace = self.clip_latent_dim*(self.text_features_unnorm_logstd.exp().pow(2)/self.prior_logstd.exp().pow(2)).sum()
        kl_diff_sq = torch.sum((self.text_features_unnorm_mean-self.prior_mean).pow(2)/(self.prior_logstd.exp().pow(2)[:,None])) 
        kl_logdet = self.clip_latent_dim*(self.prior_logstd.exp().pow(2).log()-self.text_features_unnorm_logstd.exp().pow(2).log()).sum()
        kl = kl_weight*(kl_trace+kl_diff_sq+kl_logdet)

        loss = negloglik + kl
        return loss, negloglik, kl
    
    def sample_text_features_unnorm(self, num_samples):
        """
        Sample text features from the posterior distribution

        Arguments:
        num_samples: int. The number of samples to draw
        """
        gauss_sample = torch.randn(num_samples, self.num_classes, self.clip_latent_dim).to(self.device)    # shape: (num_samples, num_classes, clip_latent_dim) 
        std = torch.exp(self.text_features_unnorm_logstd)[:,None]   # shape: (num_classes, 1)
        return gauss_sample*std + self.text_features_unnorm_mean


def train(model, train_features_list, train_labels_list, save_folder):
    """
    Training the model

    Arguments:
    model: BayesAdapter model
    train_features_list: list of torch.Tensor. The features of the training images
    train_labels_list: list of torch.Tensor. The labels of the training images
    save_folder: str. The folder where to save the model
    """

    num_epochs = 300
    saving_frequency = 50
           
    # Define: optimizer, scheduler
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, float(num_epochs))

    # Do the training loop
    assert train_features_list[0].dim() == 3
    for epoch in range(num_epochs):
        kl_weight = (epoch/num_epochs)*1/(1000*(model.num_classes*model.clip_latent_dim))
        for i, (features, labels) in enumerate(zip(train_features_list, train_labels_list)):
            loss, negloglik, kl_term = model.get_loss(features[torch.randint(0, features.shape[0], (features.shape[1], )),torch.arange(features.shape[1]),:].to(model.device), labels.to(model.device),
                                                      num_samples=3,
                                                      kl_weight=kl_weight)
            if i==0:
                if epoch==0:
                    print(f"Initial loss: {loss.item()}| negloglik: {negloglik.item()} | kl_term: {kl_term.item()}")
                else:
                    print(f"Epoch {epoch}/{num_epochs}, Loss: {loss.item()}| negloglik: {negloglik.item()} | kl_term: {kl_term.item()}")
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        scheduler.step()
        if ((epoch+1)%saving_frequency == 0) or epoch==(num_epochs-1):
            folder = os.path.join(save_folder, f"epoch{epoch+1}")
            os.makedirs(folder, exist_ok=True)
            state_dict = {key: value.detach().cpu() for key, value in model.state_dict().items() if "clip_model" not in key}
            torch.save(state_dict, os.path.join(folder, f"model.pth"))


def test(model, test_features_list, test_labels_list, save_folder):
    """
    Evaluate the model on the test set

    Arguments:
    model: BayesAdapter model
    test_features_list: list of torch.Tensor. The features of the test images
    test_labels_list: list of torch.Tensor. The labels of the test images
    save_folder: str. The folder where to save the results
    """
    model.eval()
    with torch.no_grad():
        logits_all, labels_all = [], []
        for i,(feats,labels) in tqdm.tqdm(enumerate(zip(test_features_list, test_labels_list))):
            logits = model(feats, num_samples=10) # shape: (batch_size, num_classes)
            if logits.dim() == 3:
                logits_all.append(logits.mean(dim=0))
            elif logits.dim() == 2:
                logits_all.append(logits)
            else:
                raise ValueError("Logits have an unexpected shape")
            labels_all.append(labels)
        logits_all = torch.cat(logits_all, dim=0)
        labels_all = torch.cat(labels_all, dim=0)
    
    os.makedirs(os.path.join(save_folder, "test_info"), exist_ok=True)
    torch.save(logits_all, os.path.join(save_folder, 'test_info', 'logits.pt'))
    torch.save(labels_all, os.path.join(save_folder, 'test_info', 'labels.pt'))

    dict_of_results = get_results(logits_all, labels_all, relu=None, folder_to_save = os.path.join(save_folder, "test_info"))

    with open(os.path.join(save_folder, 'results_test.json'), 'w') as file:
        json.dump(dict_of_results, file, indent=4)

if __name__ == "__main__":
    
    tt = time.time()

    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="Caltech101")
    parser.add_argument("--num_shots", type=int, default=1)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--output_folder", type=str, default="results")
    parser.add_argument("--use_vit", action="store_true", help="Set this flag to use ViT instead of RN50")
    parser.add_argument("--skip_train", action="store_true", help="Set this flag to skip training")
    parser.add_argument("--skip_test", action="store_true", help="Set this flag to skip evaluation on iid test set (default is False)")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_random_seed(args.seed)

    with open("classnames.json") as file:
        classnames = json.load(file)[args.dataset]

    templates = get_templates(args.dataset)
    if args.use_vit:
        clip_model, _ = clip.load("ViT-B/16", device=device)
    else:
        clip_model, _ = clip.load("RN50", device=device)
    clip_model.to(torch.float32)
    clip_model.eval()
    
    # Freeze the CLIP model
    for param in clip_model.parameters():
        param.requires_grad_(False)
   
    if args.use_vit:
        features_folder = "features_ViT16"
    else:
        features_folder = "features_RN50"
    test_features_list = torch.load(os.path.join(features_folder, args.dataset, "test_features.pt"))
    test_labels_list = torch.load(os.path.join(features_folder, args.dataset, "test_labels.pt"))
    train_features_list = torch.load(os.path.join(features_folder, args.dataset, str(args.num_shots), f"seed{args.seed}","train_features.pt"))
    train_labels_list = torch.load(os.path.join(features_folder, args.dataset, str(args.num_shots), f"seed{args.seed}","train_labels.pt"))

    model = BayesAdapter(classnames, clip_model, device, templates)

    save_folder = os.path.join(args.output_folder, args.dataset, str(args.num_shots), f"seed{args.seed}")
    os.makedirs(save_folder, exist_ok=True)

    if not args.skip_train:
        train(model, train_features_list, train_labels_list, save_folder)
    else:
        model.load_state_dict(torch.load(os.path.join(save_folder, "epoch300", "model.pth")), strict=False)
    if not args.skip_test:
        test(model, test_features_list, test_labels_list, save_folder)

    print("Total time: {:.1f} minutes".format((time.time()-tt)/60))
