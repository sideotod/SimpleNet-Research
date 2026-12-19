# ------------------------------------------------------------------
# SimpleNet: A Simple Network for Image Anomaly Detection and Localization (https://openaccess.thecvf.com/content/CVPR2023/papers/Liu_SimpleNet_A_Simple_Network_for_Image_Anomaly_Detection_and_Localization_CVPR_2023_paper.pdf)
# Github source: https://github.com/DonaldRR/SimpleNet
# Licensed under the MIT License [see LICENSE for details]
# The script is based on the code of PatchCore (https://github.com/amazon-science/patchcore-inspection)
# ------------------------------------------------------------------

"""detection methods."""
import logging
import os
import time
import json
import pickle
from collections import OrderedDict

import math
import numpy as np
import torch
import torch.nn.functional as F
import tqdm
from torch.utils.tensorboard import SummaryWriter

import common
import metrics
import analysis  # [HW2] per-epoch feature analysis (--feat_analysis)
import synth  # [HW2] GAS / BCE ablation and training statistics
from utils import plot_segmentation_images

LOGGER = logging.getLogger(__name__)

def init_weight(m):

    if isinstance(m, torch.nn.Linear):
        torch.nn.init.xavier_normal_(m.weight)
    elif isinstance(m, torch.nn.Conv2d):
        torch.nn.init.xavier_normal_(m.weight)


class Discriminator(torch.nn.Module):
    def __init__(self, in_planes, n_layers=1, hidden=None):
        super(Discriminator, self).__init__()

        _hidden = in_planes if hidden is None else hidden
        self.body = torch.nn.Sequential()
        for i in range(n_layers-1):
            _in = in_planes if i == 0 else _hidden
            _hidden = int(_hidden // 1.5) if hidden is None else hidden
            self.body.add_module('block%d'%(i+1),
                                 torch.nn.Sequential(
                                     torch.nn.Linear(_in, _hidden),
                                     torch.nn.BatchNorm1d(_hidden),
                                     torch.nn.LeakyReLU(0.2)
                                 ))
        self.tail = torch.nn.Linear(_hidden, 1, bias=False)
        self.apply(init_weight)

    def forward(self,x):
        dw = getattr(self, "dw", None)
        if dw is not None:  # [GM2] zero-init residual 3x3 depthwise conv on the patch grid, between the first Linear and its BN
            H, W = self.grid
            h = self.body[0][0](x)
            g = h.view(-1, H, W, h.shape[1]).permute(0, 3, 1, 2)
            h = (g + dw(g)).permute(0, 2, 3, 1).reshape(-1, h.shape[1])
            return self.tail(self.body[1:](self.body[0][1:](h)))
        out = self.tail(self.body(x))
        C = getattr(self, "proto_centers", None)
        if C is not None:  # [GM4] radial term: farther from the nearest learnable centre -> lower D -> higher anomaly score
            d = ((x * x).sum(1, keepdim=True) + (C * C).sum(1)[None] - 2.0 * x @ C.T).clamp_min(1e-8).sqrt().min(1, keepdim=True).values
            out = out - F.softplus(self.proto_alpha) * (d / self.proto_scale - 1.0)
        qp = getattr(self, "quad_proj", None)
        if qp is not None:  # [GM7] zero-init anisotropic pseudo-Huber quadratic energy branch
            z = self.quad_bn(qp(x))
            out = out + self.quad_out((z * z + 1.0).sqrt() - 1.0)
        return out


class Projection(torch.nn.Module):
    
    def __init__(self, in_planes, out_planes=None, n_layers=1, layer_type=0):
        super(Projection, self).__init__()
        
        if out_planes is None:
            out_planes = in_planes
        self.layers = torch.nn.Sequential()
        _in = None
        _out = None
        for i in range(n_layers):
            _in = in_planes if i == 0 else _out
            _out = out_planes 
            self.layers.add_module(f"{i}fc", 
                                   torch.nn.Linear(_in, _out, bias=False))
            if i < n_layers - 1:
                # if layer_type > 0:
                #     self.layers.add_module(f"{i}bn", 
                #                            torch.nn.BatchNorm1d(_out))
                if layer_type > 1:
                    self.layers.add_module(f"{i}relu",
                                           torch.nn.LeakyReLU(.2))
        self.apply(init_weight)
    
    def forward(self, x):
        
        # x = .1 * self.layers(x) + x
        x = self.layers(x)
        return x


class TBWrapper:
    
    def __init__(self, log_dir):
        self.g_iter = 0
        self.logger = SummaryWriter(log_dir=log_dir)
    
    def step(self):
        self.g_iter += 1

class SimpleNet(torch.nn.Module):
    def __init__(self, device):
        """anomaly detection class."""
        super(SimpleNet, self).__init__()
        self.device = device

    def load(
        self,
        backbone,
        layers_to_extract_from,
        device,
        input_shape,
        pretrain_embed_dimension, # 1536
        target_embed_dimension, # 1536
        patchsize=3, # 3
        patchstride=1, 
        embedding_size=None, # 256
        meta_epochs=1, # 40
        aed_meta_epochs=1,
        gan_epochs=1, # 4
        noise_std=0.05,
        mix_noise=1,
        noise_type="GAU",
        dsc_layers=2, # 2
        dsc_hidden=None, # 1024
        dsc_margin=.8, # .5
        dsc_lr=0.0002,
        train_backbone=False,
        auto_noise=0,
        cos_lr=False,
        lr=1e-3,
        pre_proj=0, # 1
        proj_layer_type=0,
        **kwargs,
    ):
        pid = os.getpid()
        def show_mem():
            return(psutil.Process(pid).memory_info())

        self.backbone = backbone.to(device)
        self.layers_to_extract_from = layers_to_extract_from
        self.input_shape = input_shape

        self.device = device
        self.patch_maker = PatchMaker(patchsize, stride=patchstride)

        self.forward_modules = torch.nn.ModuleDict({})

        feature_aggregator = common.NetworkFeatureAggregator(
            self.backbone, self.layers_to_extract_from, self.device, train_backbone
        )
        feature_dimensions = feature_aggregator.feature_dimensions(input_shape)
        self.forward_modules["feature_aggregator"] = feature_aggregator

        preprocessing = common.Preprocessing(
            feature_dimensions, pretrain_embed_dimension
        )
        self.forward_modules["preprocessing"] = preprocessing

        self.target_embed_dimension = target_embed_dimension
        preadapt_aggregator = common.Aggregator(
            target_dim=target_embed_dimension
        )

        _ = preadapt_aggregator.to(self.device)

        self.forward_modules["preadapt_aggregator"] = preadapt_aggregator

        self.anomaly_segmentor = common.RescaleSegmentor(
            device=self.device, target_size=input_shape[-2:]
        )

        self.embedding_size = embedding_size if embedding_size is not None else self.target_embed_dimension
        self.meta_epochs = meta_epochs
        self.lr = lr
        self.cos_lr = cos_lr
        self.train_backbone = train_backbone
        if self.train_backbone:
            self.backbone_opt = torch.optim.AdamW(self.forward_modules["feature_aggregator"].backbone.parameters(), lr)
        # AED
        self.aed_meta_epochs = aed_meta_epochs

        self.pre_proj = pre_proj
        if self.pre_proj > 0:
            self.pre_projection = Projection(self.target_embed_dimension, self.target_embed_dimension, pre_proj, proj_layer_type)
            self.pre_projection.to(self.device)
            self.proj_opt = torch.optim.Adam(self.pre_projection.parameters(), lr=lr * .1, weight_decay=1e-5)

        # Discriminator
        self.auto_noise = [auto_noise, None]
        self.dsc_lr = dsc_lr
        self.gan_epochs = gan_epochs
        self.mix_noise = mix_noise
        self.noise_type = noise_type
        self.noise_std = noise_std
        self.discriminator = Discriminator(self.target_embed_dimension, n_layers=dsc_layers, hidden=dsc_hidden)
        self.discriminator.to(self.device)
        self.dsc_opt = torch.optim.Adam(self.discriminator.parameters(), lr=self.dsc_lr, weight_decay=1e-5)
        self.dsc_schl = torch.optim.lr_scheduler.CosineAnnealingLR(self.dsc_opt, (meta_epochs - aed_meta_epochs) * gan_epochs, self.dsc_lr*.4)
        self.dsc_margin= dsc_margin 

        self.model_dir = ""
        self.dataset_name = ""
        self.tau = 1
        self.logger = None

    def set_model_dir(self, model_dir, dataset_name):

        self.model_dir = model_dir 
        os.makedirs(self.model_dir, exist_ok=True)
        self.ckpt_dir = os.path.join(self.model_dir, dataset_name)
        os.makedirs(self.ckpt_dir, exist_ok=True)
        self.tb_dir = os.path.join(self.ckpt_dir, "tb")
        os.makedirs(self.tb_dir, exist_ok=True)
        self.logger = TBWrapper(self.tb_dir) #SummaryWriter(log_dir=tb_dir)
    

    def embed(self, data):
        if isinstance(data, torch.utils.data.DataLoader):
            features = []
            for image in data:
                if isinstance(image, dict):
                    image = image["image"]
                    input_image = image.to(torch.float).to(self.device)
                with torch.no_grad():
                    features.append(self._embed(input_image))
            return features
        return self._embed(data)

    def _embed(self, images, detach=True, provide_patch_shapes=False, evaluation=False):
        """Returns feature embeddings for images."""

        B = len(images)
        if not evaluation and self.train_backbone:
            self.forward_modules["feature_aggregator"].train()
            features = self.forward_modules["feature_aggregator"](images, eval=evaluation)
        else:
            _ = self.forward_modules["feature_aggregator"].eval()
            with torch.no_grad():
                features = self.forward_modules["feature_aggregator"](images)

        features = [features[layer] for layer in self.layers_to_extract_from]

        for i, feat in enumerate(features):
            if len(feat.shape) == 3:
                B, L, C = feat.shape
                features[i] = feat.reshape(B, int(math.sqrt(L)), int(math.sqrt(L)), C).permute(0, 3, 1, 2)

        features = [
            self.patch_maker.patchify(x, return_spatial_info=True) for x in features
        ]
        patch_shapes = [x[1] for x in features]
        features = [x[0] for x in features]
        ref_num_patches = patch_shapes[0]

        for i in range(1, len(features)):
            _features = features[i]
            patch_dims = patch_shapes[i]

            # TODO(pgehler): Add comments
            _features = _features.reshape(
                _features.shape[0], patch_dims[0], patch_dims[1], *_features.shape[2:]
            )
            _features = _features.permute(0, -3, -2, -1, 1, 2)
            perm_base_shape = _features.shape
            _features = _features.reshape(-1, *_features.shape[-2:])
            _features = F.interpolate(
                _features.unsqueeze(1),
                size=(ref_num_patches[0], ref_num_patches[1]),
                mode="bilinear",
                align_corners=False,
            )
            _features = _features.squeeze(1)
            _features = _features.reshape(
                *perm_base_shape[:-2], ref_num_patches[0], ref_num_patches[1]
            )
            _features = _features.permute(0, -2, -1, 1, 2, 3)
            _features = _features.reshape(len(_features), -1, *_features.shape[-3:])
            features[i] = _features
        features = [x.reshape(-1, *x.shape[-3:]) for x in features]
        
        # As different feature backbones & patching provide differently
        # sized features, these are brought into the correct form here.
        features = self.forward_modules["preprocessing"](features) # pooling each feature to same channel and stack together
        features = self.forward_modules["preadapt_aggregator"](features) # further pooling        
        if getattr(self, "_lio_scale", None) is not None:  # [GM3] per-layer radius whitening, set once by synth.srs_prepare
            features = features * self._lio_scale


        return features, patch_shapes


    def _embed_dual(self, images, evaluation=False):
        """[GM1] layer2 / layer3 patch features at their own grids, each mean-mapped to 768 (= the two halves of the
        1536 embedding, but layer3 is not upsampled). Frozen backbone only."""
        with torch.no_grad():
            _ = self.forward_modules["feature_aggregator"].eval()
            feats = self.forward_modules["feature_aggregator"](images)
        out = {}
        for l, layer in zip(("2", "3"), self.layers_to_extract_from):
            x, (h, w) = self.patch_maker.patchify(feats[layer], return_spatial_info=True)  # (B, h*w, C, p, p)
            out[l] = F.adaptive_avg_pool1d(x.reshape(-1, 1, x[0, 0].numel()), 768).squeeze(1)
            out["grid" + l] = (h, w)
        return out
    
    def test(self, training_data, test_data, save_segmentation_images):

        ckpt_path = os.path.join(self.ckpt_dir, "models.ckpt")
        if os.path.exists(ckpt_path):
            state_dicts = torch.load(ckpt_path, map_location=self.device)
            if "pretrained_enc" in state_dicts:
                self.feature_enc.load_state_dict(state_dicts["pretrained_enc"])
            if "pretrained_dec" in state_dicts:
                self.feature_dec.load_state_dict(state_dicts["pretrained_dec"])

        aggregator = {"scores": [], "segmentations": [], "features": []}
        scores, segmentations, features, labels_gt, masks_gt = self.predict(test_data)
        aggregator["scores"].append(scores)
        aggregator["segmentations"].append(segmentations)
        aggregator["features"].append(features)

        scores = np.array(aggregator["scores"])
        min_scores = scores.min(axis=-1).reshape(-1, 1)
        max_scores = scores.max(axis=-1).reshape(-1, 1)
        scores = (scores - min_scores) / (max_scores - min_scores)
        scores = np.mean(scores, axis=0)

        segmentations = np.array(aggregator["segmentations"])
        min_scores = (
            segmentations.reshape(len(segmentations), -1)
            .min(axis=-1)
            .reshape(-1, 1, 1, 1)
        )
        max_scores = (
            segmentations.reshape(len(segmentations), -1)
            .max(axis=-1)
            .reshape(-1, 1, 1, 1)
        )
        segmentations = (segmentations - min_scores) / (max_scores - min_scores)
        segmentations = np.mean(segmentations, axis=0)

        anomaly_labels = [
            x[1] != "good" for x in test_data.dataset.data_to_iterate
        ]

        if save_segmentation_images:
            self.save_segmentation_images(test_data, segmentations, scores)
            
        auroc = metrics.compute_imagewise_retrieval_metrics(
            scores, anomaly_labels
        )["auroc"]

        # Compute PRO score & PW Auroc for all images
        pixel_scores = metrics.compute_pixelwise_retrieval_metrics(
            segmentations, masks_gt
        )
        full_pixel_auroc = pixel_scores["auroc"]

        return auroc, full_pixel_auroc
    
    def _evaluate(self, test_data, scores, segmentations, features, labels_gt, masks_gt):
        
        scores = np.squeeze(np.array(scores))
        img_min_scores = scores.min(axis=-1)
        img_max_scores = scores.max(axis=-1)
        scores = (scores - img_min_scores) / (img_max_scores - img_min_scores)
        # scores = np.mean(scores, axis=0)

        auroc = metrics.compute_imagewise_retrieval_metrics(
            scores, labels_gt 
        )["auroc"]

        if len(masks_gt) > 0:
            segmentations = np.array(segmentations)
            min_scores = (
                segmentations.reshape(len(segmentations), -1)
                .min(axis=-1)
                .reshape(-1, 1, 1, 1)
            )
            max_scores = (
                segmentations.reshape(len(segmentations), -1)
                .max(axis=-1)
                .reshape(-1, 1, 1, 1)
            )
            norm_segmentations = np.zeros_like(segmentations)
            for min_score, max_score in zip(min_scores, max_scores):
                norm_segmentations += (segmentations - min_score) / max(max_score - min_score, 1e-2)
            norm_segmentations = norm_segmentations / len(scores)


            # Compute PRO score & PW Auroc for all images
            pixel_scores = metrics.compute_pixelwise_retrieval_metrics(
                norm_segmentations, masks_gt)
                # segmentations, masks_gt
            full_pixel_auroc = pixel_scores["auroc"]
            pixel_ap = pixel_scores["pixel_ap"]

            pro = metrics.compute_pro(np.squeeze(np.array(masks_gt)), 
                                            norm_segmentations)
        else:
            full_pixel_auroc = -1 
            pixel_ap = -1
            pro = -1

        return auroc, full_pixel_auroc, pixel_ap, pro
        
    
    def train(self, training_data, test_data):

        state_dict = {}
        ckpt_path = os.path.join(self.ckpt_dir, "ckpt.pth")
        if os.path.exists(ckpt_path):
            state_dict = torch.load(ckpt_path, map_location=self.device)
            if 'discriminator' in state_dict:
                self.discriminator.load_state_dict(state_dict['discriminator'])
                if "pre_projection" in state_dict:
                    self.pre_projection.load_state_dict(state_dict["pre_projection"])
            else:
                self.load_state_dict(state_dict, strict=False)

            self.predict(training_data, "train_")
            scores, segmentations, features, labels_gt, masks_gt = self.predict(test_data)
            auroc, full_pixel_auroc, pixel_ap, pro = self._evaluate(test_data, scores, segmentations, features, labels_gt, masks_gt)

            return auroc, full_pixel_auroc, pro, pixel_ap
        
        def update_state_dict(d):
            
            state_dict["discriminator"] = OrderedDict({
                k:v.detach().cpu() 
                for k, v in self.discriminator.state_dict().items()})
            if self.pre_proj > 0:
                state_dict["pre_projection"] = OrderedDict({
                    k:v.detach().cpu() 
                    for k, v in self.pre_projection.state_dict().items()})
            if getattr(self, "_lio_scale", None) is not None:  # [GM3] the per-layer scale is part of the model at inference
                state_dict["lio_scale"] = self._lio_scale.detach().cpu()
                
        def save_checkpoint(filename):
            
            state = {}
            state["discriminator"] = OrderedDict({
                k:v.detach().cpu() 
                for k, v in self.discriminator.state_dict().items()})
            
            if self.pre_proj > 0:
                state["pre_projection"] = OrderedDict({
                    k:v.detach().cpu() 
                    for k, v in self.pre_projection.state_dict().items()})
            if getattr(self, "_lio_scale", None) is not None:  # [GM3] the per-layer scale is part of the model at inference
                state["lio_scale"] = self._lio_scale.detach().cpu()
                
            torch.save(state, os.path.join(self.ckpt_dir, filename))

        history = []
        total_train_time = 0.0
        max_train_vram = 0.0
        
        best_record = None
        # [HW2] collapse checkpoints / per-epoch feature analysis
        prev_state, max_auroc = None, None
        fa_cache = analysis.build_cache(self, training_data.dataset, test_data.dataset) if getattr(self, "feat_analysis", False) else None
        if getattr(self, "hw2", None) and self.hw2["synth"] == "srs":  # [E1]
            synth.srs_prepare(self, training_data)
        for i_mepoch in range(self.meta_epochs):
            
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)

            start = time.perf_counter()
            
            self._train_discriminator(training_data)
            
            torch.cuda.synchronize(self.device)

            train_time = time.perf_counter() - start
            peak_vram = (torch.cuda.max_memory_allocated(self.device) / 1024**2)
            
            total_train_time += train_time
            max_train_vram = max(max_train_vram, peak_vram)

            # torch.cuda.empty_cache()
            synth.ema_swap(self, True)  # [CL1] evaluate / checkpoint the EMA weights (no-op unless ema_halflife > 0)
            scores, segmentations, features, labels_gt, masks_gt = self.predict(test_data)
            auroc, full_pixel_auroc, pixel_ap, pro = self._evaluate(test_data, scores, segmentations, features, labels_gt, masks_gt)
            self.logger.logger.add_scalar("i-auroc", auroc, i_mepoch)
            self.logger.logger.add_scalar("p-auroc", full_pixel_auroc, i_mepoch)
            self.logger.logger.add_scalar("pro", pro, i_mepoch)
            self.logger.logger.add_scalar("pixel-ap", pixel_ap, i_mepoch)
            
            self.logger.logger.add_scalar("train/time_sec", train_time, i_mepoch)
            self.logger.logger.add_scalar("train/peak_vram_mib", peak_vram, i_mepoch)

            # [HW2] collapse = I-AUROC more than 5%p below the best of the previous epochs
            collapse = max_auroc is not None and auroc < max_auroc - 0.05
            fa = analysis.feature_epoch(self, fa_cache, i_mepoch) if fa_cache is not None else None

            history.append({
                "meta_epoch": i_mepoch + 1,
                "i_auroc": float(auroc),
                "p_auroc": float(full_pixel_auroc),
                "pixel_ap": float(pixel_ap),
                "pro": float(pro),
                "train_time_sec": float(train_time),
                "peak_train_vram_mib": float(peak_vram),
                "collapse": bool(collapse),  # [HW2]
                "feature_analysis": fa,  # [HW2]
                "train_stats": synth.epoch_stats(self),  # [HW2]
            })
            
            with open(os.path.join(self.ckpt_dir, "training_stats.json"), "w") as f:
                json.dump({
                    "total_train_time_sec": total_train_time,
                    "max_train_vram_mib": max_train_vram,
                    "history": history
                }, f, indent=2)
            
            if best_record is None:
                best_record = [auroc, full_pixel_auroc, pro, pixel_ap]
                update_state_dict(state_dict)
                # state_dict = OrderedDict({k:v.detach().cpu() for k, v in self.state_dict().items()})
            else:
                if auroc > best_record[0]:
                    best_record = [auroc, full_pixel_auroc, pro, pixel_ap]
                    update_state_dict(state_dict)
                    # state_dict = OrderedDict({k:v.detach().cpu() for k, v in self.state_dict().items()})
                elif auroc == best_record[0] and full_pixel_auroc > best_record[1]:
                    best_record[1] = full_pixel_auroc
                    best_record[2] = pro 
                    best_record[3] = pixel_ap
                    update_state_dict(state_dict)
                    # state_dict = OrderedDict({k:v.detach().cpu() for k, v in self.state_dict().items()})
            
            mepoch = i_mepoch + 1
            if mepoch % 10 == 0 or mepoch == 1:  # [HW2] + epoch 1
                save_checkpoint(f"meta_epoch_{mepoch:03d}.pth")
            if mepoch == self.meta_epochs:
                save_checkpoint("last.pth")

            # [HW2] keep the collapsed epoch and the epoch right before it
            if collapse:
                save_checkpoint(f"collapse_epoch_{mepoch:03d}.pth")
                torch.save(prev_state, os.path.join(self.ckpt_dir, f"collapse_epoch_{mepoch:03d}_prev.pth"))
            prev_state = {"discriminator": OrderedDict({k: v.detach().cpu().clone() for k, v in self.discriminator.state_dict().items()})}
            if self.pre_proj > 0:
                prev_state["pre_projection"] = OrderedDict({k: v.detach().cpu().clone() for k, v in self.pre_projection.state_dict().items()})
            max_auroc = auroc if max_auroc is None else max(max_auroc, auroc)
            synth.ema_swap(self, False)  # [CL1] back to the live weights for the next meta-epoch

            print(f"----- {i_mepoch}th meta epoch -----\n"
                  f"  I-AUROC:{round(auroc, 4)}(MAX:{round(best_record[0], 4)})\n"
                  f"  P-AUROC:{round(full_pixel_auroc, 4)}(MAX:{round(best_record[1], 4)}\n"
                  f"  PRO-AUROC:{round(pro, 4)}(MAX:{round(best_record[2], 4)})\n"
                  f"  Pixel-AP:{round(pixel_ap, 4)}(MAX:{round(best_record[3], 4)})\n")
        
        torch.save(state_dict, os.path.join(self.ckpt_dir, "best.pth"))
        
        return best_record
            

    def _train_discriminator(self, input_data):
        """Computes and sets the support features for SPADE."""
        _ = self.forward_modules.eval()
        
        if self.pre_proj > 0:
            self.pre_projection.train()
        self.discriminator.train()
        # self.feature_enc.eval()
        # self.feature_dec.eval()
        i_iter = 0
        hw2 = getattr(self, "hw2", None)  # [HW2]
        srs = bool(hw2 and hw2["synth"] == "srs")  # [E1]
        LOGGER.info(f"Training discriminator...")
        with tqdm.tqdm(total=self.gan_epochs) as pbar:
            for i_epoch in range(self.gan_epochs):
                all_loss = []
                all_p_true = []
                all_p_fake = []
                all_p_interp = []
                embeddings_list = []
                for data_item in input_data:
                    self.dsc_opt.zero_grad()
                    if self.pre_proj > 0:
                        self.proj_opt.zero_grad()
                    # self.dec_opt.zero_grad()

                    i_iter += 1
                    img = data_item["image"]
                    img = img.to(torch.float).to(self.device)
                    if hw2 and (hw2.get("dual_scale_gd") or hw2.get("spatial_conv_gd")):  # [GM1/GM2] own step, see synth.gm_step
                        loss, true_loss, fake_loss, true_feats, fake_feats = synth.gm_step(self, data_item, img)
                        p_true, p_fake = (true_loss.detach() == 0).float().mean(), (fake_loss.detach() == 0).float().mean()
                    else:
                        if self.pre_proj > 0:
                            o = self._embed(img, evaluation=False)[0]  # [E1] backbone feature
                            true_feats = self.pre_projection(o)
                        else:
                            true_feats = self._embed(img, evaluation=False)[0]

                        if srs:  # [E1]
                            ids = synth.image_ids(self, data_item, true_feats.shape[0] // len(img))
                            probe_fn = synth.srs_pair_probes if hw2["dsc_loss"] == "ordinal" else synth.srs_probes  # [E2]
                            fake_feats, fake_sel, _ = probe_fn(self, o, ids, true_feats)
                        else:
                            noise_idxs = torch.randint(0, self.mix_noise, torch.Size([true_feats.shape[0]]))
                            noise_one_hot = torch.nn.functional.one_hot(noise_idxs, num_classes=self.mix_noise).to(self.device) # (N, K)
                            noise = torch.stack([
                                torch.normal(0, self.noise_std * 1.1**(k), true_feats.shape)
                                for k in range(self.mix_noise)], dim=1).to(self.device) # (N, K, C)
                            noise = (noise * noise_one_hot.unsqueeze(-1)).sum(1)
                            fake_feats = true_feats + noise
                        if hw2 and hw2["synth"] in ("gas", "matched"):  # [HW2]
                            fake_feats = synth.gas(self, true_feats, noise, matched=hw2["synth"] == "matched")

                        scores = self.discriminator(torch.cat([true_feats, fake_feats]))
                        true_scores = scores[:len(true_feats)]
                        fake_scores = scores[len(fake_feats):]
                    
                        th = self.dsc_margin
                        p_true = (true_scores.detach() >= th).sum() / len(true_scores)
                        p_fake = (fake_scores.detach() < -th).sum() / len(fake_scores)
                        true_loss = torch.clip(-true_scores + th, min=0)
                        fake_loss = torch.clip(fake_scores + th, min=0)

                        self.logger.logger.add_scalar(f"p_true", p_true, self.logger.g_iter)
                        self.logger.logger.add_scalar(f"p_fake", p_fake, self.logger.g_iter)

                        if srs:  # [E1] fake hinge only on accepted SRS probes + isotropic probes
                            fake_loss = fake_loss[fake_sel]
                            loss = true_loss.mean() + fake_loss.sum() / max(fake_loss.numel(), 1)
                        else:
                            loss = true_loss.mean() + fake_loss.mean()
                        if hw2 and hw2["dsc_loss"] == "bce":  # [HW2]
                            loss = synth.bce_loss(true_scores, fake_scores)
                        if hw2 and hw2["dsc_loss"] == "ordinal":  # [E2] SimpleNet hinges + within-source severity order
                            loss = loss + synth.order_loss(self, fake_scores)
                        if hw2 and hw2["dsc_loss"] == "graded":  # [E2] hinge on normals, graded severity on fakes
                            loss = synth.graded_loss(self, true_scores, fake_scores, fake_sel)
                        if hw2 and hw2["dsc_loss"] == "teacher":  # [E1]
                            loss = synth.teacher_loss(self, true_scores, fake_scores, true_feats, fake_feats, ids, fake_sel)
                    self.logger.logger.add_scalar("loss", loss, self.logger.g_iter)
                    self.logger.step()

                    loss.backward()
                    snapshot = synth.before_step(self) if hw2 and hw2["train_stats"] else None  # [HW2]
                    if self.pre_proj > 0:
                        self.proj_opt.step()
                    if self.train_backbone:
                        self.backbone_opt.step()
                    self.dsc_opt.step()
                    if hw2:
                        synth.ema_update(self, len(input_data) * self.gan_epochs)  # [CL1] no-op unless ema_halflife > 0
                    if snapshot is not None:  # [HW2]
                        synth.after_step(self, snapshot, true_loss, fake_loss, true_feats, fake_feats)

                    loss = loss.detach().cpu() 
                    all_loss.append(loss.item())
                    all_p_true.append(p_true.cpu().item())
                    all_p_fake.append(p_fake.cpu().item())
                
                if len(embeddings_list) > 0:
                    self.auto_noise[1] = torch.cat(embeddings_list).std(0).mean(-1)
                
                if self.cos_lr:
                    self.dsc_schl.step()
                
                all_loss = sum(all_loss) / len(input_data)
                all_p_true = sum(all_p_true) / len(input_data)
                all_p_fake = sum(all_p_fake) / len(input_data)
                cur_lr = self.dsc_opt.state_dict()['param_groups'][0]['lr']
                pbar_str = f"epoch:{i_epoch} loss:{round(all_loss, 5)} "
                pbar_str += f"lr:{round(cur_lr, 6)}"
                pbar_str += f" p_true:{round(all_p_true, 3)} p_fake:{round(all_p_fake, 3)}"
                if len(all_p_interp) > 0:
                    pbar_str += f" p_interp:{round(sum(all_p_interp) / len(input_data), 3)}"
                pbar.set_description_str(pbar_str)
                pbar.update(1)


    def predict(self, data, prefix=""):
        if isinstance(data, torch.utils.data.DataLoader):
            return self._predict_dataloader(data, prefix)
        return self._predict(data)

    def _predict_dataloader(self, dataloader, prefix):
        """This function provides anomaly scores/maps for full dataloaders."""
        _ = self.forward_modules.eval()


        img_paths = []
        scores = []
        masks = []
        features = []
        labels_gt = []
        masks_gt = []
        from sklearn.manifold import TSNE

        with tqdm.tqdm(dataloader, desc="Inferring...", leave=False) as data_iterator:
            for data in data_iterator:
                if isinstance(data, dict):
                    labels_gt.extend(data["is_anomaly"].numpy().tolist())
                    if data.get("mask", None) is not None:
                        masks_gt.extend(data["mask"].numpy().tolist())
                    image = data["image"]
                    img_paths.extend(data['image_path'])
                _scores, _masks, _feats = self._predict(image)
                for score, mask, feat, is_anomaly in zip(_scores, _masks, _feats, data["is_anomaly"].numpy().tolist()):
                    scores.append(score)
                    masks.append(mask)

        return scores, masks, features, labels_gt, masks_gt

    def _predict(self, images):
        """Infer score and mask for a batch of images."""
        images = images.to(torch.float).to(self.device)
        _ = self.forward_modules.eval()

        batchsize = images.shape[0]
        if self.pre_proj > 0:
            self.pre_projection.eval()
        self.discriminator.eval()
        hw = getattr(self, "hw2", None) or {}
        if hw.get("dual_scale_gd"):  # [GM1] S = softplus(s2, 2) + softplus(up(s3), 2), s = -D (anomaly score), on the layer2 grid
            with torch.no_grad():
                f = self._embed_dual(images, evaluation=True)
                (H, W), (h3, w3) = f["grid2"], f["grid3"]
                f2 = self.pre_projection["2"](f["2"])
                s2 = -self.discriminator["2"](f2).reshape(batchsize, 1, H, W)
                s3 = -self.discriminator["3"](self.pre_projection["3"](f["3"])).reshape(batchsize, 1, h3, w3)
                s3 = F.interpolate(s3, size=(H, W), mode="bilinear", align_corners=False)
                S = F.softplus(s2, beta=2.0) + F.softplus(s3, beta=2.0)
                image_scores = S.reshape(batchsize, -1).max(1).values.cpu().numpy()
                masks, features = self.anomaly_segmentor.convert_to_segmentation(S.reshape(batchsize, H, W).cpu().numpy(), f2.reshape(batchsize, H, W, -1))
            return list(image_scores), list(masks), list(features)
        with torch.no_grad():
            features, patch_shapes = self._embed(images,
                                                 provide_patch_shapes=True, 
                                                 evaluation=True)
            if hw.get("spatial_conv_gd"):  # [GM2] D needs the patch grid
                self.discriminator.grid = tuple(patch_shapes[0])
            if self.pre_proj > 0:
                features = self.pre_projection(features)

            # features = features.cpu().numpy()
            # features = np.ascontiguousarray(features.cpu().numpy())
            patch_scores = image_scores = -self.discriminator(features)
            patch_scores = patch_scores.cpu().numpy()
            image_scores = image_scores.cpu().numpy()

            image_scores = self.patch_maker.unpatch_scores(
                image_scores, batchsize=batchsize
            )
            image_scores = image_scores.reshape(*image_scores.shape[:2], -1)
            image_scores = self.patch_maker.score(image_scores)

            patch_scores = self.patch_maker.unpatch_scores(
                patch_scores, batchsize=batchsize
            )
            scales = patch_shapes[0]
            patch_scores = patch_scores.reshape(batchsize, scales[0], scales[1])
            features = features.reshape(batchsize, scales[0], scales[1], -1)
            masks, features = self.anomaly_segmentor.convert_to_segmentation(patch_scores, features)

        return list(image_scores), list(masks), list(features)

    @staticmethod
    def _params_file(filepath, prepend=""):
        return os.path.join(filepath, prepend + "params.pkl")

    def save_to_path(self, save_path: str, prepend: str = ""):
        LOGGER.info("Saving data.")
        self.anomaly_scorer.save(
            save_path, save_features_separately=False, prepend=prepend
        )
        params = {
            "backbone.name": self.backbone.name,
            "layers_to_extract_from": self.layers_to_extract_from,
            "input_shape": self.input_shape,
            "pretrain_embed_dimension": self.forward_modules[
                "preprocessing"
            ].output_dim,
            "target_embed_dimension": self.forward_modules[
                "preadapt_aggregator"
            ].target_dim,
            "patchsize": self.patch_maker.patchsize,
            "patchstride": self.patch_maker.stride,
            "anomaly_scorer_num_nn": self.anomaly_scorer.n_nearest_neighbours,
        }
        with open(self._params_file(save_path, prepend), "wb") as save_file:
            pickle.dump(params, save_file, pickle.HIGHEST_PROTOCOL)

    def save_segmentation_images(self, data, segmentations, scores):
        image_paths = [
            x[2] for x in data.dataset.data_to_iterate
        ]
        mask_paths = [
            x[3] for x in data.dataset.data_to_iterate
        ]

        def image_transform(image):
            in_std = np.array(
                data.dataset.transform_std
            ).reshape(-1, 1, 1)
            in_mean = np.array(
                data.dataset.transform_mean
            ).reshape(-1, 1, 1)
            image = data.dataset.transform_img(image)
            return np.clip(
                (image.numpy() * in_std + in_mean) * 255, 0, 255
            ).astype(np.uint8)

        def mask_transform(mask):
            return data.dataset.transform_mask(mask).numpy()

        plot_segmentation_images(
            './output',
            image_paths,
            segmentations,
            scores,
            mask_paths,
            image_transform=image_transform,
            mask_transform=mask_transform,
        )

# Image handling classes.
class PatchMaker:
    def __init__(self, patchsize, top_k=0, stride=None):
        self.patchsize = patchsize
        self.stride = stride
        self.top_k = top_k

    def patchify(self, features, return_spatial_info=False):
        """Convert a tensor into a tensor of respective patches.
        Args:
            x: [torch.Tensor, bs x c x w x h]
        Returns:
            x: [torch.Tensor, bs * w//stride * h//stride, c, patchsize,
            patchsize]
        """
        padding = int((self.patchsize - 1) / 2)
        unfolder = torch.nn.Unfold(
            kernel_size=self.patchsize, stride=self.stride, padding=padding, dilation=1
        )
        unfolded_features = unfolder(features)
        number_of_total_patches = []
        for s in features.shape[-2:]:
            n_patches = (
                s + 2 * padding - 1 * (self.patchsize - 1) - 1
            ) / self.stride + 1
            number_of_total_patches.append(int(n_patches))
        unfolded_features = unfolded_features.reshape(
            *features.shape[:2], self.patchsize, self.patchsize, -1
        )
        unfolded_features = unfolded_features.permute(0, 4, 1, 2, 3)

        if return_spatial_info:
            return unfolded_features, number_of_total_patches
        return unfolded_features

    def unpatch_scores(self, x, batchsize):
        return x.reshape(batchsize, -1, *x.shape[1:])

    def score(self, x):
        was_numpy = False
        if isinstance(x, np.ndarray):
            was_numpy = True
            x = torch.from_numpy(x)
        while x.ndim > 2:
            x = torch.max(x, dim=-1).values
        if x.ndim == 2:
            if self.top_k > 1:
                x = torch.topk(x, self.top_k, dim=1).values.mean(1)
            else:
                x = torch.max(x, dim=1).values
        if was_numpy:
            return x.numpy()
        return x


# --- NIGHT_CACHE hook (appended by install_cache.py): off unless NIGHT_CACHE=1 ---
import os as _nc_os
if _nc_os.environ.get("NIGHT_CACHE") == "1":
    import sys as _nc_sys
    import cache_train as _nc
    _nc.install(_nc_sys.modules[__name__], synth)
