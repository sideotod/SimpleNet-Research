# ------------------------------------------------------------------
# SimpleNet: A Simple Network for Image Anomaly Detection and Localization (https://openaccess.thecvf.com/content/CVPR2023/papers/Liu_SimpleNet_A_Simple_Network_for_Image_Anomaly_Detection_and_Localization_CVPR_2023_paper.pdf)
# Github source: https://github.com/DonaldRR/SimpleNet
# Licensed under the MIT License [see LICENSE for details]
# The script is based on the code of PatchCore (https://github.com/amazon-science/patchcore-inspection)
# ------------------------------------------------------------------

import json
import logging
import os
import sys

import click
import numpy as np
import torch

sys.path.append("src")
import backbones
import common
import metrics
import simplenet 
import synth  # [HW2]
import utils

LOGGER = logging.getLogger(__name__)

_DATASETS = {
    "mvtec": ["datasets.mvtec", "MVTecDataset"],
    "mvtec2": ["datasets.mvtec2", "MVTec2Dataset"],  # [HW2] MVTec AD 2
}


@click.group(chain=True)
@click.option("--results_path", type=str)
@click.option("--gpu", type=int, default=[0], multiple=True, show_default=True)
@click.option("--seed", type=int, default=0, show_default=True)
@click.option("--log_group", type=str, default="group")
@click.option("--log_project", type=str, default="project")
@click.option("--run_name", type=str, default="test")
@click.option("--test", is_flag=True)
@click.option("--save_segmentation_images", is_flag=True, default=False, show_default=True)
@click.option("--feat_analysis", is_flag=True)  # [HW2] per-epoch feature analysis (analysis.py)
# [HW2] ablation options (synth.py)
@click.option("--synth_mode", type=click.Choice(["gauss", "gas", "matched", "srs"]), default="gauss", show_default=True)
@click.option("--dsc_loss", type=click.Choice(["l1", "bce", "teacher", "graded", "ordinal"]), default="l1", show_default=True)
@click.option("--gas_steps", type=int, default=20, show_default=True)
@click.option("--gas_eta", type=float, default=0.001, show_default=True)
@click.option("--gas_r1", type=float, default=0.5, show_default=True)
@click.option("--weight_decay", type=float, default=None)
@click.option("--srs_iso_frac", type=float, default=None)  # [E1] SRS isotropic share (default 0.2)
@click.option("--graded_target", type=click.Choice(["amp", "dist", "excess", "shuf", "dense", "logdist"]), default="excess")  # [E2]; shuf = [E3] control
@click.option("--srs_kmin", type=float, default=None)  # [E2] source-inclusive yardstick: multipliers >= kmin
@click.option("--graded_grad", type=float, default=0.0)  # [E5] Sobolev weight on accepted fakes (graded loss)
@click.option("--graded_grad_mode", type=click.Choice(["sobolev", "radial", "tangential", "norm", "ray"]), default="sobolev")  # [E6]
@click.option("--graded_gate_q", type=float, default=None)  # [E8a] reliability gate quantile
@click.option("--graded_dir", type=click.Choice(["knn", "chart"]), default="knn")  # [E8b]
@click.option("--graded_normal_tan", type=float, default=0.0)  # [E8c] normal-tangent invariance weight
@click.option("--graded_normal_dir", type=click.Choice(["chart", "ray", "iso", "pair", "decor"]), default="chart")  # [E9] direction of the normal-side term
@click.option("--train_stats", is_flag=True)
@click.option("--srs_blockmix", type=click.FloatRange(0, 1), default=0.0)  # [CX1]
@click.option("--layer_lio_norm", is_flag=True)  # [GM3]
@click.option("--dual_scale_gd", is_flag=True)  # [GM1]
@click.option("--spatial_conv_gd", is_flag=True)  # [GM2]
@click.option("--ring_leak", type=float, default=0.0)  # [CL3]
@click.option("--proto_dsc", type=click.IntRange(0, None), default=0)  # [GM4] learnable radial centres in D; 0 = off
@click.option("--hard_normal_ohem", type=click.FloatRange(0, None), default=0.0)  # [GM6] weight of the top-5% normal hinge term; 0 = off
@click.option("--train_folded_head", is_flag=True, default=False)  # [CX4] compose the adapter into D's first Linear once; adapter fixed at identity
@click.option("--quad_dsc", type=click.IntRange(0, None), default=0)  # [GM7] rank of the zero-init pseudo-Huber quadratic branch in D; 0 = off
@click.option("--srs_bank_per_image", type=click.IntRange(0, None), default=0)  # [CX3] >0: SRS bank patches per training image; 0 keeps 64
@click.option("--dsc_layers_override", type=click.IntRange(0, None), default=0)  # [GM5] >0 replaces the net command's --dsc_layers (run_q.sh passes request flags before "net")
@click.option("--ema_halflife", type=float, default=0.0)  # [CL1] weight-EMA half-life (meta-epochs) for evaluation; 0 = off
def main(**kwargs):
    pass


@main.result_callback()
def run(
    methods,
    results_path,
    gpu,
    seed,
    log_group,
    log_project,
    run_name,
    test,
    save_segmentation_images,
    feat_analysis,  # [HW2]
    synth_mode, dsc_loss, gas_steps, gas_eta, gas_r1, weight_decay, srs_iso_frac, graded_target, srs_kmin, graded_grad, graded_grad_mode, graded_gate_q, graded_dir, graded_normal_tan, graded_normal_dir, train_stats, ema_halflife, srs_blockmix, layer_lio_norm, dual_scale_gd, spatial_conv_gd, ring_leak, proto_dsc, dsc_layers_override, srs_bank_per_image, hard_normal_ohem, quad_dsc, train_folded_head,  # [HW2]
):
    methods = {key: item for (key, item) in methods}

    run_save_path = utils.create_storage_folder(
        results_path, log_project, log_group, run_name, mode="overwrite"
    )

    pid = os.getpid()
    list_of_dataloaders = methods["get_dataloaders"](seed)

    device = utils.set_torch_device(gpu)

    result_collect = []
    for dataloader_count, dataloaders in enumerate(list_of_dataloaders):
        LOGGER.info(
            "Evaluating dataset [{}] ({}/{})...".format(
                dataloaders["training"].name,
                dataloader_count + 1,
                len(list_of_dataloaders),
            )
        )

        utils.fix_seeds(seed, device)

        dataset_name = dataloaders["training"].name

        imagesize = dataloaders["training"].dataset.imagesize
        simplenet_list = methods["get_simplenet"](imagesize, device, dsc_layers_override)

        models_dir = os.path.join(run_save_path, "models")
        os.makedirs(models_dir, exist_ok=True)
        for i, SimpleNet in enumerate(simplenet_list):
            # torch.cuda.empty_cache()
            if SimpleNet.backbone.seed is not None:
                utils.fix_seeds(SimpleNet.backbone.seed, device)
            LOGGER.info(
                "Training models ({}/{})".format(i + 1, len(simplenet_list))
            )
            # torch.cuda.empty_cache()

            SimpleNet.set_model_dir(os.path.join(models_dir, f"{i}"), dataset_name)
            SimpleNet.feat_analysis = feat_analysis  # [HW2]
            synth.setup(SimpleNet, synth=synth_mode, dsc_loss=dsc_loss, gas_steps=gas_steps,  # [HW2]
                        gas_eta=gas_eta, gas_r1=gas_r1, weight_decay=weight_decay, srs_iso_frac=srs_iso_frac, graded_target=graded_target, srs_kmin=srs_kmin, graded_grad=graded_grad, graded_grad_mode=graded_grad_mode, graded_gate_q=graded_gate_q, graded_dir=graded_dir, graded_normal_tan=graded_normal_tan, graded_normal_dir=graded_normal_dir, train_stats=train_stats, ema_halflife=ema_halflife, srs_blockmix=srs_blockmix, layer_lio_norm=layer_lio_norm, dual_scale_gd=dual_scale_gd, spatial_conv_gd=spatial_conv_gd, ring_leak=ring_leak, proto_dsc=proto_dsc, dsc_layers_override=dsc_layers_override, srs_bank_per_image=srs_bank_per_image, hard_normal_ohem=hard_normal_ohem, quad_dsc=quad_dsc, train_folded_head=train_folded_head)
            if not test:
                i_auroc, p_auroc, pro_auroc, pixel_ap = SimpleNet.train(dataloaders["training"], dataloaders["testing"])
            else:
                # BUG: the following line is not using. Set test with True by default.
                # i_auroc, p_auroc, pro_auroc =  SimpleNet.test(dataloaders["training"], dataloaders["testing"], save_segmentation_images)
                print("Warning: Pls set test with true by default")

            # Last meta epoch metrics (written every epoch by SimpleNet.train)
            last = {}
            stats_path = os.path.join(SimpleNet.ckpt_dir, "training_stats.json")
            if os.path.exists(stats_path):
                with open(stats_path) as f:
                    last = json.load(f)["history"][-1]

            result_collect.append(
                {
                    "dataset_name": dataset_name,
                    "instance_auroc": i_auroc, # auroc,
                    "full_pixel_auroc": p_auroc, # full_pixel_auroc,
                    "anomaly_pixel_auroc": pro_auroc,
                    "pixel_ap": pixel_ap,
                    "last_instance_auroc": last.get("i_auroc", float("nan")),
                    "last_full_pixel_auroc": last.get("p_auroc", float("nan")),
                    "last_anomaly_pixel_auroc": last.get("pro", float("nan")),
                    "last_pixel_ap": last.get("pixel_ap", float("nan")),
                }
            )

            for key, item in result_collect[-1].items():
                if key != "dataset_name":
                    LOGGER.info("{0}: {1:3.3f}".format(key, item))

            # Per-class result: <ckpt_dir>/results.csv
            utils.compute_and_store_final_results(
                SimpleNet.ckpt_dir,
                [list(result_collect[-1].values())[1:]],
                column_names=list(result_collect[-1].keys())[1:],
                row_names=[dataset_name],
            )

        # Store all results and mean scores to a csv-file.
        # Updated after every class so finished classes are kept even if a later one fails.
        result_metric_names = list(result_collect[-1].keys())[1:]
        result_dataset_names = [results["dataset_name"] for results in result_collect]
        result_scores = [list(results.values())[1:] for results in result_collect]
        utils.compute_and_store_final_results(
            run_save_path,
            result_scores,
            column_names=result_metric_names,
            row_names=result_dataset_names,
        )

        LOGGER.info("\n\n-----\n")


@main.command("net")
@click.option("--backbone_names", "-b", type=str, multiple=True, default=[])
@click.option("--layers_to_extract_from", "-le", type=str, multiple=True, default=[])
@click.option("--pretrain_embed_dimension", type=int, default=1024)
@click.option("--target_embed_dimension", type=int, default=1024)
@click.option("--patchsize", type=int, default=3)
@click.option("--embedding_size", type=int, default=1024)
@click.option("--meta_epochs", type=int, default=1)
@click.option("--aed_meta_epochs", type=int, default=1)
@click.option("--gan_epochs", type=int, default=1)
@click.option("--dsc_layers", type=int, default=2)
@click.option("--dsc_hidden", type=int, default=None)
@click.option("--noise_std", type=float, default=0.05)
@click.option("--dsc_margin", type=float, default=0.8)
@click.option("--dsc_lr", type=float, default=0.0002)
@click.option("--auto_noise", type=float, default=0)
@click.option("--train_backbone", is_flag=True)
@click.option("--cos_lr", is_flag=True)
@click.option("--pre_proj", type=int, default=0)
@click.option("--proj_layer_type", type=int, default=0)
@click.option("--mix_noise", type=int, default=1)
def net(
    backbone_names,
    layers_to_extract_from,
    pretrain_embed_dimension,
    target_embed_dimension,
    patchsize,
    embedding_size,
    meta_epochs,
    aed_meta_epochs,
    gan_epochs,
    noise_std,
    dsc_layers, 
    dsc_hidden,
    dsc_margin,
    dsc_lr,
    auto_noise,
    train_backbone,
    cos_lr,
    pre_proj,
    proj_layer_type,
    mix_noise,
):
    backbone_names = list(backbone_names)
    if len(backbone_names) > 1:
        layers_to_extract_from_coll = [[] for _ in range(len(backbone_names))]
        for layer in layers_to_extract_from:
            idx = int(layer.split(".")[0])
            layer = ".".join(layer.split(".")[1:])
            layers_to_extract_from_coll[idx].append(layer)
    else:
        layers_to_extract_from_coll = [layers_to_extract_from]

    def get_simplenet(input_shape, device, dsc_layers_override=0):
        simplenets = []
        for backbone_name, layers_to_extract_from in zip(
            backbone_names, layers_to_extract_from_coll
        ):
            backbone_seed = None
            if ".seed-" in backbone_name:
                backbone_name, backbone_seed = backbone_name.split(".seed-")[0], int(
                    backbone_name.split("-")[-1]
                )
            backbone = backbones.load(backbone_name)
            backbone.name, backbone.seed = backbone_name, backbone_seed

            simplenet_inst = simplenet.SimpleNet(device)
            simplenet_inst.load(
                backbone=backbone,
                layers_to_extract_from=layers_to_extract_from,
                device=device,
                input_shape=input_shape,
                pretrain_embed_dimension=pretrain_embed_dimension,
                target_embed_dimension=target_embed_dimension,
                patchsize=patchsize,
                embedding_size=embedding_size,
                meta_epochs=meta_epochs,
                aed_meta_epochs=aed_meta_epochs,
                gan_epochs=gan_epochs,
                noise_std=noise_std,
                dsc_layers=dsc_layers_override or dsc_layers,  # [GM5]
                dsc_hidden=dsc_hidden,
                dsc_margin=dsc_margin,
                dsc_lr=dsc_lr,
                auto_noise=auto_noise,
                train_backbone=train_backbone,
                cos_lr=cos_lr,
                pre_proj=pre_proj,
                proj_layer_type=proj_layer_type,
                mix_noise=mix_noise,
            )
            simplenets.append(simplenet_inst)
        return simplenets

    return ("get_simplenet", get_simplenet)


@main.command("dataset")
@click.argument("name", type=str)
@click.argument("data_path", type=click.Path(exists=True, file_okay=False))
@click.option("--subdatasets", "-d", multiple=True, type=str, required=True)
@click.option("--train_val_split", type=float, default=1, show_default=True)
@click.option("--batch_size", default=2, type=int, show_default=True)
@click.option("--num_workers", default=2, type=int, show_default=True)
@click.option("--resize", default=256, type=int, show_default=True)
@click.option("--imagesize", default=224, type=int, show_default=True)
@click.option("--rotate_degrees", default=0, type=int)
@click.option("--translate", default=0, type=float)
@click.option("--scale", default=0.0, type=float)
@click.option("--brightness", default=0.0, type=float)
@click.option("--contrast", default=0.0, type=float)
@click.option("--saturation", default=0.0, type=float)
@click.option("--gray", default=0.0, type=float)
@click.option("--hflip", default=0.0, type=float)
@click.option("--vflip", default=0.0, type=float)
@click.option("--augment", is_flag=True)
def dataset(
    name,
    data_path,
    subdatasets,
    train_val_split,
    batch_size,
    resize,
    imagesize,
    num_workers,
    rotate_degrees,
    translate,
    scale,
    brightness,
    contrast,
    saturation,
    gray,
    hflip,
    vflip,
    augment,
):
    dataset_info = _DATASETS[name]
    dataset_library = __import__(dataset_info[0], fromlist=[dataset_info[1]])

    def get_dataloaders(seed):
        dataloaders = []
        for subdataset in subdatasets:
            train_dataset = dataset_library.__dict__[dataset_info[1]](
                data_path,
                classname=subdataset,
                resize=resize,
                train_val_split=train_val_split,
                imagesize=imagesize,
                split=dataset_library.DatasetSplit.TRAIN,
                seed=seed,
                rotate_degrees=rotate_degrees,
                translate=translate,
                brightness_factor=brightness,
                contrast_factor=contrast,
                saturation_factor=saturation,
                gray_p=gray,
                h_flip_p=hflip,
                v_flip_p=vflip,
                scale=scale,
                augment=augment,
            )

            test_dataset = dataset_library.__dict__[dataset_info[1]](
                data_path,
                classname=subdataset,
                resize=resize,
                imagesize=imagesize,
                split=dataset_library.DatasetSplit.TEST,
                seed=seed,
            )
            
            LOGGER.info(f"Dataset: train={len(train_dataset)} test={len(test_dataset)}")

            train_dataloader = torch.utils.data.DataLoader(
                train_dataset,
                batch_size=batch_size,
                shuffle=True,
                num_workers=num_workers,
                prefetch_factor=2,
                pin_memory=True,
            )

            test_dataloader = torch.utils.data.DataLoader(
                test_dataset,
                batch_size=batch_size,
                shuffle=False,
                num_workers=num_workers,
                prefetch_factor=2,
                pin_memory=True,
            )

            train_dataloader.name = name
            if subdataset is not None:
                train_dataloader.name += "_" + subdataset

            if train_val_split < 1:
                val_dataset = dataset_library.__dict__[dataset_info[1]](
                    data_path,
                    classname=subdataset,
                    resize=resize,
                    train_val_split=train_val_split,
                    imagesize=imagesize,
                    split=dataset_library.DatasetSplit.VAL,
                    seed=seed,
                )

                val_dataloader = torch.utils.data.DataLoader(
                    val_dataset,
                    batch_size=batch_size,
                    shuffle=False,
                    num_workers=num_workers,
                    prefetch_factor=4,
                    pin_memory=True,
                )
            else:
                val_dataloader = None
            dataloader_dict = {
                "training": train_dataloader,
                "validation": val_dataloader,
                "testing": test_dataloader,
            }

            dataloaders.append(dataloader_dict)
        return dataloaders

    return ("get_dataloaders", get_dataloaders)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    LOGGER.info("Command line arguments: {}".format(" ".join(sys.argv)))
    main()
