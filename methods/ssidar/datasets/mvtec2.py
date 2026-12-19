"""[HW2] MVTec AD 2 loader. Same interface as datasets/mvtec.py (MVTecDataset).

Differences from MVTec AD:
  - splits: train/good, validation/good, test_public/{good,bad} (test_private* have no GT, unused)
  - masks:  <class>/test_public/ground_truth/bad/<name>_mask.png
  - the whole image is resized to imagesize x imagesize (no center crop), because
    AD 2 defects can lie near the border. `resize` is ignored.
  - the resized mask is binarized with > 0 (any overlap = defect). AD 2 defects are tiny
    (can: 0.007% of the image), so the MVTec rule (bilinear + astype(int), i.e. == 1)
    would erase them: e.g. can keeps 0 / 90 defect masks, fabric 36 / 90.
"""
import os

from torchvision import transforms

from datasets.mvtec import IMAGENET_MEAN, IMAGENET_STD, DatasetSplit, MVTecDataset

_CLASSNAMES = ["can", "fabric", "fruit_jelly", "rice", "sheet_metal", "vial", "wallplugs", "walnuts"]

_FOLDERS = {DatasetSplit.TRAIN: "train", DatasetSplit.VAL: "validation", DatasetSplit.TEST: "test_public"}


def binarize(mask):
    return (mask > 0).float()


class MVTec2Dataset(MVTecDataset):
    def __init__(self, source, classname, resize=256, imagesize=256, **kwargs):
        super().__init__(source, classname, resize=resize, imagesize=imagesize, **kwargs)
        size = (imagesize, imagesize)
        self.transform_img = transforms.Compose([
            transforms.Resize(size),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])
        self.transform_mask = transforms.Compose([transforms.Resize(size), transforms.ToTensor(), binarize])

    def get_image_data(self):
        classnames = [c for c in self.classnames_to_use if c in _CLASSNAMES] or _CLASSNAMES
        imgpaths_per_class, data_to_iterate = {}, []
        for classname in sorted(classnames):
            root = os.path.join(self.source, classname, _FOLDERS[self.split])
            imgpaths_per_class[classname] = {}
            for anomaly in sorted(os.listdir(root)):
                if anomaly == "ground_truth":
                    continue
                paths = [os.path.join(root, anomaly, f) for f in sorted(os.listdir(os.path.join(root, anomaly)))]
                imgpaths_per_class[classname][anomaly] = paths
                for p in paths:
                    mask = None
                    if self.split == DatasetSplit.TEST and anomaly != "good":
                        name = os.path.splitext(os.path.basename(p))[0]
                        mask = os.path.join(root, "ground_truth", anomaly, f"{name}_mask.png")
                    data_to_iterate.append([classname, anomaly, p, mask])
        return imgpaths_per_class, data_to_iterate
