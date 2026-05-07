import random
from typing import Optional, Sequence, Tuple

import torch
from PIL import Image
from torchvision.transforms import functional as TF
from torchvision.transforms.functional import InterpolationMode

class Compose:
    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, image, mask):
        for t in self.transforms:
            image, mask = t(image, mask)
        return image, mask

class Resize:
    def __init__(self, size: int | Tuple[int, int]):
        if isinstance(size, int):
            self.size = (size, size)
        else:
            self.size = size

    def __call__(self, image: Image.Image, mask: Image.Image):
        image = TF.resize(image, self.size, interpolation=InterpolationMode.BILINEAR)
        mask = TF.resize(mask, self.size, interpolation=InterpolationMode.NEAREST)
        return image, mask

class RandomHorizontalFlip:
    def __init__(self, p: float = 0.5):
        self.p = p

    def __call__(self, image: Image.Image, mask: Image.Image):
        if random.random() < self.p:
            image = TF.hflip(image)
            mask = TF.hflip(mask)
        return image, mask

class RandomVerticalFlip:
    def __init__(self, p: float = 0.0):
        self.p = p

    def __call__(self, image: Image.Image, mask: Image.Image):
        if random.random() < self.p:
            image = TF.vflip(image)
            mask = TF.vflip(mask)
        return image, mask

class RandomAffine:
    def __init__(
        self,
        degrees: float = 0.0,
        translate: Optional[Tuple[float, float]] = None,
        scale: Optional[Tuple[float, float]] = None,
        shear: Optional[float | Tuple[float, float]] = None,
        fill: int | Sequence[int] = 0,
        mask_fill: int = 0,
    ):
        self.degrees = degrees
        self.translate = translate
        self.scale = scale
        self.shear = shear
        self.fill = fill
        self.mask_fill = mask_fill

    def _sample_params(self, width: int, height: int):
        angle = random.uniform(-self.degrees, self.degrees)

        if self.translate is not None:
            max_dx = self.translate[0] * width
            max_dy = self.translate[1] * height
            translations = (
                int(round(random.uniform(-max_dx, max_dx))),
                int(round(random.uniform(-max_dy, max_dy))),
            )
        else:
            translations = (0, 0)

        if self.scale is not None:
            scale = random.uniform(self.scale[0], self.scale[1])
        else:
            scale = 1.0

        if self.shear is None:
            shear = 0.0
        elif isinstance(self.shear, (tuple, list)):
            shear = random.uniform(self.shear[0], self.shear[1])
        else:
            shear = random.uniform(-self.shear, self.shear)

        return angle, translations, scale, shear

    def __call__(self, image: Image.Image, mask: Image.Image):
        width, height = image.size
        angle, translations, scale, shear = self._sample_params(width, height)

        image = TF.affine(
            image,
            angle=angle,
            translate=translations,
            scale=scale,
            shear=shear,
            interpolation=InterpolationMode.BILINEAR,
            fill=self.fill,
        )
        mask = TF.affine(
            mask,
            angle=angle,
            translate=translations,
            scale=scale,
            shear=shear,
            interpolation=InterpolationMode.NEAREST,
            fill=self.mask_fill,
        )
        return image, mask


class ToTensor:
    def __call__(self, image: Image.Image, mask: Image.Image):
        image = TF.to_tensor(image)
        mask = TF.to_tensor(mask)
        return image, mask


class Normalize:
    def __init__(
        self,
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
    ):
        self.mean = mean
        self.std = std

    def __call__(self, image: torch.Tensor, mask: torch.Tensor):
        image = TF.normalize(image, mean=self.mean, std=self.std)
        return image, mask


class BinarizeMask:
    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold

    def __call__(self, image: torch.Tensor, mask: torch.Tensor):
        mask = (mask > self.threshold).float()
        return image, mask


def build_train_seg_transforms(
    image_size: int = 320,
    hflip_p: float = 0.5,
    vflip_p: float = 0.0,
    degrees: float = 25.0,
    translate: Tuple[float, float] = (0.15, 0.15),
    scale: Tuple[float, float] = (0.85, 1.15),
    shear: float = 15.0,
):
    return Compose([
        Resize(image_size),
        RandomHorizontalFlip(p=hflip_p),
        RandomVerticalFlip(p=vflip_p),
        RandomAffine(
            degrees=degrees,
            translate=translate,
            scale=scale,
            shear=shear,
            fill=0,
            mask_fill=0,
        ),
        ToTensor(),
        BinarizeMask(threshold=0.5),
        Normalize(),
    ])

def build_eval_seg_transforms(
    image_size: int = 320,
):
    return Compose([
        Resize(image_size),
        ToTensor(),
        BinarizeMask(threshold=0.5),
        Normalize(),
    ])