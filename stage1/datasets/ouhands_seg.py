from pathlib import Path
from typing import Callable, List, Optional, Tuple

from PIL import Image
from torch.utils.data import Dataset


IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def is_image_file(path: Path) -> bool:
    return path.suffix.lower() in IMG_EXTS


class OUHandsSegDataset(Dataset):
    def __init__(
        self,
        root: str,
        split: str = "train",
        transform: Optional[Callable] = None,
        return_path: bool = False,
    ) -> None:
        super().__init__()

        if split not in {"train", "test"}:
            raise ValueError("split must be 'train' or 'test'")

        self.root = Path(root)
        self.split = split
        self.transform = transform
        self.return_path = return_path

        colour_dir = self.root / split / "hand_data" / "colour"
        mask_dir = self.root / split / "hand_data" / "segmentation"

        if not colour_dir.exists():
            raise FileNotFoundError(f"colour dir not found: {colour_dir}")
        if not mask_dir.exists():
            raise FileNotFoundError(f"segmentation dir not found: {mask_dir}")

        self.samples = self._build_pairs(colour_dir, mask_dir)

        if len(self.samples) == 0:
            raise RuntimeError(
                f"No matched image-mask pairs found in {colour_dir} and {mask_dir}"
            )

    def _build_pairs(self, colour_dir: Path, mask_dir: Path) -> List[Tuple[Path, Path]]:
        image_files = sorted(
            [p for p in colour_dir.iterdir() if p.is_file() and is_image_file(p)]
        )
        mask_map = {
            p.stem: p for p in mask_dir.iterdir()
            if p.is_file() and is_image_file(p)
        }

        pairs = []
        for img_path in image_files:
            stem = img_path.stem
            if stem in mask_map:
                pairs.append((img_path, mask_map[stem]))

        return pairs

    def __len__(self) -> int:
        return len(self.samples)

    def _load_image(self, path: Path) -> Image.Image:
        return Image.open(path).convert("RGB")

    def _load_mask(self, path: Path) -> Image.Image:
        return Image.open(path).convert("L")

    def __getitem__(self, index: int):
        img_path, mask_path = self.samples[index]

        image = self._load_image(img_path)
        mask = self._load_mask(mask_path)

        if self.transform is not None:
            image, mask = self.transform(image, mask)

        sample = {
            "image": image,
            "mask": mask,
        }

        if self.return_path:
            sample["image_path"] = str(img_path)
            sample["mask_path"] = str(mask_path)

        return sample