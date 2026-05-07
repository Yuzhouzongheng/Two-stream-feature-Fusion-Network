from pathlib import Path
import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from config import CLASS_NAMES, IMAGE_SIZE, SEG_WEIGHT_PATH, REC_WEIGHT_PATH
from models import SegModel, RecModel
from keypoints import HandKeypointExtractor, coords_to_heatmaps


class GestureRecognizer:
    def __init__(self, seg_weight_path=SEG_WEIGHT_PATH, rec_weight_path=REC_WEIGHT_PATH, device=None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.class_names = CLASS_NAMES
        self.transform = transforms.Compose([
            transforms.Resize(IMAGE_SIZE),
            transforms.ToTensor(),
        ])
        self.keypoint_extractor = HandKeypointExtractor(model_path="hand_landmarker.task")
        self.model = self._load_model(Path(seg_weight_path), Path(rec_weight_path))

    def _load_state_dict(self, path):
        if not path.exists():
            raise FileNotFoundError(f"Weight file not found: {path}")
        checkpoint = torch.load(path, map_location=self.device)
        return checkpoint["model_state_dict"] if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint else checkpoint

    def _load_model(self, seg_weight_path, rec_weight_path):
        seg_model = SegModel().to(self.device)
        seg_model.load_state_dict(self._load_state_dict(seg_weight_path))
        seg_model.eval()
        for p in seg_model.parameters():
            p.requires_grad = False

        rec_model = RecModel(num_classes=len(self.class_names), seg_model=seg_model).to(self.device)
        rec_model.load_state_dict(self._load_state_dict(rec_weight_path))
        rec_model.eval()
        return rec_model

    def preprocess_rgb(self, image_rgb):
        pil_image = Image.fromarray(image_rgb).convert("RGB")
        return self.transform(pil_image).unsqueeze(0).to(self.device)

    @torch.no_grad()
    def predict_rgb(self, image_rgb):
        """
        image_rgb: RGB uint8 image.
        Returns dict with label, confidence, probabilities, coords, mediapipe results.
        """
        coords, mp_results = self.keypoint_extractor.extract(image_rgb)
        if coords is None:
            return {
                "ok": False,
                "message": "未检测到手部关键点，请让手部完整出现在画面中。",
                "coords": None,
                "mp_results": mp_results,
            }

        image_tensor = self.preprocess_rgb(image_rgb)
        heatmaps = coords_to_heatmaps(coords, height=IMAGE_SIZE[0], width=IMAGE_SIZE[1])
        heatmaps_tensor = torch.from_numpy(heatmaps).unsqueeze(0).to(self.device)

        logits = self.model(image_tensor, heatmaps_tensor)
        probs = torch.softmax(logits, dim=1).squeeze(0).detach().cpu().numpy()
        pred_idx = int(np.argmax(probs))
        return {
            "ok": True,
            "label": self.class_names[pred_idx],
            "index": pred_idx,
            "confidence": float(probs[pred_idx]),
            "probabilities": probs,
            "coords": coords,
            "mp_results": mp_results,
        }

    def predict_bgr(self, image_bgr):
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        return self.predict_rgb(image_rgb)
