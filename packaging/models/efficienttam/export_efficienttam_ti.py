#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import importlib
import sys
import urllib.request
from pathlib import Path

CHECKPOINT = {
    "url": "https://huggingface.co/yunyangx/efficient-track-anything/resolve/"
           "9bdd8ab585b19ef95f9c9ed847ac9478301890b4/efficienttam_ti.pt",
    "sha256": "acbb17b28cca1f860acee09c9ecb6efdb732080dc7a85a07292c31813175fa7d",
}
CONFIG = {
    "url": "https://raw.githubusercontent.com/yformer/EfficientTAM/"
           "abcd061ebd3cc6e7527d152d75b890126aaa53f6/"
           "efficient_track_anything/configs/efficienttam/efficienttam_ti.yaml",
    "sha256": "65b03d82f744954283adfc9dc268f6449daa8e83e05fab65d1852c6589944fc3",
}
PACKAGE = ("efficient-track-anything", "1.0")
EXPECTED = {
    "efficienttam-ti-encoder.onnx": "cee07a2919f59274b6f5a69113e037498fa14404f746c526d3b8fd0d2a65a8a4",
    "efficienttam-ti-decoder.onnx": "d6529a817e5db815ed07dac941d29e1e81c097de506e1e512fff67cada7e357d",
}
OPSET = 17


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def pinned(given: str | None, pin: dict, folder: Path) -> Path:
    if given:
        path = Path(given)
    else:
        path = folder / pin["url"].rsplit("/", 1)[-1]
        if not path.exists():
            print(f"fetching {pin['url']}", file=sys.stderr)
            urllib.request.urlretrieve(pin["url"], path)
    found = sha256(path)
    if found != pin["sha256"]:
        sys.exit(f"{path}: SHA-256 {found}, not the pinned {pin['sha256']}")
    return path


def instantiate(node):
    if isinstance(node, dict):
        if "_target_" in node:
            path = node["_target_"].replace(
                "efficient_track_anything.modeling.efficienttam_base.EfficientTAMBase",
                "sam2.modeling.sam2_base.SAM2Base").replace("efficient_track_anything.", "sam2.")
            module, name = path.rsplit(".", 1)
            cls = getattr(importlib.import_module(module), name)
            return cls(**{k: instantiate(v) for k, v in node.items() if k != "_target_"})
        return {k: instantiate(v) for k, v in node.items()}
    if isinstance(node, list):
        return [instantiate(v) for v in node]
    if isinstance(node, str):
        try:
            return float(node)
        except ValueError:
            return node
    return node


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("outdir")
    parser.add_argument("--checkpoint", help="efficienttam_ti.pt (else fetched)")
    parser.add_argument("--config", help="efficienttam_ti.yaml (else fetched)")
    args = parser.parse_args()
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)

    from importlib.metadata import version
    if version(PACKAGE[0]) != PACKAGE[1]:
        sys.exit(f"{PACKAGE[0]} {version(PACKAGE[0])} installed, not {PACKAGE[1]}")
    import torch
    import yaml
    from torch import nn

    checkpoint = pinned(args.checkpoint, CHECKPOINT, out)
    config = pinned(args.config, CONFIG, out)
    cfg = yaml.safe_load(config.read_text())["model"]
    cfg["compile_image_encoder"] = False
    model = instantiate(cfg)
    state = torch.load(str(checkpoint), map_location="cpu", weights_only=True)
    state = state.get("model", state)
    loaded = model.load_state_dict(state, strict=False)
    image_path = ("image_encoder.", "sam_prompt_encoder.", "sam_mask_decoder.", "no_mem_embed")
    missing = [key for key in loaded.missing_keys if key.startswith(image_path)]
    if missing:
        sys.exit(f"the checkpoint leaves the image path's {missing[:5]} unloaded")
    model = model.eval()

    class Encoder(nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, image):
            features = self.m.forward_image(image)
            _, vision, _, _ = self.m._prepare_backbone_features(features)
            embed = vision[-1] + self.m.no_mem_embed if self.m.directly_add_no_mem_embed else vision[-1]
            embed = embed.permute(1, 2, 0).reshape(1, 256, 64, 64)
            zero0 = (embed[:, :32, :1, :1] * 0).expand(1, 32, 256, 256)
            zero1 = (embed[:, :64, :1, :1] * 0).expand(1, 64, 128, 128)
            return zero0, zero1, embed

    class Decoder(nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, image_embed, high_res_feats_0, high_res_feats_1, point_coords,
                    point_labels, mask_input, has_mask_input):
            prompts = self.m.sam_prompt_encoder
            coords = torch.cat([point_coords + 0.5, torch.zeros_like(point_coords[:, :1])], dim=1)
            labels = torch.cat([point_labels, -torch.ones_like(point_labels[:, :1])], dim=1)
            embed = prompts.pe_layer._pe_encoding(coords / 1024.0)
            label = labels.unsqueeze(-1)
            embed = (embed * (label != -1).to(embed.dtype) +
                     prompts.not_a_point_embed.weight * (label == -1).to(embed.dtype))
            for i in range(prompts.num_point_embeddings):
                embed = embed + prompts.point_embeddings[i].weight * (label == i).to(embed.dtype)
            has = has_mask_input.reshape(-1, 1, 1, 1)
            dense = (has * prompts.mask_downscaling(mask_input) +
                     (1 - has) * prompts.no_mask_embed.weight.reshape(1, -1, 1, 1))
            low, iou, _, _ = self.m.sam_mask_decoder(
                image_embeddings=image_embed, image_pe=prompts.get_dense_pe(),
                sparse_prompt_embeddings=embed, dense_prompt_embeddings=dense,
                multimask_output=True, repeat_image=False, high_res_features=None)
            low = low + 0.0 * (high_res_feats_0[0, 0, 0, 0] + high_res_feats_1[0, 0, 0, 0])
            return low, iou

    encoder, decoder = Encoder(model).eval(), Decoder(model).eval()
    torch.manual_seed(0)
    image = torch.randn(1, 3, 1024, 1024)
    with torch.no_grad():
        zero0, zero1, embed = encoder(image)
    torch.onnx.export(encoder, (image,), str(out / "efficienttam-ti-encoder.onnx"), dynamo=False,
                      opset_version=OPSET, input_names=["image"],
                      output_names=["high_res_feats_0", "high_res_feats_1", "image_embed"])
    coords = torch.tensor([[[100.0, 100.0], [900.0, 900.0]]])
    labels = torch.tensor([[2.0, 3.0]])
    torch.onnx.export(decoder, (embed, zero0, zero1, coords, labels, torch.zeros(1, 1, 256, 256),
                                torch.zeros(1)),
                      str(out / "efficienttam-ti-decoder.onnx"), dynamo=False, opset_version=OPSET,
                      input_names=["image_embed", "high_res_feats_0", "high_res_feats_1",
                                   "point_coords", "point_labels", "mask_input", "has_mask_input"],
                      output_names=["masks", "iou_predictions"],
                      dynamic_axes={"point_coords": {1: "num_points"},
                                    "point_labels": {1: "num_points"}})
    same = True
    for name, expected in EXPECTED.items():
        found = sha256(out / name)
        print(f"{name} {(out / name).stat().st_size} {found}")
        if found != expected:
            same = False
            print(f"  not the reference export's {expected} (another platform or package "
                  "version lays the graph out differently)", file=sys.stderr)
    sys.exit(0 if same else 3)


if __name__ == "__main__":
    main()
