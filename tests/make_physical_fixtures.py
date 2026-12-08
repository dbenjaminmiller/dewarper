#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil

import cv2
import numpy as np
from PIL import Image

from native_tools import work_dir


def rotation(angles):
    ax, ay, az = np.deg2rad(angles)
    rx = np.array([[1, 0, 0], [0, np.cos(ax), -np.sin(ax)], [0, np.sin(ax), np.cos(ax)]])
    ry = np.array([[np.cos(ay), 0, np.sin(ay)], [0, 1, 0], [-np.sin(ay), 0, np.cos(ay)]])
    rz = np.array([[np.cos(az), -np.sin(az), 0], [np.sin(az), np.cos(az), 0], [0, 0, 1]])
    return rz @ ry @ rx


def make_texture(indent=True):
    width, height = 1200, 1650
    texture = np.full((height, width, 3), (245, 240, 225), np.uint8)
    rng = np.random.default_rng(6341)
    left, right = 130, 1090
    groups = [165, 270, 375, 515, 630, 740, 865, 990, 1100, 1235, 1360, 1465]
    spacing = 10
    cv2.putText(texture, "CURVED MUSIC / PHYSICAL FIXTURE", (170, 80), cv2.FONT_HERSHEY_SIMPLEX, .85, (25, 25, 25), 2, cv2.LINE_AA)
    cv2.putText(texture, "TITLE OUTSIDE MUSIC RECTANGLE", (240, 116), cv2.FONT_HERSHEY_SIMPLEX, .55, (30, 30, 30), 1, cv2.LINE_AA)
    cv2.putText(texture, "FOOTER MUST REMAIN", (370, 1595), cv2.FONT_HERSHEY_SIMPLEX, .7, (30, 30, 30), 1, cv2.LINE_AA)
    lines = []
    for group, top in enumerate(groups):
        x0 = left + (170 if indent and group == 0 else 0)
        for line in range(5):
            y = top + line * spacing
            cv2.line(texture, (x0, y), (right, y), (25, 25, 25), 1, cv2.LINE_AA)
            lines.append({"group": group, "line": line, "start": [x0 - width / 2, y - height / 2], "end": [right - width / 2, y - height / 2]})
        for x in [x0, 495, 805, right]:
            if x >= x0:
                cv2.line(texture, (x, top), (x, top + 4 * spacing), (25, 25, 25), 2, cv2.LINE_AA)
        cv2.putText(texture, ["Fl.", "Ob.", "Cl.", "Fg.", "V. I", "V. II"][group % 6], (x0 - 65, top + 28), cv2.FONT_HERSHEY_SIMPLEX, .47, (25, 25, 25), 1, cv2.LINE_AA)
        for x in np.arange(x0 + 70, right - 30, 76):
            y = top + int(rng.integers(-1, 10)) * 5
            cv2.ellipse(texture, (int(x), y), (7, 5), -18, 0, 360, (20, 20, 20), -1, cv2.LINE_AA)
            cv2.line(texture, (int(x) + 6, y), (int(x) + 6, y - 31), (20, 20, 20), 2, cv2.LINE_AA)
        if group % 3 == 1:
            cv2.ellipse(texture, (620, top + 17), (85, 31), 0, 183, 353, (25, 25, 25), 1, cv2.LINE_AA)
        cv2.putText(texture, "p" if group % 2 else "f", (x0 + 180, top + 65), cv2.FONT_HERSHEY_SIMPLEX, .65, (25, 25, 25), 1, cv2.LINE_AA)
    for x, y, color in [(45, 45, (225, 45, 45)), (1155, 45, (45, 170, 45)), (45, 1605, (45, 45, 225)), (1155, 1605, (185, 45, 185))]:
        cv2.rectangle(texture, (x - 10, y - 10), (x + 10, y + 10), color, -1)
    corners = [[left - width / 2, groups[0] - height / 2], [right - width / 2, groups[0] - height / 2], [right - width / 2, groups[-1] + 40 - height / 2], [left - width / 2, groups[-1] + 40 - height / 2]]
    return texture, lines, corners


def photograph(texture, lines, corners, *, bend, angles, crop, name, output):
    canvas_w, canvas_h = 1300, 1700
    focal = 2100.0
    radius = 1120.0
    orientation = rotation(angles)
    translation = np.array([0.0, 0.0, 2500.0])
    principal = np.array([650.0, 850.0])
    yy, xx = np.indices((canvas_h, canvas_w), dtype=float)
    rays_camera = np.stack([(xx - principal[0]) / focal, (yy - principal[1]) / focal, np.ones_like(xx)], axis=-1)
    directions = rays_camera @ orientation
    origin = -orientation.T @ translation
    if bend:
        a = directions[..., 0] ** 2 + directions[..., 2] ** 2
        b = 2 * (origin[0] * directions[..., 0] + (origin[2] - bend * radius) * directions[..., 2])
        c = origin[0] ** 2 + (origin[2] - bend * radius) ** 2 - radius ** 2
        discriminant = b * b - 4 * a * c
        root1 = (-b - np.sqrt(np.maximum(discriminant, 0))) / (2 * a)
        root2 = (-b + np.sqrt(np.maximum(discriminant, 0))) / (2 * a)
        p1 = origin + root1[..., None] * directions
        p2 = origin + root2[..., None] * directions
        choose_first = np.abs(p1[..., 2]) < np.abs(p2[..., 2])
        points = np.where(choose_first[..., None], p1, p2)
        s = radius * np.arctan2(points[..., 0], radius - bend * points[..., 2])
        v = points[..., 1]
        valid = discriminant >= 0
    else:
        distance = -origin[2] / directions[..., 2]
        points = origin + distance[..., None] * directions
        s, v = points[..., 0], points[..., 1]
        valid = distance > 0
    tex_h, tex_w = texture.shape[:2]
    valid &= (np.abs(s) < tex_w / 2 - 1) & (np.abs(v) < tex_h / 2 - 1)
    projected = cv2.remap(texture, (s + tex_w / 2).astype(np.float32), (v + tex_h / 2).astype(np.float32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=(45, 49, 54))
    projected[~valid] = (45, 49, 54)
    shade = 0.94 + 0.045 * np.cos((xx - 300) / 700) - 0.035 * yy / canvas_h
    noise = np.random.default_rng(981).normal(0, .5, projected.shape)
    projected = np.clip(projected * shade[..., None] + noise, 0, 255).astype(np.uint8)
    left, top, right, bottom = crop
    projected = projected[top:bottom, left:right]

    def project(flat):
        flat = np.asarray(flat, dtype=float)
        s_, v_ = flat[..., 0], flat[..., 1]
        if bend:
            world = np.stack([radius * np.sin(s_ / radius), v_, bend * radius * (1 - np.cos(s_ / radius))], axis=-1)
        else:
            world = np.stack([s_, v_, np.zeros_like(s_)], axis=-1)
        camera = world @ orientation.T + translation
        return camera[..., :2] / camera[..., 2:3] * focal + principal - np.array([left, top])

    observed_lines = []
    for line in lines:
        flat = np.linspace(line["start"], line["end"], 121)
        observed_lines.append({**line, "flat": flat.tolist(), "image": project(flat).tolist()})
    projected_corners = project(corners)
    metadata = {"name": name, "width": projected.shape[1], "height": projected.shape[0], "bend": bend, "radius": radius, "rotation_degrees": angles, "camera_rotation": orientation.tolist(), "camera_translation": translation.tolist(), "focal_length": focal, "principal_point": (principal - np.array([left, top])).tolist(), "texture_shape": [tex_w, tex_h], "music_corners_flat": corners, "music_corners_image": projected_corners.tolist(), "staff_lines": observed_lines}
    target = output / name
    target.mkdir(parents=True, exist_ok=True)
    Image.fromarray(projected).save(target / "input.tif", compression="tiff_lzw")
    Image.fromarray(projected).save(target / "input.jpg", quality=92)
    shutil.copyfile(target / "input.jpg", target / "input.unknown")
    (target / "ground_truth.json").write_text(json.dumps(metadata, indent=2) + "\n")
    preview = projected.copy()
    for line in observed_lines:
        if line["line"] in [0, 4]:
            poly = np.rint(line["image"]).astype(np.int32)
            cv2.polylines(preview, [poly], False, (240, 40, 40), 1, cv2.LINE_AA)
    cv2.polylines(preview, [np.rint(projected_corners).astype(np.int32)], True, (30, 180, 250), 2, cv2.LINE_AA)
    Image.fromarray(preview).save(target / "ground_truth_overlay.png")
    print(target / "input.tif")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", nargs="?", type=Path, help="default: work_dir('synthetic')")
    args = parser.parse_args()
    args.output = args.output or work_dir("synthetic")
    texture, lines, corners = make_texture(indent=True)
    photograph(texture, lines, corners, bend=1, angles=[8, 14, -4], crop=[0, 0, 1300, 1700], name="convex_indented", output=args.output)
    photograph(texture, lines, corners, bend=-1, angles=[-6, -11, 3], crop=[100, 70, 1250, 1660], name="concave_cropped", output=args.output)
    photograph(texture, lines, corners, bend=0, angles=[5, 9, -3], crop=[0, 0, 1300, 1700], name="flat_perspective", output=args.output)
    Image.fromarray(texture).save(args.output / "flat_texture.png")


if __name__ == "__main__":
    main()
