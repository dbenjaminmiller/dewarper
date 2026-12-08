#!/usr/bin/env python3
from __future__ import annotations
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from make_physical_fixtures import rotation


def make_fixture(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    texture = np.full((1300, 900), 235, np.uint8)
    for inset in (0, 9, 18):
        cv2.rectangle(texture, (80+inset, 100+inset), (820-inset, 1200-inset), 25, 2)
    for text, xy in [('A PRINTED TITLE', (220, 330)), ('FOR ORCHESTRA', (250, 660)),
                     ('PUBLISHER', (300, 1100))]:
        cv2.putText(texture, text, xy, cv2.FONT_HERSHEY_SIMPLEX, 1., 35, 2, cv2.LINE_AA)
    table_t = np.linspace(-2500., 2500., 50001)
    theta = .28*np.cos(2*np.pi*(table_t+90.)/500.)
    dt = table_t[1]-table_t[0]
    table_y = np.r_[0., np.cumsum((np.cos(theta[:-1])+np.cos(theta[1:]))*.5*dt)]
    table_z = np.r_[0., np.cumsum((np.sin(theta[:-1])+np.sin(theta[1:]))*.5*dt)]
    table_y -= np.interp(0., table_t, table_y)
    table_z -= np.interp(0., table_t, table_z)
    orientation = rotation([4., 28., -1.])
    translation = np.array([0., 0., 1900.])
    focal = 1700.
    principal = np.array([600., 800.])
    yy, xx = np.indices((1600, 1200), dtype=float)
    rays = np.stack([(xx-principal[0])/focal, (yy-principal[1])/focal,
                     np.ones_like(xx)], axis=-1) @ orientation
    origin = -orientation.T@translation
    distance = -origin[2]/rays[..., 2]
    t = origin[1]+distance*rays[..., 1]
    ratio = rays[..., 1]/rays[..., 2]
    for _ in range(14):
        y = np.interp(t, table_t, table_y)
        z = np.interp(t, table_t, table_z)
        angle = .28*np.cos(2*np.pi*(t+90.)/500.)
        residual = y-origin[1]-(z-origin[2])*ratio
        derivative = np.cos(angle)-np.sin(angle)*ratio
        t -= residual/derivative
    z = np.interp(t, table_t, table_z)
    distance = (z-origin[2])/rays[..., 2]
    u = origin[0]+distance*rays[..., 0]
    photo = cv2.remap(texture, (u+450.).astype('float32'), (t+650.).astype('float32'),
                      cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=16)
    Image.fromarray(photo).save(folder/'input.tif', compression='tiff_lzw')
    def project(material):
        u, t = material.T
        world = np.column_stack((u, np.interp(t, table_t, table_y), np.interp(t, table_t, table_z)))
        camera = world@orientation.T+translation
        return camera[:, :2]/camera[:, 2:]*focal+principal
    lines = []
    for inset in (0, 18):
        for side, endpoints, axis in [
            ('left', [[80+inset, 100+inset], [80+inset, 1200-inset]], 0),
            ('right', [[820-inset, 100+inset], [820-inset, 1200-inset]], 0),
            ('top', [[80+inset, 100+inset], [820-inset, 100+inset]], 1),
            ('bottom', [[80+inset, 1200-inset], [820-inset, 1200-inset]], 1)]:
            material = np.linspace(*endpoints, 241)-[450., 650.]
            lines.append({'side': side, 'inset': inset, 'axis': axis,
                          'material': material.tolist(), 'image': project(material).tolist()})
    truth = {'model': 'isometric extruded vertical sinusoidal 3D sheet',
             'width': 1200, 'height': 1600, 'lines': lines,
             'maximum_tangent_angle_radians': .28, 'material_period': 500.,
             'paper_metric_strain': 0.}
    (folder/'ground_truth.json').write_text(json.dumps(truth, indent=2)+'\n')
    return photo, truth


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    make_fixture(args.output)
