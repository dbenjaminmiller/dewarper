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
    amplitude, period = 5., 650.
    orientation = rotation([4., 28., -1.])
    translation = np.array([0., 0., 1900.])
    focal, principal = 1700., np.array([600., 800.])
    yy, xx = np.indices((1600, 1200), dtype=float)
    rays = np.stack([(xx-principal[0])/focal, (yy-principal[1])/focal,
                     np.ones_like(xx)], axis=-1) @ orientation
    origin = -orientation.T@translation
    distance = -origin[2]/rays[..., 2]
    world = origin+distance[..., None]*rays
    v = world[..., 1]
    u = world[..., 0]-amplitude*np.sin(2*np.pi*v/period)
    photo = cv2.remap(texture, (u+450.).astype('float32'), (v+650.).astype('float32'),
                      cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=16)
    Image.fromarray(photo).save(folder/'input.tif', compression='tiff_lzw')

    def project(material):
        u, v = material.T
        world = np.column_stack((u+amplitude*np.sin(2*np.pi*v/period), v, v*0.))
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
    for y in (330, 660, 1100):
        material = np.column_stack((np.linspace(200., 700., 241), np.full(241, y)))-[450., 650.]
        lines.append({'side': 'text_baseline_'+str(y), 'inset': None, 'axis': 1,
                      'material': material.tolist(), 'image': project(material).tolist()})
    slope = amplitude*2*np.pi/period
    max_stretch = np.sqrt((2+slope*slope+np.sqrt(4*slope*slope+slope**4))/2)
    truth = {'model': 'one shallow lateral sinusoidal sheet in an independent perspective camera',
             'width': 1200, 'height': 1600, 'lines': lines, 'amplitude': amplitude,
             'material_period': period, 'paper_metric_strain': float(max_stretch-1.)}
    (folder/'ground_truth.json').write_text(json.dumps(truth, indent=2)+'\n')
    return photo, truth


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    make_fixture(args.output)
