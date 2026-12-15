#!/usr/bin/env python3
import argparse
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, features

SCRIPT_PAGES = {
    "hangul": (False, 16, [("/System/Library/Fonts/AppleSDGothicNeo.ttc", 0),
                       ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 1),
                       ("/usr/share/fonts/google-noto-cjk/NotoSansCJK-Regular.ttc", 1),
                       ("C:/Windows/Fonts/malgun.ttf", 0)],
               ["나 보기가 역겨워 가실 때에는", "말없이 고이 보내 드리우리다",
                "영변에 약산 진달래꽃", "아름 따다 가실 길에 뿌리우리다",
                "가시는 걸음 걸음 놓인 그 꽃을", "사뿐히 즈려밟고 가시옵소서"]),
    "arabic": (True, 8, [("/System/Library/Fonts/GeezaPro.ttc", 0),
                      ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 0),
                      ("C:/Windows/Fonts/arial.ttf", 0)],
               ["في البدء خلق الله السماوات والأرض", "وكانت الأرض خربة وخالية",
                "وروح الله يرف على وجه المياه", "وقال الله ليكن نور فكان نور",
                "ورأى الله النور أنه حسن", "وفصل الله بين النور والظلمة"]),
}


def probe(binary, image, output, request):
    output.mkdir(parents=True, exist_ok=True)
    image_path = output / 'input.png'
    cv2.imwrite(str(image_path), image)
    request_path = output / 'request.json'
    request_path.write_text(json.dumps(request))
    run = subprocess.run([str(binary), str(image_path), str(request_path)],
                         capture_output=True, text=True, check=True)
    result = json.loads(run.stdout)
    (output / 'result.json').write_text(json.dumps(result, indent=2))
    return result


def script_rows(probe_binary, output, script):
    rtl, least_rows, fonts, lines = SCRIPT_PAGES[script]
    font = next((ImageFont.truetype(path, 34, index=index) for path, index in fonts
                 if Path(path).is_file()), None)
    if font is None or (rtl and not features.check("raqm")):
        return None
    page = Image.new('L', (1100, 1500), 235)
    drawing = ImageDraw.Draw(page)
    baselines = []
    for index, line in enumerate(lines * 3):
        y = 200 + index * 64
        anchor, x, direction = ('rs', 960, 'rtl') if rtl else ('ls', 140, None)
        left, _, right, _ = drawing.textbbox((x, y), line, font=font, anchor=anchor,
                                             direction=direction)
        drawing.text((x, y), line, font=font, fill=20, anchor=anchor, direction=direction)
        baselines.append(np.column_stack((np.linspace(left + 4, right - 4, 41), np.full(41, y))))
    transform = np.array([[1., .015, 0.], [.10, 1., 0.], [.00027, .000015, 1.]])
    photo = cv2.warpPerspective(np.asarray(page), transform, page.size, borderValue=235)
    points = cv2.perspectiveTransform(np.concatenate(baselines)[None], transform)[0]
    result = probe(probe_binary, photo, output,
                   {'fit': True, 'page_count': 1, 'crinkled': False, 'points': points.tolist(),
                    'script': script})
    model = result['pages'][0]
    assert model['diagnostics']['text_line_count'] >= least_rows, model['diagnostics']
    flat = np.asarray(model['flat_points']).reshape(len(baselines), -1, 2)
    ranges = np.ptp(flat[:, :, 1], axis=1) * model['pixel_scale']
    assert max(ranges) < 3., ranges.tolist()
    return {'text_line_count': model['diagnostics']['text_line_count'],
            'line_ranges_px': ranges.tolist()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--probe', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    height, width = 1500, 1100
    page = np.full((height, width), 235, np.uint8)
    baselines = []
    for y in range(220, 1300, 58):
        cv2.putText(page, 'WORDS PRINTED ON A PAGE WITH CLIPPED EDGES', (140, y),
                    cv2.FONT_HERSHEY_SIMPLEX, .85, 20, 2, cv2.LINE_AA)
        baselines.append(np.column_stack((np.linspace(145, 810, 41), np.full(41, y))))
    transform = np.array([[1., .015, 0.], [.10, 1., 0.], [.00027, .000015, 1.]])
    photo = cv2.warpPerspective(page, transform, (width, height), borderValue=235)
    points = cv2.perspectiveTransform(np.concatenate(baselines)[None], transform)[0]
    border_x = np.linspace(0, width - 1, 101)
    border_y = np.linspace(0, height - 1, 101)
    perimeter = np.concatenate([
        np.column_stack((border_x, border_x * 0)),
        np.column_stack((border_x, border_x * 0 + height - 1)),
        np.column_stack((border_y * 0, border_y)),
        np.column_stack((border_y * 0 + width - 1, border_y)),
    ])
    observations = np.concatenate((points, perimeter))
    result = probe(args.probe, photo, args.output / 'clipped_text',
                   {'fit': True, 'page_count': 1, 'crinkled': False,
                    'points': observations.tolist()})
    model = result['pages'][0]
    assert model['diagnostics']['reference_boundary'] == 'text margins', model['diagnostics']
    all_flat = np.asarray(model['flat_points'])
    assert np.isfinite(all_flat).all()
    flat = all_flat[:len(points)].reshape(len(baselines), -1, 2)
    line_ranges = np.ptp(flat[:, :, 1], axis=1) * model['pixel_scale']
    assert max(line_ranges) < 2., line_ranges.tolist()
    roundtrip = np.asarray(model['roundtrip_points'])
    assert np.max(np.linalg.norm(roundtrip - observations, axis=1)) < .05

    rng = np.random.default_rng(20260927)
    blank = np.full((1600, 1100), 222, np.uint8)
    blank = np.clip(blank.astype(float) + rng.normal(0, .7, blank.shape), 0, 255).astype('uint8')
    cv2.line(blank, (960, 160), (940, 1450), 185, 5)
    for x, y in rng.integers([150, 200], [850, 1400], size=(12, 2)):
        cv2.circle(blank, (int(x), int(y)), 1, 125, -1)
    assessment = probe(args.probe, blank, args.output / 'blank_with_gutter', {})['assessment']
    assert assessment['action'] == 'passthrough', assessment
    assert assessment['reason'] == 'blank', assessment
    blank_assessment = assessment

    fragmented_gutter = np.full((1600, 1100), 222, np.uint8)
    for y in range(220, 1420, 90):
        x = 150 + (y - 220) // 40
        cv2.line(fragmented_gutter, (x, y), (x + 1, y + 7), 170, 2)
    fragmented_assessment = probe(args.probe, fragmented_gutter,
                                  args.output / 'fragmented_gutter', {})['assessment']
    assert fragmented_assessment['action'] == 'passthrough', fragmented_assessment
    assert fragmented_assessment['reason'] == 'blank', fragmented_assessment
    assert fragmented_assessment['metrics']['fragmented_boundary_marks']

    sparse_mark_results = {}
    for name, coordinates in [
        ('compact_faded_stamp', [(750, 260), (820, 265), (753, 300)]),
        ('isolated_marks', [(250, 260), (820, 700), (550, 1250)]),
    ]:
        sparse_marks = np.full((1600, 1100), 222, np.uint8)
        for x, y in coordinates:
            cv2.line(sparse_marks, (x, y), (x + 1, y + 12), 150, 1)
        assessment = probe(args.probe, sparse_marks, args.output / name, {})['assessment']
        expected_reason = ('insufficient_foreground_geometry'
                           if name == 'compact_faded_stamp' else 'blank')
        assert assessment['action'] == 'passthrough', assessment
        assert assessment['reason'] == expected_reason, assessment
        assert assessment['metrics']['local_mark_pixels'] < 40, assessment
        sparse_mark_results[name] = assessment

    tiny_results = {}
    for name, image, expected_blank in [
        ('single_white_pixel', np.full((1, 1), 255, np.uint8), True),
        ('tiny_white_page', np.full((16, 12), 252, np.uint8), True),
        ('single_dark_pixel', np.zeros((1, 1), np.uint8), False),
        ('tiny_nonuniform_page', np.pad(np.zeros((2, 2), np.uint8), 5,
                                       constant_values=255), False),
    ]:
        assessment = probe(args.probe, image, args.output / name, {})['assessment']
        assert (assessment['reason'] == 'blank') == expected_blank, assessment
        tiny_results[name] = assessment

    texture_results = {}
    texture_rng = np.random.default_rng(87156)
    rectangle = np.array([[100., 100.], [1000., 100.],
                          [1000., 1500.], [100., 1500.]])
    for amplitude in [10, 25]:
        textured_page = np.full((1600, 1100), 90, np.uint8)
        cv2.rectangle(textured_page, (100, 100), (1000, 1500), 220, -1)
        grain = texture_rng.normal(160, amplitude, (1360, 860))
        textured_page[120:1480, 120:980] = np.clip(grain, 0, 255).astype('uint8')
        result = probe(args.probe, textured_page,
                       args.output / f'textured_stock_{amplitude}',
                       {'fit': True, 'page_count': 1, 'crinkled': False,
                        'points': rectangle.tolist()})
        page_model = result['pages'][0]
        diagnostics = page_model['diagnostics']
        assert diagnostics['text_line_count'] <= 4, diagnostics
        assert max(np.abs(diagnostics['camera_rotation'])) < .01, diagnostics
        corners = np.asarray(page_model['flat_points'])
        measured_width = np.linalg.norm(corners[1] - corners[0])
        measured_height = np.linalg.norm(corners[3] - corners[0])
        aspect_ratio = (measured_width / measured_height) / (900 / 1400)
        assert abs(aspect_ratio - 1) < .02, aspect_ratio
        texture_results[str(amplitude)] = {
            'text_line_count': diagnostics['text_line_count'],
            'aspect_ratio_relative_to_truth': aspect_ratio,
            'camera_rotation': diagnostics['camera_rotation'],
        }

    narrow_results = {}
    small_type_results = {}
    for name, row_positions in [
        ('dense_small_type', range(600, 900, 12)),
        ('small_type_stamp', [720, 732, 744]),
    ]:
        small_page = np.full((2000, 1500), 60, np.uint8)
        cv2.rectangle(small_page, (100, 100), (1400, 1900), 235, -1)
        for y in row_positions:
            for origin in [350, 850]:
                for index in range(32):
                    x = origin + index * 7
                    cv2.line(small_page, (x, y - 4), (x, y), 20)
                    cv2.line(small_page, (x + 2, y - 4), (x + 2, y), 20)
                    cv2.line(small_page, (x, y - 2), (x + 2, y - 2), 20)
        result = probe(args.probe, small_page, args.output / name,
                       {'fit': True, 'page_count': 1, 'crinkled': False})
        diagnostics = result['pages'][0]['diagnostics']
        if name == 'dense_small_type':
            assert diagnostics['text_line_count'] >= 40, diagnostics
            assert diagnostics['text_residual_p95_px'] < 1., diagnostics
        else:
            assert diagnostics['text_line_count'] == 0, diagnostics
        small_type_results[name] = {
            'text_line_count': diagnostics['text_line_count'],
            'text_residual_p95_px': diagnostics['text_residual_p95_px'],
        }

    for name, row_positions in [('narrow_poem', [560, 660, 760, 860, 960]),
                                ('small_stamp', [720, 736, 752])]:
        narrow_page = np.full((1600, 1200), 65, np.uint8)
        cv2.rectangle(narrow_page, (100, 90), (1100, 1510), 235, -1)
        for y in row_positions:
            for index in range(8):
                x = 665 + index * 13
                cv2.line(narrow_page, (x, y - 11), (x, y), 20, 1)
                cv2.line(narrow_page, (x + 6, y - 11), (x + 6, y), 20, 1)
                cv2.line(narrow_page, (x, y - 6), (x + 6, y - 6), 20, 1)
        result = probe(args.probe, narrow_page, args.output / name,
                       {'fit': True, 'page_count': 1, 'crinkled': False})
        assessment = result['assessment']
        if name == 'narrow_poem':
            assert assessment['action'] == 'analyze', assessment
            assert assessment['metrics']['coherent_printed_text'], assessment
            assert result['pages'][0]['diagnostics']['text_line_count'] >= 3
        else:
            assert assessment['action'] == 'passthrough', assessment
            assert assessment['reason'] == 'insufficient_foreground_geometry', assessment
        narrow_results[name] = assessment

    dark_results = {}
    for name, ink in [('dark_ink', 15), ('light_ink', 230)]:
        cover = np.full((1500, 1100), 190, np.uint8)
        cv2.rectangle(cover, (160, 210), (955, 1320), 65, -1)
        for y in range(380, 1150, 100):
            cv2.putText(cover, 'DARK COVER WITH PRINTED WORDS', (230, y),
                        cv2.FONT_HERSHEY_SIMPLEX, .9, ink, 2, cv2.LINE_AA)
        result = probe(args.probe, cover, args.output / name,
                       {'fit': True, 'page_count': 1, 'crinkled': False})
        assert result['assessment']['action'] == 'analyze', result['assessment']
        assert result['pages'][0]['diagnostics']['text_line_count'] >= 5
        dark_results[name] = result['pages'][0]['diagnostics']
    rows_by_script = {script: script_rows(args.probe, args.output / (script + '_rows'), script)
                      for script in SCRIPT_PAGES}
    print(json.dumps({'text_reference_ranges_px': line_ranges.tolist(),
                      'rows_by_script': rows_by_script,
                      'blank_with_gutter': blank_assessment,
                      'blank_with_fragmented_gutter': fragmented_assessment,
                      'sparse_mark_clusters': sparse_mark_results,
                      'tiny_pages': tiny_results,
                      'textured_stock': texture_results,
                      'narrow_text_and_stamp': narrow_results,
                      'dense_small_type_and_stamp': small_type_results,
                      'dark_covers': dark_results}, indent=2))


if __name__ == '__main__':
    main()
