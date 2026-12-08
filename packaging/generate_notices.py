#!/usr/bin/env python3
from pathlib import Path
import hashlib
import json
import shutil
import re
import sys

root = Path(__file__).resolve().parent.parent
inventory = json.loads((root / 'packaging/dependency-inventory.json').read_text())
sys.path.insert(0, str(root / 'packaging'))
sys.path.insert(0, str(root / 'packaging/numerics'))
import acknowledgments
from numerics_notices import sections as numerical_sections, windows_components


def named(path):
    return str(path.relative_to(root)) if path.is_relative_to(root) else str(path)


sections = []
manifest = []
for component in inventory['components']:
    name = component['name']
    if name in ('ceres-solver', 'eigen'):
        continue
    paths = [root / p for p in component['licenses'] if not p.endswith(('.html', '.h'))]
    if name == 'wxwidgets':
        paths = sorted((root / 'packaging/licenses/wxwidgets').glob('*.txt'))
    if name == 'freetype':
        paths += sorted((root / 'packaging/licenses/freetype').glob('*.TXT'))
    copyright_lines = []
    copyright_sources = []
    source_root = root / component['root']
    candidates = paths + list((source_root / 'include').rglob('*.h'))[:200]
    if name == 'eigen':
        candidates += list((source_root / 'include').rglob('Core'))[:2]
    if name == 'nanosvg':
        candidates += list((source_root / 'src').glob('nanosvg*.h'))
    if name == 'core-math':
        candidates += sorted(source_root.glob('*.c'))
    for candidate in candidates:
        if not candidate.is_file():
            continue
        lines = candidate.read_text(errors='replace').splitlines()
        if candidate not in paths:
            lines = lines[:45]
        for line in lines:
            notice = line.strip().lstrip('/* ').strip()
            if re.search(r'copyright.*(?:19|20)[0-9]{2}', notice, re.I) and '[yyyy]' not in notice.lower():
                if notice not in copyright_lines:
                    copyright_lines.append(notice)
                    copyright_sources.append(named(candidate))
    seen = set()
    contents = []
    for path in paths:
        body = path.read_text(errors='replace').strip()
        digest = hashlib.sha256(body.encode()).hexdigest()
        if digest in seen:
            continue
        seen.add(digest)
        destination = (path if path.is_relative_to(root / 'third_party')
                       else root / 'packaging/licenses' / name / path.name)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not destination.exists() or not destination.samefile(path):
            shutil.copy2(path, destination)
        contents.append(body)
        manifest.append({'component': name, 'source': named(path), 'copy': str(destination.relative_to(root)), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
    if copyright_lines:
        contents.insert(0, '\n'.join(copyright_lines))
        manifest.append({'component': name, 'copyright_sources': sorted(set(copyright_sources))})
    if contents:
        sections.append(name + '\n' + '=' * len(name) + '\n\n' + '\n\n'.join(contents))
sections.extend(numerical_sections().values())
for name, directory, filenames, _ in windows_components():
    for filename in filenames:
        path = directory / filename
        manifest.append({'component': name, 'source': named(path),
                         'copy': str(path.relative_to(root)),
                         'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
text = acknowledgments.INTRODUCTION + '\n\n\n' + '\n\n\n'.join(sections) + '\n'
header = ('#pragma once\n\n#ifdef DEWARPER_ACKNOWLEDGMENTS_HEADER\n#include DEWARPER_ACKNOWLEDGMENTS_HEADER\n#else\n'
          + acknowledgments.declaration(text, wrap=True) + '#endif\n')
acknowledgments.write(root / 'resources', text, header, root / 'src/acknowledgments.hpp')
(root / 'packaging/licenses/manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
print(f'{len(sections)} components; {len(manifest)} verbatim source files; {len(text):,} characters')
