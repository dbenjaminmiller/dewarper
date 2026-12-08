#!/usr/bin/env python3
import argparse
from pathlib import Path
import re
import subprocess

parser = argparse.ArgumentParser()
parser.add_argument('prefix', type=Path)
args = parser.parse_args()
sdk = Path(subprocess.check_output(['xcrun', '--show-sdk-path'], text=True).strip())
directory = args.prefix / 'lib/pkgconfig'
directory.mkdir(parents=True, exist_ok=True)
zlib_version = re.search(r'#define\s+ZLIB_VERSION\s+"([^"]+)"',
                        (sdk / 'usr/include/zlib.h').read_text()).group(1)
xml_version = re.search(r'#define\s+LIBXML_DOTTED_VERSION\s+"([^"]+)"',
                       (sdk / 'usr/include/libxml2/libxml/xmlversion.h').read_text()).group(1)
for name, version, library, flags in [('zlib', zlib_version, 'z', ''),
                                     ('libxml-2.0', xml_version, 'xml2', f'-I{sdk}/usr/include/libxml2')]:
    (directory / (name + '.pc')).write_text(
        f'Name: {name}\nDescription: Apple SDK system {name}\nVersion: {version}\n'
        f'Libs: -l{library}\nCflags: {flags}\n')
