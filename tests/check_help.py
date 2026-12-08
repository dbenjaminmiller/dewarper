#!/usr/bin/env python3
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ElementTree

ROOT = Path(__file__).resolve().parents[1]
HELP = ROOT / 'packaging/help.py'


def words(text):
    return re.findall(r'\w+', text)


class HelpChecks(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix='dewarper-help-check-')
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.text = words((ROOT / 'resources/help.md').read_text(encoding='utf-8'))

    def write(self, system, name):
        subprocess.run([sys.executable, str(HELP), system, str(self.root / name)], check=True)
        return self.root / name

    def pages(self, folder, suffix):
        index = (folder / ('index' + suffix)).read_text(encoding='utf-8')
        return index, {path.stem: path.read_text(encoding='utf-8')
                       for path in folder.glob('*' + suffix) if path.stem != 'index'}

    def test_the_help_book_holds_every_word_in_order(self):
        index, pages = self.pages(self.write('macos', 'Dewarper.help') / 'Contents/Resources/en.lproj', '.html')
        linked = re.findall(r'href="([a-z-]+)\.html"', index)
        self.assertEqual(sorted(linked), sorted(pages))
        text = ''.join(re.sub(r'<[^>]+>', ' ', pages[name].split('<body>')[1]) for name in linked)
        self.assertEqual(words(text.replace('&quot;', '"').replace('&#x27;', "'")), self.text)

    def test_the_linux_pages_hold_every_word_in_order(self):
        _, pages = self.pages(self.write('linux', 'dewarper'), '.page')
        mallard = '{http://projectmallard.org/1.0/}'
        topics = []
        for page in pages.values():
            topic = ElementTree.fromstring(page)
            info = topic.find(mallard + 'info')
            topics.append((int(info.find(mallard + 'title').text), topic))
            topic.remove(info)
        text = ' '.join(' '.join(topic.itertext()) for _, topic in sorted(topics, key=lambda item: item[0]))
        self.assertEqual(words(text), self.text)

    @unittest.skipUnless(shutil.which('chmcmd'), 'Free Pascal required')
    def test_the_windows_help_compiles(self):
        self.assertEqual(self.write('windows', 'dewarper.chm').read_bytes()[:4], b'ITSF')


if __name__ == '__main__':
    unittest.main()
