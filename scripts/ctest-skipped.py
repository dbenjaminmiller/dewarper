#!/usr/bin/env python3
import sys
import xml.etree.ElementTree as ElementTree

for case in ElementTree.parse(sys.argv[1]).iter("testcase"):
    if case.find("skipped") is not None:
        lines = (case.findtext("system-out") or "").strip().splitlines()
        print(f"{case.get('name')} skipped: {lines[0] if lines else 'no reason given'}")
