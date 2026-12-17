"""Local environment capture, with no network calls or credentials."""
import sys, platform, hashlib
from importlib.metadata import version,PackageNotFoundError
from pathlib import Path

def environment():
    packages={}
    for name in ('deepstatguard','numpy','scipy','scikit-learn','pandas','torch','tensorflow'):
        try:packages[name]=version(name)
        except PackageNotFoundError:packages[name]=None
    return dict(python=sys.version.split()[0],platform=platform.system(),machine=platform.machine(),packages=packages)

def file_sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()
