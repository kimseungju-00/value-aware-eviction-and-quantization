import pathlib
import sys

_EXT_CODE = pathlib.Path(__file__).resolve().parents[1] / "extension" / "code"
if str(_EXT_CODE) not in sys.path:
    sys.path.insert(0, str(_EXT_CODE))
