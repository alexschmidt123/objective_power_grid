"""Use the same comparison and score locks in the new study directory."""
from pathlib import Path

paired = Path(__file__).resolve().parent.parent/'paired'/'collect.py'
# The collector resolves its destination from __file__. Keep its checks intact.
exec(compile(paired.read_text(), str(paired), 'exec'))
