from pathlib import Path
import runpy
runpy.run_path(str(Path(__file__).resolve().parent / "GA" / "gui.py"), run_name="__main__")
