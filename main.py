from pathlib import Path
import runpy

if __name__ == "__main__":
    gui_path = Path(__file__).resolve().parent / "GUI" / "GUI2.py"

    runpy.run_path(str(gui_path), run_name="__main__")