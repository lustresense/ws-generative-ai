from pathlib import Path
import runpy

runpy.run_path(
    str(Path(__file__).resolve().parents[2] / "pages" / Path(__file__).name),
    run_name="__main__",
)
