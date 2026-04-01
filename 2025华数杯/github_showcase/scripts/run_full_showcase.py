from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from hs2025_showcase.constants import DEFAULT_DATA_PATH
from hs2025_showcase.pipeline import PipelineConfig, run_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run full Huashu Cup 2025 GitHub showcase pipeline.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH, help="Path to Excel data file")
    parser.add_argument("--sheet", type=str, default="Sheet1", help="Excel sheet name")
    parser.add_argument("--population-size", type=int, default=160, help="GA population size")
    parser.add_argument("--generations", type=int, default=140, help="GA generations")
    parser.add_argument("--seed", type=int, default=20260331, help="Random seed")
    parser.add_argument("--gif-fps", type=int, default=14, help="Cover GIF frames per second")
    parser.add_argument("--gif-max-frames", type=int, default=90, help="Maximum frames used in cover GIF")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = PipelineConfig(
        data_path=args.data,
        sheet_name=args.sheet,
        output_dir=ROOT / "outputs",
        population_size=args.population_size,
        generations=args.generations,
        random_seed=args.seed,
        gif_fps=args.gif_fps,
        gif_max_frames=args.gif_max_frames,
    )

    summary = run_pipeline(config)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
