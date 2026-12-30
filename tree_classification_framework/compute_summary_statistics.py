import argparse
import json
import sys
from pathlib import Path

import numpy as np
from imageio.v3 import imread
from tqdm import tqdm


def compute_summary_statistics(
    dataset_folder: Path | str,
    extension: str = "",
    num_files: int | None = None,
    seed: int = 0,
) -> tuple[list, list]:
    """Compute the channel-wise mean and standard deviation of a folder of images

    Only one image is held in memory at a time.

    Args:
        dataset_folder (Path | str):
            Path to a folder of images. This will be searched recursively.
        extension (str, optional):
            Only include files with this extension. Defaults to "", which includes all files.
        num_files (int, optional):
            Subset the images to this number of random files for computational tractability. If
            unset, all images will be used. Defaults to None.
        seed (int, optional):
            Seed for choosing the random files, so repeated runs on the same images give the same
            result. Defaults to 0.

    Returns:
        list: channel-wise means
        list: channel-wise standard deviations
    """
    # Sorted because the order files are listed in can vary, which would change which are sampled
    files = sorted(
        x for x in Path(dataset_folder).rglob("*" + extension) if x.is_file()
    )

    if len(files) == 0:
        raise ValueError(
            f"No files in {dataset_folder}"
            + ("" if extension == "" else f" with extension {extension}")
        )

    if num_files is not None and num_files < len(files):
        rng = np.random.default_rng(seed)
        files = [files[i] for i in rng.choice(len(files), num_files, replace=False)]

    # Accumulate the sums one image at a time, rather than loading every image at once
    n_pixels = 0
    sums = np.zeros(3)
    sums_of_squares = np.zeros(3)
    for file in tqdm(files):
        # Flatten to one row per pixel, since images can be different sizes. Converted to float
        # because squaring the original 8-bit values would overflow. Reading as RGB drops any alpha
        # channel and expands grayscale images to three channels.
        pixels = np.reshape(imread(file, mode="RGB"), (-1, 3)).astype(np.float64)
        n_pixels += len(pixels)
        sums += pixels.sum(axis=0)
        sums_of_squares += np.square(pixels).sum(axis=0)

    means = sums / n_pixels
    # Rounding error could make the variance of a constant channel slightly negative
    variances = np.maximum(sums_of_squares / n_pixels - np.square(means), 0)
    stds = np.sqrt(variances)

    return means.tolist(), stds.tolist()


def main(
    dataset_folder: Path | str,
    extension: str = "",
    num_files: int | None = None,
    output_file: Path | None = None,
    seed: int = 0,
):
    """Compute the channel-wise summary statistics and class names and the number thereof.

    Args:
        dataset_folder (Path | str):
            Path to a folder of images. This will be searched recursively.
        extension (str, optional):
            see `compute_summary_statistics
        num_files (int, optional):
            see `compute_summary_statistics
        output_file (Path, optional)
            if provided, write the summary statistics to this file. Otherwise they are printed. Defaults to None.
        seed (int, optional):
            see `compute_summary_statistics

    Writes to a file or prints to stdout the summary as a json-formatted string
    """
    # It's critical that the classes are sorted
    classes = sorted([p.name for p in list(Path(dataset_folder).glob("*"))])
    n_classes = len(classes)

    means, stds = compute_summary_statistics(
        dataset_folder, extension=extension, num_files=num_files, seed=seed
    )

    output_dict = {
        "classes": classes,
        "n_classes": n_classes,
        "means": means,
        "stds": stds,
    }

    # Print or write the output
    if output_file is None:
        json.dump(output_dict, sys.stdout)
    else:
        output_file.parent.mkdir(exist_ok=True, parents=True)
        with open(output_file, "w") as output_file_h:
            json.dump(output_dict, output_file_h, sort_keys=True, indent=4)


def parse_args():
    parser = argparse.ArgumentParser(
        description="This script computes summary statistics of a folder of images, already formatted for classification model training. This includes the channel-wise mean, standard deviation, list of classes and the number of classes. The data is returned in a json representation for easy downstream use."
    )
    parser.add_argument(
        "dataset_folder",
        type=Path,
        help="The input folder to compute the channel-wise mean and std of, as well as list the classes of. This is frequently the training folder.",
    )
    parser.add_argument(
        "--extension",
        type=str,
        help="Only search for this extension when computing the summary statistics. If unset, all files will be included.",
        default="",
    )
    parser.add_argument(
        "--num-files",
        type=int,
        help="Subset to this many random files prior to computing statistics.",
    )
    parser.add_argument(
        "--output-file",
        type=Path,
        help="If provided, write the results to this .json file rather than printing them.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        help="Seed for choosing the random files. (default: %(default)s)",
        default=0,
    )
    args = parser.parse_args()
    return args


if __name__ == "__main__":
    args = parse_args()

    main(
        args.dataset_folder, args.extension, args.num_files, args.output_file, args.seed
    )
