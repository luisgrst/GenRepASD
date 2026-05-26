import glob
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


def get_filename_list(dir_path, pattern="*", ext="*"):
    """
    Find files recursively under a directory.

    This version is Windows-safe and works with paths that contain either
    forward slashes or backslashes.
    """
    filename_list = []
    dir_path = os.path.normpath(dir_path)

    for root, _, _ in os.walk(dir_path):
        file_path_pattern = os.path.join(root, f"{pattern}.{ext}")
        filename_list.extend(sorted(glob.glob(file_path_pattern)))

    return filename_list


def _path_parts(path):
    """Return normalized path parts for Windows/Linux-safe folder parsing."""
    return Path(os.path.normpath(path)).parts


def _basename(path):
    return os.path.basename(os.path.normpath(path))


def _machine_from_split_dir(split_dir):
    """
    Expected directory shape:
        ... / raw / <machine> / train
        ... / raw / <machine> / test

    Therefore the machine is the parent of train/test.
    """
    parts = _path_parts(split_dir)

    if len(parts) < 2:
        raise ValueError(f"Cannot infer machine name from directory: {split_dir}")

    return parts[-2]


def _machine_from_file_path(file_path):
    """
    Expected file shape:
        ... / raw / <machine> / train / file.wav
        ... / raw / <machine> / test  / file.wav

    Therefore the machine is the parent of train/test.
    """
    parts = _path_parts(file_path)

    if len(parts) < 4:
        raise ValueError(f"Cannot infer machine name from file path: {file_path}")

    return parts[-3]


def get_meta_list(file_list):
    label_list = []
    source_list = []

    for file_path in file_list:
        file_name = _basename(file_path)

        label_list.append(0 if "normal" in file_name else 1)
        source_list.append("source" if "source" in file_name else "target")

    return label_list, source_list


def get_data_list(file_dirs):
    file_list = []

    for fd in file_dirs:
        files = get_filename_list(fd, ext="wav")
        file_list.extend(files)

    label_list, source_list = get_meta_list(file_list)
    return file_list, label_list, source_list


def get_test_data_list(test_dirs):
    """
    Load DCASE2023 evaluation test files and official ground-truth labels/domains.

    Expected ground-truth files:
        ./dcase2023_task2_evaluator/ground_truth_data/ground_truth_<machine>_section_00_test.csv
        ./dcase2023_task2_evaluator/ground_truth_domain/ground_truth_<machine>_section_00_test.csv
    """
    root_path = Path("./")

    test_file_list = []
    test_label_list = []
    test_machine_list = []
    test_source_list = []

    for td in test_dirs:
        machine = _machine_from_split_dir(td)
        test_files = get_filename_list(td, ext="wav")

        gt_data_path = (
            root_path
            / "dcase2023_task2_evaluator"
            / "ground_truth_data"
            / f"ground_truth_{machine}_section_00_test.csv"
        )
        gt_domain_path = (
            root_path
            / "dcase2023_task2_evaluator"
            / "ground_truth_domain"
            / f"ground_truth_{machine}_section_00_test.csv"
        )

        if not gt_data_path.exists():
            raise FileNotFoundError(f"Missing ground-truth data file: {gt_data_path}")

        if not gt_domain_path.exists():
            raise FileNotFoundError(f"Missing ground-truth domain file: {gt_domain_path}")

        gt_list = pd.read_csv(gt_data_path, header=None).iloc[:, 1].to_numpy().tolist()

        # In the DCASE2023 evaluator, domain value 0 corresponds to source.
        source_bool = pd.read_csv(gt_domain_path, header=None).iloc[:, 1].to_numpy() == 0
        s_list = ["source" if is_source else "target" for is_source in source_bool]

        if len(test_files) != len(gt_list):
            raise ValueError(
                f"File/ground-truth length mismatch for {machine}: "
                f"{len(test_files)} wav files vs {len(gt_list)} labels"
            )

        test_file_list.extend(test_files)
        test_label_list.extend(gt_list)
        test_source_list.extend(s_list)
        test_machine_list.extend([machine] * len(test_files))

    test_attr_list = [0] * len(test_file_list)

    return (
        test_file_list,
        test_label_list,
        test_source_list,
        np.array(test_machine_list),
        test_attr_list,
    )


def get_attributes(file_list, source_list):
    """
    Create machine names and attribute identifiers.

    Expected DCASE2023 filename shape includes:
        section_00
    and additional attribute tokens after the sixth underscore-separated field.

    The original repo used ext_id.split('/'), which breaks on Windows.
    This version uses pathlib/os.path and correctly returns machine names such
    as bearing, fan, bandsaw, ToyDrone, etc., instead of raw.
    """
    machine_list = []
    attrs = []

    for idx, file_path in enumerate(file_list):
        source = str(source_list[idx])
        machine = _machine_from_file_path(file_path)
        file_name = _basename(file_path)

        section_match = re.search(r"section_[0-9][0-9]", file_name)
        if section_match is None:
            raise ValueError(f"Could not find section id in filename: {file_name}")

        section_id = section_match.group(0).split("_")[-1]

        file_stem = file_name.rsplit(".wav", 1)[0]
        split_tokens = file_stem.split("_")
        att_id = "_".join(split_tokens[6:]) if len(split_tokens) > 6 else "none"

        machine_id = f"{machine}_{section_id}"

        machine_list.append(machine)
        attrs.append("###".join([machine_id, att_id, source]))

    return np.array(machine_list), np.array(attrs)


def prepare_data(split_dirs):
    file_list, label_list, source_list = get_data_list(split_dirs)
    machine_names, file_attrs = get_attributes(file_list, source_list)

    return file_list, label_list, source_list, machine_names, file_attrs


def get_dcase2023(train_split="train+add"):
    """
    Args:
        train_split:
            train     -> development train folders only
            add       -> evaluation train folders only
            train+add -> both development train and evaluation train folders

    The default script for the DCASE2023 evaluation setting typically uses
    train_split="add", because eval_data/raw/<machine>/train is the support
    memory bank for eval_data/raw/<machine>/test.
    """
    with open("./data_config.yaml", "r") as ymlfile:
        data_config = yaml.load(ymlfile, Loader=yaml.FullLoader)

    if train_split == "train+add":
        train_dirs = sorted(data_config["dcase2023_train_dirs"]) + sorted(
            data_config["dcase2023_add_dirs"]
        )
    elif train_split == "train":
        train_dirs = sorted(data_config["dcase2023_train_dirs"])
    elif train_split == "add":
        train_dirs = sorted(data_config["dcase2023_add_dirs"])
    else:
        raise ValueError(f"Unknown train_split: {train_split}")

    train_file_list, train_label_list, train_source_list, train_machine_names, train_file_attrs = (
        prepare_data(train_dirs)
    )

    valid_dirs = sorted(data_config["dcase2023_valid_dirs"])
    valid_file_list, valid_label_list, valid_source_list, valid_machine_names, valid_file_attrs = (
        prepare_data(valid_dirs)
    )

    test_dirs = sorted(data_config["dcase2023_test_dirs"])
    test_file_list, test_label_list, test_source_list, test_machine_names, test_file_attrs = (
        get_test_data_list(test_dirs)
    )

    datasets = {
        "train": {
            "file_list": train_file_list,
            "label_list": train_label_list,
            "source_list": train_source_list,
            "machine_names": train_machine_names,
            "file_attrs": train_file_attrs,
        },
        "valid": {
            "file_list": valid_file_list,
            "label_list": valid_label_list,
            "source_list": valid_source_list,
            "machine_names": valid_machine_names,
            "file_attrs": valid_file_attrs,
        },
        "test": {
            "file_list": test_file_list,
            "label_list": test_label_list,
            "source_list": test_source_list,
            "machine_names": test_machine_names,
            "file_attrs": test_file_attrs,
        },
    }

    return datasets
