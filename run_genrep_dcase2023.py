"""legacy experiment script; use scripts/run_experiment.py for maintained experiments"""

import pickle
import os
import re
import sys
import contextlib
import io

_YAMNET_FLAGS = {'--use_yamnet', '--yamnet_dry_run', '--yamnet_refined_comparison'}
_yamnet_early_import_error = None
if any(flag in sys.argv for flag in _YAMNET_FLAGS):
    try:
        import tensorflow as _yamnet_early_tf
        import tensorflow_hub as _yamnet_early_hub
    except Exception as exc:
        _yamnet_early_import_error = exc

import numpy as np
import pandas as pd
import time
from tqdm import tqdm
from scipy.stats import hmean
from scipy.signal import butter, resample_poly, sosfilt, sosfiltfilt
from src.datasets.prepare_dcase2023 import get_dcase2023
from src.datasets.audio_dataset import AudioDataset

import torch 
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score, roc_curve, precision_recall_curve
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import argparse

FEATURE_CACHE_ROOT = os.path.join("artifacts", "features")
DEFAULT_FEATURE_SAVE_PATH = os.path.join(FEATURE_CACHE_ROOT, "train_features")

parser = argparse.ArgumentParser()
parser.add_argument('--model_name', type=str, default="ast", help='ast or beats')
parser.add_argument('--train_pct', type=float, default=1, help='path to save results')
parser.add_argument('--pretrained_model_dir', type=str, default="../transformer-ssl-asd/beats", help='path to saved models')
parser.add_argument('--dataset_name', type=str, default='dcase2023')
parser.add_argument('--eval_split', type=str, default="test", help='Include test set')
parser.add_argument('--train_split', type=str, default="add", help='train, add, or train+add')
parser.add_argument('--top_k', type=int, default=1, help='Top k')
parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
parser.add_argument('--temporal_pooling', action="store_true", default=False, help='Temporal pooling or not')
parser.add_argument('--spectral_pooling', action="store_true", default=False, help='Spectral pooling or not')
parser.add_argument('--audio_length', type=int, default=160000, help='Audio length')
parser.add_argument('--save_path', type=str, default=DEFAULT_FEATURE_SAVE_PATH, help='path to save feature caches')
parser.add_argument('--n_mix_support', type=int, default=None, help='Number of support samples to mix')
parser.add_argument('--alpha', type=float, default=0.90, help='Alpha value for mixup')
parser.add_argument('--save_official', action="store_true", default=False, help='Save official submission files')
parser.add_argument('--scoring_mode', type=str, default='clip_level', choices=['clip_level', 'frame_level', 'mahalanobis_pca'], help='Clip-level, frame-level, or PCA-Mahalanobis scoring')
parser.add_argument('--frame_aggregation', type=str, default='max', choices=['max', 'p90', 'p95', 'mean'], help='Frame-level score aggregation')
parser.add_argument('--machine_filter', type=str, default=None, help='Optional single machine to evaluate')
parser.add_argument('--layer_filter', type=int, default=None, help='Optional single 1-based layer to score')
parser.add_argument('--frame_level_comparison', action="store_true", default=False, help='Run grinder/layer-4 temporal baseline vs frame-level comparison')
parser.add_argument('--mahalanobis_pca_comparison', action="store_true", default=False, help='Run grinder/layer-4 temporal kNN split baseline vs PCA-Mahalanobis comparison')
parser.add_argument('--representation_audit', action="store_true", default=False, help='Run grinder layers 3-6 kNN vs supervised linear probe representation audit')
parser.add_argument('--pseudo_anomaly_comparison', action="store_true", default=False, help='Run grinder/layer-5 kNN split baseline vs embedding pseudo-anomaly linear scorers')
parser.add_argument('--boundary_pseudo_comparison', action="store_true", default=False, help='Run grinder/layer-5 boundary-filtered PCA pseudo-anomaly scoring')
parser.add_argument('--radius_boundary_pseudo_comparison', action="store_true", default=False, help='Run grinder/layer-5 radius-matched boundary PCA pseudo-anomaly scoring')
parser.add_argument('--target_normal_scaling', action="store_true", default=False, help='Run grinder/layer-5 target-normal scaling experiment')
parser.add_argument('--allow_oracle_test_normals', action="store_true", default=False, help='Allow confirmed normal target-domain test clips as oracle target memory samples')
parser.add_argument('--hard_normal_diagnostics', action="store_true", default=False, help='Run grinder/layer-5 hard-normal diagnostics and oracle scaling')
parser.add_argument('--source_size_sensitivity', action="store_true", default=False, help='Run grinder/layer-5 source memory size sensitivity experiment')
parser.add_argument('--hard_normal_memmixup_tradeoff', action="store_true", default=False, help='Run grinder/layer-5 hard-normal memory bank with small MemMixup tradeoff')
parser.add_argument('--refined_memory_scoring_sweep', action="store_true", default=False, help='Run grinder/layer-5 refined-memory scoring sweep')
parser.add_argument('--refined_memory_pca_knn_sweep', action="store_true", default=False, help='Run grinder/layer-5 refined-memory PCA-kNN dimensionality sweep')
parser.add_argument('--all_machines_best_refined', action="store_true", default=False, help='Run best refined-memory oracle setup across all DCASE2023 eval machines')
parser.add_argument('--all_machines_layer_sweep_refined', action="store_true", default=False, help='Run refined-memory oracle layer sweep across all DCASE2023 eval machines')
parser.add_argument('--use_yamnet', action="store_true", default=False, help='Use frozen YAMNet TensorFlow Hub feature backend')
parser.add_argument('--yamnet_model_handle', type=str, default='https://tfhub.dev/google/yamnet/1', help='TensorFlow Hub handle for YAMNet')
parser.add_argument('--yamnet_model_dir', type=str, default='../pretrained/yamnet/1', help='Local TensorFlow SavedModel directory for YAMNet')
parser.add_argument('--yamnet_pooling', type=str, default='mean_frame', choices=['mean_frame', 'max_frame', 'p95_frame'], help='YAMNet frame embedding pooling mode')
parser.add_argument('--yamnet_dry_run', action="store_true", default=False, help='Load YAMNet and process one grinder train/test clip')
parser.add_argument('--yamnet_refined_comparison', action="store_true", default=False, help='Compare YAMNet refined memory against BEATs layer-4 refined reference')
parser.add_argument('--use_efficientat', action="store_true", default=False, help='Use frozen EfficientAT PyTorch feature backend')
parser.add_argument('--efficientat_repo_dir', type=str, default='../pretrained/efficientat/EfficientAT', help='EfficientAT repository directory')
parser.add_argument('--efficientat_weights_dir', type=str, default='../pretrained/efficientat/weights', help='EfficientAT local checkpoint directory')
parser.add_argument('--efficientat_model_name', type=str, default='mn40_as', help='EfficientAT model name')
parser.add_argument('--efficientat_pooling', type=str, default='default', choices=['default', 'mean_frame', 'max_frame'], help='EfficientAT feature pooling mode')
parser.add_argument('--efficientat_dry_run', action="store_true", default=False, help='Load EfficientAT and process one grinder train/test clip')
parser.add_argument('--efficientat_refined_comparison', action="store_true", default=False, help='Compare EfficientAT refined memory against BEATs layer-4 and YAMNet references')
parser.add_argument('--efficientat_scout', action="store_true", default=False, help='Scout EfficientAT repository, checkpoint, imports, preprocessing, and feature shapes')
parser.add_argument('--efficientat_tap_scout', action="store_true", default=False, help='Scout EfficientAT intermediate feature-map taps')
parser.add_argument('--efficientat_tap_dry_run', action="store_true", default=False, help='Extract selected EfficientAT taps for one grinder train/test clip')
parser.add_argument('--efficientat_tap_sweep', action="store_true", default=False, help='Run EfficientAT selected-tap refined-memory sweep across all DCASE2023 eval machines')
parser.add_argument('--efficientat_multiview_sweep', action="store_true", default=False, help='Run deterministic multiview score fusion for EfficientAT mn40_as middle_2')
parser.add_argument('--random_seed', type=int, default=0, help='Random seed for deterministic ablations')
parser.add_argument('--dcase2020_root', type=str, default='../data/dcase2020', help='DCASE2020 dataset root')
parser.add_argument('--dcase2020_toycar_scout', action="store_true", default=False, help='Scout local DCASE2020 ToyCar files')
parser.add_argument('--dcase2020_toycar_smoke_test', action="store_true", default=False, help='Run one-ID DCASE2020 ToyCar BEATs hard-normal smoke test')
parser.add_argument('--dcase2020_toycar_beats_hardnormals', action="store_true", default=False, help='Run DCASE2020 ToyCar BEATs baseline and normal-only hard-normal variants')
parser.add_argument('--dcase2020_all_machines_scout', action="store_true", default=False, help='Scout local DCASE2020 files for all machine types')
parser.add_argument('--dcase2020_all_machines_smoke_test', action="store_true", default=False, help='Run one-ID DCASE2020 all-machines smoke test')
parser.add_argument('--dcase2020_all_machines_beats_hardnormals', action="store_true", default=False, help='Run DCASE2020 all-machine BEATs baseline and normal-only hard-normal variants')

args = parser.parse_args()
if (
    args.dcase2020_toycar_scout
    or args.dcase2020_toycar_smoke_test
    or args.dcase2020_toycar_beats_hardnormals
    or args.dcase2020_all_machines_scout
    or args.dcase2020_all_machines_smoke_test
    or args.dcase2020_all_machines_beats_hardnormals
):
    _src_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "src")
    if _src_dir not in sys.path:
        sys.path.insert(0, _src_dir)
    from asd.experiments.dcase2020_toycar import run_beats_hardnormals, run_scout

    if args.dcase2020_toycar_scout:
        run_scout(args.dcase2020_root, machine_types=["ToyCar"], output_prefix="dcase2020_toycar")
    if args.dcase2020_toycar_smoke_test:
        run_beats_hardnormals(
            args.dcase2020_root,
            args.pretrained_model_dir,
            seed=args.random_seed,
            batch_size=args.batch_size,
            smoke_test=True,
            machine_types=["ToyCar"],
            output_prefix="dcase2020_toycar",
        )
    if args.dcase2020_toycar_beats_hardnormals:
        run_beats_hardnormals(
            args.dcase2020_root,
            args.pretrained_model_dir,
            seed=args.random_seed,
            batch_size=args.batch_size,
            smoke_test=False,
            machine_types=["ToyCar"],
            output_prefix="dcase2020_toycar",
        )
    if args.dcase2020_all_machines_scout:
        run_scout(args.dcase2020_root, machine_types=None, output_prefix="dcase2020_all_machines")
    if args.dcase2020_all_machines_smoke_test:
        run_beats_hardnormals(
            args.dcase2020_root,
            args.pretrained_model_dir,
            seed=args.random_seed,
            batch_size=args.batch_size,
            smoke_test=True,
            machine_types=None,
            output_prefix="dcase2020_all_machines",
        )
    if args.dcase2020_all_machines_beats_hardnormals:
        run_beats_hardnormals(
            args.dcase2020_root,
            args.pretrained_model_dir,
            seed=args.random_seed,
            batch_size=args.batch_size,
            smoke_test=False,
            machine_types=None,
            output_prefix="dcase2020_all_machines",
        )
    raise SystemExit(0)
if args.frame_level_comparison:
    args.model_name = 'beats_ft1'
    args.top_k = 1
    args.temporal_pooling = True
    args.spectral_pooling = False
    args.n_mix_support = None
    args.machine_filter = 'grinder'
    args.layer_filter = 4
if args.mahalanobis_pca_comparison:
    args.model_name = 'beats_ft1'
    args.top_k = 1
    args.temporal_pooling = True
    args.spectral_pooling = False
    args.n_mix_support = None
    args.machine_filter = 'grinder'
    args.layer_filter = 4
    args.scoring_mode = 'mahalanobis_pca'
if args.representation_audit:
    args.model_name = 'beats_ft1'
    args.top_k = 1
    args.temporal_pooling = True
    args.spectral_pooling = False
    args.n_mix_support = None
    args.machine_filter = 'grinder'
if args.pseudo_anomaly_comparison:
    args.model_name = 'beats_ft1'
    args.top_k = 1
    args.temporal_pooling = True
    args.spectral_pooling = False
    args.n_mix_support = None
    args.machine_filter = 'grinder'
    args.layer_filter = 5
if args.boundary_pseudo_comparison:
    args.model_name = 'beats_ft1'
    args.top_k = 1
    args.temporal_pooling = True
    args.spectral_pooling = False
    args.n_mix_support = None
    args.machine_filter = 'grinder'
    args.layer_filter = 5
if args.radius_boundary_pseudo_comparison:
    args.model_name = 'beats_ft1'
    args.top_k = 1
    args.temporal_pooling = True
    args.spectral_pooling = False
    args.n_mix_support = None
    args.machine_filter = 'grinder'
    args.layer_filter = 5
if args.target_normal_scaling:
    args.model_name = 'beats_ft1'
    args.top_k = 1
    args.temporal_pooling = True
    args.spectral_pooling = False
    args.n_mix_support = None
    args.machine_filter = 'grinder'
    args.layer_filter = 5
    args.train_split = 'add'
    args.eval_split = 'test'
    args.scoring_mode = 'clip_level'
if args.hard_normal_diagnostics:
    args.model_name = 'beats_ft1'
    args.top_k = 1
    args.temporal_pooling = True
    args.spectral_pooling = False
    args.n_mix_support = None
    args.machine_filter = 'grinder'
    args.layer_filter = 5
    args.train_split = 'add'
    args.eval_split = 'test'
    args.scoring_mode = 'clip_level'
if args.source_size_sensitivity:
    args.model_name = 'beats_ft1'
    args.top_k = 1
    args.temporal_pooling = True
    args.spectral_pooling = False
    args.n_mix_support = None
    args.machine_filter = 'grinder'
    args.layer_filter = 5
    args.train_split = 'add'
    args.eval_split = 'test'
    args.scoring_mode = 'clip_level'
if args.hard_normal_memmixup_tradeoff:
    args.model_name = 'beats_ft1'
    args.top_k = 1
    args.temporal_pooling = True
    args.spectral_pooling = False
    args.n_mix_support = None
    args.machine_filter = 'grinder'
    args.layer_filter = 5
    args.train_split = 'add'
    args.eval_split = 'test'
    args.scoring_mode = 'clip_level'
if args.refined_memory_scoring_sweep:
    args.model_name = 'beats_ft1'
    args.top_k = 1
    args.temporal_pooling = True
    args.spectral_pooling = False
    args.n_mix_support = None
    args.machine_filter = 'grinder'
    args.layer_filter = 5
    args.train_split = 'add'
    args.eval_split = 'test'
    args.scoring_mode = 'clip_level'
if args.refined_memory_pca_knn_sweep:
    args.model_name = 'beats_ft1'
    args.top_k = 1
    args.temporal_pooling = True
    args.spectral_pooling = False
    args.n_mix_support = None
    args.machine_filter = 'grinder'
    args.layer_filter = 5
    args.train_split = 'add'
    args.eval_split = 'test'
    args.scoring_mode = 'clip_level'
if args.all_machines_best_refined:
    args.model_name = 'beats_ft1'
    args.top_k = 1
    args.temporal_pooling = True
    args.spectral_pooling = False
    args.n_mix_support = None
    args.layer_filter = 5
    args.train_split = 'add'
    args.eval_split = 'test'
    args.scoring_mode = 'clip_level'
if args.all_machines_layer_sweep_refined:
    args.model_name = 'beats_ft1'
    args.top_k = 1
    args.temporal_pooling = True
    args.spectral_pooling = False
    args.n_mix_support = None
    args.train_split = 'add'
    args.eval_split = 'test'
    args.scoring_mode = 'clip_level'
if args.yamnet_dry_run or args.yamnet_refined_comparison:
    args.use_yamnet = True
if args.efficientat_dry_run or args.efficientat_refined_comparison or args.efficientat_scout or args.efficientat_tap_scout or args.efficientat_tap_dry_run or args.efficientat_tap_sweep or args.efficientat_multiview_sweep:
    args.use_efficientat = True
if args.use_yamnet:
    args.model_name = 'yamnet'
    args.top_k = 1
    args.temporal_pooling = True
    args.spectral_pooling = False
    args.n_mix_support = None
    args.train_split = 'add'
    args.eval_split = 'test'
    args.scoring_mode = 'clip_level'
if args.use_efficientat:
    args.model_name = 'efficientat'
    args.top_k = 1
    args.temporal_pooling = True
    args.spectral_pooling = False
    args.n_mix_support = None
    args.train_split = 'add'
    args.eval_split = 'test'
    args.scoring_mode = 'clip_level'

model_name = args.model_name
pt_model_dir = args.pretrained_model_dir
if model_name.lower() == "beats_ft1":
    single_best_layer = 4
else:
    single_best_layer = 5

dataset_name = args.dataset_name
train_split = args.train_split
top_k = args.top_k
batch_size = args.batch_size
pooling_feature = None
temporal_pooling = args.temporal_pooling or args.scoring_mode in ['frame_level', 'mahalanobis_pca'] or args.frame_level_comparison or args.mahalanobis_pca_comparison or args.representation_audit or args.pseudo_anomaly_comparison or args.boundary_pseudo_comparison or args.radius_boundary_pseudo_comparison or args.target_normal_scaling or args.hard_normal_diagnostics or args.source_size_sensitivity or args.hard_normal_memmixup_tradeoff or args.refined_memory_scoring_sweep or args.refined_memory_pca_knn_sweep or args.all_machines_best_refined or args.all_machines_layer_sweep_refined
spectral_pooling = args.spectral_pooling
if (args.scoring_mode in ['frame_level', 'mahalanobis_pca'] or args.frame_level_comparison or args.mahalanobis_pca_comparison or args.representation_audit or args.pseudo_anomaly_comparison or args.boundary_pseudo_comparison or args.radius_boundary_pseudo_comparison or args.target_normal_scaling or args.hard_normal_diagnostics or args.source_size_sensitivity or args.hard_normal_memmixup_tradeoff or args.refined_memory_scoring_sweep or args.refined_memory_pca_knn_sweep or args.all_machines_best_refined or args.all_machines_layer_sweep_refined) and spectral_pooling:
    raise ValueError('frame_level and mahalanobis_pca scoring use temporal-pooled train memory and are incompatible with --spectral_pooling')
if temporal_pooling:
    pooling_feature = "temporal"
elif spectral_pooling:
    pooling_feature = "spectral"
eval_split = args.eval_split
audio_length = args.audio_length
n_mix_support = args.n_mix_support
alpha = args.alpha
save_official = args.save_official
scoring_mode = args.scoring_mode
frame_aggregation = args.frame_aggregation
layer_filter = args.layer_filter

scoring_condition = ''
if scoring_mode in ['frame_level', 'mahalanobis_pca'] or args.frame_level_comparison or args.mahalanobis_pca_comparison:
    scoring_condition = f'_scoring{scoring_mode}_frameagg{frame_aggregation}'
if args.frame_level_comparison:
    scoring_condition = '_frame_level_comparison'
if args.mahalanobis_pca_comparison:
    scoring_condition = '_mahalanobis_pca_comparison'
if args.representation_audit:
    scoring_condition = '_representation_audit'
if args.pseudo_anomaly_comparison:
    scoring_condition = '_pseudo_anomaly_comparison'
if args.boundary_pseudo_comparison:
    scoring_condition = '_boundary_pseudo_comparison'
if args.radius_boundary_pseudo_comparison:
    scoring_condition = '_radius_boundary_pseudo_comparison'
if args.target_normal_scaling:
    scoring_condition = '_target_normal_scaling_oracle' if args.allow_oracle_test_normals else '_target_normal_scaling_official'
if args.hard_normal_diagnostics:
    scoring_condition = '_hard_normal_diagnostics'
if args.source_size_sensitivity:
    scoring_condition = '_source_size_sensitivity'
if args.hard_normal_memmixup_tradeoff:
    scoring_condition = '_hard_normal_memmixup_tradeoff'
if args.refined_memory_scoring_sweep:
    scoring_condition = '_refined_memory_scoring_sweep'
if args.refined_memory_pca_knn_sweep:
    scoring_condition = '_refined_memory_pca_knn_sweep'
if args.all_machines_best_refined:
    scoring_condition = '_all_machines_best_refined'
if args.all_machines_layer_sweep_refined:
    scoring_condition = '_all_machines_layer_sweep_refined'
if args.yamnet_dry_run:
    scoring_condition = f'_yamnet_dry_run_{args.yamnet_pooling}'
if args.yamnet_refined_comparison:
    scoring_condition = f'_yamnet_refined_comparison_{args.yamnet_pooling}'
if args.efficientat_scout:
    scoring_condition = f'_efficientat_scout_{args.efficientat_model_name}_{args.efficientat_pooling}'
if args.efficientat_dry_run:
    scoring_condition = f'_efficientat_dry_run_{args.efficientat_model_name}_{args.efficientat_pooling}'
if args.efficientat_refined_comparison:
    scoring_condition = f'_efficientat_refined_comparison_{args.efficientat_model_name}_{args.efficientat_pooling}'
if args.efficientat_tap_scout:
    scoring_condition = f'_efficientat_tap_scout_{args.efficientat_model_name}'
if args.efficientat_tap_dry_run:
    scoring_condition = f'_efficientat_tap_dry_run_{args.efficientat_model_name}'
if args.efficientat_tap_sweep:
    scoring_condition = f'_efficientat_tap_sweep_{args.efficientat_model_name}'
if args.efficientat_multiview_sweep:
    scoring_condition = f'_efficientat_multiview_sweep_{args.efficientat_model_name}_middle2'
log_condition = f'DNASD_model_name{model_name}_topk{top_k}_trainsplit{train_split}_evalsplit{eval_split}_pooling{pooling_feature}_n_mix_support{n_mix_support}_alpha{alpha}{scoring_condition}'
save_dir = f"out/{dataset_name}_test/patch_diff_{model_name}/{log_condition}/log_{time.strftime('%Y%m%d-%H%M%S')}"
if not (args.pseudo_anomaly_comparison or args.boundary_pseudo_comparison or args.radius_boundary_pseudo_comparison):
    os.makedirs(save_dir, exist_ok=True)

datasets = get_dcase2023(train_split)
train_data = datasets['train']
test_data = datasets[eval_split]

train_file_attrs = np.array(train_data['file_attrs'])
train_machine_names = np.array(train_data['machine_names'])


def find_saved_model_dir(candidate_dir):
    if not os.path.isdir(candidate_dir):
        return None
    for file_name in ['saved_model.pb', 'saved_model.pbtxt']:
        if os.path.exists(os.path.join(candidate_dir, file_name)):
            return candidate_dir
    for root, _, files in os.walk(candidate_dir):
        if 'saved_model.pb' in files or 'saved_model.pbtxt' in files:
            return root
    return None


def resolve_efficientat_repo_dir(candidate_dir):
    candidate_dir = os.path.abspath(os.path.normpath(candidate_dir))
    if os.path.exists(os.path.join(candidate_dir, 'inference.py')):
        return candidate_dir, None
    parent_dir = os.path.dirname(candidate_dir)
    if os.path.exists(os.path.join(parent_dir, 'inference.py')):
        return parent_dir, f'WARNING: EfficientAT repo not found at {candidate_dir}; using {parent_dir} instead.'
    return candidate_dir, f'WARNING: EfficientAT repo not found at {candidate_dir}.'


def efficientat_weight_path(weights_dir, model_name):
    return os.path.abspath(os.path.join(weights_dir, f'{model_name}_mAP_484.pt'))


def import_efficientat_modules(repo_dir):
    old_cwd = os.getcwd()
    added_path = False
    if repo_dir not in sys.path:
        sys.path.insert(0, repo_dir)
        added_path = True
    try:
        os.chdir(repo_dir)
        from helpers.utils import NAME_TO_WIDTH
        from models.mn.model import get_model as get_mobilenet
        from models.preprocess import AugmentMelSTFT
    except Exception:
        if added_path and repo_dir in sys.path:
            sys.path.remove(repo_dir)
        raise
    finally:
        os.chdir(old_cwd)
    return NAME_TO_WIDTH, get_mobilenet, AugmentMelSTFT


def efficientat_width(NAME_TO_WIDTH, model_name):
    if callable(NAME_TO_WIDTH):
        return NAME_TO_WIDTH(model_name)
    return NAME_TO_WIDTH[model_name]


def strip_checkpoint_prefixes(state):
    prefixes = ['module.', 'model.', 'net.']
    stripped = {}
    for key, value in state.items():
        new_key = key
        changed = True
        while changed:
            changed = False
            for prefix in prefixes:
                if new_key.startswith(prefix):
                    new_key = new_key[len(prefix):]
                    changed = True
        stripped[new_key] = value
    return stripped


def load_efficientat_model_and_mel(repo_dir, weights_dir, model_name, device):
    NAME_TO_WIDTH, get_mobilenet, AugmentMelSTFT = import_efficientat_modules(repo_dir)
    width_mult = efficientat_width(NAME_TO_WIDTH, model_name)
    model_stdout = io.StringIO()
    with contextlib.redirect_stdout(model_stdout):
        model = get_mobilenet(
            width_mult=width_mult,
            pretrained_name=None,
            strides=[2, 2, 2, 2],
            head_type='mlp',
        )
    weight_path = efficientat_weight_path(weights_dir, model_name)
    if not os.path.exists(weight_path):
        raise FileNotFoundError(f'EfficientAT checkpoint not found: {weight_path}')

    ckpt = torch.load(weight_path, map_location=device)
    if isinstance(ckpt, dict) and 'state_dict' in ckpt:
        state = ckpt['state_dict']
        checkpoint_format = 'state_dict'
    elif isinstance(ckpt, dict) and 'model' in ckpt:
        state = ckpt['model']
        checkpoint_format = 'model'
    else:
        state = ckpt
        checkpoint_format = 'raw_state_dict'
    state = strip_checkpoint_prefixes(state)
    incompatible = model.load_state_dict(state, strict=False)
    missing_keys = list(incompatible.missing_keys)
    unexpected_keys = list(incompatible.unexpected_keys)
    model_key_count = len(model.state_dict())
    too_many_missing = len(missing_keys) > max(20, int(0.05 * model_key_count))
    too_many_unexpected = len(unexpected_keys) > max(20, int(0.05 * len(state)))
    if too_many_missing or too_many_unexpected:
        raise RuntimeError(
            f'EfficientAT checkpoint load mismatch is too large: '
            f'{len(missing_keys)} missing, {len(unexpected_keys)} unexpected.'
        )

    model.to(device)
    model.eval()
    mel = AugmentMelSTFT(n_mels=128, sr=32000, win_length=800, hopsize=320)
    mel.to(device)
    mel.eval()
    load_info = {
        'repo_dir': repo_dir,
        'weight_path': weight_path,
        'width_mult': width_mult,
        'checkpoint_format': checkpoint_format,
        'missing_keys': missing_keys,
        'unexpected_keys': unexpected_keys,
        'model_forward_signature': 'preds, features = model(spec.unsqueeze(0))',
        'model_repr_head': model_stdout.getvalue().splitlines()[:20],
    }
    return model, mel, load_info
        
# ======== model ========
print(f'model name used: {model_name}')
model = None
yamnet_model = None
efficientat_model = None
efficientat_mel = None
efficientat_load_info = {}
efficientat_setup_error = None
tf = None
hub = None
if args.use_yamnet:
    if _yamnet_early_import_error is not None:
        if isinstance(_yamnet_early_import_error, ImportError):
            print('YAMNet backend requires tensorflow and tensorflow_hub. Install them or use an environment with TensorFlow.')
        else:
            print(f'YAMNet backend could not import TensorFlow/TensorFlow Hub: {_yamnet_early_import_error}')
        raise SystemExit(1)
    import tensorflow as tf
    import tensorflow_hub as hub

    local_saved_model_dir = find_saved_model_dir(args.yamnet_model_dir)
    if local_saved_model_dir is not None:
        yamnet_source = 'local_dir'
        yamnet_load_path = local_saved_model_dir
    else:
        yamnet_source = 'tfhub_handle'
        yamnet_load_path = args.yamnet_model_handle
        print(f'WARNING: local YAMNet SavedModel not found in {args.yamnet_model_dir}; loading from TF Hub handle may download/cache via TF Hub.')

    print(f'YAMNet model source: {yamnet_source}')
    print(f'YAMNet load path: {yamnet_load_path}')
    print(f'TensorFlow version: {tf.__version__}')
    print(f'TensorFlow devices: {tf.config.list_physical_devices()}')
    try:
        yamnet_model = hub.load(yamnet_load_path)
    except Exception as exc:
        print(f'Could not load YAMNet model from {yamnet_load_path}: {exc}')
        raise
elif args.use_efficientat:
    resolved_repo_dir, repo_warning = resolve_efficientat_repo_dir(args.efficientat_repo_dir)
    if repo_warning is not None:
        print(repo_warning)
    efficientat_device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'EfficientAT model name: {args.efficientat_model_name}')
    print(f'EfficientAT repo dir requested: {args.efficientat_repo_dir}')
    print(f'EfficientAT repo dir resolved: {resolved_repo_dir}')
    print(f'EfficientAT weight path: {efficientat_weight_path(args.efficientat_weights_dir, args.efficientat_model_name)}')
    print(f'EfficientAT device: {efficientat_device}')
    try:
        efficientat_model, efficientat_mel, efficientat_load_info = load_efficientat_model_and_mel(
            resolved_repo_dir,
            args.efficientat_weights_dir,
            args.efficientat_model_name,
            efficientat_device,
        )
    except Exception as exc:
        efficientat_setup_error = str(exc)
        print(f'EfficientAT backend setup failed: {exc}')
        if not args.efficientat_scout:
            raise SystemExit(1)
    if efficientat_load_info and (efficientat_load_info['missing_keys'] or efficientat_load_info['unexpected_keys']):
        print(f'EfficientAT checkpoint missing keys: {len(efficientat_load_info["missing_keys"])}')
        print(f'EfficientAT checkpoint unexpected keys: {len(efficientat_load_info["unexpected_keys"])}')
elif model_name.startswith("beats"):
    import torch
    from beats.BEATs import BEATs, BEATsConfig
    if model_name == "beats":
        ckpt_path = f"{pt_model_dir}/BEATs_iter3_plus_AS2M.pt" 
    elif model_name == "beats_ft1":
        ckpt_path = f"{pt_model_dir}/BEATs_iter3_plus_AS2M_finetuned_on_AS2M_cpt1.pt"
    elif model_name == "beats_ft2":
        ckpt_path = f"{pt_model_dir}/BEATs_iter3_plus_AS2M_finetuned_on_AS2M_cpt2.pt"
    elif model_name == "beats_iter3":
        ckpt_path = f"{pt_model_dir}/BEATs_iter3.pt"
    elif model_name == "beats_iter3_ft1":
        ckpt_path = f"{pt_model_dir}/BEATs_iter3_finetuned_on_AS2M_cpt1.pt"
    elif model_name == "beats_iter3_ft2":
        ckpt_path = f"{pt_model_dir}/BEATs_iter3_finetuned_on_AS2M_cpt2.pt"
    checkpoint = torch.load(ckpt_path)

    cfg = BEATsConfig(checkpoint['cfg'])
    model = BEATs(cfg)
    model.load_state_dict(checkpoint['model'])

elif model_name == "beats_tokenizer":
    import torch
    from beats.Tokenizers import TokenizersConfig, Tokenizers

    # load the pre-trained checkpoints
    checkpoint = torch.load(f'{pt_model_dir}/Tokenizer_iter3_plus_AS2M.pt')

    cfg = TokenizersConfig(checkpoint['cfg'])
    model = Tokenizers(cfg)
    model.load_state_dict(checkpoint['model'])

if model is not None:
    print(sum([p.numel() for p in model.parameters() if p.requires_grad]))


# ======== distance matrix ========
# original
# def calc_dist_matrix(x, y):
#     """Calculate Euclidean distance matrix with torch.tensor"""
#     n = x.size(0)
#     m = y.size(0)
#     d = x.size(1)
#     x = x.unsqueeze(1).expand(n, m, d)
#     y = y.unsqueeze(0).expand(n, m, d)
#     dist_matrix = torch.sqrt(torch.pow(x - y, 2).sum(2))
#     return dist_matrix

def calc_dist_matrix(x, y):
    """Efficient Euclidean distance matrix calculation using broadcasting"""
    x_norm = (x**2).sum(dim=1, keepdim=True)  # Shape: (N, 1)
    y_norm = (y**2).sum(dim=1, keepdim=True).T  # Shape: (1, M)
    dist_matrix = torch.sqrt(x_norm + y_norm - 2 * x @ y.T)  # Shape: (N, M)
    return dist_matrix

# ======== evaluation function ========
def eval_score(gt_list, scores):
    gt_list = np.asarray(gt_list)
    scores = np.asarray(scores)
    fpr, tpr, _ = roc_curve(gt_list, scores)
    img_roc_auc = roc_auc_score(gt_list, scores)
    pauc = roc_auc_score(gt_list, scores, max_fpr=0.1)
    precision, recall, thresholds = precision_recall_curve(gt_list, scores)
    f1_scores = (2 * precision * recall) / (precision + recall + np.finfo(float).eps)
    idx = np.argmax(f1_scores)
    normal_scores = scores[gt_list == 0]
    anomaly_scores = scores[gt_list != 0]
    score_gap = np.mean(anomaly_scores) - np.mean(normal_scores)
    pooled_std = np.sqrt((np.var(anomaly_scores) + np.var(normal_scores)) / 2) + np.finfo(float).eps
    return {
        'auc': img_roc_auc,
        'pauc': pauc,
        'f1': f1_scores[idx],
        'recall_at_1_fpr': np.max(tpr[fpr <= 0.01]) if np.any(fpr <= 0.01) else 0.0,
        'recall_at_5_fpr': np.max(tpr[fpr <= 0.05]) if np.any(fpr <= 0.05) else 0.0,
        'recall_at_10_fpr': np.max(tpr[fpr <= 0.10]) if np.any(fpr <= 0.10) else 0.0,
        'fpr_at_90_recall': np.min(fpr[tpr >= 0.90]) if np.any(tpr >= 0.90) else 1.0,
        'fpr_at_95_recall': np.min(fpr[tpr >= 0.95]) if np.any(tpr >= 0.95) else 1.0,
        'score_gap': score_gap,
        'standardized_gap': score_gap / pooled_std,
    }


def aggregate_frame_scores(frame_scores, aggregation):
    if aggregation == 'max':
        return frame_scores.max(dim=1).values
    if aggregation == 'p90':
        return torch.quantile(frame_scores, 0.90, dim=1)
    if aggregation == 'p95':
        return torch.quantile(frame_scores, 0.95, dim=1)
    if aggregation == 'mean':
        return frame_scores.mean(dim=1)
    raise ValueError(f'Unsupported frame aggregation: {aggregation}')


def compute_knn_scores(train_all_lasts, test_all_lasts, mode, aggregation):
    if mode == 'frame_level' and aggregation != 'mean':
        n_clips, n_frames = test_all_lasts.shape[:2]
        test_frames = test_all_lasts.reshape(n_clips * n_frames, -1)
        dist_matrix = calc_dist_matrix(test_frames, torch.flatten(train_all_lasts, 1))
        source_dist = dist_matrix[:, :990]
        target_dist = dist_matrix[:, 990:]

        topk_value_source, topk_index_source = torch.topk(source_dist, k=top_k, dim=1, largest=False)
        topk_value_target, topk_index_target = torch.topk(target_dist, k=top_k, dim=1, largest=False)
        topk_index_target = topk_index_target + 990

        value_source_frames = torch.mean(topk_value_source, 1).reshape(n_clips, n_frames)
        value_target_frames = torch.mean(topk_value_target, 1).reshape(n_clips, n_frames)
        value_source = aggregate_frame_scores(value_source_frames, aggregation).cpu().detach().numpy()
        value_target = aggregate_frame_scores(value_target_frames, aggregation).cpu().detach().numpy()

        if aggregation == 'max':
            frame_indices = torch.minimum(value_source_frames, value_target_frames).argmax(dim=1)
            topk_indexes_frames = torch.cat([topk_index_source, topk_index_target], 1).reshape(n_clips, n_frames, -1)
            topk_indexes = topk_indexes_frames[torch.arange(n_clips), frame_indices]
        else:
            topk_indexes = None
        print(f"source_dist.size(): {source_dist.size()}")
        print(f"target_dist.size(): {target_dist.size()}")
        return value_source, value_target, topk_indexes

    if mode == 'frame_level' and aggregation == 'mean':
        # Sanity-check path: score the mean frame embedding, matching temporal-pooling baseline.
        test_all_lasts = test_all_lasts.mean(1)

    dist_matrix = calc_dist_matrix(torch.flatten(test_all_lasts, 1),
                                torch.flatten(train_all_lasts, 1))
    
    source_dist = dist_matrix[:, :990]
    target_dist = dist_matrix[:, 990:]
    print(f"source_dist.size(): {source_dist.size()}")
    print(f"target_dist.size(): {target_dist.size()}")

    topk_value_source, topk_index_source = torch.topk(source_dist, k=top_k, dim=1, largest=False)
    topk_value_target, topk_index_target = torch.topk(target_dist, k=top_k, dim=1, largest=False)
    topk_index_target = topk_index_target + 990

    topk_indexes = torch.cat([topk_index_source, topk_index_target], 1)
    value_source = torch.mean(topk_value_source, 1).cpu().detach().numpy()
    value_target = torch.mean(topk_value_target, 1).cpu().detach().numpy()
    return value_source, value_target, topk_indexes


def knn_scores_full_bank(memory_bank, samples):
    dist_matrix = calc_dist_matrix(
        torch.as_tensor(samples, dtype=torch.float32),
        torch.as_tensor(memory_bank, dtype=torch.float32),
    )
    topk_value, _ = torch.topk(dist_matrix, k=top_k, dim=1, largest=False)
    return torch.mean(topk_value, 1).cpu().detach().numpy()


def knn_scores_numpy(memory_bank, samples):
    dist_matrix = calc_dist_matrix(
        torch.as_tensor(samples, dtype=torch.float32),
        torch.as_tensor(memory_bank, dtype=torch.float32),
    )
    topk_value, _ = torch.topk(dist_matrix, k=1, dim=1, largest=False)
    return topk_value[:, 0].cpu().detach().numpy()


def fit_mahalanobis_pca(X_fit, pca_dim):
    scaler = StandardScaler()
    X_fit_scaled = scaler.fit_transform(X_fit)
    pca = PCA(n_components=pca_dim, random_state=0)
    Z_fit = pca.fit_transform(X_fit_scaled)
    mu = Z_fit.mean(axis=0)
    var = Z_fit.var(axis=0) + 1e-6
    return scaler, pca, mu, var


def mahalanobis_pca_scores(X, scaler, pca, mu, var):
    z = pca.transform(scaler.transform(X))
    return np.sum(((z - mu) ** 2) / var, axis=1)


def conformal_threshold(cal_scores, alpha):
    cal_scores = np.sort(cal_scores)
    n = len(cal_scores)
    k = int(np.ceil((n + 1) * (1 - alpha)))
    k = min(max(k, 1), n)
    return cal_scores[k - 1]


def threshold_metrics(gt_list, scores, threshold):
    gt_list = np.asarray(gt_list).astype(bool)
    pred = np.asarray(scores) > threshold
    tp = np.sum(pred & gt_list)
    fp = np.sum(pred & ~gt_list)
    tn = np.sum(~pred & ~gt_list)
    fn = np.sum(~pred & gt_list)
    precision = tp / (tp + fp + np.finfo(float).eps)
    recall = tp / (tp + fn + np.finfo(float).eps)
    fpr = fp / (fp + tn + np.finfo(float).eps)
    f1 = (2 * precision * recall) / (precision + recall + np.finfo(float).eps)
    return fpr, recall, precision, f1


def ranking_row(variant, gt_list, scores, include_standardized_gap=False):
    metrics = eval_score(gt_list, scores)
    if metrics['auc'] < 0.5:
        print("WARNING: AUC below 0.5. Check score direction or model failure.")
    row = {
        'variant': variant,
        'AUC': metrics['auc'],
        'pAUC': metrics['pauc'],
        'Recall@1%FPR': metrics['recall_at_1_fpr'],
        'Recall@5%FPR': metrics['recall_at_5_fpr'],
        'Recall@10%FPR': metrics['recall_at_10_fpr'],
        'FPR@90%Recall': metrics['fpr_at_90_recall'],
        'FPR@95%Recall': metrics['fpr_at_95_recall'],
        'score_gap': metrics['score_gap'],
    }
    if include_standardized_gap:
        row['standardized_gap'] = metrics['standardized_gap']
    return row


def genrep_domain_normalized_scores(source_bank, target_bank, samples, knn_k=None):
    if knn_k is None:
        knn_k = top_k
    source_dist = calc_dist_matrix(
        torch.as_tensor(samples, dtype=torch.float32),
        torch.as_tensor(source_bank, dtype=torch.float32),
    )
    target_dist = calc_dist_matrix(
        torch.as_tensor(samples, dtype=torch.float32),
        torch.as_tensor(target_bank, dtype=torch.float32),
    )

    topk_value_source, _ = torch.topk(source_dist, k=knn_k, dim=1, largest=False)
    topk_value_target, _ = torch.topk(target_dist, k=knn_k, dim=1, largest=False)
    value_source = torch.mean(topk_value_source, 1).cpu().detach().numpy()
    value_target = torch.mean(topk_value_target, 1).cpu().detach().numpy()

    source_mean = np.mean(value_source)
    source_std = np.std(value_source)
    standardized_source_scores = (value_source - source_mean) / source_std
    target_mean = np.mean(value_target)
    target_std = np.std(value_target)
    standardized_target_scores = (value_target - target_mean) / target_std
    return np.minimum(standardized_source_scores, standardized_target_scores)


def genrep_domain_normalized_details(
        source_bank,
        target_bank,
        samples,
        source_bank_files=None,
        target_bank_files=None,
        knn_k=None,
):
    if knn_k is None:
        knn_k = top_k
    source_dist = calc_dist_matrix(
        torch.as_tensor(samples, dtype=torch.float32),
        torch.as_tensor(source_bank, dtype=torch.float32),
    )
    target_dist = calc_dist_matrix(
        torch.as_tensor(samples, dtype=torch.float32),
        torch.as_tensor(target_bank, dtype=torch.float32),
    )

    source_top_values, source_top_indices = torch.topk(source_dist, k=knn_k, dim=1, largest=False)
    target_top_values, target_top_indices = torch.topk(target_dist, k=knn_k, dim=1, largest=False)
    source_score_raw = torch.mean(source_top_values, 1).cpu().detach().numpy()
    target_score_raw = torch.mean(target_top_values, 1).cpu().detach().numpy()
    source_nn_distance = source_top_values[:, 0].cpu().detach().numpy()
    target_nn_distance = target_top_values[:, 0].cpu().detach().numpy()
    source_nn_index = source_top_indices[:, 0].cpu().detach().numpy()
    target_nn_index = target_top_indices[:, 0].cpu().detach().numpy()

    source_mean = np.mean(source_score_raw)
    source_std = np.std(source_score_raw)
    source_score_norm = (source_score_raw - source_mean) / source_std
    target_mean = np.mean(target_score_raw)
    target_std = np.std(target_score_raw)
    target_score_norm = (target_score_raw - target_mean) / target_std
    use_source = source_score_norm <= target_score_norm
    scores = np.minimum(source_score_norm, target_score_norm)

    nearest_neighbor_file = []
    nearest_neighbor_domain = []
    nearest_neighbor_distance = []
    for idx, choose_source in enumerate(use_source):
        if choose_source:
            nn_idx = source_nn_index[idx]
            nearest_neighbor_file.append(source_bank_files[nn_idx] if source_bank_files is not None else pd.NA)
            nearest_neighbor_domain.append('source')
            nearest_neighbor_distance.append(source_nn_distance[idx])
        else:
            nn_idx = target_nn_index[idx]
            nearest_neighbor_file.append(target_bank_files[nn_idx] if target_bank_files is not None else pd.NA)
            nearest_neighbor_domain.append('target')
            nearest_neighbor_distance.append(target_nn_distance[idx])

    return {
        'scores': scores,
        'source_score_raw': source_score_raw,
        'target_score_raw': target_score_raw,
        'source_score_norm': source_score_norm,
        'target_score_norm': target_score_norm,
        'chosen_domain': np.where(use_source, 'source', 'target'),
        'nearest_neighbor_file': np.asarray(nearest_neighbor_file, dtype=object),
        'nearest_neighbor_domain': np.asarray(nearest_neighbor_domain, dtype=object),
        'nearest_neighbor_distance': np.asarray(nearest_neighbor_distance),
    }


def section_id_from_file(file_path):
    match = re.search(r"section_[0-9][0-9]", os.path.basename(os.path.normpath(file_path)))
    return match.group(0).split("_")[-1] if match is not None else pd.NA


def metrics_row(split, gt_list, scores):
    gt_list = np.asarray(gt_list).astype(int)
    scores = np.asarray(scores)
    row = {
        'split': split,
        'num_normals': int(np.sum(gt_list == 0)),
        'num_anomalies': int(np.sum(gt_list != 0)),
        'AUC': np.nan,
        'pAUC': np.nan,
        'Recall@1%FPR': np.nan,
        'Recall@5%FPR': np.nan,
        'Recall@10%FPR': np.nan,
        'FPR@90%Recall': np.nan,
        'FPR@95%Recall': np.nan,
        'score_gap': np.nan,
        'standardized_gap': np.nan,
    }
    if np.any(gt_list == 0) and np.any(gt_list != 0):
        metrics = eval_score(gt_list, scores)
        row.update({
            'AUC': metrics['auc'],
            'pAUC': metrics['pauc'],
            'Recall@1%FPR': metrics['recall_at_1_fpr'],
            'Recall@5%FPR': metrics['recall_at_5_fpr'],
            'Recall@10%FPR': metrics['recall_at_10_fpr'],
            'FPR@90%Recall': metrics['fpr_at_90_recall'],
            'FPR@95%Recall': metrics['fpr_at_95_recall'],
            'score_gap': metrics['score_gap'],
            'standardized_gap': metrics['standardized_gap'],
        })
    return row


def safe_ranking_metrics(gt_list, scores):
    gt_list = np.asarray(gt_list).astype(int)
    scores = np.asarray(scores)
    keys = [
        'AUC',
        'pAUC',
        'Recall@1%FPR',
        'Recall@5%FPR',
        'Recall@10%FPR',
        'FPR@90%Recall',
        'FPR@95%Recall',
        'score_gap',
        'standardized_gap',
    ]
    if not (np.any(gt_list == 0) and np.any(gt_list != 0)):
        return {key: np.nan for key in keys}
    metrics = eval_score(gt_list, scores)
    return {
        'AUC': metrics['auc'],
        'pAUC': metrics['pauc'],
        'Recall@1%FPR': metrics['recall_at_1_fpr'],
        'Recall@5%FPR': metrics['recall_at_5_fpr'],
        'Recall@10%FPR': metrics['recall_at_10_fpr'],
        'FPR@90%Recall': metrics['fpr_at_90_recall'],
        'FPR@95%Recall': metrics['fpr_at_95_recall'],
        'score_gap': metrics['score_gap'],
        'standardized_gap': metrics['standardized_gap'],
    }


def yamnet_cache_path(split_name, split_key, class_name, pooling):
    root = f'{split_name}_features_yamnet_{pooling}'
    save_dir_path = f'temp_dcase2023_{split_key}'
    file_name = f'{split_name}_yamnet_{pooling}_{class_name}.pkl'
    return os.path.join(FEATURE_CACHE_ROOT, root, save_dir_path, file_name)


def load_audio_for_yamnet(file_path, target_sr=16000, audio_length=160000):
    import librosa
    import soundfile as sf

    waveform, sample_rate = sf.read(file_path, always_2d=False)
    if waveform.ndim == 2:
        waveform = waveform.mean(axis=1)
    waveform = waveform.astype(np.float32)
    if sample_rate != target_sr:
        waveform = librosa.resample(waveform, orig_sr=sample_rate, target_sr=target_sr)
        waveform = waveform.astype(np.float32)
    if audio_length is not None:
        if waveform.shape[0] < audio_length:
            waveform = np.pad(waveform, (0, audio_length - waveform.shape[0]), mode='constant')
        else:
            waveform = waveform[:audio_length]
    waveform = np.clip(waveform, -1.0, 1.0).astype(np.float32)
    return waveform


def pool_yamnet_embeddings(frame_embeddings, pooling):
    if pooling == 'mean_frame':
        return np.mean(frame_embeddings, axis=0)
    if pooling == 'max_frame':
        return np.max(frame_embeddings, axis=0)
    if pooling == 'p95_frame':
        return np.percentile(frame_embeddings, 95, axis=0)
    raise ValueError(f'Unsupported YAMNet pooling mode: {pooling}')


def extract_yamnet_file(yamnet_model, file_path, pooling, audio_length=160000, return_debug=False):
    waveform = load_audio_for_yamnet(file_path, audio_length=audio_length)
    waveform_tensor = tf.convert_to_tensor(waveform, dtype=tf.float32)
    scores, embeddings, spectrogram = yamnet_model(waveform_tensor)
    scores_np = scores.numpy()
    embeddings_np = embeddings.numpy()
    spectrogram_np = spectrogram.numpy()
    pooled = pool_yamnet_embeddings(embeddings_np, pooling).astype(np.float32)
    if not np.all(np.isfinite(pooled)):
        print(f'WARNING: YAMNet embedding contains NaN/inf for {file_path}')
    if pooled.shape[0] != 1024:
        print(f'WARNING: expected YAMNet embedding dimension 1024, got {pooled.shape[0]} for {file_path}')
    if return_debug:
        return pooled, {
            'waveform_shape': waveform.shape,
            'waveform_min': float(np.min(waveform)),
            'waveform_max': float(np.max(waveform)),
            'scores_shape': scores_np.shape,
            'frame_embeddings_shape': embeddings_np.shape,
            'pooled_embedding_shape': pooled.shape,
            'spectrogram_shape': spectrogram_np.shape,
            'embedding_dtype': str(pooled.dtype),
        }
    return pooled


def load_or_extract_yamnet_features(yamnet_model, dataset, split_name, split_key, class_name, pooling, audio_length=160000):
    cache_path = yamnet_cache_path(split_name, split_key, class_name, pooling)
    if os.path.exists(cache_path):
        print(f'load YAMNet {split_name} features from: {cache_path}')
        with open(cache_path, 'rb') as f:
            payload = pickle.load(f)
        embeddings = np.asarray(payload['embeddings'], dtype=np.float32)
        print(f'YAMNet {split_name} embeddings shape: {embeddings.shape}')
        return payload

    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    embeddings = []
    for file_path in tqdm(dataset.file_list, f'| YAMNet feature extraction | {split_name} | {class_name} |'):
        embeddings.append(extract_yamnet_file(yamnet_model, file_path, pooling, audio_length=audio_length))
    embeddings = np.stack(embeddings).astype(np.float32)
    payload = {
        'embeddings': embeddings,
        'file_paths': list(dataset.file_list),
        'labels': list(dataset.label_list),
        'domains': list(getattr(dataset, 'source_list', [pd.NA] * len(dataset.file_list))),
        'section_ids': [section_id_from_file(file_path) for file_path in dataset.file_list],
        'machine': class_name,
        'pooling': pooling,
        'backend': 'yamnet',
    }
    print(f'save YAMNet {split_name} features to: {cache_path}')
    with open(cache_path, 'wb') as f:
        pickle.dump(payload, f)
    print(f'YAMNet {split_name} embeddings shape: {embeddings.shape}')
    return payload


def add_yamnet_mixed_target_features(source_bank_current, target_original_current, mix_k):
    if mix_k == 0:
        return target_original_current, 0
    dist_matrix = calc_dist_matrix(
        torch.as_tensor(target_original_current, dtype=torch.float32),
        torch.as_tensor(source_bank_current, dtype=torch.float32),
    )
    _, neighbor_idx = torch.topk(dist_matrix, k=mix_k, dim=1, largest=False)
    neighbor_idx = neighbor_idx.cpu().detach().numpy()
    mixed_batches = []
    for target_id, source_ids in enumerate(neighbor_idx):
        nearest_sources = source_bank_current[source_ids]
        mixed_batches.append(0.9 * target_original_current[target_id] + 0.1 * nearest_sources)
    mixed_features = np.concatenate(mixed_batches, axis=0)
    return np.concatenate([target_original_current, mixed_features], axis=0), len(mixed_features)


def efficientat_cache_path(split_name, split_key, class_name, model_name, pooling):
    root = f'{split_name}_features_efficientat_{model_name}_{pooling}'
    save_dir_path = f'temp_dcase2023_{split_key}'
    file_name = f'{split_name}_efficientat_{model_name}_{pooling}_{class_name}.pkl'
    return os.path.join(FEATURE_CACHE_ROOT, root, save_dir_path, file_name)


def load_audio_for_efficientat(file_path, target_sr=32000, audio_length=320000):
    import soundfile as sf

    waveform, sample_rate = sf.read(file_path, always_2d=False)
    if waveform.ndim == 2:
        waveform = waveform.mean(axis=1)
    waveform = waveform.astype(np.float32)
    if sample_rate != target_sr:
        gcd = np.gcd(sample_rate, target_sr)
        waveform = resample_poly(waveform, target_sr // gcd, sample_rate // gcd)
        waveform = waveform.astype(np.float32)
    if audio_length is not None:
        if waveform.shape[0] < audio_length:
            waveform = np.pad(waveform, (0, audio_length - waveform.shape[0]), mode='constant')
        else:
            waveform = waveform[:audio_length]
    waveform = np.clip(waveform, -1.0, 1.0).astype(np.float32)
    return waveform


def apply_audio_view(wav, sr, view):
    if view == 'raw':
        return wav.astype(np.float32)
    if view == 'lowpass_2000':
        sos = butter(4, 2000, btype='lowpass', fs=sr, output='sos')
    elif view == 'bandpass_500_4000':
        sos = butter(4, [500, 4000], btype='bandpass', fs=sr, output='sos')
    elif view == 'highpass_1000':
        sos = butter(4, 1000, btype='highpass', fs=sr, output='sos')
    else:
        raise ValueError(view)
    try:
        out = sosfiltfilt(sos, wav)
    except Exception:
        out = sosfilt(sos, wav)
    out = np.nan_to_num(out).astype(np.float32)
    return out


def load_audio_for_efficientat_view(file_path, view, target_sr=32000, audio_length=320000):
    import soundfile as sf

    waveform, sample_rate = sf.read(file_path, always_2d=False)
    if waveform.ndim == 2:
        waveform = waveform.mean(axis=1)
    waveform = waveform.astype(np.float32)
    if sample_rate != target_sr:
        gcd = np.gcd(sample_rate, target_sr)
        waveform = resample_poly(waveform, target_sr // gcd, sample_rate // gcd)
        waveform = waveform.astype(np.float32)
    if audio_length is not None:
        if waveform.shape[0] < audio_length:
            waveform = np.pad(waveform, (0, audio_length - waveform.shape[0]), mode='constant')
        else:
            waveform = waveform[:audio_length]
    waveform = apply_audio_view(waveform, target_sr, view)
    if not np.all(np.isfinite(waveform)):
        print(f'WARNING: filtered waveform contains NaN/inf for {file_path} view={view}')
        waveform = np.nan_to_num(waveform).astype(np.float32)
    return waveform.astype(np.float32)


def pool_efficientat_features(features, pooling):
    features = features.detach().float().cpu()
    if features.dim() == 1:
        return features.numpy().astype(np.float32)
    if features.dim() == 2:
        if features.shape[0] == 1:
            return features[0].numpy().astype(np.float32)
        return features.mean(dim=0).numpy().astype(np.float32)
    if features.dim() == 3:
        features = features[0]
        time_dim = 1 if features.shape[0] > features.shape[1] else 0
        if pooling in ['default', 'mean_frame']:
            return features.mean(dim=time_dim).numpy().astype(np.float32)
        if pooling == 'max_frame':
            return features.max(dim=time_dim).values.numpy().astype(np.float32)
    raise ValueError(f'Unsupported EfficientAT raw feature shape {tuple(features.shape)} for pooling={pooling}')


def extract_efficientat_file(model, mel, file_path, pooling, device, return_debug=False):
    waveform = load_audio_for_efficientat(file_path)
    waveform_tensor = torch.from_numpy(waveform[None, :]).to(device)
    with torch.no_grad():
        spec = mel(waveform_tensor)
        preds, features = model(spec.unsqueeze(0))
    pooled = pool_efficientat_features(features, pooling)
    if not np.all(np.isfinite(pooled)):
        print(f'WARNING: EfficientAT embedding contains NaN/inf for {file_path}')
    if pooled.shape[0] < 128 or pooled.shape[0] > 20000:
        print(f'WARNING: EfficientAT embedding dim is unexpected ({pooled.shape[0]}) for {file_path}')
    if return_debug:
        return pooled, {
            'waveform_shape': waveform.shape,
            'waveform_min': float(np.min(waveform)),
            'waveform_max': float(np.max(waveform)),
            'spec_shape': tuple(spec.shape),
            'preds_shape': tuple(preds.shape),
            'raw_features_shape': tuple(features.shape),
            'pooled_embedding_shape': pooled.shape,
            'embedding_dtype': str(pooled.dtype),
        }
    return pooled


def load_or_extract_efficientat_features(model, mel, dataset, split_name, split_key, class_name, model_name, pooling, device):
    cache_path = efficientat_cache_path(split_name, split_key, class_name, model_name, pooling)
    if os.path.exists(cache_path):
        print(f'load EfficientAT {split_name} features from: {cache_path}')
        with open(cache_path, 'rb') as f:
            payload = pickle.load(f)
        embeddings = np.asarray(payload['embeddings'], dtype=np.float32)
        print(f'EfficientAT {split_name} embeddings shape: {embeddings.shape}')
        return payload

    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    embeddings = []
    for file_path in tqdm(dataset.file_list, f'| EfficientAT feature extraction | {split_name} | {class_name} |'):
        embeddings.append(extract_efficientat_file(model, mel, file_path, pooling, device))
    embeddings = np.stack(embeddings).astype(np.float32)
    payload = {
        'embeddings': embeddings,
        'file_paths': list(dataset.file_list),
        'labels': list(dataset.label_list),
        'domains': list(getattr(dataset, 'source_list', [pd.NA] * len(dataset.file_list))),
        'section_ids': [section_id_from_file(file_path) for file_path in dataset.file_list],
        'machine': class_name,
        'backend': 'efficientat',
        'model_name': model_name,
        'pooling': pooling,
    }
    print(f'save EfficientAT {split_name} features to: {cache_path}')
    with open(cache_path, 'wb') as f:
        pickle.dump(payload, f)
    print(f'EfficientAT {split_name} embeddings shape: {embeddings.shape}')
    return payload


def add_efficientat_mixed_target_features(source_bank_current, target_original_current, mix_k):
    return add_yamnet_mixed_target_features(source_bank_current, target_original_current, mix_k)


def first_tensor_like(value):
    if torch.is_tensor(value):
        return value, None
    if isinstance(value, (tuple, list)):
        for idx, item in enumerate(value):
            if torch.is_tensor(item):
                return item, f'used first tensor-like item at index {idx}'
    return None, 'no tensor-like output'


def efficientat_tap_embedding_from_tensor(tensor):
    tensor = tensor.detach().float().cpu()
    shape = tuple(tensor.shape)
    reason = 'ok'
    if tensor.dim() == 1:
        embedding = tensor
    elif tensor.dim() == 2:
        if tensor.shape[0] != 1:
            return None, shape, '2D output does not have batch size 1'
        embedding = tensor[0]
    elif tensor.dim() == 3:
        if tensor.shape[0] != 1:
            return None, shape, '3D output does not have batch size 1'
        x = tensor[0]
        if x.shape[0] >= x.shape[1]:
            embedding = x.mean(dim=1)
            reason = 'interpreted as [B, D, T], mean over T'
        else:
            embedding = x.mean(dim=0)
            reason = 'interpreted as [B, T, D], mean over T'
    elif tensor.dim() == 4:
        if tensor.shape[0] != 1:
            return None, shape, '4D output does not have batch size 1'
        # EfficientAT/MobileNet is PyTorch channel-first. This also handles the documented [B, C, T, F] case.
        embedding = tensor[0].mean(dim=(1, 2))
        reason = 'interpreted as [B, C, T, F], global average pooled over T/F'
    else:
        return None, shape, f'unsupported tensor rank {tensor.dim()}'

    embedding = embedding.numpy().astype(np.float32)
    if not np.all(np.isfinite(embedding)):
        return None, shape, 'embedding contains NaN/inf'
    if embedding.shape[0] > 20000:
        return None, shape, f'embedding dimension {embedding.shape[0]} > 20000'
    if embedding.shape[0] < 16:
        return None, shape, f'embedding dimension {embedding.shape[0]} < 16'
    return embedding, shape, reason


def efficientat_tap_candidate_module_names(model):
    names = []
    if hasattr(model, 'features'):
        for idx, module in enumerate(model.features):
            names.append(f'features.{idx}')
    for preferred in ['backbone', 'blocks', 'stages', 'layers']:
        if hasattr(model, preferred):
            names.append(preferred)
    if hasattr(model, 'classifier'):
        names.append('classifier.0')
        names.append('classifier.2')
    seen = set()
    existing = dict(model.named_modules())
    filtered = []
    for name in names:
        if name in existing and name not in seen:
            filtered.append(name)
            seen.add(name)
    return filtered


def collect_efficientat_tap_outputs(model, mel, file_path, tap_module_names, device):
    modules = dict(model.named_modules())
    captured = {}
    handles = []

    def make_hook(module_name):
        def hook(_module, _inputs, output):
            captured[module_name] = output
        return hook

    for module_name in tap_module_names:
        if module_name not in modules:
            print(f'WARNING: EfficientAT tap hook did not register, module not found: {module_name}')
            continue
        handles.append(modules[module_name].register_forward_hook(make_hook(module_name)))
    try:
        pooled, debug = extract_efficientat_file(model, mel, file_path, 'default', device, return_debug=True)
    finally:
        for handle in handles:
            handle.remove()
    return captured, pooled, debug


def efficientat_tap_output_row(tap_id, module_name, module, raw_output):
    tensor, tensor_note = first_tensor_like(raw_output)
    row = {
        'tap_id': tap_id,
        'module_name': module_name,
        'module_class': module.__class__.__name__ if module is not None else 'final_default',
        'output_type': type(raw_output).__name__,
        'raw_shape': pd.NA,
        'num_elements': pd.NA,
        'tensor_like': tensor is not None,
        'usable': False,
        'embedding_dim': pd.NA,
        'reason': tensor_note or '',
    }
    if tensor is None:
        return row, None
    row['raw_shape'] = tuple(tensor.shape)
    row['num_elements'] = int(tensor.numel())
    embedding, raw_shape, reason = efficientat_tap_embedding_from_tensor(tensor)
    row['raw_shape'] = raw_shape
    row['reason'] = '; '.join([part for part in [row['reason'], reason] if part])
    if embedding is not None:
        row['usable'] = True
        row['embedding_dim'] = int(embedding.shape[0])
    return row, embedding


def selected_efficientat_taps(model):
    modules = dict(model.named_modules())
    wanted = [
        ('early', 'features.2'),
        ('middle_1', 'features.6'),
        ('middle_2', 'features.10'),
        ('late', 'features.15'),
        ('pre_head', 'features.16'),
        ('final_default', 'final_default'),
    ]
    return [
        {
            'tap_id': tap_id,
            'module_name': module_name,
            'module_class': modules[module_name].__class__.__name__ if module_name in modules else 'final_default',
            'tap_pooling': 'gap',
        }
        for tap_id, module_name in wanted
        if module_name == 'final_default' or module_name in modules
    ]


def extract_efficientat_taps_file(model, mel, file_path, tap_specs, device, return_debug=False):
    module_specs = [spec for spec in tap_specs if spec['module_name'] != 'final_default']
    module_names = [spec['module_name'] for spec in module_specs]
    captured, final_embedding, final_debug = collect_efficientat_tap_outputs(model, mel, file_path, module_names, device)
    modules = dict(model.named_modules())
    embeddings = {}
    debug_rows = []
    for spec in tap_specs:
        tap_id = spec['tap_id']
        module_name = spec['module_name']
        if module_name == 'final_default':
            embedding = final_embedding
            debug = {
                'tap_id': tap_id,
                'module_name': module_name,
                'module_class': 'final_default',
                'raw_shape': final_debug['raw_features_shape'],
                'pooled_embedding_shape': final_embedding.shape,
                'embedding_dim': int(final_embedding.shape[0]),
                'dtype': str(final_embedding.dtype),
                'min': float(np.min(final_embedding)),
                'max': float(np.max(final_embedding)),
                'mean': float(np.mean(final_embedding)),
                'reason': 'model exported final features',
            }
        elif module_name not in captured:
            print(f'WARNING: EfficientAT tap hook did not fire: {tap_id} ({module_name}) for {file_path}')
            continue
        else:
            row, embedding = efficientat_tap_output_row(tap_id, module_name, modules.get(module_name), captured[module_name])
            if embedding is None:
                print(f'WARNING: skip EfficientAT tap {tap_id} ({module_name}) for {file_path}: {row["reason"]}')
                continue
            debug = {
                'tap_id': tap_id,
                'module_name': module_name,
                'module_class': row['module_class'],
                'raw_shape': row['raw_shape'],
                'pooled_embedding_shape': embedding.shape,
                'embedding_dim': int(embedding.shape[0]),
                'dtype': str(embedding.dtype),
                'min': float(np.min(embedding)),
                'max': float(np.max(embedding)),
                'mean': float(np.mean(embedding)),
                'reason': row['reason'],
            }
        if not np.all(np.isfinite(embedding)):
            print(f'WARNING: EfficientAT tap embedding contains NaN/inf: {tap_id} {file_path}')
            continue
        if embedding.shape[0] > 20000 or embedding.shape[0] < 16:
            print(f'WARNING: EfficientAT tap embedding dim is unusable ({embedding.shape[0]}): {tap_id} {file_path}')
            continue
        embeddings[tap_id] = embedding.astype(np.float32)
        debug_rows.append(debug)
    if return_debug:
        return embeddings, debug_rows, final_debug
    return embeddings


def efficientat_tap_cache_path(split_name, split_key, class_name, model_name, tap_id):
    root = f'{split_name}_features_efficientat_{model_name}_tap_{tap_id}'
    save_dir_path = f'temp_dcase2023_{split_key}'
    file_name = f'{split_name}_efficientat_{model_name}_tap_{tap_id}_{class_name}.pkl'
    return os.path.join(FEATURE_CACHE_ROOT, root, save_dir_path, file_name)


def load_or_extract_efficientat_tap_features(model, mel, dataset, split_name, split_key, class_name, model_name, tap_spec, device):
    tap_id = tap_spec['tap_id']
    cache_path = efficientat_tap_cache_path(split_name, split_key, class_name, model_name, tap_id)
    if os.path.exists(cache_path):
        print(f'load EfficientAT tap {split_name} features from: {cache_path}')
        with open(cache_path, 'rb') as f:
            payload = pickle.load(f)
        embeddings = np.asarray(payload['embeddings'], dtype=np.float32)
        print(f'EfficientAT tap {tap_id} {split_name} embeddings shape: {embeddings.shape}')
        return payload

    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    embeddings = []
    single_tap = [tap_spec]
    for file_path in tqdm(dataset.file_list, f'| EfficientAT tap {tap_id} extraction | {split_name} | {class_name} |'):
        tap_embeddings = extract_efficientat_taps_file(model, mel, file_path, single_tap, device)
        if tap_id not in tap_embeddings:
            raise ValueError(f'EfficientAT tap {tap_id} did not produce embedding for {file_path}')
        embeddings.append(tap_embeddings[tap_id])
    embeddings = np.stack(embeddings).astype(np.float32)
    payload = {
        'embeddings': embeddings,
        'file_paths': list(dataset.file_list),
        'labels': list(dataset.label_list),
        'domains': list(getattr(dataset, 'source_list', [pd.NA] * len(dataset.file_list))),
        'section_ids': [section_id_from_file(file_path) for file_path in dataset.file_list],
        'machine': class_name,
        'backend': 'efficientat',
        'model_name': model_name,
        'tap_id': tap_id,
        'module_name': tap_spec['module_name'],
        'tap_pooling': 'gap',
        'embedding_dim': int(embeddings.shape[1]),
    }
    print(f'save EfficientAT tap {tap_id} {split_name} features to: {cache_path}')
    with open(cache_path, 'wb') as f:
        pickle.dump(payload, f)
    print(f'EfficientAT tap {tap_id} {split_name} embeddings shape: {embeddings.shape}')
    return payload


def efficientat_middle2_multiview_cache_path(split_name, split_key, class_name, view):
    root = f'{split_name}_features_efficientat_mn40_as_middle2_{view}'
    save_dir_path = f'temp_dcase2023_{split_key}'
    file_name = f'{split_name}_efficientat_mn40_as_middle2_{view}_{class_name}.pkl'
    return os.path.join(FEATURE_CACHE_ROOT, root, save_dir_path, file_name)


def extract_efficientat_middle2_view_file(model, mel, file_path, view, device, return_debug=False):
    waveform = load_audio_for_efficientat_view(file_path, view)
    waveform_tensor = torch.from_numpy(waveform[None, :]).to(device)
    captured = {}
    modules = dict(model.named_modules())
    module_name = 'features.10'
    if module_name not in modules:
        raise ValueError('EfficientAT middle_2 module features.10 not found')

    def hook(_module, _inputs, output):
        captured[module_name] = output

    handle = modules[module_name].register_forward_hook(hook)
    try:
        with torch.no_grad():
            spec = mel(waveform_tensor)
            _preds, _features = model(spec.unsqueeze(0))
    finally:
        handle.remove()
    if module_name not in captured:
        raise ValueError(f'EfficientAT middle_2 hook did not fire for {file_path}')
    embedding, raw_shape, reason = efficientat_tap_embedding_from_tensor(captured[module_name])
    if embedding is None:
        raise ValueError(f'EfficientAT middle_2 view embedding failed for {file_path} view={view}: {reason}')
    if not np.all(np.isfinite(embedding)):
        print(f'WARNING: EfficientAT middle_2 embedding contains NaN/inf for {file_path} view={view}')
    if return_debug:
        return embedding.astype(np.float32), {
            'waveform_shape': waveform.shape,
            'waveform_min': float(np.min(waveform)),
            'waveform_max': float(np.max(waveform)),
            'spec_shape': tuple(spec.shape),
            'raw_shape': raw_shape,
            'pooled_embedding_shape': embedding.shape,
            'embedding_dtype': str(embedding.dtype),
            'reason': reason,
        }
    return embedding.astype(np.float32)


def load_or_extract_efficientat_middle2_view_features(model, mel, dataset, split_name, split_key, class_name, view, device):
    cache_path = efficientat_middle2_multiview_cache_path(split_name, split_key, class_name, view)
    if os.path.exists(cache_path):
        print(f'load EfficientAT middle_2 {view} {split_name} features from: {cache_path}')
        with open(cache_path, 'rb') as f:
            payload = pickle.load(f)
        embeddings = np.asarray(payload['embeddings'], dtype=np.float32)
        print(f'EfficientAT middle_2 {view} {split_name} embeddings shape: {embeddings.shape}')
        return payload

    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    embeddings = []
    min_values = []
    max_values = []
    for file_path in tqdm(dataset.file_list, f'| EfficientAT middle_2 {view} extraction | {split_name} | {class_name} |'):
        embedding, debug = extract_efficientat_middle2_view_file(model, mel, file_path, view, device, return_debug=True)
        embeddings.append(embedding)
        min_values.append(debug['waveform_min'])
        max_values.append(debug['waveform_max'])
    embeddings = np.stack(embeddings).astype(np.float32)
    if not np.all(np.isfinite(embeddings)):
        print(f'WARNING: EfficientAT middle_2 {view} embeddings contain NaN/inf for {class_name} {split_name}')
    payload = {
        'embeddings': embeddings,
        'file_paths': list(dataset.file_list),
        'labels': list(dataset.label_list),
        'domains': list(getattr(dataset, 'source_list', [pd.NA] * len(dataset.file_list))),
        'section_ids': [section_id_from_file(file_path) for file_path in dataset.file_list],
        'machine': class_name,
        'backend': 'efficientat',
        'model_name': 'mn40_as',
        'tap_id': 'middle_2',
        'module_name': 'features.10',
        'view': view,
        'embedding_dim': int(embeddings.shape[1]),
        'waveform_min': float(np.min(min_values)),
        'waveform_max': float(np.max(max_values)),
    }
    print(f'save EfficientAT middle_2 {view} {split_name} features to: {cache_path}')
    print(f'filter waveform min/max for {class_name} {split_name} {view}: {payload["waveform_min"]} / {payload["waveform_max"]}')
    with open(cache_path, 'wb') as f:
        pickle.dump(payload, f)
    print(f'EfficientAT middle_2 {view} {split_name} embeddings shape: {embeddings.shape}')
    return payload


def robust_z_scores(scores, calibration_scores):
    calibration_scores = np.asarray(calibration_scores, dtype=np.float64)
    scores = np.asarray(scores, dtype=np.float64)
    median = np.median(calibration_scores)
    mad = np.median(np.abs(calibration_scores - median))
    return (scores - median) / (mad + 1e-8), median, mad


def linear_probe_oof_scores(X, y):
    y = np.asarray(y).astype(int)
    scores = np.zeros(len(y), dtype=np.float64)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    for train_idx, valid_idx in skf.split(X, y):
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X[train_idx])
        X_valid = scaler.transform(X[valid_idx])
        clf = LogisticRegression(
            max_iter=5000,
            class_weight="balanced",
            solver="liblinear",
            random_state=0,
        )
        clf.fit(X_train, y[train_idx])
        scores[valid_idx] = clf.predict_proba(X_valid)[:, 1]
    return scores


def generate_boundary_pseudo_pca(fit_pca, lo, hi, sigma, rng):
    kept_batches = []
    total_generated = 0
    total_kept = 0
    n_fit = len(fit_pca)
    max_generated = 100 * n_fit
    while total_kept < n_fit and total_generated < max_generated:
        candidates = fit_pca + sigma * rng.normal(size=fit_pca.shape)
        total_generated += len(candidates)
        candidate_dist = knn_scores_numpy(fit_pca, candidates)
        keep_mask = (candidate_dist >= lo) & (candidate_dist <= hi)
        kept = candidates[keep_mask]
        if len(kept) > 0:
            kept_batches.append(kept)
            total_kept += len(kept)
        if total_kept >= n_fit:
            break
    if len(kept_batches) == 0:
        return np.empty((0, fit_pca.shape[1]), dtype=fit_pca.dtype), total_generated, total_kept
    kept_candidates = np.concatenate(kept_batches, axis=0)
    return kept_candidates[:n_fit], total_generated, total_kept


def generate_radius_boundary_pseudo_pca(fit_pca, lo, hi, rng):
    kept_batches = []
    candidate_dist_batches = []
    total_generated = 0
    total_kept = 0
    n_fit = len(fit_pca)
    max_generated = 100 * n_fit
    while total_kept < n_fit and total_generated < max_generated:
        direction = rng.normal(size=fit_pca.shape)
        direction_norm = np.linalg.norm(direction, axis=1, keepdims=True) + 1e-12
        direction = direction / direction_norm
        radius = rng.uniform(lo, hi, size=(n_fit, 1))
        candidates = fit_pca + radius * direction
        total_generated += len(candidates)
        candidate_dist = knn_scores_numpy(fit_pca, candidates)
        candidate_dist_batches.append(candidate_dist)
        keep_mask = (candidate_dist >= lo) & (candidate_dist <= hi)
        kept = candidates[keep_mask]
        if len(kept) > 0:
            kept_batches.append(kept)
            total_kept += len(kept)
    all_candidate_dist = np.concatenate(candidate_dist_batches) if len(candidate_dist_batches) > 0 else np.array([])
    if len(kept_batches) == 0:
        return np.empty((0, fit_pca.shape[1]), dtype=fit_pca.dtype), total_generated, total_kept, all_candidate_dist
    kept_candidates = np.concatenate(kept_batches, axis=0)
    return kept_candidates[:n_fit], total_generated, total_kept, all_candidate_dist


device = "cpu" if args.use_yamnet else ("cuda" if torch.cuda.is_available() else "cpu")
if model is not None:
    model.to(device)
    model.eval()

df_log = pd.DataFrame()
df_log_wo_norm = pd.DataFrame()
comparison_rows = []
all_machines_best_rows = []
all_machines_hard_rows = []
all_machines_layer_rows = []
all_machines_layer_hard_rows = []
yamnet_comparison_rows = []
yamnet_hard_rows = []
efficientat_comparison_rows = []
efficientat_hard_rows = []
efficientat_tap_sweep_rows = []
efficientat_tap_hard_rows = []
efficientat_multiview_rows = []
efficientat_multiview_hard_rows = []

if args.frame_level_comparison:
    score_variants = [
        {'variant': 'baseline_temporal', 'mode': 'clip_level', 'aggregation': None, 'needs_frame_features': False},
        {'variant': 'frame_max', 'mode': 'frame_level', 'aggregation': 'max', 'needs_frame_features': True},
        {'variant': 'frame_p90', 'mode': 'frame_level', 'aggregation': 'p90', 'needs_frame_features': True},
        {'variant': 'frame_p95', 'mode': 'frame_level', 'aggregation': 'p95', 'needs_frame_features': True},
        {'variant': 'frame_mean', 'mode': 'frame_level', 'aggregation': 'mean', 'needs_frame_features': True},
    ]
elif scoring_mode == 'frame_level':
    score_variants = [
        {'variant': f'frame_{frame_aggregation}', 'mode': 'frame_level', 'aggregation': frame_aggregation, 'needs_frame_features': True},
    ]
else:
    score_variants = [
        {'variant': 'baseline_temporal' if temporal_pooling else f'{pooling_feature}_clip', 'mode': 'clip_level', 'aggregation': None, 'needs_frame_features': False},
    ]

from sklearn.preprocessing import LabelEncoder

# ======= Evaluation =======
machine_names = np.unique(train_data["machine_names"])
if args.machine_filter is not None:
    machine_names = np.array([m for m in machine_names if m == args.machine_filter])
    if len(machine_names) == 0:
        raise ValueError(f'Machine filter did not match any machine: {args.machine_filter}')
print(f'machine names: {machine_names}')

if args.efficientat_scout:
    os.makedirs('results', exist_ok=True)
    requested_repo = os.path.normpath(args.efficientat_repo_dir)
    resolved_repo, repo_warning = resolve_efficientat_repo_dir(args.efficientat_repo_dir)
    weight_path = efficientat_weight_path(args.efficientat_weights_dir, args.efficientat_model_name)
    report_lines = [
        '# EfficientAT Backend Scout',
        '',
        f'- Requested repo dir: `{requested_repo}`',
        f'- Resolved repo dir: `{resolved_repo}`',
        f'- EfficientAT repo exists: `{os.path.exists(os.path.join(resolved_repo, "inference.py"))}`',
        f'- Requested checkpoint: `{weight_path}`',
        f'- Checkpoint exists: `{os.path.exists(weight_path)}`',
        f'- Import status: `{"failed" if efficientat_setup_error else "ok"}`',
        f'- Setup problem: `{efficientat_setup_error}`' if efficientat_setup_error else '- Setup problem: `none`',
        f'- Repo warning: `{repo_warning}`' if repo_warning else '- Repo warning: `none`',
        '',
        '## Model And Checkpoint Loading',
        '',
        '- Loader pattern: `get_mobilenet(width_mult=NAME_TO_WIDTH(model_name), pretrained_name=None, strides=[2, 2, 2, 2], head_type="mlp")`',
        f'- Model name: `{args.efficientat_model_name}`',
        f'- Width multiplier: `{efficientat_load_info.get("width_mult", pd.NA)}`',
        f'- Checkpoint format: `{efficientat_load_info.get("checkpoint_format", pd.NA)}`',
        f'- Missing checkpoint keys: `{len(efficientat_load_info.get("missing_keys", []))}`',
        f'- Unexpected checkpoint keys: `{len(efficientat_load_info.get("unexpected_keys", []))}`',
        '',
        '## Audio Preprocessing',
        '',
        '- EfficientAT `inference.py` loads mono audio at 32000 Hz.',
        '- Mel frontend: `AugmentMelSTFT(n_mels=128, sr=32000, win_length=800, hopsize=320)`.',
        '- DCASE clips are resampled to 32000 Hz and pad/trimmed to 320000 samples.',
        '- Forward call: `spec = mel(waveform); preds, features = model(spec.unsqueeze(0))`.',
        '',
        '## Feature Shapes',
        '',
    ]
    if efficientat_setup_error is None:
        dry_machine = 'grinder'
        train_machine_mask = np.asarray(train_data['machine_names']) == dry_machine
        if not np.any(train_machine_mask):
            report_lines.append('- Shape probe: `skipped, grinder train clip not found`')
        else:
            train_file = np.asarray(train_data['file_list'])[train_machine_mask][0]
            pooled, debug = extract_efficientat_file(
                efficientat_model,
                efficientat_mel,
                train_file,
                args.efficientat_pooling,
                efficientat_device,
                return_debug=True,
            )
            report_lines.extend([
                f'- Shape probe file: `{train_file}`',
                f'- Waveform shape: `{debug["waveform_shape"]}`',
                f'- Mel/spec shape: `{debug["spec_shape"]}`',
                f'- Raw preds shape: `{debug["preds_shape"]}`',
                f'- Raw features shape: `{debug["raw_features_shape"]}`',
                f'- Final embedding shape: `{debug["pooled_embedding_shape"]}`',
                f'- Final embedding dim: `{pooled.shape[0]}`',
                f'- Final embedding dtype: `{debug["embedding_dtype"]}`',
            ])
    else:
        report_lines.append('- Shape probe: `skipped because EfficientAT setup failed`')
    report_lines.extend([
        '',
        '## Cache Paths',
        '',
        f'- Train cache: `{efficientat_cache_path("train", train_split, "grinder", args.efficientat_model_name, args.efficientat_pooling)}`',
        f'- Test cache: `{efficientat_cache_path("test", eval_split, "grinder", args.efficientat_model_name, args.efficientat_pooling)}`',
        '',
        '## Dependency Notes',
        '',
        '- The script temporarily prepends the EfficientAT repo to `sys.path` and imports `helpers.utils`, `models.mn.model`, and `models.preprocess`.',
        '- No packages are installed by this script.',
    ])
    scout_path = 'results/efficientat_backend_scout.md'
    with open(scout_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(report_lines) + '\n')
    print(f'Save EfficientAT backend scout to {scout_path}')
    if efficientat_setup_error is not None:
        raise SystemExit(1)
    raise SystemExit

if args.efficientat_tap_scout:
    os.makedirs('results', exist_ok=True)
    if efficientat_setup_error is not None:
        print(f'EfficientAT tap scout cannot continue: {efficientat_setup_error}')
        raise SystemExit(1)
    dry_machine = 'grinder'
    train_machine_mask = np.asarray(train_data['machine_names']) == dry_machine
    if not np.any(train_machine_mask):
        raise ValueError('EfficientAT tap scout requires a grinder train clip.')
    train_file = np.asarray(train_data['file_list'])[train_machine_mask][0]
    modules = dict(efficientat_model.named_modules())
    candidate_names = efficientat_tap_candidate_module_names(efficientat_model)
    captured, final_embedding, final_debug = collect_efficientat_tap_outputs(
        efficientat_model,
        efficientat_mel,
        train_file,
        candidate_names,
        efficientat_device,
    )
    rows = []
    for module_name in candidate_names:
        if module_name not in captured:
            rows.append({
                'tap_id': module_name.replace('.', '_'),
                'module_name': module_name,
                'module_class': modules[module_name].__class__.__name__,
                'output_type': 'missing',
                'raw_shape': pd.NA,
                'num_elements': pd.NA,
                'tensor_like': False,
                'usable': False,
                'embedding_dim': pd.NA,
                'reason': 'hook did not fire',
            })
            print(f'WARNING: EfficientAT tap scout hook did not fire: {module_name}')
            continue
        row, _ = efficientat_tap_output_row(
            module_name.replace('.', '_'),
            module_name,
            modules.get(module_name),
            captured[module_name],
        )
        rows.append(row)
    rows.append({
        'tap_id': 'final_default',
        'module_name': 'final_default',
        'module_class': 'final_default',
        'output_type': 'Tensor',
        'raw_shape': final_debug['raw_features_shape'],
        'num_elements': int(np.prod(final_debug['raw_features_shape'])),
        'tensor_like': True,
        'usable': True,
        'embedding_dim': int(final_embedding.shape[0]),
        'reason': 'model exported final features',
    })
    scout_df = pd.DataFrame(rows)
    scout_csv_path = 'results/efficientat_tap_scout_mn40.csv'
    scout_md_path = 'results/efficientat_tap_scout_mn40.md'
    scout_df.to_csv(scout_csv_path, index=False)

    selected_df = pd.DataFrame(selected_efficientat_taps(efficientat_model))
    report_lines = [
        '# EfficientAT Tap Scout mn40_as',
        '',
        f'- Model name: `{args.efficientat_model_name}`',
        f'- Repo dir: `{efficientat_load_info["repo_dir"]}`',
        f'- Weight path: `{efficientat_load_info["weight_path"]}`',
        f'- Probe clip: `{train_file}`',
        f'- Forward signature: `{efficientat_load_info["model_forward_signature"]}`',
        f'- Tap pooling: `gap`',
        f'- Candidate hooked modules: `{len(candidate_names)}`',
        '',
        '## Selected First-Sweep Taps',
        '',
    ]
    for _, row in selected_df.iterrows():
        match = scout_df[scout_df['module_name'] == row['module_name']]
        if row['module_name'] == 'final_default':
            raw_shape = final_debug['raw_features_shape']
            embedding_dim = final_embedding.shape[0]
            reason = 'current final/default feature'
        elif len(match) > 0:
            raw_shape = match.iloc[0]['raw_shape']
            embedding_dim = match.iloc[0]['embedding_dim']
            reason = match.iloc[0]['reason']
        else:
            raw_shape = pd.NA
            embedding_dim = pd.NA
            reason = 'not present in scout rows'
        report_lines.append(f'- `{row["tap_id"]}`: `{row["module_name"]}` ({row["module_class"]}), raw `{raw_shape}`, dim `{embedding_dim}`, {reason}')
    report_lines.extend([
        '',
        '## Candidate Rows',
        '',
        '```',
        scout_df.to_string(index=False),
        '```',
    ])
    with open(scout_md_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(report_lines) + '\n')
    print(f'Save EfficientAT tap scout markdown to {scout_md_path}')
    print(f'Save EfficientAT tap scout CSV to {scout_csv_path}')
    raise SystemExit

if args.yamnet_dry_run:
    dry_machine = 'grinder'
    train_machine_mask = np.asarray(train_data['machine_names']) == dry_machine
    test_machine_mask = np.asarray(test_data['machine_names']) == dry_machine
    if not np.any(train_machine_mask) or not np.any(test_machine_mask):
        raise ValueError('YAMNet dry run requires grinder train and test clips.')
    train_file = np.asarray(train_data['file_list'])[train_machine_mask][0]
    test_file = np.asarray(test_data['file_list'])[test_machine_mask][0]
    for split_name, split_key, file_path in [
        ('train', train_split, train_file),
        ('test', eval_split, test_file),
    ]:
        pooled, debug = extract_yamnet_file(
            yamnet_model,
            file_path,
            args.yamnet_pooling,
            audio_length=audio_length,
            return_debug=True,
        )
        print(f'\nYAMNet dry run {split_name}: {file_path}')
        print(f'waveform shape: {debug["waveform_shape"]}')
        print(f'waveform min/max: {debug["waveform_min"]} / {debug["waveform_max"]}')
        print(f'scores shape: {debug["scores_shape"]}')
        print(f'frame embeddings shape: {debug["frame_embeddings_shape"]}')
        print(f'pooled embedding shape: {debug["pooled_embedding_shape"]}')
        print(f'spectrogram shape: {debug["spectrogram_shape"]}')
        print(f'embedding dtype: {debug["embedding_dtype"]}')
        print(f'cache path: {yamnet_cache_path(split_name, split_key, dry_machine, args.yamnet_pooling)}')
    raise SystemExit

if args.efficientat_dry_run:
    if efficientat_setup_error is not None:
        print(f'EfficientAT dry run cannot continue: {efficientat_setup_error}')
        raise SystemExit(1)
    dry_machine = 'grinder'
    train_machine_mask = np.asarray(train_data['machine_names']) == dry_machine
    test_machine_mask = np.asarray(test_data['machine_names']) == dry_machine
    if not np.any(train_machine_mask) or not np.any(test_machine_mask):
        raise ValueError('EfficientAT dry run requires grinder train and test clips.')
    train_file = np.asarray(train_data['file_list'])[train_machine_mask][0]
    test_file = np.asarray(test_data['file_list'])[test_machine_mask][0]
    print(f'\nEfficientAT dry run')
    print(f'model name: {args.efficientat_model_name}')
    print(f'repo dir: {efficientat_load_info["repo_dir"]}')
    print(f'weight path: {efficientat_load_info["weight_path"]}')
    print(f'device: {efficientat_device}')
    for split_name, split_key, file_path in [
        ('train', train_split, train_file),
        ('test', eval_split, test_file),
    ]:
        pooled, debug = extract_efficientat_file(
            efficientat_model,
            efficientat_mel,
            file_path,
            args.efficientat_pooling,
            efficientat_device,
            return_debug=True,
        )
        print(f'\nEfficientAT dry run {split_name}: {file_path}')
        print(f'waveform shape: {debug["waveform_shape"]}')
        print(f'mel/spec shape: {debug["spec_shape"]}')
        print(f'preds shape: {debug["preds_shape"]}')
        print(f'raw features shape: {debug["raw_features_shape"]}')
        print(f'pooled embedding shape: {debug["pooled_embedding_shape"]}')
        print(f'embedding dim: {pooled.shape[0]}')
        print(f'dtype: {debug["embedding_dtype"]}')
        print(f'cache path: {efficientat_cache_path(split_name, split_key, dry_machine, args.efficientat_model_name, args.efficientat_pooling)}')
    raise SystemExit

if args.efficientat_tap_dry_run:
    os.makedirs('results', exist_ok=True)
    if efficientat_setup_error is not None:
        print(f'EfficientAT tap dry run cannot continue: {efficientat_setup_error}')
        raise SystemExit(1)
    dry_machine = 'grinder'
    train_machine_mask = np.asarray(train_data['machine_names']) == dry_machine
    test_machine_mask = np.asarray(test_data['machine_names']) == dry_machine
    if not np.any(train_machine_mask) or not np.any(test_machine_mask):
        raise ValueError('EfficientAT tap dry run requires grinder train and test clips.')
    train_file = np.asarray(train_data['file_list'])[train_machine_mask][0]
    test_file = np.asarray(test_data['file_list'])[test_machine_mask][0]
    tap_specs = selected_efficientat_taps(efficientat_model)
    selected_rows = []
    print('\nEfficientAT tap dry run')
    print(f'model name: {args.efficientat_model_name}')
    print(f'repo dir: {efficientat_load_info["repo_dir"]}')
    print(f'weight path: {efficientat_load_info["weight_path"]}')
    print(f'device: {efficientat_device}')
    print(f'tap count: {len(tap_specs)}')
    for split_name, file_path in [('train', train_file), ('test', test_file)]:
        embeddings, debug_rows, _ = extract_efficientat_taps_file(
            efficientat_model,
            efficientat_mel,
            file_path,
            tap_specs,
            efficientat_device,
            return_debug=True,
        )
        print(f'\nEfficientAT tap dry run {split_name}: {file_path}')
        for debug in debug_rows:
            print(f'tap name: {debug["tap_id"]}')
            print(f'module name: {debug["module_name"]}')
            print(f'raw output shape: {debug["raw_shape"]}')
            print(f'pooled embedding shape: {debug["pooled_embedding_shape"]}')
            print(f'embedding dim: {debug["embedding_dim"]}')
            print(f'dtype: {debug["dtype"]}')
            print(f'min/max/mean: {debug["min"]} / {debug["max"]} / {debug["mean"]}')
            if split_name == 'train':
                selected_rows.append({
                    'tap_id': debug['tap_id'],
                    'module_name': debug['module_name'],
                    'module_class': debug['module_class'],
                    'raw_shape': debug['raw_shape'],
                    'embedding_dim': debug['embedding_dim'],
                    'selected': debug['tap_id'] in embeddings,
                    'reason': debug['reason'],
                })
    selected_path = 'results/efficientat_tap_selected_mn40.csv'
    pd.DataFrame(selected_rows).to_csv(selected_path, index=False)
    print(f'Save selected EfficientAT tap list to {selected_path}')
    raise SystemExit

beats_layer4_reference_by_machine = {}
yamnet_reference_by_machine = {}
efficientat_final_reference_by_machine = {}
if args.yamnet_refined_comparison or args.efficientat_refined_comparison or args.efficientat_tap_sweep or args.efficientat_multiview_sweep:
    beats_reference_path = 'results/all_machines_layer_sweep_refined_layer3_6.csv'
    if os.path.exists(beats_reference_path):
        beats_reference_df = pd.read_csv(beats_reference_path)
        beats_reference_df = beats_reference_df[
            (beats_reference_df['variant'] == 'refined_100src_hard40_mix1')
            & (beats_reference_df['layer'] == 4)
        ]
        beats_layer4_reference_by_machine = {
            row['machine']: row.to_dict()
            for _, row in beats_reference_df.iterrows()
        }
        print(f'Loaded BEATs layer-4 refined reference from {beats_reference_path}')
    else:
        print(f'WARNING: BEATs layer-4 refined reference CSV not found: {beats_reference_path}. Continuing without BEATs reference.')
if args.efficientat_refined_comparison or args.efficientat_tap_sweep or args.efficientat_multiview_sweep:
    yamnet_reference_path = 'results/yamnet_refined_vs_beats_layer4_all_machines.csv'
    if os.path.exists(yamnet_reference_path):
        yamnet_reference_df = pd.read_csv(yamnet_reference_path)
        yamnet_reference_df = yamnet_reference_df[
            yamnet_reference_df['variant'] == 'yamnet_refined_100src_hard40_mix1'
        ]
        yamnet_reference_by_machine = {
            row['machine']: row.to_dict()
            for _, row in yamnet_reference_df.iterrows()
        }
        print(f'Loaded YAMNet refined reference from {yamnet_reference_path}')
    else:
        print(f'WARNING: YAMNet refined reference CSV not found: {yamnet_reference_path}. Continuing without YAMNet reference.')
if args.efficientat_tap_sweep:
    efficientat_final_reference_path = 'results/efficientat_mn40_refined_vs_beats_yamnet_all_machines.csv'
    if os.path.exists(efficientat_final_reference_path):
        efficientat_final_reference_df = pd.read_csv(efficientat_final_reference_path)
        efficientat_final_reference_df = efficientat_final_reference_df[
            efficientat_final_reference_df['variant'] == 'efficientat_refined_100src_hard40_mix1'
        ]
        efficientat_final_reference_by_machine = {
            row['machine']: row.to_dict()
            for _, row in efficientat_final_reference_df.iterrows()
        }
        print(f'Loaded EfficientAT final/default reference from {efficientat_final_reference_path}')
    else:
        print(f'WARNING: EfficientAT final/default reference CSV not found: {efficientat_final_reference_path}. Continuing without final/default reference.')

for class_name in machine_names:

    train_dataset = AudioDataset(
        file_list=train_data["file_list"], 
        label_list=train_data["label_list"], 
        machine_list=train_data["machine_names"], 
        source_list=train_data["source_list"],
        machine_name=class_name,
        audio_length=audio_length,
    )
    test_dataset = AudioDataset(
        file_list=test_data["file_list"], 
        label_list=test_data["label_list"], 
        machine_list=test_data["machine_names"],
        source_list=test_data["source_list"],
        machine_name=class_name,
        audio_length=audio_length,
    )
    train_class_ids_machine = train_file_attrs[train_machine_names == class_name]
    all_attrs = np.concatenate([train_class_ids_machine]) 
    label_encoder = LabelEncoder()
    label_encoder.fit(all_attrs)
    train_class_ids = label_encoder.transform(train_class_ids_machine)

    class_tensor = torch.from_numpy(train_class_ids)
    unique_class_tensor = torch.unique(class_tensor)
    # print(f'unique class tensor: {unique_class_tensor}')

    train_dataloader = DataLoader(train_dataset, batch_size=batch_size, pin_memory=False)
    test_dataloader = DataLoader(test_dataset, batch_size=batch_size, pin_memory=False)
    print(f'class name: {class_name}')

    if args.efficientat_multiview_sweep:
        if efficientat_setup_error is not None:
            print(f'EfficientAT multiview sweep cannot continue: {efficientat_setup_error}')
            raise SystemExit(1)
        views = ['raw', 'lowpass_2000', 'bandpass_500_4000', 'highpass_1000']
        fusion_variants = [
            ('raw_only', ['raw']),
            ('raw_lowpass_mean', ['raw', 'lowpass_2000']),
            ('raw_bandpass_mean', ['raw', 'bandpass_500_4000']),
            ('raw_highpass_mean', ['raw', 'highpass_1000']),
            ('raw_lowpass_bandpass_mean', ['raw', 'lowpass_2000', 'bandpass_500_4000']),
            ('raw_highpass_bandpass_mean', ['raw', 'highpass_1000', 'bandpass_500_4000']),
            ('raw_all_mean', ['raw', 'lowpass_2000', 'bandpass_500_4000', 'highpass_1000']),
        ]
        train_payloads = {}
        test_payloads = {}
        for view in views:
            train_payloads[view] = load_or_extract_efficientat_middle2_view_features(
                efficientat_model,
                efficientat_mel,
                train_dataset,
                'train',
                train_split,
                class_name,
                view,
                efficientat_device,
            )
            test_payloads[view] = load_or_extract_efficientat_middle2_view_features(
                efficientat_model,
                efficientat_mel,
                test_dataset,
                'test',
                eval_split,
                class_name,
                view,
                efficientat_device,
            )
            print(f'machine: {class_name}')
            print(f'view: {view}')
            print(f'embedding_dim: {np.asarray(train_payloads[view]["embeddings"]).shape[1]}')
            print(f'filter waveform min/max: {train_payloads[view].get("waveform_min", pd.NA)} / {train_payloads[view].get("waveform_max", pd.NA)}')

        raw_train_payload = train_payloads['raw']
        raw_test_payload = test_payloads['raw']
        y_test = np.asarray(raw_test_payload['labels']).astype(int)
        test_domains = np.asarray(raw_test_payload['domains'])
        test_is_source = test_domains == 'source'
        test_files = np.asarray(raw_test_payload['file_paths'])
        train_domains = np.asarray(raw_train_payload['domains'])
        train_labels = np.asarray(raw_train_payload['labels']).astype(int)
        source_train_idx = np.where((train_domains == 'source') & (train_labels == 0))[0]
        target_train_idx = np.where((train_domains == 'target') & (train_labels == 0))[0]
        if len(source_train_idx) == 0 or len(target_train_idx) == 0:
            print(f'WARNING: skip {class_name}: missing source or target official normal train clips')
            continue

        source_count = min(100, len(source_train_idx))
        normal_idx = np.where(y_test == 0)[0]
        hard_K = min(40, len(normal_idx))
        rng = np.random.default_rng(args.random_seed)
        sampled_source_idx = rng.permutation(source_train_idx)[:source_count]
        X_raw_train = np.asarray(raw_train_payload['embeddings'], dtype=np.float32)
        X_raw_test = np.asarray(raw_test_payload['embeddings'], dtype=np.float32)
        raw_source_small_bank = X_raw_train[sampled_source_idx]
        raw_target_official_bank = X_raw_train[target_train_idx]
        raw_hard_rank_details = genrep_domain_normalized_details(
            raw_source_small_bank,
            raw_target_official_bank,
            X_raw_test,
            knn_k=1,
        )
        raw_hard_scores = raw_hard_rank_details['scores']
        hard_order = normal_idx[np.argsort(-raw_hard_scores[normal_idx])]
        selected_hard_idx = hard_order[:hard_K]
        hard_source_idx = selected_hard_idx[test_is_source[selected_hard_idx]]
        hard_target_idx = selected_hard_idx[~test_is_source[selected_hard_idx]]
        print(f'hard normals selected: {len(selected_hard_idx)}')
        for rank, test_idx in enumerate(selected_hard_idx, start=1):
            domain = test_domains[test_idx]
            efficientat_multiview_hard_rows.append({
                'machine': class_name,
                'rank': rank,
                'file_path': test_files[test_idx],
                'section_id': section_id_from_file(test_files[test_idx]),
                'domain': domain,
                'raw_score': raw_hard_scores[test_idx],
                'bank_type': domain,
                'excluded_from_eval': True,
            })

        eval_mask = np.ones(len(y_test), dtype=bool)
        eval_mask[selected_hard_idx] = False
        y_eval = y_test[eval_mask]
        beats_reference_row = beats_layer4_reference_by_machine.get(class_name)
        if beats_reference_row is not None and pd.notna(beats_reference_row['num_memory_vectors']):
            beats_reference_memory = beats_reference_row['num_memory_vectors']
        else:
            beats_reference_memory = 180
            print(f'WARNING: BEATs layer-4 refined memory unavailable for {class_name}; using 180 vectors for cost proxy.')

        per_view = {}
        for view in views:
            X_train = np.asarray(train_payloads[view]['embeddings'], dtype=np.float32)
            X_test = np.asarray(test_payloads[view]['embeddings'], dtype=np.float32)
            embedding_dim = X_train.shape[1]
            if not np.all(np.isfinite(X_train)) or not np.all(np.isfinite(X_test)):
                print(f'WARNING: EfficientAT multiview embeddings contain NaN/inf for {class_name} {view}')
            source_small_bank = X_train[sampled_source_idx]
            target_refined_parts = [X_train[target_train_idx]]
            source_refined_parts = [source_small_bank]
            if len(hard_source_idx) > 0:
                source_refined_parts.append(X_test[hard_source_idx])
            if len(hard_target_idx) > 0:
                target_refined_parts.append(X_test[hard_target_idx])
            source_refined_bank = np.concatenate(source_refined_parts, axis=0)
            target_refined_original = np.concatenate(target_refined_parts, axis=0)
            target_refined_bank, num_target_mixed = add_efficientat_mixed_target_features(
                source_refined_bank,
                target_refined_original,
                1,
            )
            details = genrep_domain_normalized_details(
                source_refined_bank,
                target_refined_bank,
                X_test[eval_mask],
                knn_k=1,
            )
            eval_scores = details['scores']
            calibration_idx = np.setdiff1d(source_train_idx, sampled_source_idx, assume_unique=False)
            calibration_parts = []
            if len(calibration_idx) > 0:
                calibration_parts.append(X_train[calibration_idx])
            if len(target_train_idx) > 0:
                calibration_parts.append(X_train[target_train_idx])
            if len(calibration_parts) > 0:
                calibration_X = np.concatenate(calibration_parts, axis=0)
                calibration_details = genrep_domain_normalized_details(
                    source_refined_bank,
                    target_refined_bank,
                    calibration_X,
                    knn_k=1,
                )
                calibration_scores = calibration_details['scores']
            else:
                print(f'WARNING: calibration pool is empty for {class_name} {view}; using memory self-score statistics.')
                memory_self = np.concatenate([source_refined_bank, target_refined_original], axis=0)
                calibration_details = genrep_domain_normalized_details(
                    source_refined_bank,
                    target_refined_bank,
                    memory_self,
                    knn_k=1,
                )
                calibration_scores = calibration_details['scores']
            z_scores, cal_median, cal_mad = robust_z_scores(eval_scores, calibration_scores)
            per_view[view] = {
                'scores': eval_scores,
                'z_scores': z_scores,
                'embedding_dim': embedding_dim,
                'num_source_normals': len(source_refined_bank),
                'num_target_original': len(target_refined_original),
                'num_target_mixed': num_target_mixed,
                'memory_vectors': len(source_refined_bank) + len(target_refined_bank),
                'cal_median': cal_median,
                'cal_mad': cal_mad,
            }
            print(f'memory vectors per view: {view} {per_view[view]["memory_vectors"]}')

        raw_only_metrics = None
        for fusion_variant, views_used in fusion_variants:
            fused_scores = np.mean(np.stack([per_view[view]['z_scores'] for view in views_used], axis=0), axis=0)
            metrics = safe_ranking_metrics(y_eval, fused_scores)
            if pd.notna(metrics['AUC']) and metrics['AUC'] < 0.5:
                print(f'WARNING: AUC below 0.5 for {class_name} {fusion_variant}. Check score direction or model failure.')
            num_views = len(views_used)
            raw_view_info = per_view['raw']
            memory_vectors_per_view = raw_view_info['memory_vectors']
            embedding_dim_per_view = raw_view_info['embedding_dim']
            relative_distance_cost = (
                num_views * memory_vectors_per_view * embedding_dim_per_view
            ) / (beats_reference_memory * 6144)
            row = {
                'machine': class_name,
                'backend': 'efficientat',
                'model_name': 'mn40_as',
                'tap_id': 'middle_2',
                'fusion_variant': fusion_variant,
                'views_used': '+'.join(views_used),
                'fusion_method': 'robust_z_mean',
                'oracle_ablation': True,
                'source_count': source_count,
                'hard_K': hard_K,
                'mix_Ks': 1,
                'knn_k': 1,
                'embedding_dim_per_view': embedding_dim_per_view,
                'num_views': num_views,
                'num_source_normals': raw_view_info['num_source_normals'],
                'num_target_original': raw_view_info['num_target_original'],
                'num_target_mixed': raw_view_info['num_target_mixed'],
                'num_memory_vectors_per_view': memory_vectors_per_view,
                'total_memory_vectors_across_views': num_views * memory_vectors_per_view,
                'relative_distance_cost_vs_beats_layer4_refined': relative_distance_cost,
                'num_test_normals_eval': int(np.sum(y_eval == 0)),
                'num_test_anomalies_eval': int(np.sum(y_eval != 0)),
            }
            row.update(metrics)
            efficientat_multiview_rows.append(row)
            if fusion_variant == 'raw_only':
                raw_only_metrics = metrics
                print(f'raw_only pAUC: {metrics["pAUC"]}')
                print(f'raw_only Recall@5%FPR: {metrics["Recall@5%FPR"]}')
                tap_ref_path = 'results/efficientat_mn40_tap_sweep_all_machines.csv'
                if os.path.exists(tap_ref_path):
                    tap_ref_df = pd.read_csv(tap_ref_path)
                    tap_ref_df = tap_ref_df[
                        (tap_ref_df['machine'] == class_name)
                        & (tap_ref_df['tap_id'] == 'middle_2')
                        & (tap_ref_df['variant'] == 'efficientat_tap_refined_100src_hard40_mix1')
                    ]
                    if len(tap_ref_df) > 0:
                        ref_row = tap_ref_df.iloc[0]
                        if abs(metrics['pAUC'] - ref_row['pAUC']) > 0.02 or abs(metrics['Recall@5%FPR'] - ref_row['Recall@5%FPR']) > 0.05:
                            print(f'WARNING: raw_only differs substantially from previous EfficientAT middle_2 result for {class_name}.')
            else:
                print(f'fusion {fusion_variant} pAUC / Recall@5%FPR: {metrics["pAUC"]} / {metrics["Recall@5%FPR"]}')
                print(f'relative distance cost: {relative_distance_cost}')
        continue

    if args.efficientat_tap_sweep:
        if efficientat_setup_error is not None:
            print(f'EfficientAT tap sweep cannot continue: {efficientat_setup_error}')
            raise SystemExit(1)
        tap_specs = selected_efficientat_taps(efficientat_model)
        if len(tap_specs) == 0:
            raise ValueError('No EfficientAT tap specs were selected.')
        for tap_spec in tap_specs:
            tap_id = tap_spec['tap_id']
            module_name = tap_spec['module_name']
            train_payload = load_or_extract_efficientat_tap_features(
                efficientat_model,
                efficientat_mel,
                train_dataset,
                'train',
                train_split,
                class_name,
                args.efficientat_model_name,
                tap_spec,
                efficientat_device,
            )
            test_payload = load_or_extract_efficientat_tap_features(
                efficientat_model,
                efficientat_mel,
                test_dataset,
                'test',
                eval_split,
                class_name,
                args.efficientat_model_name,
                tap_spec,
                efficientat_device,
            )
            X_train = np.asarray(train_payload['embeddings'], dtype=np.float32)
            X_test = np.asarray(test_payload['embeddings'], dtype=np.float32)
            embedding_dim = X_train.shape[1]
            if embedding_dim > 20000 or embedding_dim < 16:
                print(f'WARNING: EfficientAT tap embedding dim is unusable ({embedding_dim}) for {class_name} {tap_id}')
                continue
            if not np.all(np.isfinite(X_train)) or not np.all(np.isfinite(X_test)):
                print(f'WARNING: EfficientAT tap embeddings contain NaN/inf for {class_name} {tap_id}')
                continue

            y_test = np.asarray(test_payload['labels']).astype(int)
            test_domains = np.asarray(test_payload['domains'])
            test_is_source = test_domains == 'source'
            test_files = np.asarray(test_payload['file_paths'])
            train_domains = np.asarray(train_payload['domains'])
            train_labels = np.asarray(train_payload['labels']).astype(int)

            source_train_idx = np.where((train_domains == 'source') & (train_labels == 0))[0]
            target_train_idx = np.where((train_domains == 'target') & (train_labels == 0))[0]
            if len(source_train_idx) == 0 or len(target_train_idx) == 0:
                print(f'WARNING: skip {class_name} {tap_id}: missing source or target official normal train clips')
                continue

            normal_idx = np.where(y_test == 0)[0]
            source_count_requested = 100
            hard_K_requested = 40
            source_count_used = min(source_count_requested, len(source_train_idx))
            hard_K_used = min(hard_K_requested, len(normal_idx))
            if len(source_train_idx) < source_count_requested:
                print(f'WARNING: {class_name} {tap_id} has only {len(source_train_idx)} source normals; using all available.')
            if len(normal_idx) < hard_K_requested:
                print(f'WARNING: {class_name} {tap_id} has only {len(normal_idx)} confirmed-normal test clips; using all available as hard normals.')

            beats_reference_row = beats_layer4_reference_by_machine.get(class_name)
            beats_reference_memory = beats_reference_row['num_memory_vectors'] if beats_reference_row is not None else np.nan

            def make_tap_sweep_row(
                    variant,
                    oracle_ablation,
                    source_count_used_value,
                    hard_K_used_value,
                    hard_source_count,
                    hard_target_count,
                    mix_Ks,
                    source_bank_current,
                    target_original_current,
                    target_bank_current,
                    num_target_mixed,
                    eval_mask,
            ):
                y_eval = y_test[eval_mask]
                X_eval = X_test[eval_mask]
                details = genrep_domain_normalized_details(
                    source_bank_current,
                    target_bank_current,
                    X_eval,
                    knn_k=1,
                )
                scores = details['scores']
                row = {
                    'machine': class_name,
                    'backend': 'efficientat',
                    'model_name': args.efficientat_model_name,
                    'tap_id': tap_id,
                    'module_name': module_name,
                    'tap_pooling': 'gap',
                    'variant': variant,
                    'oracle_ablation': oracle_ablation,
                    'source_count_used': source_count_used_value,
                    'official_target_count': len(target_train_idx),
                    'hard_K_used': hard_K_used_value,
                    'hard_source_count': hard_source_count,
                    'hard_target_count': hard_target_count,
                    'mix_Ks': mix_Ks,
                    'knn_k': 1,
                    'embedding_dim': embedding_dim,
                    'num_source_normals': len(source_bank_current),
                    'num_target_original': len(target_original_current),
                    'num_target_mixed': num_target_mixed,
                    'num_memory_vectors': len(source_bank_current) + len(target_bank_current),
                    'relative_memory_cost_vs_beats_layer4_refined': np.nan,
                    'relative_distance_cost_vs_beats_layer4_refined': np.nan,
                    'num_test_normals_eval': int(np.sum(y_eval == 0)),
                    'num_test_anomalies_eval': int(np.sum(y_eval != 0)),
                }
                if pd.notna(beats_reference_memory) and beats_reference_memory > 0:
                    row['relative_memory_cost_vs_beats_layer4_refined'] = row['num_memory_vectors'] / beats_reference_memory
                    row['relative_distance_cost_vs_beats_layer4_refined'] = (
                        row['num_memory_vectors'] * embedding_dim
                    ) / (beats_reference_memory * 6144)
                row.update(safe_ranking_metrics(y_eval, scores))
                if pd.notna(row['AUC']) and row['AUC'] < 0.5:
                    print(f'WARNING: AUC below 0.5 for {class_name} {tap_id} {variant}. Check score direction or model failure.')
                return row, details

            source_full_bank = X_train[source_train_idx]
            target_official_bank = X_train[target_train_idx]
            baseline_eval_mask = np.ones(len(y_test), dtype=bool)
            baseline_row, _ = make_tap_sweep_row(
                'efficientat_tap_baseline_full',
                False,
                len(source_train_idx),
                0,
                0,
                0,
                0,
                source_full_bank,
                target_official_bank,
                target_official_bank,
                0,
                baseline_eval_mask,
            )

            rng = np.random.default_rng(args.random_seed)
            sampled_source_idx = rng.permutation(source_train_idx)[:source_count_used]
            source_small_bank = X_train[sampled_source_idx]
            hard_rank_details = genrep_domain_normalized_details(
                source_small_bank,
                target_official_bank,
                X_test,
                knn_k=1,
            )
            hard_scores = hard_rank_details['scores']
            hard_order = normal_idx[np.argsort(-hard_scores[normal_idx])]
            selected_hard_idx = hard_order[:hard_K_used]
            hard_source_idx = selected_hard_idx[test_is_source[selected_hard_idx]]
            hard_target_idx = selected_hard_idx[~test_is_source[selected_hard_idx]]

            for rank, test_idx in enumerate(selected_hard_idx, start=1):
                domain = test_domains[test_idx]
                efficientat_tap_hard_rows.append({
                    'machine': class_name,
                    'tap_id': tap_id,
                    'module_name': module_name,
                    'rank': rank,
                    'file_path': test_files[test_idx],
                    'section_id': section_id_from_file(test_files[test_idx]),
                    'domain': domain,
                    'score': hard_scores[test_idx],
                    'bank_type': domain,
                    'excluded_from_eval': True,
                })

            source_refined_parts = [source_small_bank]
            target_refined_parts = [target_official_bank]
            if len(hard_source_idx) > 0:
                source_refined_parts.append(X_test[hard_source_idx])
            if len(hard_target_idx) > 0:
                target_refined_parts.append(X_test[hard_target_idx])
            source_refined_bank = np.concatenate(source_refined_parts, axis=0)
            target_refined_original = np.concatenate(target_refined_parts, axis=0)
            target_refined_bank, num_target_mixed = add_efficientat_mixed_target_features(
                source_refined_bank,
                target_refined_original,
                1,
            )
            refined_eval_mask = np.ones(len(y_test), dtype=bool)
            refined_eval_mask[selected_hard_idx] = False
            refined_row, _ = make_tap_sweep_row(
                'efficientat_tap_refined_100src_hard40_mix1',
                True,
                source_count_used,
                hard_K_used,
                len(hard_source_idx),
                len(hard_target_idx),
                1,
                source_refined_bank,
                target_refined_original,
                target_refined_bank,
                num_target_mixed,
                refined_eval_mask,
            )
            efficientat_tap_sweep_rows.extend([baseline_row, refined_row])

            print(f'\nEfficientAT tap sweep sanity: {class_name}')
            print(f'tap_id: {tap_id}')
            print(f'module_name: {module_name}')
            print(f'embedding_dim: {embedding_dim}')
            print(f'machine: {class_name}')
            print(f'memory vectors: {refined_row["num_memory_vectors"]}')
            print(f'pAUC baseline/refined: {baseline_row["pAUC"]} / {refined_row["pAUC"]}')
            print(f'Recall@5%FPR baseline/refined: {baseline_row["Recall@5%FPR"]} / {refined_row["Recall@5%FPR"]}')
            print(f'relative distance cost: {refined_row["relative_distance_cost_vs_beats_layer4_refined"]}')

        continue

    if args.efficientat_refined_comparison:
        if efficientat_setup_error is not None:
            print(f'EfficientAT comparison cannot continue: {efficientat_setup_error}')
            raise SystemExit(1)
        train_payload = load_or_extract_efficientat_features(
            efficientat_model,
            efficientat_mel,
            train_dataset,
            'train',
            train_split,
            class_name,
            args.efficientat_model_name,
            args.efficientat_pooling,
            efficientat_device,
        )
        test_payload = load_or_extract_efficientat_features(
            efficientat_model,
            efficientat_mel,
            test_dataset,
            'test',
            eval_split,
            class_name,
            args.efficientat_model_name,
            args.efficientat_pooling,
            efficientat_device,
        )
        X_train = np.asarray(train_payload['embeddings'], dtype=np.float32)
        X_test = np.asarray(test_payload['embeddings'], dtype=np.float32)
        embedding_dim = X_train.shape[1]
        if embedding_dim < 128 or embedding_dim > 20000:
            print(f'WARNING: EfficientAT embedding dim is unexpected ({embedding_dim}) for {class_name}')
        if not np.all(np.isfinite(X_train)) or not np.all(np.isfinite(X_test)):
            print(f'WARNING: EfficientAT embeddings contain NaN/inf for {class_name}')

        y_test = np.asarray(test_payload['labels']).astype(int)
        test_domains = np.asarray(test_payload['domains'])
        test_is_source = test_domains == 'source'
        test_files = np.asarray(test_payload['file_paths'])
        train_domains = np.asarray(train_payload['domains'])
        train_labels = np.asarray(train_payload['labels']).astype(int)

        source_train_idx = np.where((train_domains == 'source') & (train_labels == 0))[0]
        target_train_idx = np.where((train_domains == 'target') & (train_labels == 0))[0]
        if len(source_train_idx) == 0 or len(target_train_idx) == 0:
            print(f'WARNING: skip {class_name}: missing source or target official normal train clips')
            continue

        normal_idx = np.where(y_test == 0)[0]
        source_count_requested = 100
        hard_K_requested = 40
        source_count_used = min(source_count_requested, len(source_train_idx))
        hard_K_used = min(hard_K_requested, len(normal_idx))
        if len(source_train_idx) < source_count_requested:
            print(f'WARNING: {class_name} has only {len(source_train_idx)} source normals; using all available.')
        if len(normal_idx) < hard_K_requested:
            print(f'WARNING: {class_name} has only {len(normal_idx)} confirmed-normal test clips; using all available as hard normals.')

        beats_reference_row = beats_layer4_reference_by_machine.get(class_name)
        beats_reference_memory = beats_reference_row['num_memory_vectors'] if beats_reference_row is not None else np.nan

        def make_efficientat_comparison_row(
                variant,
                oracle_ablation,
                source_count_used_value,
                hard_K_used_value,
                hard_source_count,
                hard_target_count,
                mix_Ks,
                source_bank_current,
                target_original_current,
                target_bank_current,
                num_target_mixed,
                eval_mask,
        ):
            y_eval = y_test[eval_mask]
            X_eval = X_test[eval_mask]
            details = genrep_domain_normalized_details(
                source_bank_current,
                target_bank_current,
                X_eval,
                knn_k=1,
            )
            scores = details['scores']
            row = {
                'machine': class_name,
                'backend': 'efficientat',
                'model_name': args.efficientat_model_name,
                'pooling': args.efficientat_pooling,
                'variant': variant,
                'oracle_ablation': oracle_ablation,
                'source_count_used': source_count_used_value,
                'official_target_count': len(target_train_idx),
                'hard_K_used': hard_K_used_value,
                'hard_source_count': hard_source_count,
                'hard_target_count': hard_target_count,
                'mix_Ks': mix_Ks,
                'knn_k': 1,
                'embedding_dim': embedding_dim,
                'num_source_normals': len(source_bank_current),
                'num_target_original': len(target_original_current),
                'num_target_mixed': num_target_mixed,
                'num_memory_vectors': len(source_bank_current) + len(target_bank_current),
                'relative_memory_cost_vs_beats_layer4_refined': np.nan,
                'relative_distance_cost_vs_beats_layer4_refined': np.nan,
                'num_test_normals_eval': int(np.sum(y_eval == 0)),
                'num_test_anomalies_eval': int(np.sum(y_eval != 0)),
            }
            if pd.notna(beats_reference_memory) and beats_reference_memory > 0:
                row['relative_memory_cost_vs_beats_layer4_refined'] = row['num_memory_vectors'] / beats_reference_memory
                row['relative_distance_cost_vs_beats_layer4_refined'] = (
                    row['num_memory_vectors'] * embedding_dim
                ) / (beats_reference_memory * 6144)
            row.update(safe_ranking_metrics(y_eval, scores))
            if pd.notna(row['AUC']) and row['AUC'] < 0.5:
                print(f'WARNING: AUC below 0.5 for {class_name} {variant}. Check score direction or model failure.')
            return row, details

        source_full_bank = X_train[source_train_idx]
        target_official_bank = X_train[target_train_idx]
        baseline_eval_mask = np.ones(len(y_test), dtype=bool)
        baseline_row, _ = make_efficientat_comparison_row(
            'efficientat_baseline_full',
            False,
            len(source_train_idx),
            0,
            0,
            0,
            0,
            source_full_bank,
            target_official_bank,
            target_official_bank,
            0,
            baseline_eval_mask,
        )

        rng = np.random.default_rng(args.random_seed)
        sampled_source_idx = rng.permutation(source_train_idx)[:source_count_used]
        source_small_bank = X_train[sampled_source_idx]
        hard_rank_details = genrep_domain_normalized_details(
            source_small_bank,
            target_official_bank,
            X_test,
            knn_k=1,
        )
        hard_scores = hard_rank_details['scores']
        hard_order = normal_idx[np.argsort(-hard_scores[normal_idx])]
        selected_hard_idx = hard_order[:hard_K_used]
        hard_source_idx = selected_hard_idx[test_is_source[selected_hard_idx]]
        hard_target_idx = selected_hard_idx[~test_is_source[selected_hard_idx]]

        for rank, test_idx in enumerate(selected_hard_idx, start=1):
            domain = test_domains[test_idx]
            efficientat_hard_rows.append({
                'machine': class_name,
                'backend': 'efficientat',
                'model_name': args.efficientat_model_name,
                'pooling': args.efficientat_pooling,
                'rank': rank,
                'file_path': test_files[test_idx],
                'section_id': section_id_from_file(test_files[test_idx]),
                'domain': domain,
                'score': hard_scores[test_idx],
                'bank_type': domain,
                'excluded_from_eval': True,
            })

        source_refined_parts = [source_small_bank]
        target_refined_parts = [target_official_bank]
        if len(hard_source_idx) > 0:
            source_refined_parts.append(X_test[hard_source_idx])
        if len(hard_target_idx) > 0:
            target_refined_parts.append(X_test[hard_target_idx])
        source_refined_bank = np.concatenate(source_refined_parts, axis=0)
        target_refined_original = np.concatenate(target_refined_parts, axis=0)
        target_refined_bank, num_target_mixed = add_efficientat_mixed_target_features(
            source_refined_bank,
            target_refined_original,
            1,
        )
        refined_eval_mask = np.ones(len(y_test), dtype=bool)
        refined_eval_mask[selected_hard_idx] = False
        refined_row, _ = make_efficientat_comparison_row(
            'efficientat_refined_100src_hard40_mix1',
            True,
            source_count_used,
            hard_K_used,
            len(hard_source_idx),
            len(hard_target_idx),
            1,
            source_refined_bank,
            target_refined_original,
            target_refined_bank,
            num_target_mixed,
            refined_eval_mask,
        )
        efficientat_comparison_rows.extend([baseline_row, refined_row])

        yamnet_reference_row = yamnet_reference_by_machine.get(class_name)
        if yamnet_reference_row is not None:
            yamnet_row = dict(yamnet_reference_row)
            yamnet_row['model_name'] = 'yamnet'
            efficientat_comparison_rows.append(yamnet_row)

        if beats_reference_row is not None:
            beats_row = {
                'machine': class_name,
                'backend': 'beats_ft1',
                'model_name': 'beats_ft1',
                'pooling': 'temporal_layer4',
                'variant': 'beats_layer4_refined_reference',
                'oracle_ablation': True,
                'source_count_used': beats_reference_row['source_count_used'],
                'official_target_count': beats_reference_row['official_target_count'],
                'hard_K_used': beats_reference_row['hard_K_used'],
                'hard_source_count': beats_reference_row['hard_source_count'],
                'hard_target_count': beats_reference_row['hard_target_count'],
                'mix_Ks': beats_reference_row['mix_Ks'],
                'knn_k': beats_reference_row['knn_k'],
                'embedding_dim': 6144,
                'num_source_normals': beats_reference_row['num_source_normals'],
                'num_target_original': beats_reference_row['num_target_original'],
                'num_target_mixed': beats_reference_row['num_target_mixed'],
                'num_memory_vectors': beats_reference_row['num_memory_vectors'],
                'relative_memory_cost_vs_beats_layer4_refined': 1.0,
                'relative_distance_cost_vs_beats_layer4_refined': 1.0,
                'num_test_normals_eval': beats_reference_row['num_test_normals_eval'],
                'num_test_anomalies_eval': beats_reference_row['num_test_anomalies_eval'],
                'AUC': beats_reference_row['AUC'],
                'pAUC': beats_reference_row['pAUC'],
                'Recall@1%FPR': beats_reference_row['Recall@1%FPR'],
                'Recall@5%FPR': beats_reference_row['Recall@5%FPR'],
                'Recall@10%FPR': beats_reference_row['Recall@10%FPR'],
                'FPR@90%Recall': beats_reference_row['FPR@90%Recall'],
                'FPR@95%Recall': beats_reference_row['FPR@95%Recall'],
                'score_gap': beats_reference_row['score_gap'],
                'standardized_gap': beats_reference_row['standardized_gap'],
            }
            efficientat_comparison_rows.append(beats_row)

        print(f'\nEfficientAT comparison sanity: {class_name}')
        print(f'model_name: {args.efficientat_model_name}')
        print(f'pooling: {args.efficientat_pooling}')
        print(f'embedding_dim: {embedding_dim}')
        print(f'source count: {len(source_train_idx)}')
        print(f'target count: {len(target_train_idx)}')
        print(f'hard_K used: {hard_K_used}')
        print(f'hard source count: {len(hard_source_idx)}')
        print(f'hard target count: {len(hard_target_idx)}')
        print(f'target mixed count: {num_target_mixed}')
        print(f'memory vectors: {refined_row["num_memory_vectors"]}')
        print(f'pAUC baseline/refined: {baseline_row["pAUC"]} / {refined_row["pAUC"]}')
        print(f'Recall@5%FPR baseline/refined: {baseline_row["Recall@5%FPR"]} / {refined_row["Recall@5%FPR"]}')

        continue

    if args.yamnet_refined_comparison:
        train_payload = load_or_extract_yamnet_features(
            yamnet_model,
            train_dataset,
            'train',
            train_split,
            class_name,
            args.yamnet_pooling,
            audio_length=audio_length,
        )
        test_payload = load_or_extract_yamnet_features(
            yamnet_model,
            test_dataset,
            'test',
            eval_split,
            class_name,
            args.yamnet_pooling,
            audio_length=audio_length,
        )
        X_train = np.asarray(train_payload['embeddings'], dtype=np.float32)
        X_test = np.asarray(test_payload['embeddings'], dtype=np.float32)
        embedding_dim = X_train.shape[1]
        if embedding_dim != 1024:
            print(f'WARNING: expected YAMNet embedding dimension 1024, got {embedding_dim} for {class_name}')
        if not np.all(np.isfinite(X_train)) or not np.all(np.isfinite(X_test)):
            print(f'WARNING: YAMNet embeddings contain NaN/inf for {class_name}')

        y_test = np.asarray(test_payload['labels']).astype(int)
        test_domains = np.asarray(test_payload['domains'])
        test_is_source = test_domains == 'source'
        test_files = np.asarray(test_payload['file_paths'])
        train_domains = np.asarray(train_payload['domains'])
        train_labels = np.asarray(train_payload['labels']).astype(int)

        source_train_idx = np.where((train_domains == 'source') & (train_labels == 0))[0]
        target_train_idx = np.where((train_domains == 'target') & (train_labels == 0))[0]
        if len(source_train_idx) == 0 or len(target_train_idx) == 0:
            print(f'WARNING: skip {class_name}: missing source or target official normal train clips')
            continue

        normal_idx = np.where(y_test == 0)[0]
        source_count_requested = 100
        hard_K_requested = 40
        source_count_used = min(source_count_requested, len(source_train_idx))
        hard_K_used = min(hard_K_requested, len(normal_idx))
        if len(source_train_idx) < source_count_requested:
            print(f'WARNING: {class_name} has only {len(source_train_idx)} source normals; using all available.')
        if len(normal_idx) < hard_K_requested:
            print(f'WARNING: {class_name} has only {len(normal_idx)} confirmed-normal test clips; using all available as hard normals.')

        beats_reference_row = beats_layer4_reference_by_machine.get(class_name)
        beats_reference_memory = beats_reference_row['num_memory_vectors'] if beats_reference_row is not None else np.nan

        def make_yamnet_comparison_row(
                variant,
                oracle_ablation,
                source_count_used_value,
                hard_K_used_value,
                hard_source_count,
                hard_target_count,
                mix_Ks,
                source_bank_current,
                target_original_current,
                target_bank_current,
                num_target_mixed,
                eval_mask,
        ):
            y_eval = y_test[eval_mask]
            X_eval = X_test[eval_mask]
            details = genrep_domain_normalized_details(
                source_bank_current,
                target_bank_current,
                X_eval,
                knn_k=1,
            )
            scores = details['scores']
            row = {
                'machine': class_name,
                'backend': 'yamnet',
                'pooling': args.yamnet_pooling,
                'variant': variant,
                'oracle_ablation': oracle_ablation,
                'source_count_used': source_count_used_value,
                'official_target_count': len(target_train_idx),
                'hard_K_used': hard_K_used_value,
                'hard_source_count': hard_source_count,
                'hard_target_count': hard_target_count,
                'mix_Ks': mix_Ks,
                'knn_k': 1,
                'embedding_dim': embedding_dim,
                'num_source_normals': len(source_bank_current),
                'num_target_original': len(target_original_current),
                'num_target_mixed': num_target_mixed,
                'num_memory_vectors': len(source_bank_current) + len(target_bank_current),
                'relative_memory_cost_vs_beats_layer4_refined': np.nan,
                'relative_distance_cost_vs_beats_layer4_refined': np.nan,
                'num_test_normals_eval': int(np.sum(y_eval == 0)),
                'num_test_anomalies_eval': int(np.sum(y_eval != 0)),
            }
            if pd.notna(beats_reference_memory) and beats_reference_memory > 0:
                row['relative_memory_cost_vs_beats_layer4_refined'] = row['num_memory_vectors'] / beats_reference_memory
                row['relative_distance_cost_vs_beats_layer4_refined'] = (
                    row['num_memory_vectors'] * embedding_dim
                ) / (beats_reference_memory * 6144)
            row.update(safe_ranking_metrics(y_eval, scores))
            if pd.notna(row['AUC']) and row['AUC'] < 0.5:
                print(f'WARNING: AUC below 0.5 for {class_name} {variant}. Check score direction or model failure.')
            return row, details

        source_full_bank = X_train[source_train_idx]
        target_official_bank = X_train[target_train_idx]
        baseline_eval_mask = np.ones(len(y_test), dtype=bool)
        baseline_row, _ = make_yamnet_comparison_row(
            'yamnet_baseline_full',
            False,
            len(source_train_idx),
            0,
            0,
            0,
            0,
            source_full_bank,
            target_official_bank,
            target_official_bank,
            0,
            baseline_eval_mask,
        )

        rng = np.random.default_rng(args.random_seed)
        sampled_source_idx = rng.permutation(source_train_idx)[:source_count_used]
        source_small_bank = X_train[sampled_source_idx]
        hard_rank_details = genrep_domain_normalized_details(
            source_small_bank,
            target_official_bank,
            X_test,
            knn_k=1,
        )
        hard_scores = hard_rank_details['scores']
        hard_order = normal_idx[np.argsort(-hard_scores[normal_idx])]
        selected_hard_idx = hard_order[:hard_K_used]
        hard_source_idx = selected_hard_idx[test_is_source[selected_hard_idx]]
        hard_target_idx = selected_hard_idx[~test_is_source[selected_hard_idx]]

        for rank, test_idx in enumerate(selected_hard_idx, start=1):
            domain = test_domains[test_idx]
            yamnet_hard_rows.append({
                'machine': class_name,
                'backend': 'yamnet',
                'pooling': args.yamnet_pooling,
                'rank': rank,
                'file_path': test_files[test_idx],
                'section_id': section_id_from_file(test_files[test_idx]),
                'domain': domain,
                'score': hard_scores[test_idx],
                'bank_type': domain,
                'excluded_from_eval': True,
            })

        source_refined_parts = [source_small_bank]
        target_refined_parts = [target_official_bank]
        if len(hard_source_idx) > 0:
            source_refined_parts.append(X_test[hard_source_idx])
        if len(hard_target_idx) > 0:
            target_refined_parts.append(X_test[hard_target_idx])
        source_refined_bank = np.concatenate(source_refined_parts, axis=0)
        target_refined_original = np.concatenate(target_refined_parts, axis=0)
        target_refined_bank, num_target_mixed = add_yamnet_mixed_target_features(
            source_refined_bank,
            target_refined_original,
            1,
        )
        refined_eval_mask = np.ones(len(y_test), dtype=bool)
        refined_eval_mask[selected_hard_idx] = False
        refined_row, _ = make_yamnet_comparison_row(
            'yamnet_refined_100src_hard40_mix1',
            True,
            source_count_used,
            hard_K_used,
            len(hard_source_idx),
            len(hard_target_idx),
            1,
            source_refined_bank,
            target_refined_original,
            target_refined_bank,
            num_target_mixed,
            refined_eval_mask,
        )
        yamnet_comparison_rows.extend([baseline_row, refined_row])

        if beats_reference_row is not None:
            beats_row = {
                'machine': class_name,
                'backend': 'beats_ft1',
                'pooling': 'temporal_layer4',
                'variant': 'beats_layer4_refined_reference',
                'oracle_ablation': True,
                'source_count_used': beats_reference_row['source_count_used'],
                'official_target_count': beats_reference_row['official_target_count'],
                'hard_K_used': beats_reference_row['hard_K_used'],
                'hard_source_count': beats_reference_row['hard_source_count'],
                'hard_target_count': beats_reference_row['hard_target_count'],
                'mix_Ks': beats_reference_row['mix_Ks'],
                'knn_k': beats_reference_row['knn_k'],
                'embedding_dim': 6144,
                'num_source_normals': beats_reference_row['num_source_normals'],
                'num_target_original': beats_reference_row['num_target_original'],
                'num_target_mixed': beats_reference_row['num_target_mixed'],
                'num_memory_vectors': beats_reference_row['num_memory_vectors'],
                'relative_memory_cost_vs_beats_layer4_refined': 1.0,
                'relative_distance_cost_vs_beats_layer4_refined': 1.0,
                'num_test_normals_eval': beats_reference_row['num_test_normals_eval'],
                'num_test_anomalies_eval': beats_reference_row['num_test_anomalies_eval'],
                'AUC': beats_reference_row['AUC'],
                'pAUC': beats_reference_row['pAUC'],
                'Recall@1%FPR': beats_reference_row['Recall@1%FPR'],
                'Recall@5%FPR': beats_reference_row['Recall@5%FPR'],
                'Recall@10%FPR': beats_reference_row['Recall@10%FPR'],
                'FPR@90%Recall': beats_reference_row['FPR@90%Recall'],
                'FPR@95%Recall': beats_reference_row['FPR@95%Recall'],
                'score_gap': beats_reference_row['score_gap'],
                'standardized_gap': beats_reference_row['standardized_gap'],
            }
            yamnet_comparison_rows.append(beats_row)

        print(f'\nYAMNet comparison sanity: {class_name}')
        print(f'pooling: {args.yamnet_pooling}')
        print(f'embedding_dim: {embedding_dim}')
        print(f'source count: {len(source_train_idx)}')
        print(f'target count: {len(target_train_idx)}')
        print(f'hard_K used: {hard_K_used}')
        print(f'hard source vs hard target count: {len(hard_source_idx)} / {len(hard_target_idx)}')
        print(f'target mixed count: {num_target_mixed}')
        print(f'memory vectors: {refined_row["num_memory_vectors"]}')
        print(f'pAUC baseline/refined: {baseline_row["pAUC"]} / {refined_row["pAUC"]}')
        print(f'Recall@5%FPR baseline/refined: {baseline_row["Recall@5%FPR"]} / {refined_row["Recall@5%FPR"]}')

        continue

    # extract train set features
    print(f'len train dataset: {len(train_dataset)}')
    train_feature_layers = []
    train_all_lasts = []
    
    # save the embeddings if None
    save_path = args.save_path + f'_{model_name}'
    save_dir_path = f"temp_{dataset_name}_{train_split}"
    train_feature_filepath = os.path.join(save_path, save_dir_path, f'train_{pooling_feature}_%s.pkl' % class_name)
    if not os.path.exists(train_feature_filepath):
        if not (args.pseudo_anomaly_comparison or args.boundary_pseudo_comparison or args.radius_boundary_pseudo_comparison):
            os.makedirs(os.path.join(save_path, save_dir_path), exist_ok=True)
        for batch in tqdm(train_dataloader, '| feature extraction | train | %s |' % class_name):
            x = batch['input']
            x = x.to(device)
            bs = x.size(0)
            padding_mask = torch.zeros(x.shape).bool()
            padding_mask = padding_mask.to(device)

            # forward
            with torch.no_grad():
                _, _, attns = model.extract_features(x, padding_mask=padding_mask, need_weights=True, layer=11)

            # pick pooling technique
            if temporal_pooling:
                train_out_layers = [f_layer[0].transpose(0, 1).reshape(bs, 62, 8, -1).mean(1).cpu().unsqueeze(0) for f_layer in attns][1:] # skip the first pass: 12, bs, 496, 768 -> 12, bs, 768
            elif spectral_pooling:
                train_out_layers = [f_layer[0].transpose(0, 1).reshape(bs, 62, 8, -1).mean(2).cpu().unsqueeze(0) for f_layer in attns][1:] # skip the first pass: 12, bs, 496, 768 -> 12, bs, 768
            else:
                train_out_layers = [f_layer[0].transpose(0, 1).mean(1).cpu().unsqueeze(0) for f_layer in attns][1:] # skip the first pass: 12, bs, 496, 768 -> 12, bs, 768
            train_feature_layers.append(torch.cat(train_out_layers, 0))
            
        torch.cuda.empty_cache()
        train_feature_layers = torch.cat(train_feature_layers, 1).flatten(2)
        print(f"train_all_lasts.size(): {train_feature_layers.size()}")
        # save extracted feature
        if not (args.pseudo_anomaly_comparison or args.boundary_pseudo_comparison or args.radius_boundary_pseudo_comparison):
            print(f'save train set feature to: {train_feature_filepath}')
            with open(train_feature_filepath, 'wb') as f:
                pickle.dump(train_feature_layers, f)
    else:
        print('load train set feature from: %s' % train_feature_filepath)
        with open(train_feature_filepath, 'rb') as f:
            train_feature_layers = pickle.load(f)
        print(f"train_all_lasts.size(): {train_feature_layers.size()}")

    def load_or_extract_test_features(use_frame_level):
        gt_list_local = []
        test_feature_layers_local = []
        save_dir_path = f"temp_{dataset_name}_{eval_split}"
        test_cache_key = 'temporal_frame_level' if use_frame_level else pooling_feature
        test_feature_filepath = os.path.join(save_path, save_dir_path, f'{eval_split}_{test_cache_key}_%s.pkl' % class_name)

        if not os.path.exists(test_feature_filepath):
            if not (args.pseudo_anomaly_comparison or args.boundary_pseudo_comparison or args.radius_boundary_pseudo_comparison):
                os.makedirs(os.path.join(save_path, save_dir_path), exist_ok=True)
            # extract test set features
            for batch in tqdm(test_dataloader, '| feature extraction | test | %s |' % class_name):
                x = batch['input']
                x = x.to(device)
                bs = x.size(0)
                y = batch['label']
                gt_list_local.extend(y.cpu().detach().numpy())
                padding_mask = torch.zeros(x.shape).bool()
                padding_mask = padding_mask.to(device)

                # forward
                with torch.no_grad():
                    _, _, attns = model.extract_features(x, padding_mask=padding_mask, need_weights=True, layer=11)

                # pick pooling technique
                if use_frame_level:
                    test_out_layers = [f_layer[0].transpose(0, 1).reshape(bs, 62, -1).cpu().unsqueeze(0) for f_layer in attns][1:]
                elif temporal_pooling:
                    test_out_layers = [f_layer[0].transpose(0, 1).reshape(bs, 62, 8, -1).mean(1).cpu().unsqueeze(0) for f_layer in attns][1:] # skip the first pass: 12, bs, 496, 768 -> 12, bs, 768
                elif spectral_pooling:
                    test_out_layers = [f_layer[0].transpose(0, 1).reshape(bs, 62, 8, -1).mean(2).cpu().unsqueeze(0) for f_layer in attns][1:] # skip the first pass: 12, bs, 496, 768 -> 12, bs, 768
                else:
                    test_out_layers = [f_layer[0].transpose(0, 1).mean(1).cpu().unsqueeze(0) for f_layer in attns][1:] # skip the first pass: 12, bs, 496, 768 -> 12, bs, 768
                test_feature_layers_local.append(torch.cat(test_out_layers, 0))
                
            torch.cuda.empty_cache()

            test_feature_layers_local = torch.cat(test_feature_layers_local, 1)
            if not use_frame_level:
                test_feature_layers_local = test_feature_layers_local.flatten(2)
            print(f"test_all_lasts.size(): {test_feature_layers_local.size()}")
            # save extracted feature
            if not (args.pseudo_anomaly_comparison or args.boundary_pseudo_comparison or args.radius_boundary_pseudo_comparison):
                print(f'save test set feature to: {test_feature_filepath}')
                with open(test_feature_filepath, 'wb') as f:
                    pickle.dump(test_feature_layers_local, f)
        else:
            print('load test set feature from: %s' % test_feature_filepath)
            with open(test_feature_filepath, 'rb') as f:
                test_feature_layers_local = pickle.load(f)
            print(f"test_all_lasts.size(): {test_feature_layers_local.size()}")
            # get ground truth
            for batch in test_dataloader:
                y = batch['label']
                gt_list_local.extend(y.cpu().detach().numpy())
        return test_feature_layers_local, gt_list_local

    test_features_by_kind = {}
    gt_list = None
    if any(v['needs_frame_features'] for v in score_variants):
        test_features_by_kind['frame_level'], gt_list = load_or_extract_test_features(True)
    if any(not v['needs_frame_features'] for v in score_variants):
        test_features_by_kind['clip_level'], gt_list = load_or_extract_test_features(False)
    if gt_list is None:
        gt_list = []

    root_path = "./"
    if eval_split == 'test':
        gt_list = np.array(pd.read_csv(root_path + 'dcase2023_task2_evaluator/ground_truth_data/ground_truth_' + class_name + '_section_00_test.csv', header=None).iloc[:, 1] == 1)
        source_list_machine = np.array(pd.read_csv(root_path + 'dcase2023_task2_evaluator/ground_truth_domain/ground_truth_' + class_name + '_section_00_test.csv', header=None).iloc[:, 1] == 0)
    elif eval_split == 'valid':
        machine_list = np.array(test_data['machine_names'])
        source_list = np.array(test_data['source_list'])
        source_list_machine = source_list[machine_list == class_name].reshape(-1)
        source_list_machine = np.array(source_list_machine == 'source')
        gt_list = np.asarray(gt_list).reshape(-1)

    gt_source = gt_list[(source_list_machine == True) | (gt_list != 0)]
    gt_target = gt_list[(source_list_machine == False) | (gt_list != 0)]

    if args.all_machines_layer_sweep_refined:
        y_test = np.asarray(gt_list).astype(int)
        test_is_source = np.asarray(source_list_machine).astype(bool)
        test_domains = np.where(test_is_source, 'source', 'target')
        test_files = np.asarray(test_dataset.file_list)
        train_domains = np.asarray(getattr(train_dataset, 'source_list', []))
        train_labels = np.asarray(train_dataset.label_list).reshape(-1).astype(int)

        source_train_idx = np.where((train_domains == 'source') & (train_labels == 0))[0]
        target_train_idx = np.where((train_domains == 'target') & (train_labels == 0))[0]
        if len(source_train_idx) == 0 or len(target_train_idx) == 0:
            print(f'WARNING: skip {class_name}: missing source or target official normal train clips')
            continue

        normal_idx = np.where(y_test == 0)[0]
        anomaly_idx = np.where(y_test != 0)[0]
        source_count_requested = 100
        hard_K_requested = 40
        source_count_used = min(source_count_requested, len(source_train_idx))
        hard_K_used = min(hard_K_requested, len(normal_idx))
        if len(source_train_idx) < source_count_requested:
            print(f'WARNING: {class_name} has only {len(source_train_idx)} source normals; using all available.')
        if len(normal_idx) < hard_K_requested:
            print(f'WARNING: {class_name} has only {len(normal_idx)} confirmed-normal test clips; using all available as hard normals.')

        rng = np.random.default_rng(args.random_seed)
        sampled_source_idx = rng.permutation(source_train_idx)[:source_count_used]

        def build_layer_sweep_target_with_mixup(source_bank_current, target_original_current, mix_k):
            if mix_k == 0:
                return target_original_current, 0
            dist_matrix = calc_dist_matrix(
                torch.as_tensor(target_original_current, dtype=torch.float32),
                torch.as_tensor(source_bank_current, dtype=torch.float32),
            )
            _, neighbor_idx = torch.topk(dist_matrix, k=mix_k, dim=1, largest=False)
            neighbor_idx = neighbor_idx.cpu().detach().numpy()
            mixed_batches = []
            for target_id, source_ids in enumerate(neighbor_idx):
                nearest_sources = source_bank_current[source_ids]
                mixed_batches.append(0.9 * target_original_current[target_id] + 0.1 * nearest_sources)
            mixed_features = np.concatenate(mixed_batches, axis=0)
            return np.concatenate([target_original_current, mixed_features], axis=0), len(mixed_features)

        def make_layer_sweep_row(
                layer_value,
                variant,
                oracle_ablation,
                source_count_used_value,
                hard_K_used_value,
                hard_source_count,
                hard_target_count,
                mix_Ks,
                source_bank_current,
                target_original_current,
                target_bank_current,
                num_target_mixed,
                eval_mask,
                X_test_layer,
        ):
            y_eval = y_test[eval_mask]
            X_eval = X_test_layer[eval_mask]
            details = genrep_domain_normalized_details(
                source_bank_current,
                target_bank_current,
                X_eval,
                knn_k=1,
            )
            row = {
                'machine': class_name,
                'layer': layer_value,
                'variant': variant,
                'oracle_ablation': oracle_ablation,
                'source_count_used': source_count_used_value,
                'official_target_count': len(target_train_idx),
                'hard_K_used': hard_K_used_value,
                'hard_source_count': hard_source_count,
                'hard_target_count': hard_target_count,
                'mix_Ks': mix_Ks,
                'knn_k': 1,
                'num_source_normals': len(source_bank_current),
                'num_target_original': len(target_original_current),
                'num_target_mixed': num_target_mixed,
                'num_memory_vectors': len(source_bank_current) + len(target_bank_current),
                'num_test_normals_eval': int(np.sum(y_eval == 0)),
                'num_test_anomalies_eval': int(np.sum(y_eval != 0)),
            }
            row.update(safe_ranking_metrics(y_eval, details['scores']))
            return row

        for layer_value in [3, 4, 5, 6]:
            layer_idx = layer_value - 1
            X_train_layer = train_feature_layers[layer_idx].numpy()
            X_test_layer = test_features_by_kind['clip_level'][layer_idx].numpy()

            source_full_bank = X_train_layer[source_train_idx]
            target_official_bank = X_train_layer[target_train_idx]
            source_small_bank = X_train_layer[sampled_source_idx]

            baseline_eval_mask = np.ones(len(y_test), dtype=bool)
            baseline_row = make_layer_sweep_row(
                layer_value,
                'baseline_full',
                False,
                len(source_train_idx),
                0,
                0,
                0,
                0,
                source_full_bank,
                target_official_bank,
                target_official_bank,
                0,
                baseline_eval_mask,
                X_test_layer,
            )

            hard_rank_details = genrep_domain_normalized_details(
                source_small_bank,
                target_official_bank,
                X_test_layer,
                knn_k=1,
            )
            hard_scores = hard_rank_details['scores']
            hard_order = normal_idx[np.argsort(-hard_scores[normal_idx])]
            selected_hard_idx = hard_order[:hard_K_used]
            hard_source_idx = selected_hard_idx[test_is_source[selected_hard_idx]]
            hard_target_idx = selected_hard_idx[~test_is_source[selected_hard_idx]]

            for rank, test_idx in enumerate(selected_hard_idx, start=1):
                domain = test_domains[test_idx]
                all_machines_layer_hard_rows.append({
                    'machine': class_name,
                    'layer': layer_value,
                    'rank': rank,
                    'file_path': test_files[test_idx],
                    'section_id': section_id_from_file(test_files[test_idx]),
                    'domain': domain,
                    'score': hard_scores[test_idx],
                    'bank_type': domain,
                    'excluded_from_eval': True,
                })

            source_refined_parts = [source_small_bank]
            target_refined_parts = [target_official_bank]
            if len(hard_source_idx) > 0:
                source_refined_parts.append(X_test_layer[hard_source_idx])
            if len(hard_target_idx) > 0:
                target_refined_parts.append(X_test_layer[hard_target_idx])
            source_refined_bank = np.concatenate(source_refined_parts, axis=0)
            target_refined_original = np.concatenate(target_refined_parts, axis=0)
            target_refined_bank, num_target_mixed = build_layer_sweep_target_with_mixup(
                source_refined_bank,
                target_refined_original,
                1,
            )
            refined_eval_mask = np.ones(len(y_test), dtype=bool)
            refined_eval_mask[selected_hard_idx] = False
            refined_row = make_layer_sweep_row(
                layer_value,
                'refined_100src_hard40_mix1',
                True,
                source_count_used,
                hard_K_used,
                len(hard_source_idx),
                len(hard_target_idx),
                1,
                source_refined_bank,
                target_refined_original,
                target_refined_bank,
                num_target_mixed,
                refined_eval_mask,
                X_test_layer,
            )
            all_machines_layer_rows.extend([baseline_row, refined_row])

            print(f'\nLayer sweep sanity: {class_name} layer {layer_value}')
            print(f'source count: {len(source_train_idx)}')
            print(f'target count: {len(target_train_idx)}')
            print(f'hard normals selected: {hard_K_used}')
            print(f'memory vectors baseline: {baseline_row["num_memory_vectors"]}')
            print(f'memory vectors refined: {refined_row["num_memory_vectors"]}')
            print(f'pAUC baseline/refined: {baseline_row["pAUC"]} / {refined_row["pAUC"]}')
            print(f'Recall@5%FPR baseline/refined: {baseline_row["Recall@5%FPR"]} / {refined_row["Recall@5%FPR"]}')

        continue

    if args.all_machines_best_refined:
        layer_idx = args.layer_filter - 1
        X_train = train_feature_layers[layer_idx].numpy()
        X_test = test_features_by_kind['clip_level'][layer_idx].numpy()
        y_test = np.asarray(gt_list).astype(int)
        test_is_source = np.asarray(source_list_machine).astype(bool)
        test_domains = np.where(test_is_source, 'source', 'target')
        test_files = np.asarray(test_dataset.file_list)
        train_domains = np.asarray(getattr(train_dataset, 'source_list', []))
        train_labels = np.asarray(train_dataset.label_list).reshape(-1).astype(int)

        source_train_idx = np.where((train_domains == 'source') & (train_labels == 0))[0]
        target_train_idx = np.where((train_domains == 'target') & (train_labels == 0))[0]
        if len(source_train_idx) == 0 or len(target_train_idx) == 0:
            print(f'WARNING: skip {class_name}: missing source or target official normal train clips')
            continue

        normal_idx = np.where(y_test == 0)[0]
        anomaly_idx = np.where(y_test != 0)[0]
        source_count_requested = 100
        hard_K_requested = 40
        source_count_used = min(source_count_requested, len(source_train_idx))
        hard_K_used = min(hard_K_requested, len(normal_idx))
        if len(source_train_idx) < source_count_requested:
            print(f'WARNING: {class_name} has only {len(source_train_idx)} source normals; using all available.')
        if len(normal_idx) < hard_K_requested:
            print(f'WARNING: {class_name} has only {len(normal_idx)} confirmed-normal test clips; using all available as hard normals.')

        rng = np.random.default_rng(args.random_seed)
        sampled_source_idx = rng.permutation(source_train_idx)[:source_count_used]
        source_small_bank = X_train[sampled_source_idx]
        target_official_bank = X_train[target_train_idx]
        source_full_bank = X_train[source_train_idx]
        baseline_memory_vectors = len(source_full_bank) + len(target_official_bank)

        def build_all_machine_target_with_mixup(source_bank_current, target_original_current, mix_k):
            if mix_k == 0:
                return target_original_current, 0
            dist_matrix = calc_dist_matrix(
                torch.as_tensor(target_original_current, dtype=torch.float32),
                torch.as_tensor(source_bank_current, dtype=torch.float32),
            )
            _, neighbor_idx = torch.topk(dist_matrix, k=mix_k, dim=1, largest=False)
            neighbor_idx = neighbor_idx.cpu().detach().numpy()
            mixed_batches = []
            for target_id, source_ids in enumerate(neighbor_idx):
                nearest_sources = source_bank_current[source_ids]
                mixed_batches.append(0.9 * target_original_current[target_id] + 0.1 * nearest_sources)
            mixed_features = np.concatenate(mixed_batches, axis=0)
            return np.concatenate([target_original_current, mixed_features], axis=0), len(mixed_features)

        def make_all_machine_row(
                variant,
                oracle_ablation,
                source_count_requested_value,
                source_count_used_value,
                hard_K_requested_value,
                hard_K_used_value,
                hard_source_count,
                hard_target_count,
                mix_Ks,
                source_bank_current,
                target_original_current,
                target_bank_current,
                num_target_mixed,
                eval_mask,
        ):
            y_eval = y_test[eval_mask]
            X_eval = X_test[eval_mask]
            details = genrep_domain_normalized_details(
                source_bank_current,
                target_bank_current,
                X_eval,
                knn_k=1,
            )
            row = {
                'machine': class_name,
                'variant': variant,
                'oracle_ablation': oracle_ablation,
                'source_count_requested': source_count_requested_value,
                'source_count_used': source_count_used_value,
                'official_target_count': len(target_train_idx),
                'hard_K_requested': hard_K_requested_value,
                'hard_K_used': hard_K_used_value,
                'hard_source_count': hard_source_count,
                'hard_target_count': hard_target_count,
                'mix_Ks': mix_Ks,
                'knn_k': 1,
                'num_source_normals': len(source_bank_current),
                'num_target_original': len(target_original_current),
                'num_target_mixed': num_target_mixed,
                'num_memory_vectors': len(source_bank_current) + len(target_bank_current),
                'relative_memory_cost_vs_baseline_full': (len(source_bank_current) + len(target_bank_current)) / baseline_memory_vectors,
                'num_test_normals_eval': int(np.sum(y_eval == 0)),
                'num_test_anomalies_eval': int(np.sum(y_eval != 0)),
            }
            row.update(safe_ranking_metrics(y_eval, details['scores']))
            return row

        baseline_eval_mask = np.ones(len(y_test), dtype=bool)
        baseline_row = make_all_machine_row(
            'baseline_full',
            False,
            len(source_train_idx),
            len(source_train_idx),
            0,
            0,
            0,
            0,
            0,
            source_full_bank,
            target_official_bank,
            target_official_bank,
            0,
            baseline_eval_mask,
        )

        hard_rank_details = genrep_domain_normalized_details(
            source_small_bank,
            target_official_bank,
            X_test,
            knn_k=1,
        )
        hard_scores = hard_rank_details['scores']
        hard_order = normal_idx[np.argsort(-hard_scores[normal_idx])]
        selected_hard_idx = hard_order[:hard_K_used]
        selected_set = set(selected_hard_idx.tolist())
        hard_source_idx = selected_hard_idx[test_is_source[selected_hard_idx]]
        hard_target_idx = selected_hard_idx[~test_is_source[selected_hard_idx]]

        for rank, test_idx in enumerate(hard_order, start=1):
            selected = test_idx in selected_set
            domain = test_domains[test_idx]
            all_machines_hard_rows.append({
                'machine': class_name,
                'rank': rank,
                'file_path': test_files[test_idx],
                'section_id': section_id_from_file(test_files[test_idx]),
                'domain': domain,
                'score': hard_scores[test_idx],
                'selected_for_hard_memory': selected,
                'added_to_bank': selected,
                'bank_type': domain if selected else pd.NA,
                'excluded_from_eval': selected,
            })

        source_refined_parts = [source_small_bank]
        target_refined_parts = [target_official_bank]
        if len(hard_source_idx) > 0:
            source_refined_parts.append(X_test[hard_source_idx])
        if len(hard_target_idx) > 0:
            target_refined_parts.append(X_test[hard_target_idx])
        source_refined_bank = np.concatenate(source_refined_parts, axis=0)
        target_refined_original = np.concatenate(target_refined_parts, axis=0)
        target_refined_bank, num_target_mixed = build_all_machine_target_with_mixup(
            source_refined_bank,
            target_refined_original,
            1,
        )
        refined_eval_mask = np.ones(len(y_test), dtype=bool)
        refined_eval_mask[selected_hard_idx] = False
        refined_row = make_all_machine_row(
            'refined_100src_hard40_mix1',
            True,
            source_count_requested,
            source_count_used,
            hard_K_requested,
            hard_K_used,
            len(hard_source_idx),
            len(hard_target_idx),
            1,
            source_refined_bank,
            target_refined_original,
            target_refined_bank,
            num_target_mixed,
            refined_eval_mask,
        )

        refined_row['delta_AUC'] = refined_row['AUC'] - baseline_row['AUC']
        refined_row['delta_pAUC'] = refined_row['pAUC'] - baseline_row['pAUC']
        refined_row['delta_Recall@5%FPR'] = refined_row['Recall@5%FPR'] - baseline_row['Recall@5%FPR']
        refined_row['memory_reduction_ratio'] = 1 - refined_row['relative_memory_cost_vs_baseline_full']
        baseline_row['delta_AUC'] = 0.0
        baseline_row['delta_pAUC'] = 0.0
        baseline_row['delta_Recall@5%FPR'] = 0.0
        baseline_row['memory_reduction_ratio'] = 0.0
        all_machines_best_rows.extend([baseline_row, refined_row])

        print(f'\nAll-machine refined sanity: {class_name}')
        print(f'official source normal count: {len(source_train_idx)}')
        print(f'official target normal count: {len(target_train_idx)}')
        print(f'test normal count: {len(normal_idx)}')
        print(f'test anomaly count: {len(anomaly_idx)}')
        print(f'hard_K_used: {hard_K_used}')
        print(f'hard source count: {len(hard_source_idx)}')
        print(f'hard target count: {len(hard_target_idx)}')
        print(f'memory vectors baseline: {baseline_row["num_memory_vectors"]}')
        print(f'memory vectors refined: {refined_row["num_memory_vectors"]}')
        print(f'pAUC baseline/refined: {baseline_row["pAUC"]} / {refined_row["pAUC"]}')
        print(f'Recall@5%FPR baseline/refined: {baseline_row["Recall@5%FPR"]} / {refined_row["Recall@5%FPR"]}')
        continue

    if args.hard_normal_diagnostics:
        layer_idx = args.layer_filter - 1
        X_train = train_feature_layers[layer_idx].numpy()
        X_test = test_features_by_kind['clip_level'][layer_idx].numpy()
        y_test = np.asarray(gt_list).astype(int)
        test_is_source = np.asarray(source_list_machine).astype(bool)
        test_domains = np.where(test_is_source, 'source', 'target')
        test_files = np.asarray(test_dataset.file_list)
        train_domains = np.asarray(getattr(train_dataset, 'source_list', []))
        train_labels = np.asarray(train_dataset.label_list).reshape(-1).astype(int)
        train_files = np.asarray(train_dataset.file_list)

        source_train_idx = np.where((train_domains == 'source') & (train_labels == 0))[0]
        target_train_idx = np.where((train_domains == 'target') & (train_labels == 0))[0]
        if len(source_train_idx) == 0 or len(target_train_idx) == 0:
            raise ValueError('Hard-normal diagnostics require source and target normal training clips.')

        source_bank = X_train[source_train_idx]
        target_bank = X_train[target_train_idx]
        source_bank_files = train_files[source_train_idx].tolist()
        target_bank_files = train_files[target_train_idx].tolist()
        baseline_details = genrep_domain_normalized_details(
            source_bank,
            target_bank,
            X_test,
            source_bank_files=source_bank_files,
            target_bank_files=target_bank_files,
        )
        baseline_scores = baseline_details['scores']

        normal_idx = np.where(y_test == 0)[0]
        anomaly_idx = np.where(y_test != 0)[0]
        hard_normal_order = normal_idx[np.argsort(-baseline_scores[normal_idx])]

        os.makedirs('results', exist_ok=True)
        by_domain_rows = [
            metrics_row('all', y_test, baseline_scores),
            metrics_row('source_domain', y_test[test_is_source], baseline_scores[test_is_source]),
            metrics_row('target_domain', y_test[~test_is_source], baseline_scores[~test_is_source]),
            metrics_row('normal_only', y_test[normal_idx], baseline_scores[normal_idx]),
            metrics_row('anomaly_only', y_test[anomaly_idx], baseline_scores[anomaly_idx]),
        ]
        by_domain_df = pd.DataFrame(by_domain_rows)
        by_domain_df = by_domain_df[
            [
                'split',
                'num_normals',
                'num_anomalies',
                'AUC',
                'pAUC',
                'Recall@1%FPR',
                'Recall@5%FPR',
                'Recall@10%FPR',
                'FPR@90%Recall',
                'FPR@95%Recall',
                'score_gap',
                'standardized_gap',
            ]
        ]
        by_domain_path = 'results/hard_normal_diagnostics_grinder_layer5_by_domain.csv'
        by_domain_df.to_csv(by_domain_path, index=False)

        top_rows = []
        for rank, test_idx in enumerate(hard_normal_order[:50], start=1):
            top_rows.append({
                'rank': rank,
                'file_path': test_files[test_idx],
                'section_id': section_id_from_file(test_files[test_idx]),
                'domain': test_domains[test_idx],
                'score': baseline_scores[test_idx],
                'source_score_raw': baseline_details['source_score_raw'][test_idx],
                'target_score_raw': baseline_details['target_score_raw'][test_idx],
                'source_score_norm': baseline_details['source_score_norm'][test_idx],
                'target_score_norm': baseline_details['target_score_norm'][test_idx],
                'chosen_domain': baseline_details['chosen_domain'][test_idx],
                'nearest_neighbor_file': baseline_details['nearest_neighbor_file'][test_idx],
                'nearest_neighbor_domain': baseline_details['nearest_neighbor_domain'][test_idx],
                'nearest_neighbor_distance': baseline_details['nearest_neighbor_distance'][test_idx],
            })
        top_hard_df = pd.DataFrame(top_rows)
        top_hard_path = 'results/hard_normals_top50_grinder_layer5.csv'
        top_hard_df.to_csv(top_hard_path, index=False)

        def add_oracle_normals_and_score(variant, K, seed, added_test_idx, oracle_ablation):
            added_test_idx = np.asarray(added_test_idx, dtype=int)
            added_source_idx = added_test_idx[test_is_source[added_test_idx]]
            added_target_idx = added_test_idx[~test_is_source[added_test_idx]]

            source_parts = [source_bank]
            target_parts = [target_bank]
            source_files = list(source_bank_files)
            target_files = list(target_bank_files)
            if len(added_source_idx) > 0:
                source_parts.append(X_test[added_source_idx])
                source_files.extend(test_files[added_source_idx].tolist())
            if len(added_target_idx) > 0:
                target_parts.append(X_test[added_target_idx])
                target_files.extend(test_files[added_target_idx].tolist())

            source_bank_aug = np.concatenate(source_parts, axis=0)
            target_bank_aug = np.concatenate(target_parts, axis=0)
            eval_mask = np.ones(len(y_test), dtype=bool)
            eval_mask[added_test_idx] = False
            y_eval = y_test[eval_mask]
            X_eval = X_test[eval_mask]

            details = genrep_domain_normalized_details(
                source_bank_aug,
                target_bank_aug,
                X_eval,
                source_bank_files=source_files,
                target_bank_files=target_files,
            )
            row = ranking_row(variant, y_eval, details['scores'], include_standardized_gap=True)
            row.update({
                'oracle_ablation': oracle_ablation,
                'K': K,
                'seed': seed,
                'num_source_normals': len(source_bank_aug),
                'num_target_normals': len(target_bank_aug),
                'num_test_normals_eval': int(np.sum(y_eval == 0)),
                'num_test_anomalies_eval': int(np.sum(y_eval != 0)),
            })
            return row, len(added_source_idx), len(added_target_idx)

        scaling_rows = []
        baseline_row, _, _ = add_oracle_normals_and_score('baseline', 0, pd.NA, [], False)
        scaling_rows.append(baseline_row)

        print('\nHard-normal diagnostics sanity checks')
        print(f'official source normal count: {len(source_train_idx)}')
        print(f'official target normal count: {len(target_train_idx)}')
        print(f'test normal count: {len(normal_idx)}')
        print(f'test anomaly count: {len(anomaly_idx)}')
        print('\nTop 10 hard-normal file paths with scores')
        print(top_hard_df[['rank', 'file_path', 'domain', 'score']].head(10).to_string(index=False))

        for K in [5, 10, 20, 40]:
            added_idx = hard_normal_order[:K]
            hard_row, hard_source_count, hard_target_count = add_oracle_normals_and_score(
                'hard_topK',
                K,
                pd.NA,
                added_idx,
                True,
            )
            scaling_rows.append(hard_row)
            print(f'\nhard_topK K={K}')
            print(f'number of hard normals added: {K}')
            print(f'added hard normals source: {hard_source_count}')
            print(f'added hard normals target: {hard_target_count}')
            print(f'test normals remain after exclusion: {hard_row["num_test_normals_eval"]}')

            random_rows_for_k = []
            for seed_value in [0, 1, 2]:
                rng = np.random.default_rng(seed_value)
                random_added_idx = rng.choice(normal_idx, size=K, replace=False)
                random_row, random_source_count, random_target_count = add_oracle_normals_and_score(
                    f'random_{K}_seed{seed_value}',
                    K,
                    seed_value,
                    random_added_idx,
                    True,
                )
                scaling_rows.append(random_row)
                random_rows_for_k.append(random_row)
                print(f'random K={K} seed={seed_value}: added source={random_source_count}, target={random_target_count}, test normals remain={random_row["num_test_normals_eval"]}')

            random_df_for_k = pd.DataFrame(random_rows_for_k)
            mean_row = {
                'variant': f'random_{K}_mean',
                'oracle_ablation': True,
                'K': K,
                'seed': 'mean',
            }
            mean_columns = [
                'num_source_normals',
                'num_target_normals',
                'num_test_normals_eval',
                'num_test_anomalies_eval',
                'AUC',
                'pAUC',
                'Recall@1%FPR',
                'Recall@5%FPR',
                'Recall@10%FPR',
                'FPR@90%Recall',
                'FPR@95%Recall',
                'score_gap',
                'standardized_gap',
            ]
            for col in mean_columns:
                mean_row[col] = random_df_for_k[col].astype(float).mean()
            scaling_rows.append(mean_row)

        scaling_df = pd.DataFrame(scaling_rows)
        scaling_df = scaling_df[
            [
                'variant',
                'oracle_ablation',
                'K',
                'seed',
                'num_source_normals',
                'num_target_normals',
                'num_test_normals_eval',
                'num_test_anomalies_eval',
                'AUC',
                'pAUC',
                'Recall@1%FPR',
                'Recall@5%FPR',
                'Recall@10%FPR',
                'FPR@90%Recall',
                'FPR@95%Recall',
                'score_gap',
                'standardized_gap',
            ]
        ]
        scaling_path = 'results/hard_normal_oracle_scaling_grinder_layer5.csv'
        scaling_df.to_csv(scaling_path, index=False)

        print('\nHard-normal baseline metrics by domain')
        print(by_domain_df.to_string(index=False))
        print('\nHard-normal oracle scaling')
        print(scaling_df.to_string(index=False))
        print(f"Save by-domain diagnostics to {by_domain_path}")
        print(f"Save top hard normals to {top_hard_path}")
        print(f"Save hard-normal oracle scaling to {scaling_path}")
        print(f"Save log to {save_dir}")
        raise SystemExit

    if args.source_size_sensitivity:
        layer_idx = args.layer_filter - 1
        X_train = train_feature_layers[layer_idx].numpy()
        X_test = test_features_by_kind['clip_level'][layer_idx].numpy()
        y_test = np.asarray(gt_list).astype(int)
        test_is_source = np.asarray(source_list_machine).astype(bool)
        train_domains = np.asarray(getattr(train_dataset, 'source_list', []))
        train_labels = np.asarray(train_dataset.label_list).reshape(-1).astype(int)
        train_files = np.asarray(train_dataset.file_list)
        test_files = np.asarray(test_dataset.file_list)

        source_train_idx = np.where((train_domains == 'source') & (train_labels == 0))[0]
        target_train_idx = np.where((train_domains == 'target') & (train_labels == 0))[0]
        if len(source_train_idx) < 990 or len(target_train_idx) != 10:
            print(f'WARNING: expected 990 source and 10 target grinder train normals, got {len(source_train_idx)} source and {len(target_train_idx)} target.')
        if len(source_train_idx) == 0 or len(target_train_idx) == 0:
            raise ValueError('Source-size sensitivity requires source and target normal training clips.')

        normal_idx = np.where(y_test == 0)[0]
        anomaly_idx = np.where(y_test != 0)[0]
        results_rows = []
        source_counts = [100, 250, 500, 990]
        hard_ks = [0, 10, 20, 40]

        def score_source_size_variant(variant, source_bank, target_bank, eval_mask, hard_K, oracle_ablation):
            y_eval = y_test[eval_mask]
            X_eval = X_test[eval_mask]
            details = genrep_domain_normalized_details(source_bank, target_bank, X_eval)
            row = ranking_row(variant, y_eval, details['scores'], include_standardized_gap=True)
            row.update({
                'oracle_ablation': oracle_ablation,
                'source_count': requested_source_count,
                'hard_K': hard_K,
                'num_source_normals': len(source_bank),
                'num_target_normals': len(target_bank),
                'num_memory_vectors': len(source_bank) + len(target_bank),
                'num_test_normals_eval': int(np.sum(y_eval == 0)),
                'num_test_anomalies_eval': int(np.sum(y_eval != 0)),
            })
            return row

        print('\nSource-size sensitivity sanity checks')
        print(f'official source normal count: {len(source_train_idx)}')
        print(f'official target normal count: {len(target_train_idx)}')
        print(f'test normal count: {len(normal_idx)}')
        print(f'test anomaly count: {len(anomaly_idx)}')

        for requested_source_count in source_counts:
            if requested_source_count > len(source_train_idx):
                print(f'skip source_count={requested_source_count}: only {len(source_train_idx)} source normals available')
                continue

            rng = np.random.default_rng(args.random_seed)
            sampled_source_idx = rng.permutation(source_train_idx)[:requested_source_count]
            source_bank = X_train[sampled_source_idx]
            target_bank = X_train[target_train_idx]
            source_bank_files = train_files[sampled_source_idx].tolist()
            target_bank_files = train_files[target_train_idx].tolist()

            baseline_details = genrep_domain_normalized_details(
                source_bank,
                target_bank,
                X_test,
                source_bank_files=source_bank_files,
                target_bank_files=target_bank_files,
            )
            baseline_scores = baseline_details['scores']
            hard_normal_order = normal_idx[np.argsort(-baseline_scores[normal_idx])]

            for hard_K in hard_ks:
                oracle_ablation = hard_K > 0
                added_idx = hard_normal_order[:hard_K]
                added_source_idx = added_idx[test_is_source[added_idx]]
                added_target_idx = added_idx[~test_is_source[added_idx]]

                source_parts = [source_bank]
                target_parts = [target_bank]
                if len(added_source_idx) > 0:
                    source_parts.append(X_test[added_source_idx])
                if len(added_target_idx) > 0:
                    target_parts.append(X_test[added_target_idx])
                source_bank_aug = np.concatenate(source_parts, axis=0)
                target_bank_aug = np.concatenate(target_parts, axis=0)

                eval_mask = np.ones(len(y_test), dtype=bool)
                if hard_K > 0:
                    eval_mask[added_idx] = False

                variant = 'baseline' if hard_K == 0 else 'hard_topK'
                row = score_source_size_variant(
                    variant,
                    source_bank_aug,
                    target_bank_aug,
                    eval_mask,
                    hard_K,
                    oracle_ablation,
                )
                results_rows.append(row)

                print(f'\nsource_count requested: {requested_source_count}')
                print(f'actual source normals used: {len(source_bank_aug)}')
                print(f'target normals used: {len(target_bank_aug)}')
                print(f'hard normals added: {hard_K}')
                print(f'hard normals added source: {len(added_source_idx)}')
                print(f'hard normals added target: {len(added_target_idx)}')
                print(f'memory vector count: {len(source_bank_aug) + len(target_bank_aug)}')
                print(f'test normals remaining: {row["num_test_normals_eval"]}')
                print(f'test anomalies remaining: {row["num_test_anomalies_eval"]}')
                if hard_K > 0:
                    print('top added hard-normal file paths:')
                    print(pd.DataFrame({
                        'file_path': test_files[added_idx[:min(5, len(added_idx))]],
                        'score': baseline_scores[added_idx[:min(5, len(added_idx))]],
                    }).to_string(index=False))

        os.makedirs('results', exist_ok=True)
        results_df = pd.DataFrame(results_rows)
        results_df = results_df[
            [
                'variant',
                'oracle_ablation',
                'source_count',
                'hard_K',
                'num_source_normals',
                'num_target_normals',
                'num_memory_vectors',
                'num_test_normals_eval',
                'num_test_anomalies_eval',
                'AUC',
                'pAUC',
                'Recall@1%FPR',
                'Recall@5%FPR',
                'Recall@10%FPR',
                'FPR@90%Recall',
                'FPR@95%Recall',
                'score_gap',
                'standardized_gap',
            ]
        ]
        results_path = 'results/source_size_sensitivity_grinder_layer5.csv'
        results_df.to_csv(results_path, index=False)
        print('\nSource-size sensitivity: grinder layer 5')
        print(results_df.to_string(index=False))
        print(f"Save source-size sensitivity results to {results_path}")
        print(f"Save log to {save_dir}")
        raise SystemExit

    if args.hard_normal_memmixup_tradeoff:
        layer_idx = args.layer_filter - 1
        X_train = train_feature_layers[layer_idx].numpy()
        X_test = test_features_by_kind['clip_level'][layer_idx].numpy()
        y_test = np.asarray(gt_list).astype(int)
        test_is_source = np.asarray(source_list_machine).astype(bool)
        train_domains = np.asarray(getattr(train_dataset, 'source_list', []))
        train_labels = np.asarray(train_dataset.label_list).reshape(-1).astype(int)

        source_train_idx = np.where((train_domains == 'source') & (train_labels == 0))[0]
        target_train_idx = np.where((train_domains == 'target') & (train_labels == 0))[0]
        if len(source_train_idx) == 0 or len(target_train_idx) == 0:
            raise ValueError('Hard-normal MemMixup tradeoff requires source and target normal training clips.')

        normal_idx = np.where(y_test == 0)[0]
        anomaly_idx = np.where(y_test != 0)[0]
        source_counts = [100, 990]
        hard_ks = [0, 20, 40]
        mix_ks = [0, 1, 2, 5, 10]
        tradeoff_rows = []

        def build_target_bank_with_mixup(source_bank_current, target_original_current, mix_k):
            if mix_k == 0:
                return target_original_current, 0
            dist_matrix = calc_dist_matrix(
                torch.as_tensor(target_original_current, dtype=torch.float32),
                torch.as_tensor(source_bank_current, dtype=torch.float32),
            )
            _, neighbor_idx = torch.topk(dist_matrix, k=mix_k, dim=1, largest=False)
            neighbor_idx = neighbor_idx.cpu().detach().numpy()
            mixed_batches = []
            for target_id, source_ids in enumerate(neighbor_idx):
                nearest_sources = source_bank_current[source_ids]
                mixed_batches.append(0.9 * target_original_current[target_id] + 0.1 * nearest_sources)
            mixed_features = np.concatenate(mixed_batches, axis=0)
            return np.concatenate([target_original_current, mixed_features], axis=0), len(mixed_features)

        print('\nHard-normal MemMixup tradeoff sanity checks')
        print(f'official source normal count: {len(source_train_idx)}')
        print(f'official target normal count: {len(target_train_idx)}')
        print(f'test normal count: {len(normal_idx)}')
        print(f'test anomaly count: {len(anomaly_idx)}')

        for source_count in source_counts:
            if source_count > len(source_train_idx):
                print(f'skip source_count={source_count}: only {len(source_train_idx)} source normals available')
                continue

            rng = np.random.default_rng(args.random_seed)
            sampled_source_idx = rng.permutation(source_train_idx)[:source_count]
            source_bank_base = X_train[sampled_source_idx]
            target_bank_base = X_train[target_train_idx]

            baseline_details = genrep_domain_normalized_details(
                source_bank_base,
                target_bank_base,
                X_test,
            )
            baseline_scores = baseline_details['scores']
            hard_normal_order = normal_idx[np.argsort(-baseline_scores[normal_idx])]

            for hard_K in hard_ks:
                added_idx = hard_normal_order[:hard_K]
                added_source_idx = added_idx[test_is_source[added_idx]]
                added_target_idx = added_idx[~test_is_source[added_idx]]

                source_parts = [source_bank_base]
                target_original_parts = [target_bank_base]
                if len(added_source_idx) > 0:
                    source_parts.append(X_test[added_source_idx])
                if len(added_target_idx) > 0:
                    target_original_parts.append(X_test[added_target_idx])
                source_bank_current = np.concatenate(source_parts, axis=0)
                target_original_current = np.concatenate(target_original_parts, axis=0)

                eval_mask = np.ones(len(y_test), dtype=bool)
                if hard_K > 0:
                    eval_mask[added_idx] = False
                y_eval = y_test[eval_mask]
                X_eval = X_test[eval_mask]

                for mix_k in mix_ks:
                    target_bank_current, num_target_mixed = build_target_bank_with_mixup(
                        source_bank_current,
                        target_original_current,
                        mix_k,
                    )
                    details = genrep_domain_normalized_details(
                        source_bank_current,
                        target_bank_current,
                        X_eval,
                    )
                    if hard_K == 0 and mix_k == 0:
                        variant = 'baseline'
                    elif hard_K == 0:
                        variant = 'memmix'
                    elif mix_k == 0:
                        variant = 'hard_topK'
                    else:
                        variant = 'hard_topK_memmix'

                    row = ranking_row(variant, y_eval, details['scores'], include_standardized_gap=True)
                    num_memory_vectors = len(source_bank_current) + len(target_bank_current)
                    row.update({
                        'oracle_ablation': hard_K > 0,
                        'source_count': source_count,
                        'hard_K': hard_K,
                        'mix_Ks': mix_k,
                        'num_source_normals': len(source_bank_current),
                        'num_target_original': len(target_original_current),
                        'num_target_mixed': num_target_mixed,
                        'num_memory_vectors': num_memory_vectors,
                        'relative_memory_cost_vs_1000': num_memory_vectors / 1000,
                        'num_test_normals_eval': int(np.sum(y_eval == 0)),
                        'num_test_anomalies_eval': int(np.sum(y_eval != 0)),
                    })
                    tradeoff_rows.append(row)

                    print(f'\nsource_count: {source_count}')
                    print(f'hard_K: {hard_K}')
                    print(f'mix_Ks: {mix_k}')
                    print(f'source normals used: {len(source_bank_current)}')
                    print(f'original target normals used: {len(target_original_current)}')
                    print(f'mixed target features created: {num_target_mixed}')
                    print(f'total memory vectors: {num_memory_vectors}')
                    print(f'relative memory cost: {num_memory_vectors / 1000}')
                    print(f'test normals remaining: {row["num_test_normals_eval"]}')
                    print(f'test anomalies remaining: {row["num_test_anomalies_eval"]}')
                    print(f'pAUC: {row["pAUC"]}')
                    print(f'Recall@5%FPR: {row["Recall@5%FPR"]}')

        os.makedirs('results', exist_ok=True)
        tradeoff_df = pd.DataFrame(tradeoff_rows)
        tradeoff_df = tradeoff_df[
            [
                'variant',
                'oracle_ablation',
                'source_count',
                'hard_K',
                'mix_Ks',
                'num_source_normals',
                'num_target_original',
                'num_target_mixed',
                'num_memory_vectors',
                'relative_memory_cost_vs_1000',
                'num_test_normals_eval',
                'num_test_anomalies_eval',
                'AUC',
                'pAUC',
                'Recall@1%FPR',
                'Recall@5%FPR',
                'Recall@10%FPR',
                'FPR@90%Recall',
                'FPR@95%Recall',
                'score_gap',
                'standardized_gap',
            ]
        ]
        tradeoff_path = 'results/hard_normal_memmixup_tradeoff_grinder_layer5.csv'
        tradeoff_df.to_csv(tradeoff_path, index=False)
        print('\nHard-normal MemMixup tradeoff: grinder layer 5')
        print(tradeoff_df.to_string(index=False))
        print(f"Save hard-normal MemMixup tradeoff results to {tradeoff_path}")
        print(f"Save log to {save_dir}")
        raise SystemExit

    if args.refined_memory_scoring_sweep:
        layer_idx = args.layer_filter - 1
        X_train = train_feature_layers[layer_idx].numpy()
        X_test = test_features_by_kind['clip_level'][layer_idx].numpy()
        y_test = np.asarray(gt_list).astype(int)
        test_is_source = np.asarray(source_list_machine).astype(bool)
        train_domains = np.asarray(getattr(train_dataset, 'source_list', []))
        train_labels = np.asarray(train_dataset.label_list).reshape(-1).astype(int)

        source_train_idx = np.where((train_domains == 'source') & (train_labels == 0))[0]
        target_train_idx = np.where((train_domains == 'target') & (train_labels == 0))[0]
        if len(source_train_idx) == 0 or len(target_train_idx) == 0:
            raise ValueError('Refined-memory scoring sweep requires source and target normal training clips.')

        normal_idx = np.where(y_test == 0)[0]
        rng = np.random.default_rng(args.random_seed)
        source100_idx = rng.permutation(source_train_idx)[:100]
        source100_bank_base = X_train[source100_idx]
        source990_bank_base = X_train[source_train_idx]
        target_bank_base = X_train[target_train_idx]

        baseline100_details = genrep_domain_normalized_details(
            source100_bank_base,
            target_bank_base,
            X_test,
            knn_k=1,
        )
        hard_normal_order = normal_idx[np.argsort(-baseline100_details['scores'][normal_idx])]
        hard40_idx = hard_normal_order[:40]
        hard_source_idx = hard40_idx[test_is_source[hard40_idx]]
        hard_target_idx = hard40_idx[~test_is_source[hard40_idx]]

        source_refined_bank = np.concatenate([source100_bank_base, X_test[hard_source_idx]], axis=0)
        target_refined_original = np.concatenate([target_bank_base, X_test[hard_target_idx]], axis=0)
        eval_mask_refined = np.ones(len(y_test), dtype=bool)
        eval_mask_refined[hard40_idx] = False
        X_eval_refined = X_test[eval_mask_refined]
        y_eval_refined = y_test[eval_mask_refined]

        def build_refined_target_with_mixup(source_bank_current, target_original_current, mix_k):
            if mix_k == 0:
                return target_original_current, 0
            dist_matrix = calc_dist_matrix(
                torch.as_tensor(target_original_current, dtype=torch.float32),
                torch.as_tensor(source_bank_current, dtype=torch.float32),
            )
            _, neighbor_idx = torch.topk(dist_matrix, k=mix_k, dim=1, largest=False)
            neighbor_idx = neighbor_idx.cpu().detach().numpy()
            mixed_batches = []
            for target_id, source_ids in enumerate(neighbor_idx):
                nearest_sources = source_bank_current[source_ids]
                mixed_batches.append(0.9 * target_original_current[target_id] + 0.1 * nearest_sources)
            mixed_features = np.concatenate(mixed_batches, axis=0)
            return np.concatenate([target_original_current, mixed_features], axis=0), len(mixed_features)

        ranking_rows = []

        def add_sweep_row(
                variant,
                oracle_ablation,
                scorer,
                source_count,
                hard_K,
                mix_Ks,
                knn_k,
                pca_dim,
                num_source_normals,
                num_target_original,
                num_target_mixed,
                num_memory_vectors,
                y_eval,
                scores,
        ):
            row = ranking_row(variant, y_eval, scores, include_standardized_gap=True)
            row.update({
                'oracle_ablation': oracle_ablation,
                'scorer': scorer,
                'source_count': source_count,
                'hard_K': hard_K,
                'mix_Ks': mix_Ks,
                'knn_k': knn_k,
                'pca_dim': pca_dim,
                'num_source_normals': num_source_normals,
                'num_target_original': num_target_original,
                'num_target_mixed': num_target_mixed,
                'num_memory_vectors': num_memory_vectors,
                'relative_memory_cost_vs_1000': num_memory_vectors / 1000 if pd.notna(num_memory_vectors) else pd.NA,
                'num_test_normals_eval': int(np.sum(y_eval == 0)),
                'num_test_anomalies_eval': int(np.sum(y_eval != 0)),
            })
            ranking_rows.append(row)
            print(f'\nvariant: {variant}')
            print(f'scorer: {scorer}')
            print(f'mix_Ks: {mix_Ks}')
            print(f'knn_k or pca_dim: {knn_k if pd.notna(knn_k) else pca_dim}')
            print(f'source normals used: {num_source_normals}')
            print(f'original target normals used: {num_target_original}')
            print(f'mixed target features created: {num_target_mixed}')
            print(f'total memory vectors: {num_memory_vectors}')
            print(f'relative memory cost: {row["relative_memory_cost_vs_1000"]}')
            print(f'test normals remaining: {row["num_test_normals_eval"]}')
            print(f'test anomalies remaining: {row["num_test_anomalies_eval"]}')
            print(f'AUC: {row["AUC"]}')
            print(f'pAUC: {row["pAUC"]}')
            print(f'Recall@5%FPR: {row["Recall@5%FPR"]}')

        print('\nRefined-memory scoring sweep sanity checks')
        print(f'official source normal count: {len(source_train_idx)}')
        print(f'official target normal count: {len(target_train_idx)}')
        print(f'selected hard normals: {len(hard40_idx)}')
        print(f'selected hard normals source: {len(hard_source_idx)}')
        print(f'selected hard normals target: {len(hard_target_idx)}')
        print(f'test normals after hard-normal exclusion: {int(np.sum(y_eval_refined == 0))}')
        print(f'test anomalies after hard-normal exclusion: {int(np.sum(y_eval_refined != 0))}')

        original_details = genrep_domain_normalized_details(
            source990_bank_base,
            target_bank_base,
            X_test,
            knn_k=1,
        )
        add_sweep_row(
            'original_990source_nohard_nomix_knn1',
            False,
            'knn',
            990,
            0,
            0,
            1,
            pd.NA,
            len(source990_bank_base),
            len(target_bank_base),
            0,
            len(source990_bank_base) + len(target_bank_base),
            y_test,
            original_details['scores'],
        )

        refined_banks = {}
        for mix_k in [0, 1, 2]:
            target_bank_current, num_target_mixed = build_refined_target_with_mixup(
                source_refined_bank,
                target_refined_original,
                mix_k,
            )
            refined_banks[mix_k] = (target_bank_current, num_target_mixed)
            for knn_k_value in [1, 2, 3, 5, 10]:
                details = genrep_domain_normalized_details(
                    source_refined_bank,
                    target_bank_current,
                    X_eval_refined,
                    knn_k=knn_k_value,
                )
                add_sweep_row(
                    f'refined_mix{mix_k}_knn{knn_k_value}',
                    True,
                    'knn',
                    100,
                    40,
                    mix_k,
                    knn_k_value,
                    pd.NA,
                    len(source_refined_bank),
                    len(target_refined_original),
                    num_target_mixed,
                    len(source_refined_bank) + len(target_bank_current),
                    y_eval_refined,
                    details['scores'],
                )

        for mix_k in [0, 1, 2]:
            target_bank_current, num_target_mixed = refined_banks[mix_k]
            refined_memory_bank = np.concatenate([source_refined_bank, target_bank_current], axis=0)
            for pca_dim_value in [64, 128, 256]:
                if pca_dim_value > min(refined_memory_bank.shape):
                    print(f'skip refined_mix{mix_k}_maha{pca_dim_value}: pca_dim exceeds min(memory_samples, feature_dim)={min(refined_memory_bank.shape)}')
                    continue
                scaler, pca, mu, var = fit_mahalanobis_pca(refined_memory_bank, pca_dim_value)
                scores = mahalanobis_pca_scores(X_eval_refined, scaler, pca, mu, var)
                add_sweep_row(
                    f'refined_mix{mix_k}_maha{pca_dim_value}',
                    True,
                    'mahalanobis_pca',
                    100,
                    40,
                    mix_k,
                    pd.NA,
                    pca_dim_value,
                    len(source_refined_bank),
                    len(target_refined_original),
                    num_target_mixed,
                    len(source_refined_bank) + len(target_bank_current),
                    y_eval_refined,
                    scores,
                )

        probe_scores = linear_probe_oof_scores(X_eval_refined, y_eval_refined)
        add_sweep_row(
            'linear_probe_upper_bound',
            True,
            'linear_probe',
            pd.NA,
            pd.NA,
            pd.NA,
            pd.NA,
            pd.NA,
            pd.NA,
            pd.NA,
            pd.NA,
            pd.NA,
            y_eval_refined,
            probe_scores,
        )

        os.makedirs('results', exist_ok=True)
        ranking_df = pd.DataFrame(ranking_rows)
        ranking_df = ranking_df[
            [
                'variant',
                'oracle_ablation',
                'scorer',
                'source_count',
                'hard_K',
                'mix_Ks',
                'knn_k',
                'pca_dim',
                'num_source_normals',
                'num_target_original',
                'num_target_mixed',
                'num_memory_vectors',
                'relative_memory_cost_vs_1000',
                'num_test_normals_eval',
                'num_test_anomalies_eval',
                'AUC',
                'pAUC',
                'Recall@1%FPR',
                'Recall@5%FPR',
                'Recall@10%FPR',
                'FPR@90%Recall',
                'FPR@95%Recall',
                'score_gap',
                'standardized_gap',
            ]
        ]
        ranking_path = 'results/refined_memory_scoring_sweep_grinder_layer5_ranking.csv'
        ranking_df.to_csv(ranking_path, index=False)
        print('\nRefined-memory scoring sweep ranking')
        print(ranking_df.to_string(index=False))
        print('No clean non-test calibration-normal split exists for this oracle refined-memory mode; threshold CSV skipped.')
        print(f"Save refined-memory scoring sweep ranking to {ranking_path}")
        print(f"Save log to {save_dir}")
        raise SystemExit

    if args.refined_memory_pca_knn_sweep:
        layer_idx = args.layer_filter - 1
        X_train = train_feature_layers[layer_idx].numpy()
        X_test = test_features_by_kind['clip_level'][layer_idx].numpy()
        y_test = np.asarray(gt_list).astype(int)
        test_is_source = np.asarray(source_list_machine).astype(bool)
        train_domains = np.asarray(getattr(train_dataset, 'source_list', []))
        train_labels = np.asarray(train_dataset.label_list).reshape(-1).astype(int)

        embedding_dim_original = X_train.shape[1]
        source_train_idx = np.where((train_domains == 'source') & (train_labels == 0))[0]
        target_train_idx = np.where((train_domains == 'target') & (train_labels == 0))[0]
        if len(source_train_idx) == 0 or len(target_train_idx) == 0:
            raise ValueError('Refined-memory PCA-kNN sweep requires source and target normal training clips.')

        normal_idx = np.where(y_test == 0)[0]
        rng = np.random.default_rng(args.random_seed)
        source100_idx = rng.permutation(source_train_idx)[:100]
        source100_bank_base = X_train[source100_idx]
        target_bank_base = X_train[target_train_idx]

        baseline100_details = genrep_domain_normalized_details(
            source100_bank_base,
            target_bank_base,
            X_test,
            knn_k=1,
        )
        hard_normal_order = normal_idx[np.argsort(-baseline100_details['scores'][normal_idx])]
        hard40_idx = hard_normal_order[:40]
        hard_source_idx = hard40_idx[test_is_source[hard40_idx]]
        hard_target_idx = hard40_idx[~test_is_source[hard40_idx]]

        source_refined_bank = np.concatenate([source100_bank_base, X_test[hard_source_idx]], axis=0)
        target_refined_original = np.concatenate([target_bank_base, X_test[hard_target_idx]], axis=0)
        eval_mask_refined = np.ones(len(y_test), dtype=bool)
        eval_mask_refined[hard40_idx] = False
        X_eval_refined = X_test[eval_mask_refined]
        y_eval_refined = y_test[eval_mask_refined]

        def build_pca_knn_target_with_mixup(source_bank_current, target_original_current, mix_k):
            if mix_k == 0:
                return target_original_current, 0
            dist_matrix = calc_dist_matrix(
                torch.as_tensor(target_original_current, dtype=torch.float32),
                torch.as_tensor(source_bank_current, dtype=torch.float32),
            )
            _, neighbor_idx = torch.topk(dist_matrix, k=mix_k, dim=1, largest=False)
            neighbor_idx = neighbor_idx.cpu().detach().numpy()
            mixed_batches = []
            for target_id, source_ids in enumerate(neighbor_idx):
                nearest_sources = source_bank_current[source_ids]
                mixed_batches.append(0.9 * target_original_current[target_id] + 0.1 * nearest_sources)
            mixed_features = np.concatenate(mixed_batches, axis=0)
            return np.concatenate([target_original_current, mixed_features], axis=0), len(mixed_features)

        sweep_rows = []
        pca_dims = [128, 256, 512, 768, 1024, 2048, 4096, 6144]

        print('\nRefined-memory PCA-kNN sweep sanity checks')
        print(f'official source normal count: {len(source_train_idx)}')
        print(f'official target normal count: {len(target_train_idx)}')
        print(f'selected hard normals: {len(hard40_idx)}')
        print(f'selected hard normals source: {len(hard_source_idx)}')
        print(f'selected hard normals target: {len(hard_target_idx)}')
        print(f'test normals after hard-normal exclusion: {int(np.sum(y_eval_refined == 0))}')
        print(f'test anomalies after hard-normal exclusion: {int(np.sum(y_eval_refined != 0))}')

        for mix_k in [0, 1, 2]:
            target_bank_current, num_target_mixed = build_pca_knn_target_with_mixup(
                source_refined_bank,
                target_refined_original,
                mix_k,
            )
            refined_memory_bank = np.concatenate([source_refined_bank, target_bank_current], axis=0)
            num_memory_vectors = len(refined_memory_bank)

            for pca_dim_value in pca_dims:
                if pca_dim_value == embedding_dim_original:
                    source_scored = source_refined_bank
                    target_scored = target_bank_current
                    test_scored = X_eval_refined
                    embedding_dim_used = embedding_dim_original
                    explained_variance = pd.NA
                    variant = f'refined_mix{mix_k}_pca{pca_dim_value}_knn1'
                else:
                    if pca_dim_value > min(refined_memory_bank.shape):
                        print(f'skip mix_Ks={mix_k}, pca_dim={pca_dim_value}: pca_dim exceeds min(memory_samples, feature_dim)={min(refined_memory_bank.shape)}')
                        continue
                    scaler = StandardScaler()
                    memory_scaled = scaler.fit_transform(refined_memory_bank)
                    pca = PCA(n_components=pca_dim_value, random_state=0)
                    memory_pca = pca.fit_transform(memory_scaled)
                    source_scored = memory_pca[:len(source_refined_bank)]
                    target_scored = memory_pca[len(source_refined_bank):]
                    test_scored = pca.transform(scaler.transform(X_eval_refined))
                    embedding_dim_used = pca_dim_value
                    explained_variance = np.sum(pca.explained_variance_ratio_)
                    variant = f'refined_mix{mix_k}_pca{pca_dim_value}_knn1'

                details = genrep_domain_normalized_details(
                    source_scored,
                    target_scored,
                    test_scored,
                    knn_k=1,
                )
                row = ranking_row(variant, y_eval_refined, details['scores'], include_standardized_gap=True)
                row.update({
                    'oracle_ablation': True,
                    'source_count': 100,
                    'hard_K': 40,
                    'mix_Ks': mix_k,
                    'pca_dim': pca_dim_value,
                    'embedding_dim_original': embedding_dim_original,
                    'embedding_dim_used': embedding_dim_used,
                    'num_source_normals': len(source_refined_bank),
                    'num_target_original': len(target_refined_original),
                    'num_target_mixed': num_target_mixed,
                    'num_memory_vectors': num_memory_vectors,
                    'relative_memory_vectors_vs_1000': num_memory_vectors / 1000,
                    'relative_distance_cost_vs_original_baseline': (num_memory_vectors * embedding_dim_used) / (1000 * embedding_dim_original),
                    'relative_distance_cost_vs_refined_6144d': embedding_dim_used / embedding_dim_original,
                    'num_test_normals_eval': int(np.sum(y_eval_refined == 0)),
                    'num_test_anomalies_eval': int(np.sum(y_eval_refined != 0)),
                })
                sweep_rows.append(row)

                print(f'\nmix_Ks: {mix_k}')
                print(f'pca_dim: {pca_dim_value}')
                print(f'PCA explained variance: {explained_variance}')
                print(f'memory vectors: {num_memory_vectors}')
                print(f'embedding_dim_used: {embedding_dim_used}')
                print(f'relative distance cost vs original baseline: {row["relative_distance_cost_vs_original_baseline"]}')
                print(f'pAUC: {row["pAUC"]}')
                print(f'Recall@5%FPR: {row["Recall@5%FPR"]}')

        os.makedirs('results', exist_ok=True)
        sweep_df = pd.DataFrame(sweep_rows)
        sweep_df = sweep_df[
            [
                'variant',
                'oracle_ablation',
                'source_count',
                'hard_K',
                'mix_Ks',
                'pca_dim',
                'embedding_dim_original',
                'embedding_dim_used',
                'num_source_normals',
                'num_target_original',
                'num_target_mixed',
                'num_memory_vectors',
                'relative_memory_vectors_vs_1000',
                'relative_distance_cost_vs_original_baseline',
                'relative_distance_cost_vs_refined_6144d',
                'num_test_normals_eval',
                'num_test_anomalies_eval',
                'AUC',
                'pAUC',
                'Recall@1%FPR',
                'Recall@5%FPR',
                'Recall@10%FPR',
                'FPR@90%Recall',
                'FPR@95%Recall',
                'score_gap',
                'standardized_gap',
            ]
        ]
        sweep_df = sweep_df.sort_values(
            by=['Recall@5%FPR', 'pAUC', 'relative_distance_cost_vs_original_baseline'],
            ascending=[False, False, True],
        )
        sweep_path = 'results/refined_memory_pca_knn_sweep_grinder_layer5.csv'
        sweep_df.to_csv(sweep_path, index=False)
        print('\nRefined-memory PCA-kNN sweep: grinder layer 5')
        print(sweep_df.to_string(index=False))
        print(f"Save refined-memory PCA-kNN sweep results to {sweep_path}")
        print(f"Save log to {save_dir}")
        raise SystemExit

    if args.target_normal_scaling:
        layer_idx = args.layer_filter - 1
        X_train = train_feature_layers[layer_idx].numpy()
        X_test = test_features_by_kind['clip_level'][layer_idx].numpy()
        y_test = np.asarray(gt_list).astype(int)
        test_is_source = np.asarray(source_list_machine).astype(bool)
        train_domains = np.asarray(getattr(train_dataset, 'source_list', []))
        train_labels = np.asarray(train_dataset.label_list).reshape(-1).astype(int)

        source_train_idx = np.where((train_domains == 'source') & (train_labels == 0))[0]
        official_target_train_idx = np.where((train_domains == 'target') & (train_labels == 0))[0]
        if len(source_train_idx) == 0 or len(official_target_train_idx) == 0:
            raise ValueError('Target-normal scaling requires source and target normal training clips.')

        source_bank = X_train[source_train_idx]
        official_target_bank = X_train[official_target_train_idx]
        oracle_target_test_idx = np.where((y_test == 0) & (~test_is_source))[0]
        rng = np.random.default_rng(args.random_seed)
        oracle_order = rng.permutation(oracle_target_test_idx)

        official_target_count = len(official_target_train_idx)
        all_available_count = official_target_count + len(oracle_target_test_idx)
        requested_counts = [10, 25, 50, 100, 200, 'all_available']
        scaling_rows = []

        print('\nTarget-normal scaling sanity checks')
        print(f'source normal count: {len(source_train_idx)}')
        print(f'official target normal count: {official_target_count}')
        print(f'available oracle target normal count: {len(oracle_target_test_idx)}')
        if not args.allow_oracle_test_normals:
            print('official mode: no larger official target-normal counts are available beyond 10')

        for requested_count in requested_counts:
            if requested_count == 'all_available':
                target_count = all_available_count
                variant = 'target_count_all_available'
            else:
                target_count = requested_count
                variant = f'target_count_{target_count}'

            if target_count < official_target_count:
                print(f'skip {variant}: requested fewer than official target normals')
                continue
            if target_count > official_target_count and not args.allow_oracle_test_normals:
                print(f'skip {variant}: requires oracle test normals')
                continue
            if target_count > all_available_count:
                print(f'skip {variant}: requested {target_count}, but only {all_available_count} confirmed target normals are available')
                continue
            if requested_count == 'all_available' and target_count == official_target_count and len(scaling_rows) > 0:
                print(f'skip {variant}: same target count as official mode')
                continue

            num_oracle_needed = max(0, target_count - official_target_count)
            selected_oracle_idx = oracle_order[:num_oracle_needed]
            oracle_ablation = num_oracle_needed > 0
            target_bank_parts = [official_target_bank]
            if num_oracle_needed > 0:
                target_bank_parts.append(X_test[selected_oracle_idx])
            target_bank = np.concatenate(target_bank_parts, axis=0)

            eval_mask = np.ones(len(y_test), dtype=bool)
            if num_oracle_needed > 0:
                eval_mask[selected_oracle_idx] = False
            y_eval = y_test[eval_mask]
            X_eval = X_test[eval_mask]

            num_test_normals_eval = int(np.sum(y_eval == 0))
            num_test_anomalies_eval = int(np.sum(y_eval != 0))
            print(f'\nvariant: {variant}')
            print(f'source normal count: {len(source_train_idx)}')
            print(f'official target normal count: {official_target_count}')
            print(f'extra oracle target normal count: {num_oracle_needed}')
            print(f'total target normals used: {len(target_bank)}')
            print(f'test normals remaining for evaluation: {num_test_normals_eval}')
            print(f'test anomalies remaining for evaluation: {num_test_anomalies_eval}')
            print(f'oracle_ablation: {oracle_ablation}')

            if num_test_normals_eval == 0 or num_test_anomalies_eval == 0:
                print(f'skip {variant}: evaluation requires both normal and anomaly clips')
                continue

            scores = genrep_domain_normalized_scores(source_bank, target_bank, X_eval)
            row = ranking_row(variant, y_eval, scores, include_standardized_gap=True)
            row.update({
                'oracle_ablation': oracle_ablation,
                'target_count': target_count,
                'num_source_normals': len(source_train_idx),
                'num_target_normals_used': len(target_bank),
                'num_test_normals_eval': num_test_normals_eval,
                'num_test_anomalies_eval': num_test_anomalies_eval,
            })
            scaling_rows.append(row)

        os.makedirs('results', exist_ok=True)
        scaling_df = pd.DataFrame(scaling_rows)
        scaling_df = scaling_df[
            [
                'variant',
                'oracle_ablation',
                'target_count',
                'num_source_normals',
                'num_target_normals_used',
                'num_test_normals_eval',
                'num_test_anomalies_eval',
                'AUC',
                'pAUC',
                'Recall@1%FPR',
                'Recall@5%FPR',
                'Recall@10%FPR',
                'FPR@90%Recall',
                'FPR@95%Recall',
                'score_gap',
                'standardized_gap',
            ]
        ]
        scaling_path = 'results/target_normal_scaling_grinder_layer5.csv'
        scaling_df.to_csv(scaling_path, index=False)
        print('\nTarget-normal scaling: grinder layer 5')
        print(scaling_df.to_string(index=False))
        print(f"Save target-normal scaling results to {scaling_path}")
        print(f"Save log to {save_dir}")
        raise SystemExit

    if args.mahalanobis_pca_comparison:
        layer_idx = args.layer_filter - 1
        X_train = train_feature_layers[layer_idx].numpy()
        X_test = test_features_by_kind['clip_level'][layer_idx].numpy()
        train_indices = np.arange(X_train.shape[0])
        train_domains = np.asarray(getattr(train_dataset, 'source_list', []))
        stratify = train_domains if len(train_domains) == len(train_indices) else None
        fit_idx, cal_idx = train_test_split(
            train_indices,
            test_size=0.2,
            random_state=0,
            stratify=stratify,
        )
        X_fit = X_train[fit_idx]
        X_cal = X_train[cal_idx]

        print(f'Number of fit clips: {len(fit_idx)}')
        print(f'Number of calibration clips: {len(cal_idx)}')
        print(f'Number of test normal clips: {np.sum(gt_list == 0)}')
        print(f'Number of test anomaly clips: {np.sum(gt_list != 0)}')

        ranking_rows = []
        conformal_rows = []

        variant = 'baseline_temporal_knn_split'
        cal_scores = knn_scores_full_bank(X_fit, X_cal)
        test_scores = knn_scores_full_bank(X_fit, X_test)
        ranking_rows.append(ranking_row(variant, gt_list, test_scores))
        print(f'{variant} mean normal score: {np.mean(test_scores[gt_list == 0])}')
        print(f'{variant} mean anomaly score: {np.mean(test_scores[gt_list != 0])}')
        for alpha_value in [0.01, 0.05, 0.10]:
            threshold = conformal_threshold(cal_scores, alpha_value)
            test_fpr, test_recall, test_precision, test_f1 = threshold_metrics(gt_list, test_scores, threshold)
            conformal_rows.append({
                'variant': variant,
                'alpha': alpha_value,
                'threshold': threshold,
                'test_FPR': test_fpr,
                'test_recall': test_recall,
                'test_precision': test_precision,
                'test_F1': test_f1,
            })

        for pca_dim in [32, 64, 128, 256]:
            variant = f'maha_pca{pca_dim}'
            scaler, pca, mu, var = fit_mahalanobis_pca(X_fit, pca_dim)
            cal_scores = mahalanobis_pca_scores(X_cal, scaler, pca, mu, var)
            test_scores = mahalanobis_pca_scores(X_test, scaler, pca, mu, var)
            print(f'{variant} PCA explained variance ratio sum: {np.sum(pca.explained_variance_ratio_)}')
            print(f'{variant} mean normal score: {np.mean(test_scores[gt_list == 0])}')
            print(f'{variant} mean anomaly score: {np.mean(test_scores[gt_list != 0])}')
            ranking_rows.append(ranking_row(variant, gt_list, test_scores))
            for alpha_value in [0.01, 0.05, 0.10]:
                threshold = conformal_threshold(cal_scores, alpha_value)
                test_fpr, test_recall, test_precision, test_f1 = threshold_metrics(gt_list, test_scores, threshold)
                conformal_rows.append({
                    'variant': variant,
                    'alpha': alpha_value,
                    'threshold': threshold,
                    'test_FPR': test_fpr,
                    'test_recall': test_recall,
                    'test_precision': test_precision,
                    'test_F1': test_f1,
                })

        os.makedirs('results', exist_ok=True)
        ranking_df = pd.DataFrame(ranking_rows)
        conformal_df = pd.DataFrame(conformal_rows)
        ranking_path = 'results/mahalanobis_pca_grinder_layer4_ranking.csv'
        conformal_path = 'results/mahalanobis_pca_grinder_layer4_conformal.csv'
        ranking_df.to_csv(ranking_path, index=False)
        conformal_df.to_csv(conformal_path, index=False)
        print('\nPCA-Mahalanobis ranking metrics: grinder layer 4')
        print(ranking_df.to_string(index=False))
        print('\nPCA-Mahalanobis conformal metrics: grinder layer 4')
        print(conformal_df.to_string(index=False))
        print(f"Save ranking comparison to {ranking_path}")
        print(f"Save conformal comparison to {conformal_path}")
        print(f"Save log to {save_dir}")
        raise SystemExit

    if args.representation_audit:
        audit_rows = []
        y_test = np.asarray(gt_list).astype(int)
        for layer in [3, 4, 5, 6]:
            layer_idx = layer - 1
            X_train = train_feature_layers[layer_idx].numpy()
            X_test = test_features_by_kind['clip_level'][layer_idx].numpy()

            knn_scores = knn_scores_full_bank(X_train, X_test)
            row = ranking_row('knn', gt_list, knn_scores)
            row['layer'] = layer
            row['method'] = 'knn'
            row.pop('variant')
            audit_rows.append(row)

            probe_scores = linear_probe_oof_scores(X_test, y_test)
            row = ranking_row('linear_probe', gt_list, probe_scores)
            row['layer'] = layer
            row['method'] = 'linear_probe'
            row.pop('variant')
            audit_rows.append(row)

        os.makedirs('results', exist_ok=True)
        audit_df = pd.DataFrame(audit_rows)
        audit_df = audit_df[
            [
                'layer',
                'method',
                'AUC',
                'pAUC',
                'Recall@1%FPR',
                'Recall@5%FPR',
                'Recall@10%FPR',
                'FPR@90%Recall',
                'FPR@95%Recall',
                'score_gap',
            ]
        ]
        audit_path = 'results/representation_audit_grinder_layers3_6.csv'
        audit_df.to_csv(audit_path, index=False)
        print('\nRepresentation audit: grinder layers 3-6')
        print(audit_df.to_string(index=False))
        print(f"Save representation audit to {audit_path}")
        print(f"Save log to {save_dir}")
        raise SystemExit

    if args.pseudo_anomaly_comparison:
        layer_idx = 4
        X_train = train_feature_layers[layer_idx].numpy()
        X_test = test_features_by_kind['clip_level'][layer_idx].numpy()
        y_test = np.asarray(gt_list).astype(int)
        train_indices = np.arange(X_train.shape[0])
        train_domains = np.asarray(getattr(train_dataset, 'source_list', []))
        stratify = train_domains if len(train_domains) == len(train_indices) else None
        fit_idx, cal_idx = train_test_split(
            train_indices,
            test_size=0.2,
            random_state=0,
            stratify=stratify,
        )
        fit_normals = X_train[fit_idx]
        calibration_normals = X_train[cal_idx]

        print(f'number of fit normal clips: {len(fit_normals)}')
        print(f'number of calibration normal clips: {len(calibration_normals)}')
        print(f'number of test normal clips: {np.sum(y_test == 0)}')
        print(f'number of test anomaly clips: {np.sum(y_test != 0)}')

        rng = np.random.default_rng(0)
        feature_std = fit_normals.std(axis=0) + 1e-6
        gauss_noise = rng.normal(size=fit_normals.shape)
        pair_idx = rng.integers(0, len(fit_normals), size=len(fit_normals))
        self_pair = pair_idx == np.arange(len(fit_normals))
        pair_idx[self_pair] = (pair_idx[self_pair] + 1) % len(fit_normals)

        ranking_rows = []
        threshold_rows = []

        def add_variant_results(variant, cal_scores, test_scores):
            row = ranking_row(variant, gt_list, test_scores, include_standardized_gap=True)
            ranking_rows.append(row)
            print(f'{variant} mean normal score: {np.mean(test_scores[y_test == 0])}')
            print(f'{variant} mean anomaly score: {np.mean(test_scores[y_test != 0])}')
            print(f'{variant} AUC: {row["AUC"]}')
            for alpha_value in [0.01, 0.05, 0.10]:
                threshold = np.quantile(cal_scores, 1 - alpha_value)
                test_fpr, test_recall, test_precision, test_f1 = threshold_metrics(gt_list, test_scores, threshold)
                threshold_rows.append({
                    'variant': variant,
                    'alpha': alpha_value,
                    'threshold': threshold,
                    'test_FPR': test_fpr,
                    'test_recall': test_recall,
                    'test_precision': test_precision,
                    'test_F1': test_f1,
                })

        variant = 'knn_layer5_split'
        cal_scores = knn_scores_full_bank(fit_normals, calibration_normals)
        test_scores = knn_scores_full_bank(fit_normals, X_test)
        add_variant_results(variant, cal_scores, test_scores)

        for sigma in [0.25, 0.5, 1.0]:
            variant = f'pseudo_gauss_{sigma}'
            pseudo_anomalies = fit_normals + sigma * feature_std * gauss_noise
            X_cls = np.concatenate([fit_normals, pseudo_anomalies], axis=0)
            y_cls = np.concatenate([
                np.zeros(len(fit_normals), dtype=int),
                np.ones(len(pseudo_anomalies), dtype=int),
            ])
            clf = Pipeline([
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(
                    max_iter=5000,
                    class_weight="balanced",
                    solver="liblinear",
                    random_state=0,
                )),
            ])
            clf.fit(X_cls, y_cls)
            cal_scores = clf.predict_proba(calibration_normals)[:, 1]
            test_scores = clf.predict_proba(X_test)[:, 1]
            add_variant_results(variant, cal_scores, test_scores)

        for gamma in [0.25, 0.5, 1.0]:
            variant = f'pseudo_extrap_{gamma}'
            pseudo_anomalies = fit_normals + gamma * (fit_normals - fit_normals[pair_idx])
            X_cls = np.concatenate([fit_normals, pseudo_anomalies], axis=0)
            y_cls = np.concatenate([
                np.zeros(len(fit_normals), dtype=int),
                np.ones(len(pseudo_anomalies), dtype=int),
            ])
            clf = Pipeline([
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(
                    max_iter=5000,
                    class_weight="balanced",
                    solver="liblinear",
                    random_state=0,
                )),
            ])
            clf.fit(X_cls, y_cls)
            cal_scores = clf.predict_proba(calibration_normals)[:, 1]
            test_scores = clf.predict_proba(X_test)[:, 1]
            add_variant_results(variant, cal_scores, test_scores)

        variant = 'linear_probe_upper_bound'
        test_scores = linear_probe_oof_scores(X_test, y_test)
        upper_bound_clf = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(
                max_iter=5000,
                class_weight="balanced",
                solver="liblinear",
                random_state=0,
            )),
        ])
        upper_bound_clf.fit(X_test, y_test)
        cal_scores = upper_bound_clf.predict_proba(calibration_normals)[:, 1]
        add_variant_results(variant, cal_scores, test_scores)

        os.makedirs('results', exist_ok=True)
        ranking_df = pd.DataFrame(ranking_rows)
        ranking_df = ranking_df[
            [
                'variant',
                'AUC',
                'pAUC',
                'Recall@1%FPR',
                'Recall@5%FPR',
                'Recall@10%FPR',
                'FPR@90%Recall',
                'FPR@95%Recall',
                'score_gap',
                'standardized_gap',
            ]
        ]
        thresholds_df = pd.DataFrame(threshold_rows)
        thresholds_df = thresholds_df[
            [
                'variant',
                'alpha',
                'threshold',
                'test_FPR',
                'test_recall',
                'test_precision',
                'test_F1',
            ]
        ]
        ranking_path = 'results/pseudo_anomaly_grinder_layer5_ranking.csv'
        thresholds_path = 'results/pseudo_anomaly_grinder_layer5_thresholds.csv'
        ranking_df.to_csv(ranking_path, index=False)
        thresholds_df.to_csv(thresholds_path, index=False)
        print('\nPseudo-anomaly ranking metrics: grinder layer 5')
        print(ranking_df.to_string(index=False))
        print('\nPseudo-anomaly threshold metrics: grinder layer 5')
        print(thresholds_df.to_string(index=False))
        print(f"Save pseudo-anomaly ranking to {ranking_path}")
        print(f"Save pseudo-anomaly thresholds to {thresholds_path}")
        raise SystemExit

    if args.boundary_pseudo_comparison:
        layer_idx = 4
        X_train = train_feature_layers[layer_idx].numpy()
        X_test = test_features_by_kind['clip_level'][layer_idx].numpy()
        y_test = np.asarray(gt_list).astype(int)
        train_indices = np.arange(X_train.shape[0])
        train_domains = np.asarray(getattr(train_dataset, 'source_list', []))
        stratify = train_domains if len(train_domains) == len(train_indices) else None
        fit_idx, cal_idx = train_test_split(
            train_indices,
            test_size=0.2,
            random_state=0,
            stratify=stratify,
        )
        fit_normals = X_train[fit_idx]
        calibration_normals = X_train[cal_idx]

        print(f'number of fit normal clips: {len(fit_normals)}')
        print(f'number of calibration normal clips: {len(calibration_normals)}')
        print(f'number of test normal clips: {np.sum(y_test == 0)}')
        print(f'number of test anomaly clips: {np.sum(y_test != 0)}')

        rng = np.random.default_rng(0)
        ranking_rows = []
        threshold_rows = []

        def add_boundary_variant_results(variant, cal_scores, test_scores, include_thresholds=True):
            row = ranking_row(variant, gt_list, test_scores, include_standardized_gap=True)
            ranking_rows.append(row)
            print(f'{variant} mean normal score: {np.mean(test_scores[y_test == 0])}')
            print(f'{variant} mean anomaly score: {np.mean(test_scores[y_test != 0])}')
            print(f'{variant} AUC: {row["AUC"]}')
            if include_thresholds:
                for alpha_value in [0.01, 0.05, 0.10]:
                    threshold = np.quantile(cal_scores, 1 - alpha_value)
                    test_fpr, test_recall, test_precision, test_f1 = threshold_metrics(gt_list, test_scores, threshold)
                    threshold_rows.append({
                        'variant': variant,
                        'alpha': alpha_value,
                        'threshold': threshold,
                        'test_FPR': test_fpr,
                        'test_recall': test_recall,
                        'test_precision': test_precision,
                        'test_F1': test_f1,
                    })

        variant = 'knn_layer5_split'
        cal_scores = knn_scores_full_bank(fit_normals, calibration_normals)
        test_scores = knn_scores_full_bank(fit_normals, X_test)
        add_boundary_variant_results(variant, cal_scores, test_scores)

        for pca_dim in [128, 256]:
            pre = Pipeline([
                ("scaler1", StandardScaler()),
                ("pca", PCA(n_components=pca_dim, random_state=0)),
                ("scaler2", StandardScaler()),
            ])
            fit_pca = pre.fit_transform(fit_normals)
            calibration_pca = pre.transform(calibration_normals)
            test_pca = pre.transform(X_test)
            explained_variance = np.sum(pre.named_steps["pca"].explained_variance_ratio_)
            cal_knn_dist = knn_scores_numpy(fit_pca, calibration_pca)
            lo = np.quantile(cal_knn_dist, 0.90)
            hi = np.quantile(cal_knn_dist, 0.99)

            for sigma in [0.05, 0.10, 0.20]:
                variant = f'boundary_pseudo_pca{pca_dim}_sigma{sigma:.2f}'
                pseudo, generated, kept = generate_boundary_pseudo_pca(fit_pca, lo, hi, sigma, rng)
                acceptance_rate = kept / generated if generated > 0 else 0.0
                print(f'{variant} pca_dim: {pca_dim}')
                print(f'{variant} sigma: {sigma}')
                print(f'{variant} PCA explained variance: {explained_variance}')
                print(f'{variant} number of pseudo candidates generated: {generated}')
                print(f'{variant} number of pseudo candidates kept: {kept}')
                print(f'{variant} pseudo acceptance rate: {acceptance_rate}')
                if len(pseudo) < len(fit_pca):
                    print(f'WARNING: {variant} kept {len(pseudo)} pseudo candidates, fewer than {len(fit_pca)} fit normals.')

                if len(pseudo) == 0:
                    print(f'WARNING: {variant} has no pseudo candidates; using constant zero scores.')
                    cal_scores = np.zeros(len(calibration_pca))
                    test_scores = np.zeros(len(test_pca))
                    add_boundary_variant_results(variant, cal_scores, test_scores)
                    continue

                X_cls = np.concatenate([fit_pca, pseudo], axis=0)
                y_cls = np.concatenate([
                    np.zeros(len(fit_pca), dtype=int),
                    np.ones(len(pseudo), dtype=int),
                ])
                clf = LogisticRegression(
                    max_iter=5000,
                    class_weight="balanced",
                    solver="liblinear",
                    random_state=0,
                )
                clf.fit(X_cls, y_cls)
                cal_scores = clf.predict_proba(calibration_pca)[:, 1]
                test_scores = clf.predict_proba(test_pca)[:, 1]
                add_boundary_variant_results(variant, cal_scores, test_scores)

        variant = 'linear_probe_upper_bound'
        test_scores = linear_probe_oof_scores(X_test, y_test)
        add_boundary_variant_results(variant, None, test_scores, include_thresholds=False)

        os.makedirs('results', exist_ok=True)
        ranking_df = pd.DataFrame(ranking_rows)
        ranking_df = ranking_df[
            [
                'variant',
                'AUC',
                'pAUC',
                'Recall@1%FPR',
                'Recall@5%FPR',
                'Recall@10%FPR',
                'FPR@90%Recall',
                'FPR@95%Recall',
                'score_gap',
                'standardized_gap',
            ]
        ]
        thresholds_df = pd.DataFrame(threshold_rows)
        thresholds_df = thresholds_df[
            [
                'variant',
                'alpha',
                'threshold',
                'test_FPR',
                'test_recall',
                'test_precision',
                'test_F1',
            ]
        ]
        ranking_path = 'results/boundary_pseudo_grinder_layer5_ranking.csv'
        thresholds_path = 'results/boundary_pseudo_grinder_layer5_thresholds.csv'
        ranking_df.to_csv(ranking_path, index=False)
        thresholds_df.to_csv(thresholds_path, index=False)
        print('\nBoundary pseudo-anomaly ranking metrics: grinder layer 5')
        print(ranking_df.to_string(index=False))
        print('\nBoundary pseudo-anomaly threshold metrics: grinder layer 5')
        print(thresholds_df.to_string(index=False))
        print(f"Save boundary pseudo-anomaly ranking to {ranking_path}")
        print(f"Save boundary pseudo-anomaly thresholds to {thresholds_path}")
        raise SystemExit

    if args.radius_boundary_pseudo_comparison:
        layer_idx = 4
        X_train = train_feature_layers[layer_idx].numpy()
        X_test = test_features_by_kind['clip_level'][layer_idx].numpy()
        y_test = np.asarray(gt_list).astype(int)
        train_indices = np.arange(X_train.shape[0])
        train_domains = np.asarray(getattr(train_dataset, 'source_list', []))
        stratify = train_domains if len(train_domains) == len(train_indices) else None
        fit_idx, cal_idx = train_test_split(
            train_indices,
            test_size=0.2,
            random_state=0,
            stratify=stratify,
        )
        fit_normals = X_train[fit_idx]
        calibration_normals = X_train[cal_idx]

        print(f'number of fit normal clips: {len(fit_normals)}')
        print(f'number of calibration normal clips: {len(calibration_normals)}')
        print(f'number of test normal clips: {np.sum(y_test == 0)}')
        print(f'number of test anomaly clips: {np.sum(y_test != 0)}')

        rng = np.random.default_rng(0)
        ranking_rows = []
        threshold_rows = []

        def add_radius_variant_results(variant, cal_scores, test_scores, include_thresholds=True):
            row = ranking_row(variant, gt_list, test_scores, include_standardized_gap=True)
            ranking_rows.append(row)
            print(f'{variant} AUC: {row["AUC"]}')
            if include_thresholds:
                for alpha_value in [0.01, 0.05, 0.10]:
                    threshold = np.quantile(cal_scores, 1 - alpha_value)
                    test_fpr, test_recall, test_precision, test_f1 = threshold_metrics(gt_list, test_scores, threshold)
                    threshold_rows.append({
                        'variant': variant,
                        'alpha': alpha_value,
                        'threshold': threshold,
                        'test_FPR': test_fpr,
                        'test_recall': test_recall,
                        'test_precision': test_precision,
                        'test_F1': test_f1,
                    })

        variant = 'knn_layer5_split'
        cal_scores = knn_scores_full_bank(fit_normals, calibration_normals)
        test_scores = knn_scores_full_bank(fit_normals, X_test)
        add_radius_variant_results(variant, cal_scores, test_scores)

        for pca_dim in [128, 256]:
            pre = Pipeline([
                ("scaler1", StandardScaler()),
                ("pca", PCA(n_components=pca_dim, random_state=0)),
                ("scaler2", StandardScaler()),
            ])
            fit_pca = pre.fit_transform(fit_normals)
            calibration_pca = pre.transform(calibration_normals)
            test_pca = pre.transform(X_test)
            explained_variance = np.sum(pre.named_steps["pca"].explained_variance_ratio_)
            cal_knn_dist = knn_scores_numpy(fit_pca, calibration_pca)
            cal_median = np.median(cal_knn_dist)

            for band_low in [0.80, 0.90]:
                lo = np.quantile(cal_knn_dist, band_low)
                hi = np.quantile(cal_knn_dist, 0.99)
                band_label = f'{int(band_low * 100)}_99'
                variant = f'radius_boundary_pca{pca_dim}_band{band_label}'
                pseudo, generated, kept, candidate_dist = generate_radius_boundary_pseudo_pca(fit_pca, lo, hi, rng)
                acceptance_rate = kept / generated if generated > 0 else 0.0
                print(f'{variant} pca_dim: {pca_dim}')
                print(f'{variant} band: {band_label}')
                print(f'{variant} PCA explained variance: {explained_variance}')
                print(f'{variant} lo: {lo}')
                print(f'{variant} hi: {hi}')
                print(f'{variant} calibration kNN median: {cal_median}')
                if len(candidate_dist) > 0:
                    print(f'{variant} candidate distance min: {np.min(candidate_dist)}')
                    print(f'{variant} candidate distance median: {np.median(candidate_dist)}')
                    print(f'{variant} candidate distance max: {np.max(candidate_dist)}')
                else:
                    print(f'{variant} candidate distance min: nan')
                    print(f'{variant} candidate distance median: nan')
                    print(f'{variant} candidate distance max: nan')
                print(f'{variant} number generated: {generated}')
                print(f'{variant} number kept: {kept}')
                print(f'{variant} acceptance rate: {acceptance_rate}')
                if len(pseudo) < len(fit_pca):
                    print(f'WARNING: {variant} kept {len(pseudo)} pseudo candidates, fewer than {len(fit_pca)} fit normals.')

                if len(pseudo) == 0:
                    print(f'WARNING: {variant} has no pseudo candidates; using constant zero scores.')
                    cal_scores = np.zeros(len(calibration_pca))
                    test_scores = np.zeros(len(test_pca))
                    add_radius_variant_results(variant, cal_scores, test_scores)
                    continue

                X_cls = np.concatenate([fit_pca, pseudo], axis=0)
                y_cls = np.concatenate([
                    np.zeros(len(fit_pca), dtype=int),
                    np.ones(len(pseudo), dtype=int),
                ])
                clf = LogisticRegression(
                    max_iter=5000,
                    class_weight="balanced",
                    solver="liblinear",
                    random_state=0,
                )
                clf.fit(X_cls, y_cls)
                cal_scores = clf.predict_proba(calibration_pca)[:, 1]
                test_scores = clf.predict_proba(test_pca)[:, 1]
                add_radius_variant_results(variant, cal_scores, test_scores)

        variant = 'linear_probe_upper_bound'
        test_scores = linear_probe_oof_scores(X_test, y_test)
        add_radius_variant_results(variant, None, test_scores, include_thresholds=False)

        os.makedirs('results', exist_ok=True)
        ranking_df = pd.DataFrame(ranking_rows)
        ranking_df = ranking_df[
            [
                'variant',
                'AUC',
                'pAUC',
                'Recall@1%FPR',
                'Recall@5%FPR',
                'Recall@10%FPR',
                'FPR@90%Recall',
                'FPR@95%Recall',
                'score_gap',
                'standardized_gap',
            ]
        ]
        thresholds_df = pd.DataFrame(threshold_rows)
        thresholds_df = thresholds_df[
            [
                'variant',
                'alpha',
                'threshold',
                'test_FPR',
                'test_recall',
                'test_precision',
                'test_F1',
            ]
        ]
        ranking_path = 'results/radius_boundary_pseudo_grinder_layer5_ranking.csv'
        thresholds_path = 'results/radius_boundary_pseudo_grinder_layer5_thresholds.csv'
        ranking_df.to_csv(ranking_path, index=False)
        thresholds_df.to_csv(thresholds_path, index=False)
        print('\nRadius boundary pseudo-anomaly ranking metrics: grinder layer 5')
        print(ranking_df.to_string(index=False))
        print('\nRadius boundary pseudo-anomaly threshold metrics: grinder layer 5')
        print(thresholds_df.to_string(index=False))
        print(f"Save radius boundary pseudo-anomaly ranking to {ranking_path}")
        print(f"Save radius boundary pseudo-anomaly thresholds to {thresholds_path}")
        raise SystemExit

    results_an = pd.DataFrame()
    results_an['output1'] = [f.split('/')[-1] for f in test_dataset.file_list]
    results_dec = pd.DataFrame()
    results_dec['output1'] = [f.split('/')[-1] for f in test_dataset.file_list]
    best_score = 0
    best_layer = None
    for score_variant in score_variants:
        variant_name = score_variant['variant']
        variant_mode = score_variant['mode']
        variant_aggregation = score_variant['aggregation']
        feature_kind = 'frame_level' if score_variant['needs_frame_features'] else 'clip_level'
        test_feature_layers = test_features_by_kind[feature_kind]
        print(f'variant: {variant_name}')

        for num_layer, (train_all_lasts, test_all_lasts) in enumerate(zip(train_feature_layers, test_feature_layers)):
            if layer_filter is not None and num_layer + 1 != layer_filter:
                continue
            print(f' layer {num_layer+1}')

            augmented_target_samples = []
            if n_mix_support is not None:
                source_train_features = train_all_lasts[:990]
                target_train_features = train_all_lasts[990:]

                # Compute distance matrix between target and source features
                ST_dist_matrix = calc_dist_matrix(
                    torch.flatten(target_train_features, 1),
                    torch.flatten(source_train_features, 1)
                )

                # Get top-k nearest source features for each target feature
                topk_values, topk_indexes = torch.topk(ST_dist_matrix, k=n_mix_support, dim=1, largest=False)

                # Perform mixup augmentation
                for i, topk_index in enumerate(topk_indexes):
                    nearest_sources = source_train_features[topk_index]
                    mixed_samples = alpha * target_train_features[i] + (1 - alpha) * nearest_sources
                    augmented_target_samples.append(mixed_samples)

                # Stack augmented samples and update training features
                augmented_target_samples = torch.cat(augmented_target_samples, dim=0)
                print(f"augmented_target_samples: {augmented_target_samples.size()}")

                train_all_lasts = torch.cat([train_all_lasts, augmented_target_samples], dim=0)

            value_source, value_target, topk_indexes = compute_knn_scores(
                train_all_lasts,
                test_all_lasts,
                variant_mode,
                variant_aggregation,
            )

            # Standardize source and target scores
            source_mean = np.mean(value_source)
            source_std = np.std(value_source)
            standardized_source_scores = (value_source - source_mean) / source_std
            target_mean = np.mean(value_target)
            target_std = np.std(value_target)
            standardized_target_scores = (value_target - target_mean) / target_std

            # with norm
            # pick whether the score from source or target
            scores = np.minimum(standardized_source_scores, standardized_target_scores)
            min_indices = np.argmin(np.stack((standardized_source_scores, standardized_target_scores), axis=-1), axis=-1)
            topk_indexes_w_norm = None if topk_indexes is None else topk_indexes[np.arange(topk_indexes.shape[0]), min_indices]

            # without norm
            scores_wo_norm = np.minimum(value_source, value_target)
            min_indices_wo_norm = np.argmin(np.stack((value_source, value_target), axis=-1), axis=-1)
            topk_indexes_wo_norm = None if topk_indexes is None else topk_indexes[np.arange(topk_indexes.shape[0]), min_indices_wo_norm]

            # with norm
            # by including anomalous sample of different domain, we pick the same threshold
            score_source = scores[(source_list_machine == True) | (gt_list != 0)]
            score_target = scores[(source_list_machine == False) | (gt_list != 0)]

            metrics_all = eval_score(gt_list, scores)
            metrics_source = eval_score(gt_source, score_source)
            metrics_target = eval_score(gt_target, score_target)
            auc_all, pauc_all, f1_all = metrics_all['auc'], metrics_all['pauc'], metrics_all['f1']
            auc_source, pauc_source, f1_source = metrics_source['auc'], metrics_source['pauc'], metrics_source['f1']
            auc_target, pauc_target, f1_target = metrics_target['auc'], metrics_target['pauc'], metrics_target['f1']

            official_score = hmean([auc_source, auc_target, pauc_all])

            # without norm
            score_source_wo_norm = scores_wo_norm[(source_list_machine == True) | (gt_list != 0)]
            score_target_wo_norm = scores_wo_norm[(source_list_machine == False) | (gt_list != 0)]

            metrics_all_wo_norm = eval_score(gt_list, scores_wo_norm)
            metrics_source_wo_norm = eval_score(gt_source, score_source_wo_norm)
            metrics_target_wo_norm = eval_score(gt_target, score_target_wo_norm)
            auc_all_wo_norm, pauc_all_wo_norm, f1_all_wo_norm = metrics_all_wo_norm['auc'], metrics_all_wo_norm['pauc'], metrics_all_wo_norm['f1']
            auc_source_wo_norm, pauc_source_wo_norm, f1_source_wo_norm = metrics_source_wo_norm['auc'], metrics_source_wo_norm['pauc'], metrics_source_wo_norm['f1']
            auc_target_wo_norm, pauc_target_wo_norm, f1_target_wo_norm = metrics_target_wo_norm['auc'], metrics_target_wo_norm['pauc'], metrics_target_wo_norm['f1']

            official_score_wo_norm = hmean([auc_source_wo_norm, auc_target_wo_norm, pauc_all_wo_norm])

            print('AUC: %.4f, PAUC: %.4f, F1: %.4f' % (auc_all, pauc_all, f1_all))
            print('AUC source: %.4f, PAUC source: %.4f, F1 source: %.4f' % (auc_source, pauc_source, f1_source))
            print('AUC target: %.4f, PAUC target: %.4f, F1 target: %.4f' % (auc_target, pauc_target, f1_target))

            # ===== find the retrieval accuracy
            # with norm
            source = 0
            
            if n_mix_support is not None or topk_indexes_w_norm is None:
                acc_source = 0
                acc_target = 0
                acc_source_wo_norm = 0
                acc_target_wo_norm = 0
            else:
                topk_indexes_source = topk_indexes_w_norm[source_list_machine]
                topk_indexes_target = topk_indexes_w_norm[~source_list_machine]
                print(f'len topk indexes source: {len(topk_indexes_source)}')
                for id, ix in enumerate(topk_indexes_source):
                    ret_name = train_dataset.file_list[ix].split('/')[-1]
                    # print(ix, ret_name)
                    if 'source' in ret_name:
                        source+=1
                acc_source = source / len(topk_indexes_source)
    
                target = 0
                print(f'len topk indexes target: {len(topk_indexes_target)}')
                # print(topk_indexes_target)
                for id, ix in enumerate(topk_indexes_target):
                    # print(f'ix: {ix}')
                    ret_name = train_dataset.file_list[ix].split('/')[-1]
                    # print(ix, ret_name)
                    if 'target' in ret_name:
                        target+=1
                acc_target = target / len(topk_indexes_target)
                print(f'retrieval acc source: {acc_source}, target: {acc_target}')
    
                # without norm
                topk_indexes_source_wo_norm = topk_indexes_wo_norm[source_list_machine]
                topk_indexes_target_wo_norm = topk_indexes_wo_norm[~source_list_machine]
                source_wo_norm = 0
                print(f'len topk indexes source: {len(topk_indexes_source_wo_norm)}')
                for id, ix in enumerate(topk_indexes_source_wo_norm):
                    ret_name = train_dataset.file_list[ix].split('/')[-1]
                    # print(ix, ret_name)
                    if 'source' in ret_name:
                        source_wo_norm+=1
                acc_source_wo_norm = source_wo_norm / len(topk_indexes_source_wo_norm)
    
                target_wo_norm = 0
                print(f'len topk indexes target: {len(topk_indexes_target_wo_norm)}')
                for id, ix in enumerate(topk_indexes_target_wo_norm):
                    ret_name = train_dataset.file_list[ix].split('/')[-1]
                    # print(ix, ret_name)
                    if 'target' in ret_name:
                        target_wo_norm+=1
                acc_target_wo_norm = target_wo_norm / len(topk_indexes_target_wo_norm)
                print(f'retrieval acc source: {acc_source_wo_norm}, target: {acc_target_wo_norm}')
    
            if args.frame_level_comparison:
                comparison_rows.append({
                    'Variant': variant_name,
                    'AUC': auc_all,
                    'pAUC': pauc_all,
                    'Recall@1%FPR': metrics_all['recall_at_1_fpr'],
                    'Recall@5%FPR': metrics_all['recall_at_5_fpr'],
                    'Recall@10%FPR': metrics_all['recall_at_10_fpr'],
                    'FPR@90%Recall': metrics_all['fpr_at_90_recall'],
                    'FPR@95%Recall': metrics_all['fpr_at_95_recall'],
                    'score_gap': metrics_all['score_gap'],
                })

            df_log = pd.concat([df_log, pd.DataFrame({
                'layer': [num_layer+1], 
                'machine': [class_name], 
                'variant': [variant_name],
                'auc_source': [auc_source],
                'auc_target': [auc_target],
                'pauc': [pauc_all], 
                'official_score': [official_score],
                'auc': [auc_all], 
                'pauc_source': [pauc_source],
                'pauc_target': [pauc_target],
                'acc_source': [acc_source],
                'acc_target': [acc_target],
                'f1': [f1_all],
                'f1_source': [f1_source],
                'f1_target': [f1_target],
                'recall_at_1_fpr': [metrics_all['recall_at_1_fpr']],
                'recall_at_5_fpr': [metrics_all['recall_at_5_fpr']],
                'recall_at_10_fpr': [metrics_all['recall_at_10_fpr']],
                'fpr_at_90_recall': [metrics_all['fpr_at_90_recall']],
                'fpr_at_95_recall': [metrics_all['fpr_at_95_recall']],
                'score_gap': [metrics_all['score_gap']],
                })]
            )
            df_log.to_csv(f'{save_dir}/result.csv', index=False)
    
            df_log_wo_norm = pd.concat([df_log_wo_norm, pd.DataFrame({
                'layer': [num_layer+1], 
                'machine': [class_name], 
                'variant': [variant_name],
                'auc_source': [auc_source_wo_norm],
                'auc_target': [auc_target_wo_norm],
                'pauc': [pauc_all_wo_norm], 
                'official_score': [official_score_wo_norm],
                'auc': [auc_all_wo_norm], 
                'pauc_source': [pauc_source_wo_norm],
                'pauc_target': [pauc_target_wo_norm],
                'acc_source': [acc_source_wo_norm],
                'acc_target': [acc_target_wo_norm],
                'f1': [f1_all_wo_norm],
                'f1_source': [f1_source_wo_norm],
                'f1_target': [f1_target_wo_norm],
                'recall_at_1_fpr': [metrics_all_wo_norm['recall_at_1_fpr']],
                'recall_at_5_fpr': [metrics_all_wo_norm['recall_at_5_fpr']],
                'recall_at_10_fpr': [metrics_all_wo_norm['recall_at_10_fpr']],
                'fpr_at_90_recall': [metrics_all_wo_norm['fpr_at_90_recall']],
                'fpr_at_95_recall': [metrics_all_wo_norm['fpr_at_95_recall']],
                'score_gap': [metrics_all_wo_norm['score_gap']],
                })]
            )
            df_log_wo_norm.to_csv(f'{save_dir}/result_wo_norm.csv', index=False)
    
    
            # ======== create challenge submission files ========
            # use layer 5 for anomaly detection
            if save_official:
                sub_path_sb = f'./dcase2023_task2_evaluator/teams/submission/team_GenRep_{model_name}_pooling{pooling_feature}_n_mix_support{n_mix_support}_alpha{alpha}_single_best'
                sub_path_mb = f'./dcase2023_task2_evaluator/teams/submission/team_GenRep_{model_name}_pooling{pooling_feature}_n_mix_support{n_mix_support}_alpha{alpha}_machine_best'
                if not os.path.exists(sub_path_sb):
                    os.makedirs(sub_path_sb)
                if not os.path.exists(sub_path_mb):
                    os.makedirs(sub_path_mb)
                
                results_an[num_layer+1] = [str(s) for s in scores]
                # decision results
                precision, recall, thresholds = precision_recall_curve(gt_list, scores)
                f1_scores = (2 * precision * recall) / (precision + recall + np.finfo(float).eps)
                idx = np.argmax(f1_scores)
                optimal_threshold = thresholds[idx]
                # threshold = np.percentile(train_scores, q=90)
                decisions = scores > optimal_threshold
                results_dec[num_layer+1] = [str(int(s)) for s in decisions]
    
                if num_layer+1 == single_best_layer:
                    results_an_single = pd.DataFrame()
                    results_an_single['output1'] = results_an['output1']
                    results_an_single[num_layer+1] = results_an[num_layer+1]
                    results_dec_single = pd.DataFrame()
                    results_dec_single['output1'] = results_dec['output1']
                    results_dec_single[num_layer+1] = results_dec[num_layer+1]
                    results_an_single.to_csv(sub_path_sb + '/anomaly_score_' + class_name + '_section_00' + '_test.csv',
                        encoding='utf-8', index=False, header=False)
                    results_dec_single.to_csv(sub_path_sb + '/decision_result_' + class_name + '_section_00' + '_test.csv',
                        encoding='utf-8', index=False, header=False)
                    
                if official_score > best_score:
                    best_score = official_score
                    best_layer = num_layer+1

    if save_official:
        # save file
        print(f'best layer: {best_layer}')
        print(f'best score: {best_score}')
        results_an_best = pd.DataFrame()
        results_an_best['output1'] = results_an['output1']
        results_an_best[best_layer] = results_an[best_layer]
        results_dec_best = pd.DataFrame()
        results_dec_best['output1'] = results_dec['output1']
        results_dec_best[best_layer] = results_dec[best_layer]
        results_an_best.to_csv(sub_path_mb + '/anomaly_score_' + class_name + '_section_00' + '_test.csv',
            encoding='utf-8', index=False, header=False)
        results_dec_best.to_csv(sub_path_mb + '/decision_result_' + class_name + '_section_00' + '_test.csv',
            encoding='utf-8', index=False, header=False)
        # save to DCASE evaluator path
        if not os.path.exists(sub_path_mb): 
            os.makedirs(sub_path_mb)
        results_an_best.to_csv(sub_path_mb + '/anomaly_score_' + class_name + '_section_00' + '_test.csv',
            encoding='utf-8', index=False, header=False)
        results_dec_best.to_csv(sub_path_mb + '/decision_result_' + class_name + '_section_00' + '_test.csv',
            encoding='utf-8', index=False, header=False)

if args.efficientat_multiview_sweep:
    os.makedirs('results', exist_ok=True)
    result_columns = [
        'machine',
        'backend',
        'model_name',
        'tap_id',
        'views_used',
        'fusion_method',
        'oracle_ablation',
        'source_count',
        'hard_K',
        'mix_Ks',
        'knn_k',
        'embedding_dim_per_view',
        'num_views',
        'num_source_normals',
        'num_target_original',
        'num_target_mixed',
        'num_memory_vectors_per_view',
        'total_memory_vectors_across_views',
        'relative_distance_cost_vs_beats_layer4_refined',
        'num_test_normals_eval',
        'num_test_anomalies_eval',
        'AUC',
        'pAUC',
        'Recall@1%FPR',
        'Recall@5%FPR',
        'Recall@10%FPR',
        'FPR@90%Recall',
        'FPR@95%Recall',
        'score_gap',
        'standardized_gap',
    ]
    results_df = pd.DataFrame(efficientat_multiview_rows)
    if len(results_df) == 0:
        raise ValueError('No machine rows were produced for --efficientat_multiview_sweep')
    for col in result_columns:
        if col not in results_df.columns:
            results_df[col] = pd.NA
    output_df = results_df[result_columns]

    hard_columns = [
        'machine',
        'rank',
        'file_path',
        'section_id',
        'domain',
        'raw_score',
        'bank_type',
        'excluded_from_eval',
    ]
    hard_df = pd.DataFrame(efficientat_multiview_hard_rows)
    hard_df = hard_df[hard_columns] if len(hard_df) > 0 else pd.DataFrame(columns=hard_columns)

    summary_rows = []
    for fusion_variant, group_df in results_df.groupby('fusion_variant', sort=False):
        summary_rows.append({
            'fusion_variant': fusion_variant,
            'views_used': group_df['views_used'].iloc[0],
            'fusion_method': group_df['fusion_method'].iloc[0],
            'macro_AUC': pd.to_numeric(group_df['AUC'], errors='coerce').mean(),
            'macro_pAUC': pd.to_numeric(group_df['pAUC'], errors='coerce').mean(),
            'macro_Recall@5%FPR': pd.to_numeric(group_df['Recall@5%FPR'], errors='coerce').mean(),
            'macro_memory_vectors_total': pd.to_numeric(group_df['total_memory_vectors_across_views'], errors='coerce').mean(),
            'macro_relative_distance_cost_vs_beats': pd.to_numeric(group_df['relative_distance_cost_vs_beats_layer4_refined'], errors='coerce').mean(),
        })
    summary_df = pd.DataFrame(summary_rows)

    output_path = 'results/efficientat_mn40_middle2_multiview_sweep.csv'
    hard_path = 'results/efficientat_mn40_middle2_multiview_hard_normals.csv'
    summary_path = 'results/efficientat_mn40_middle2_multiview_summary.csv'
    output_df.to_csv(output_path, index=False)
    hard_df.to_csv(hard_path, index=False)
    summary_df.to_csv(summary_path, index=False)

    print('\nEfficientAT mn40 middle_2 multiview sweep')
    print(output_df.to_string(index=False))
    print('\nEfficientAT mn40 middle_2 multiview macro summary')
    print(summary_df.to_string(index=False))
    print(f"Save EfficientAT multiview sweep to {output_path}")
    print(f"Save EfficientAT multiview hard-normal details to {hard_path}")
    print(f"Save EfficientAT multiview summary to {summary_path}")
    print(f"Save log to {save_dir}")
    raise SystemExit

if args.efficientat_tap_sweep:
    os.makedirs('results', exist_ok=True)
    result_columns = [
        'machine',
        'backend',
        'model_name',
        'tap_id',
        'module_name',
        'tap_pooling',
        'variant',
        'oracle_ablation',
        'source_count_used',
        'official_target_count',
        'hard_K_used',
        'hard_source_count',
        'hard_target_count',
        'mix_Ks',
        'knn_k',
        'embedding_dim',
        'num_source_normals',
        'num_target_original',
        'num_target_mixed',
        'num_memory_vectors',
        'relative_memory_cost_vs_beats_layer4_refined',
        'relative_distance_cost_vs_beats_layer4_refined',
        'num_test_normals_eval',
        'num_test_anomalies_eval',
        'AUC',
        'pAUC',
        'Recall@1%FPR',
        'Recall@5%FPR',
        'Recall@10%FPR',
        'FPR@90%Recall',
        'FPR@95%Recall',
        'score_gap',
        'standardized_gap',
    ]
    results_df = pd.DataFrame(efficientat_tap_sweep_rows)
    if len(results_df) == 0:
        raise ValueError('No machine rows were produced for --efficientat_tap_sweep')
    for col in result_columns:
        if col not in results_df.columns:
            results_df[col] = pd.NA
    results_df = results_df[result_columns]

    hard_columns = [
        'machine',
        'tap_id',
        'module_name',
        'rank',
        'file_path',
        'section_id',
        'domain',
        'score',
        'bank_type',
        'excluded_from_eval',
    ]
    hard_df = pd.DataFrame(efficientat_tap_hard_rows)
    hard_df = hard_df[hard_columns] if len(hard_df) > 0 else pd.DataFrame(columns=hard_columns)

    summary_rows = []
    for (tap_id, module_name, embedding_dim, variant), group_df in results_df.groupby(
            ['tap_id', 'module_name', 'embedding_dim', 'variant'],
            sort=False,
    ):
        summary_rows.append({
            'tap_id': tap_id,
            'module_name': module_name,
            'embedding_dim': embedding_dim,
            'variant': variant,
            'macro_AUC': pd.to_numeric(group_df['AUC'], errors='coerce').mean(),
            'macro_pAUC': pd.to_numeric(group_df['pAUC'], errors='coerce').mean(),
            'macro_Recall@5%FPR': pd.to_numeric(group_df['Recall@5%FPR'], errors='coerce').mean(),
            'macro_memory_vectors': pd.to_numeric(group_df['num_memory_vectors'], errors='coerce').mean(),
            'macro_relative_distance_cost_vs_beats': pd.to_numeric(group_df['relative_distance_cost_vs_beats_layer4_refined'], errors='coerce').mean(),
        })
    summary_df = pd.DataFrame(summary_rows)
    refined_summary = summary_df[summary_df['variant'] == 'efficientat_tap_refined_100src_hard40_mix1'].copy()
    best_tap_by_macro_pauc = pd.NA
    best_tap_by_macro_recall5 = pd.NA
    best_efficiency_tap = pd.NA
    if len(refined_summary) > 0:
        best_pauc_row = refined_summary.sort_values(['macro_pAUC', 'macro_Recall@5%FPR'], ascending=[False, False]).iloc[0]
        best_recall_row = refined_summary.sort_values(['macro_Recall@5%FPR', 'macro_pAUC'], ascending=[False, False]).iloc[0]
        best_tap_by_macro_pauc = best_pauc_row['tap_id']
        best_tap_by_macro_recall5 = best_recall_row['tap_id']
        within = refined_summary[refined_summary['macro_pAUC'] >= best_pauc_row['macro_pAUC'] - 0.03]
        if len(within) > 0:
            best_efficiency_tap = within.sort_values(
                ['macro_relative_distance_cost_vs_beats', 'macro_pAUC'],
                ascending=[True, False],
            ).iloc[0]['tap_id']
    summary_df['best_tap_by_macro_pAUC'] = best_tap_by_macro_pauc
    summary_df['best_tap_by_macro_Recall@5%FPR'] = best_tap_by_macro_recall5
    summary_df['best_efficiency_tap_within_0.03_pAUC_of_best'] = best_efficiency_tap

    output_path = 'results/efficientat_mn40_tap_sweep_all_machines.csv'
    hard_path = 'results/efficientat_mn40_tap_sweep_hard_normals.csv'
    summary_path = 'results/efficientat_mn40_tap_sweep_summary.csv'
    results_df.to_csv(output_path, index=False)
    hard_df.to_csv(hard_path, index=False)
    summary_df.to_csv(summary_path, index=False)

    print('\nEfficientAT mn40 tap sweep')
    print(results_df.to_string(index=False))
    print('\nEfficientAT mn40 tap sweep macro summary')
    print(summary_df.to_string(index=False))
    print(f"best_tap_by_macro_pAUC: {best_tap_by_macro_pauc}")
    print(f"best_tap_by_macro_Recall@5%FPR: {best_tap_by_macro_recall5}")
    print(f"best_efficiency_tap_within_0.03_pAUC_of_best: {best_efficiency_tap}")
    print(f"Save EfficientAT tap sweep to {output_path}")
    print(f"Save EfficientAT tap hard-normal details to {hard_path}")
    print(f"Save EfficientAT tap summary to {summary_path}")
    print(f"Save log to {save_dir}")
    raise SystemExit

if args.efficientat_refined_comparison:
    os.makedirs('results', exist_ok=True)
    result_columns = [
        'machine',
        'backend',
        'model_name',
        'pooling',
        'variant',
        'oracle_ablation',
        'source_count_used',
        'official_target_count',
        'hard_K_used',
        'hard_source_count',
        'hard_target_count',
        'mix_Ks',
        'knn_k',
        'embedding_dim',
        'num_source_normals',
        'num_target_original',
        'num_target_mixed',
        'num_memory_vectors',
        'relative_memory_cost_vs_beats_layer4_refined',
        'relative_distance_cost_vs_beats_layer4_refined',
        'num_test_normals_eval',
        'num_test_anomalies_eval',
        'AUC',
        'pAUC',
        'Recall@1%FPR',
        'Recall@5%FPR',
        'Recall@10%FPR',
        'FPR@90%Recall',
        'FPR@95%Recall',
        'score_gap',
        'standardized_gap',
    ]
    results_df = pd.DataFrame(efficientat_comparison_rows)
    if len(results_df) == 0:
        raise ValueError('No machine rows were produced for --efficientat_refined_comparison')
    for col in result_columns:
        if col not in results_df.columns:
            results_df[col] = pd.NA
    results_df = results_df[result_columns]

    hard_columns = [
        'machine',
        'backend',
        'model_name',
        'pooling',
        'rank',
        'file_path',
        'section_id',
        'domain',
        'score',
        'bank_type',
        'excluded_from_eval',
    ]
    hard_df = pd.DataFrame(efficientat_hard_rows)
    hard_df = hard_df[hard_columns] if len(hard_df) > 0 else pd.DataFrame(columns=hard_columns)

    output_path = 'results/efficientat_mn40_refined_vs_beats_yamnet_all_machines.csv'
    hard_path = 'results/efficientat_mn40_hard_normals_selected_all_machines.csv'
    results_df.to_csv(output_path, index=False)
    hard_df.to_csv(hard_path, index=False)

    macro_columns = [
        'AUC',
        'pAUC',
        'Recall@5%FPR',
        'num_memory_vectors',
        'embedding_dim',
        'relative_distance_cost_vs_beats_layer4_refined',
    ]
    macro_rows = []
    macro_variant_order = [
        'efficientat_baseline_full',
        'efficientat_refined_100src_hard40_mix1',
        'yamnet_refined_100src_hard40_mix1',
        'beats_layer4_refined_reference',
    ]
    for variant_name in macro_variant_order:
        variant_df = results_df[results_df['variant'] == variant_name]
        if len(variant_df) == 0:
            continue
        row = {'variant': variant_name}
        for col in macro_columns:
            row[col] = pd.to_numeric(variant_df[col], errors='coerce').mean()
        macro_rows.append(row)
    macro_df = pd.DataFrame(macro_rows)

    print('\nEfficientAT mn40 refined vs BEATs layer-4 and YAMNet references')
    print(results_df.to_string(index=False))
    print('\nMacro means')
    print(macro_df.to_string(index=False))
    print(f"Save EfficientAT comparison to {output_path}")
    print(f"Save EfficientAT selected hard-normal details to {hard_path}")
    print(f"Save log to {save_dir}")
    raise SystemExit

if args.yamnet_refined_comparison:
    os.makedirs('results', exist_ok=True)
    result_columns = [
        'machine',
        'backend',
        'pooling',
        'variant',
        'oracle_ablation',
        'source_count_used',
        'official_target_count',
        'hard_K_used',
        'hard_source_count',
        'hard_target_count',
        'mix_Ks',
        'knn_k',
        'embedding_dim',
        'num_source_normals',
        'num_target_original',
        'num_target_mixed',
        'num_memory_vectors',
        'relative_memory_cost_vs_beats_layer4_refined',
        'relative_distance_cost_vs_beats_layer4_refined',
        'num_test_normals_eval',
        'num_test_anomalies_eval',
        'AUC',
        'pAUC',
        'Recall@1%FPR',
        'Recall@5%FPR',
        'Recall@10%FPR',
        'FPR@90%Recall',
        'FPR@95%Recall',
        'score_gap',
        'standardized_gap',
    ]
    results_df = pd.DataFrame(yamnet_comparison_rows)
    if len(results_df) == 0:
        raise ValueError('No machine rows were produced for --yamnet_refined_comparison')
    results_df = results_df[result_columns]

    hard_columns = [
        'machine',
        'backend',
        'pooling',
        'rank',
        'file_path',
        'section_id',
        'domain',
        'score',
        'bank_type',
        'excluded_from_eval',
    ]
    hard_df = pd.DataFrame(yamnet_hard_rows)
    hard_df = hard_df[hard_columns] if len(hard_df) > 0 else pd.DataFrame(columns=hard_columns)

    output_path = 'results/yamnet_refined_vs_beats_layer4_all_machines.csv'
    hard_path = 'results/yamnet_hard_normals_selected_all_machines.csv'
    results_df.to_csv(output_path, index=False)
    hard_df.to_csv(hard_path, index=False)

    macro_columns = [
        'AUC',
        'pAUC',
        'Recall@5%FPR',
        'num_memory_vectors',
        'relative_distance_cost_vs_beats_layer4_refined',
    ]
    macro_rows = []
    for variant_name, variant_df in results_df.groupby('variant', sort=False):
        row = {'variant': variant_name}
        for col in macro_columns:
            row[col] = pd.to_numeric(variant_df[col], errors='coerce').mean()
        macro_rows.append(row)
    macro_df = pd.DataFrame(macro_rows)

    print('\nYAMNet refined vs BEATs layer-4 reference')
    print(results_df.to_string(index=False))
    print('\nMacro means')
    print(macro_df.to_string(index=False))
    print(f"Save YAMNet comparison to {output_path}")
    print(f"Save YAMNet selected hard-normal details to {hard_path}")
    print(f"Save log to {save_dir}")
    raise SystemExit

if args.all_machines_layer_sweep_refined:
    os.makedirs('results', exist_ok=True)
    results_df = pd.DataFrame(all_machines_layer_rows)
    if len(results_df) == 0:
        raise ValueError('No machine rows were produced for --all_machines_layer_sweep_refined')

    result_columns = [
        'machine',
        'layer',
        'variant',
        'oracle_ablation',
        'source_count_used',
        'official_target_count',
        'hard_K_used',
        'hard_source_count',
        'hard_target_count',
        'mix_Ks',
        'knn_k',
        'num_source_normals',
        'num_target_original',
        'num_target_mixed',
        'num_memory_vectors',
        'num_test_normals_eval',
        'num_test_anomalies_eval',
        'AUC',
        'pAUC',
        'Recall@1%FPR',
        'Recall@5%FPR',
        'Recall@10%FPR',
        'FPR@90%Recall',
        'FPR@95%Recall',
        'score_gap',
        'standardized_gap',
    ]
    results_df = results_df[result_columns]

    hard_df = pd.DataFrame(all_machines_layer_hard_rows)
    hard_columns = [
        'machine',
        'layer',
        'rank',
        'file_path',
        'section_id',
        'domain',
        'score',
        'bank_type',
        'excluded_from_eval',
    ]
    hard_df = hard_df[hard_columns] if len(hard_df) > 0 else pd.DataFrame(columns=hard_columns)

    metric_columns = [
        'source_count_used',
        'official_target_count',
        'hard_K_used',
        'hard_source_count',
        'hard_target_count',
        'mix_Ks',
        'knn_k',
        'num_source_normals',
        'num_target_original',
        'num_target_mixed',
        'num_memory_vectors',
        'num_test_normals_eval',
        'num_test_anomalies_eval',
        'AUC',
        'pAUC',
        'Recall@1%FPR',
        'Recall@5%FPR',
        'Recall@10%FPR',
        'FPR@90%Recall',
        'FPR@95%Recall',
        'score_gap',
        'standardized_gap',
    ]
    summary_rows = []
    for (variant_name, layer_value), group_df in results_df.groupby(['variant', 'layer'], sort=False):
        row = {
            'summary_type': 'macro_mean_by_variant_layer',
            'machine': 'macro_mean',
            'selection_metric': pd.NA,
            'selected_layer': layer_value,
            'variant': variant_name,
            'layer': layer_value,
            'oracle_ablation': bool(group_df['oracle_ablation'].iloc[0]),
        }
        for col in metric_columns:
            row[col] = pd.to_numeric(group_df[col], errors='coerce').mean()
        summary_rows.append(row)

    layer5_df = results_df[results_df['layer'] == 5]
    for variant_name, group_df in layer5_df.groupby('variant', sort=False):
        row = {
            'summary_type': 'fixed_layer5_macro_result',
            'machine': 'macro_mean',
            'selection_metric': 'fixed_layer5',
            'selected_layer': 5,
            'variant': variant_name,
            'layer': 5,
            'oracle_ablation': bool(group_df['oracle_ablation'].iloc[0]),
        }
        for col in metric_columns:
            row[col] = pd.to_numeric(group_df[col], errors='coerce').mean()
        summary_rows.append(row)

    refined_df = results_df[results_df['variant'] == 'refined_100src_hard40_mix1']
    for machine_name, machine_df in refined_df.groupby('machine', sort=False):
        for metric_name, summary_type in [
            ('pAUC', 'oracle_best_layer_by_pAUC'),
            ('Recall@5%FPR', 'oracle_best_layer_by_Recall@5%FPR'),
        ]:
            metric_values = pd.to_numeric(machine_df[metric_name], errors='coerce')
            if metric_values.notna().any():
                best_idx = metric_values.idxmax()
                best_row = machine_df.loc[best_idx].to_dict()
                row = {
                    'summary_type': summary_type,
                    'machine': machine_name,
                    'selection_metric': metric_name,
                    'selected_layer': best_row['layer'],
                    'variant': best_row['variant'],
                    'layer': best_row['layer'],
                    'oracle_ablation': best_row['oracle_ablation'],
                }
                for col in metric_columns:
                    row[col] = best_row[col]
                summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)
    summary_columns = [
        'summary_type',
        'machine',
        'selection_metric',
        'selected_layer',
        'variant',
        'layer',
        'oracle_ablation',
    ] + metric_columns
    summary_df = summary_df[summary_columns]

    result_path = 'results/all_machines_layer_sweep_refined_layer3_6.csv'
    hard_path = 'results/all_machines_layer_sweep_hard_normals_layer3_6.csv'
    summary_path = 'results/all_machines_layer_sweep_refined_summary.csv'
    results_df.to_csv(result_path, index=False)
    hard_df.to_csv(hard_path, index=False)
    summary_df.to_csv(summary_path, index=False)
    print('\nAll machines layer sweep refined rows')
    print(results_df.to_string(index=False))
    print('\nAll machines layer sweep summary')
    print(summary_df.to_string(index=False))
    print(f"Save layer sweep rows to {result_path}")
    print(f"Save selected hard-normal details to {hard_path}")
    print(f"Save layer sweep summary to {summary_path}")
    print(f"Save log to {save_dir}")
    raise SystemExit

if args.all_machines_best_refined:
    os.makedirs('results', exist_ok=True)
    results_df = pd.DataFrame(all_machines_best_rows)
    if len(results_df) == 0:
        raise ValueError('No machine rows were produced for --all_machines_best_refined')

    ordered_columns = [
        'machine',
        'variant',
        'oracle_ablation',
        'source_count_requested',
        'source_count_used',
        'official_target_count',
        'hard_K_requested',
        'hard_K_used',
        'hard_source_count',
        'hard_target_count',
        'mix_Ks',
        'knn_k',
        'num_source_normals',
        'num_target_original',
        'num_target_mixed',
        'num_memory_vectors',
        'relative_memory_cost_vs_baseline_full',
        'num_test_normals_eval',
        'num_test_anomalies_eval',
        'AUC',
        'pAUC',
        'Recall@1%FPR',
        'Recall@5%FPR',
        'Recall@10%FPR',
        'FPR@90%Recall',
        'FPR@95%Recall',
        'score_gap',
        'standardized_gap',
        'delta_AUC',
        'delta_pAUC',
        'delta_Recall@5%FPR',
        'memory_reduction_ratio',
    ]
    results_df = results_df[ordered_columns]

    macro_rows = []
    numeric_columns = [col for col in ordered_columns if col not in ['machine', 'variant', 'oracle_ablation']]
    for variant_name, variant_df in results_df.groupby('variant', sort=False):
        macro_row = {
            'machine': 'macro_mean',
            'variant': variant_name,
            'oracle_ablation': bool(variant_df['oracle_ablation'].iloc[0]),
        }
        for col in numeric_columns:
            macro_row[col] = pd.to_numeric(variant_df[col], errors='coerce').mean()
        macro_rows.append(macro_row)
    output_df = pd.concat([results_df, pd.DataFrame(macro_rows)[ordered_columns]], ignore_index=True)

    hard_df = pd.DataFrame(all_machines_hard_rows)
    hard_columns = [
        'machine',
        'rank',
        'file_path',
        'section_id',
        'domain',
        'score',
        'selected_for_hard_memory',
        'added_to_bank',
        'bank_type',
        'excluded_from_eval',
    ]
    hard_df = hard_df[hard_columns] if len(hard_df) > 0 else pd.DataFrame(columns=hard_columns)

    output_path = 'results/all_machines_best_refined_vs_baseline_layer5.csv'
    hard_path = 'results/all_machines_hard_normals_selected_layer5.csv'
    output_df.to_csv(output_path, index=False)
    hard_df.to_csv(hard_path, index=False)
    print('\nAll machines best refined vs baseline')
    print(output_df.to_string(index=False))
    print(f"Save all-machine comparison to {output_path}")
    print(f"Save selected hard-normal details to {hard_path}")
    print(f"Save log to {save_dir}")
    raise SystemExit

if args.frame_level_comparison:
    os.makedirs('results', exist_ok=True)
    comparison_df = pd.DataFrame(comparison_rows)
    comparison_path = 'results/frame_level_comparison_grinder_layer4.csv'
    comparison_df.to_csv(comparison_path, index=False)
    print('\nFrame-level comparison: grinder layer 4')
    print(comparison_df.to_string(index=False))
    print(f"Save comparison to {comparison_path}")
    print(f"Save log to {save_dir}")
    raise SystemExit

# ======== Summary with norm ========
df_test = df_log.reset_index(drop=True)
summary_columns = [c for c in df_test.columns if c not in ['layer', 'machine', 'variant']]
df_avg = df_test.groupby('layer')[summary_columns].agg(hmean)
df_avg['oc'] = df_avg[['auc_source', 'auc_target', 'pauc']].agg(hmean, axis=1) # just in case
print(df_avg)

print(f'BEST LAYER WISE SCORE')
best_layer_wise = df_avg['oc'].argmax()+1 # index + 1 to get the layer
machine_layer_wise = df_test[df_test['layer'] == best_layer_wise][['machine', 'auc', 'pauc', 'auc_source', 'auc_target', 'official_score']]
print(machine_layer_wise)

print(f' All layer wise score:')
final_best_layer_wise = pd.DataFrame(df_avg.iloc[df_avg['official_score'].argmax()]).T
print(final_best_layer_wise)

print(f'BEST each machine')
best_each_machine = df_test.loc[df_test.groupby('machine')['official_score'].idxmax()]
print(best_each_machine)

print(f'FINAL BEST SCORE')
final_best_score = pd.DataFrame(best_each_machine[['auc_source', 'auc_target', 'pauc', 'official_score']].agg(hmean)).T
print(final_best_score)

df_log.to_csv(f'{save_dir}/result.csv', index=False)
df_avg.to_csv(f'{save_dir}/df_avg.csv', index=False)
machine_layer_wise.to_csv(f'{save_dir}/machine_layer_wise.csv', index=False)
final_best_layer_wise.to_csv(f'{save_dir}/final_best_layer_wise.csv', index=False)
best_each_machine.to_csv(f'{save_dir}/best_each_machine.csv', index=False)
final_best_score.to_csv(f'{save_dir}/final_best_score.csv', index=False)

# ======== Summary without norm ========
df_test = df_log_wo_norm.reset_index(drop=True)
summary_columns = [c for c in df_test.columns if c not in ['layer', 'machine', 'variant']]
df_avg = df_test.groupby('layer')[summary_columns].agg(hmean)
df_avg['oc'] = df_avg[['auc_source', 'auc_target', 'pauc']].agg(hmean, axis=1) # just in case
print(df_avg)

print(f'BEST LAYER WISE SCORE')
best_layer_wise = df_avg['oc'].argmax()+1 # index + 1 to get the layer
machine_layer_wise = df_test[df_test['layer'] == best_layer_wise][['machine', 'auc', 'pauc', 'auc_source', 'auc_target', 'official_score']]
print(machine_layer_wise)

print(f' All layer wise score:')
final_best_layer_wise = pd.DataFrame(df_avg.iloc[df_avg['official_score'].argmax()]).T
print(final_best_layer_wise)

print(f'BEST each machine')
best_each_machine = df_test.loc[df_test.groupby('machine')['official_score'].idxmax()]
print(best_each_machine)

print(f'FINAL BEST SCORE')
final_best_score = pd.DataFrame(best_each_machine[['auc_source', 'auc_target', 'pauc', 'official_score']].agg(hmean)).T
print(final_best_score)

df_log_wo_norm.to_csv(f'{save_dir}/result_wo_norm.csv', index=False)

print(f"Save log to {save_dir}")
df_avg.to_csv(f'{save_dir}/df_avg_wo_norm.csv', index=False)
machine_layer_wise.to_csv(f'{save_dir}/machine_layer_wise_wo_norm.csv', index=False)
final_best_layer_wise.to_csv(f'{save_dir}/final_best_layer_wise_wo_norm.csv', index=False)
best_each_machine.to_csv(f'{save_dir}/best_each_machine_wo_norm.csv', index=False)
final_best_score.to_csv(f'{save_dir}/final_best_score_wo_norm.csv', index=False)

print(f"Done")
