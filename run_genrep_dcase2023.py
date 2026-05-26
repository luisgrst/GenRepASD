import pickle
import os
import numpy as np
import pandas as pd
import time
from tqdm import tqdm
from scipy.stats import hmean
from src.datasets.prepare_dcase2023 import get_dcase2023
from src.datasets.audio_dataset import AudioDataset

import torch 
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score, roc_curve, precision_recall_curve
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

import argparse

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
parser.add_argument('--save_path', type=str, default='train_features', help='path to save results')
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

args = parser.parse_args()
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
temporal_pooling = args.temporal_pooling or args.scoring_mode in ['frame_level', 'mahalanobis_pca'] or args.frame_level_comparison or args.mahalanobis_pca_comparison or args.representation_audit
spectral_pooling = args.spectral_pooling
if (args.scoring_mode in ['frame_level', 'mahalanobis_pca'] or args.frame_level_comparison or args.mahalanobis_pca_comparison or args.representation_audit) and spectral_pooling:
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
log_condition = f'DNASD_model_name{model_name}_topk{top_k}_trainsplit{train_split}_evalsplit{eval_split}_pooling{pooling_feature}_n_mix_support{n_mix_support}_alpha{alpha}{scoring_condition}'
save_dir = f"out/{dataset_name}_test/patch_diff_{model_name}/{log_condition}/log_{time.strftime('%Y%m%d-%H%M%S')}"
os.makedirs(save_dir, exist_ok=True)

datasets = get_dcase2023(train_split)
train_data = datasets['train']
test_data = datasets[eval_split]

train_file_attrs = np.array(train_data['file_attrs'])
train_machine_names = np.array(train_data['machine_names'])
        
# ======== model ========
print(f'model name used: {model_name}')
if model_name.startswith("beats"):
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
    return {
        'auc': img_roc_auc,
        'pauc': pauc,
        'f1': f1_scores[idx],
        'recall_at_1_fpr': np.max(tpr[fpr <= 0.01]) if np.any(fpr <= 0.01) else 0.0,
        'recall_at_5_fpr': np.max(tpr[fpr <= 0.05]) if np.any(fpr <= 0.05) else 0.0,
        'recall_at_10_fpr': np.max(tpr[fpr <= 0.10]) if np.any(fpr <= 0.10) else 0.0,
        'fpr_at_90_recall': np.min(fpr[tpr >= 0.90]) if np.any(tpr >= 0.90) else 1.0,
        'fpr_at_95_recall': np.min(fpr[tpr >= 0.95]) if np.any(tpr >= 0.95) else 1.0,
        'score_gap': np.mean(anomaly_scores) - np.mean(normal_scores),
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


def ranking_row(variant, gt_list, scores):
    metrics = eval_score(gt_list, scores)
    if metrics['auc'] < 0.5:
        print("WARNING: AUC below 0.5. Check score direction or model failure.")
    return {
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


device = "cuda"
model.to(device)
model.eval()

df_log = pd.DataFrame()
df_log_wo_norm = pd.DataFrame()
comparison_rows = []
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

    # extract train set features
    print(f'len train dataset: {len(train_dataset)}')
    train_feature_layers = []
    train_all_lasts = []
    
    # save the embeddings if None
    save_path = args.save_path + f'_{model_name}'
    save_dir_path = f"temp_{dataset_name}_{train_split}"
    os.makedirs(os.path.join(save_path, save_dir_path), exist_ok=True)
    train_feature_filepath = os.path.join(save_path, save_dir_path, f'train_{pooling_feature}_%s.pkl' % class_name)
    if not os.path.exists(train_feature_filepath):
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
        os.makedirs(os.path.join(save_path, save_dir_path), exist_ok=True)
        test_cache_key = 'temporal_frame_level' if use_frame_level else pooling_feature
        test_feature_filepath = os.path.join(save_path, save_dir_path, f'{eval_split}_{test_cache_key}_%s.pkl' % class_name)

        if not os.path.exists(test_feature_filepath):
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
