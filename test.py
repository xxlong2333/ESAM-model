"""
python test.py --config save/pv03_esam_seed42/config.yaml --model save/pv03_esam_seed42/checkpoint_best.pth

带导出：

python test.py --config configs/cod-sam-vit-b-pvp-esam.yaml --model save/pvp_esam_seed42/checkpoint_best.pth --save-dir save/pvp_esam_seed42/pvp_test_vis --threshold 0.5 --max-save 10

python test.py --config configs/cod-sam-vit-b-pv01-esam.yaml --model save/pv01_esam_seed42/model_epoch_best.pth --save-dir save/pv01_esam_seed42/pv01_test_vis --threshold 0.5 --max-save 10

python test.py --config configs/cod-sam-vit-b-pv03-esam.yaml --model save/pv03_esam_seed42/model_epoch_best.pth --save-dir save/pv03_esam_seed42/pv03_test_vis --threshold 0.5 --max-save 10

python test.py --config configs/cod-sam-vit-b-pv08-esam.yaml --model save/pv08_esam_seed42_seed42/model_epoch_best.pth --save-dir save/pv08_esam_seed42/pv08_test_vis --threshold 0.5 --max-save 10

"""

import argparse
import csv
import os
import shutil

import numpy as np
import torch
import yaml
from PIL import Image
from torch.utils.data import DataLoader
from tqdm import tqdm

import datasets
import models
import train as train_lib
import utils


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/cod-sam-vit-l.yaml')
    parser.add_argument('--model', required=True, help='Path to model checkpoint, e.g. model_epoch_best.pth')
    parser.add_argument('--save-dir', default=None, help='Optional directory for exporting per-image results')
    parser.add_argument('--threshold', type=float, default=0.5, help='Threshold for binarizing predictions')
    parser.add_argument('--max-save', type=int, default=None, help='Only export the first N samples')
    parser.add_argument('--seed', type=int, default=None, help='Optional seed for deterministic dataloader behavior')
    return parser.parse_args()


def load_config(path):
    with open(path, 'r') as f:
        return yaml.load(f, Loader=yaml.FullLoader)


def unwrap_state_dict(state):
    if not isinstance(state, dict):
        return state
    for key in ('state_dict', 'model', 'sd'):
        if key in state and isinstance(state[key], dict):
            return state[key]
    return state


def make_test_loader(config, seed=None):
    test_spec = config.get('test_dataset')
    if test_spec is None:
        raise ValueError('Missing `test_dataset` in config')

    dataset = datasets.make(test_spec['dataset'])
    dataset = datasets.make(test_spec['wrapper'], args={'dataset': dataset})

    loader_seed = seed if seed is not None else config.get('seed')
    loader_generator = None
    worker_init_fn = None
    if loader_seed is not None:
        loader_generator = torch.Generator()
        loader_generator.manual_seed(loader_seed + 1)
        worker_init_fn = getattr(train_lib, 'seed_worker', None)

    return DataLoader(
        dataset,
        batch_size=test_spec['batch_size'],
        shuffle=bool(test_spec.get('shuffle', False)),
        num_workers=test_spec.get('num_workers', 8),
        pin_memory=bool(test_spec.get('pin_memory', True)),
        worker_init_fn=worker_init_fn if loader_generator is not None else None,
        generator=loader_generator,
    )


def get_eval_spec(eval_type):
    if hasattr(train_lib, 'get_eval_spec'):
        metric_fn, metric_names, _, _ = train_lib.get_eval_spec(eval_type)
        return metric_fn, metric_names

    spec_map = {
        'f1': (utils.calc_f1, ('f1', 'auc', 'none', 'none')),
        'fmeasure': (utils.calc_fmeasure, ('f_mea', 'mae', 'none', 'none')),
        'ber': (utils.calc_ber, ('shadow', 'non_shadow', 'ber', 'none')),
        'cod': (utils.calc_cod, ('sm', 'em', 'wfm', 'mae')),
        'seg': (utils.calc_seg, ('precision', 'recall', 'f1', 'iou')),
    }
    if eval_type not in spec_map:
        raise ValueError(f'Unsupported eval_type: {eval_type!r}')
    return spec_map[eval_type]


def autocast_context(device_type, enabled):
    if hasattr(torch, 'amp') and hasattr(torch.amp, 'autocast'):
        return torch.amp.autocast(device_type=device_type, enabled=enabled)
    return torch.cuda.amp.autocast(enabled=enabled)


def evaluate_metrics(metric_fn, eval_type, pred, gt, threshold):
    if eval_type == 'seg':
        return utils.calc_seg(pred, gt, threshold=threshold)
    return metric_fn(pred, gt)


def metrics_to_tuple(metrics):
    return tuple(float(np.asarray(value)) for value in metrics)


def format_metrics(metric_names, metric_values):
    parts = []
    for name, value in zip(metric_names, metric_values):
        if name == 'none':
            continue
        parts.append(f'{name}={value:.4f}')
    return ', '.join(parts)


def get_export_source_paths(wrapped_dataset, sample_idx):
    base_dataset = getattr(wrapped_dataset, 'dataset', None)
    if base_dataset is None or not hasattr(base_dataset, 'dataset_1') or not hasattr(base_dataset, 'dataset_2'):
        raise ValueError('Export requires a wrapped paired-image-folders dataset')

    image_dataset = base_dataset.dataset_1
    gt_dataset = base_dataset.dataset_2

    image_entry = image_dataset.files[sample_idx % len(image_dataset.files)]
    gt_entry = gt_dataset.files[sample_idx % len(gt_dataset.files)]
    if not isinstance(image_entry, str) or not isinstance(gt_entry, str):
        raise ValueError('Export requires dataset cache=none so source file paths are available')

    root_dir = image_dataset.path
    return image_entry, gt_entry, root_dir


def build_relative_stem(image_path, root_dir):
    rel_path = os.path.relpath(image_path, root_dir)
    rel_stem, _ = os.path.splitext(rel_path)
    return rel_stem


def ensure_parent(path):
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)


def probability_to_mask(prob_map, output_size, threshold):
    prob_image = Image.fromarray(np.clip(prob_map * 255.0, 0, 255).astype(np.uint8), mode='L')
    prob_image = prob_image.resize(output_size, resample=Image.BILINEAR)
    prob_array = np.asarray(prob_image, dtype=np.float32) / 255.0
    mask_array = (prob_array >= threshold).astype(np.uint8) * 255
    return Image.fromarray(mask_array, mode='L')


def make_overlay(image, mask, color=(255, 0, 0), alpha=0.45):
    image_array = np.asarray(image, dtype=np.float32)
    mask_array = np.asarray(mask) > 0
    overlay_array = image_array.copy()
    overlay_array[mask_array] = (
        overlay_array[mask_array] * (1.0 - alpha) + np.asarray(color, dtype=np.float32) * alpha
    )
    return Image.fromarray(np.clip(overlay_array, 0, 255).astype(np.uint8), mode='RGB')


def make_panel(image, gt, pred_mask, overlay):
    if gt.size != image.size:
        gt = gt.resize(image.size, resample=Image.NEAREST)
    if pred_mask.size != image.size:
        pred_mask = pred_mask.resize(image.size, resample=Image.NEAREST)
    if overlay.size != image.size:
        overlay = overlay.resize(image.size, resample=Image.BILINEAR)

    tiles = [
        image.convert('RGB'),
        gt.convert('RGB'),
        pred_mask.convert('RGB'),
        overlay.convert('RGB'),
    ]
    panel_array = np.concatenate([np.asarray(tile) for tile in tiles], axis=1)
    return Image.fromarray(panel_array, mode='RGB')


def export_sample(save_dir, image_path, gt_path, root_dir, prob_map, threshold):
    image = Image.open(image_path).convert('RGB')
    gt = Image.open(gt_path).convert('L')
    pred_mask = probability_to_mask(prob_map, image.size, threshold)
    overlay = make_overlay(image, pred_mask)
    panel = make_panel(image, gt, pred_mask, overlay)

    relative_path = os.path.relpath(image_path, root_dir)
    relative_stem = build_relative_stem(image_path, root_dir)
    image_path_out = os.path.join(save_dir, 'images', relative_path)
    gt_path_out = os.path.join(save_dir, 'gt', relative_stem + '.png')
    pred_path = os.path.join(save_dir, 'pred', relative_stem + '.png')
    overlay_path = os.path.join(save_dir, 'overlays', relative_stem + '.png')
    panel_path = os.path.join(save_dir, 'panels', relative_stem + '.png')
    for output_path in (image_path_out, gt_path_out, pred_path, overlay_path, panel_path):
        ensure_parent(output_path)

    shutil.copy2(image_path, image_path_out)
    gt.save(gt_path_out)
    pred_mask.save(pred_path)
    overlay.save(overlay_path)
    panel.save(panel_path)

    return relative_stem.replace(os.sep, '/')


def write_metrics_csv(save_dir, metric_names, rows):
    csv_path = os.path.join(save_dir, 'metrics.csv')
    fieldnames = ['index', 'name'] + [name for name in metric_names if name != 'none']
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def run_test(config, args):
    if not 0.0 <= args.threshold <= 1.0:
        raise ValueError('--threshold must be in [0, 1]')
    if args.max_save is not None and args.max_save < 1:
        raise ValueError('--max-save must be a positive integer')

    if args.seed is not None:
        train_lib.set_random_seed(args.seed)
        run_seed = args.seed
    else:
        run_seed = config.get('seed')
        if run_seed is not None:
            train_lib.set_random_seed(run_seed)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    use_amp = device.type == 'cuda' and bool(config.get('amp', torch.cuda.is_available()))

    loader = make_test_loader(config, seed=run_seed)
    model = models.make(config['model']).to(device)

    state = utils.torch_load_compat(args.model, map_location='cpu')
    state_dict = unwrap_state_dict(state)
    load_result = model.load_state_dict(state_dict, strict=False)
    model.eval()

    metric_fn, metric_names = get_eval_spec(config.get('eval_type'))
    branch_results = {'seg': [], 'edge': [], 'fine': []}
    csv_rows = []
    exported_count = 0
    sample_offset = 0

    if args.save_dir is not None:
        os.makedirs(args.save_dir, exist_ok=True)

    pbar = tqdm(total=len(loader), desc='test', leave=False)
    with torch.no_grad():
        for batch in loader:
            for key, value in batch.items():
                batch[key] = value.to(device, non_blocking=device.type == 'cuda')

            inp = batch['inp']
            gt = batch['gt']
            bgt = batch['bgt']

            with autocast_context(device.type, use_amp):
                pred, predb, fine = model.infer(inp)

            pred = torch.sigmoid(pred)
            predb = torch.sigmoid(predb)
            fine = torch.sigmoid(fine)

            branch_batch_metrics = {
                'seg': metrics_to_tuple(evaluate_metrics(metric_fn, config.get('eval_type'), pred, gt, args.threshold)),
                'edge': metrics_to_tuple(evaluate_metrics(metric_fn, config.get('eval_type'), predb, bgt, args.threshold)),
                'fine': metrics_to_tuple(evaluate_metrics(metric_fn, config.get('eval_type'), fine, gt, args.threshold)),
            }
            for branch_name, metric_values in branch_batch_metrics.items():
                branch_results[branch_name].append(metric_values)

            if args.save_dir is not None and (args.max_save is None or exported_count < args.max_save):
                batch_size = inp.shape[0]
                remaining = batch_size if args.max_save is None else min(batch_size, args.max_save - exported_count)
                for sample_idx_in_batch in range(remaining):
                    sample_idx = sample_offset + sample_idx_in_batch
                    image_path, gt_path, root_dir = get_export_source_paths(loader.dataset, sample_idx)
                    prob_map = fine[sample_idx_in_batch, 0].detach().cpu().numpy()
                    sample_name = export_sample(
                        args.save_dir,
                        image_path=image_path,
                        gt_path=gt_path,
                        root_dir=root_dir,
                        prob_map=prob_map,
                        threshold=args.threshold,
                    )
                    sample_metrics = metrics_to_tuple(
                        evaluate_metrics(
                            metric_fn,
                            config.get('eval_type'),
                            fine[sample_idx_in_batch:sample_idx_in_batch + 1],
                            gt[sample_idx_in_batch:sample_idx_in_batch + 1],
                            args.threshold,
                        )
                    )
                    row = {'index': sample_idx, 'name': sample_name}
                    for metric_name, metric_value in zip(metric_names, sample_metrics):
                        if metric_name == 'none':
                            continue
                        row[metric_name] = metric_value
                    csv_rows.append(row)
                exported_count += remaining

            sample_offset += inp.shape[0]
            pbar.update(1)
    pbar.close()

    print(f'checkpoint: {args.model}')
    if load_result.missing_keys:
        print(f'missing_keys: {len(load_result.missing_keys)}')
    if load_result.unexpected_keys:
        print(f'unexpected_keys: {len(load_result.unexpected_keys)}')

    for branch_name in ('seg', 'edge', 'fine'):
        branch_mean = np.mean(np.asarray(branch_results[branch_name], dtype=np.float64), axis=0)
        print(f'test {branch_name}: {format_metrics(metric_names, branch_mean)}')

    if args.save_dir is not None:
        write_metrics_csv(args.save_dir, metric_names, csv_rows)
        print(f'exported {len(csv_rows)} samples to {args.save_dir}')


def main():
    args = parse_args()
    config = load_config(args.config)
    run_test(config, args)


if __name__ == '__main__':
    main()
