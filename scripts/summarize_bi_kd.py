import argparse
import csv
import math
import os
from statistics import mean, stdev


parser = argparse.ArgumentParser(description='Summarize CIFAR-100 Bi-KD test accuracy across seeds')
parser.add_argument('--output_dir', required=True, type=str)
args = parser.parse_args()

conditions = ('clean_standard', 'clean_filtered', 'noisy_standard', 'noisy_filtered')
seeds = (42, 43, 44)
metrics = (
	'train_loss',
	'train_ce_vit',
	'train_ce_resnet',
	'train_distill_loss',
	'val_acc_resnet',
	'val_acc_vit',
	'teacher_share_resnet',
	'filter_retention_clean',
	'filter_retention_noisy',
	'teacher_acc_vs_clean_on_noisy',
	'teacher_acc_vs_observed_on_noisy',
	'test_acc_resnet',
	'test_acc_vit',
)
grouped_values = {}
epochs_by_condition = {}

for condition in conditions:
	condition_epochs = set()
	for seed in seeds:
		metrics_path = os.path.join(args.output_dir, f'{condition}_seed{seed}', 'metrics.csv')
		with open(metrics_path, newline='', encoding='utf-8') as metrics_file:
			rows = csv.DictReader(metrics_file)
			metric_rows = list(rows)
		if not any(row['epoch'] == 'final_test' for row in metric_rows):
			raise ValueError(f'Missing final_test row in {metrics_path}')
		for row in metric_rows:
			epoch = row['epoch']
			condition_epochs.add(epoch)
			for metric in metrics:
				value = row.get(metric, '')
				if not value:
					continue
				numeric_value = float(value)
				if math.isfinite(numeric_value):
					grouped_values.setdefault((condition, epoch, metric), []).append(numeric_value)
	epochs_by_condition[condition] = sorted(
		condition_epochs,
		key=lambda epoch: (epoch == 'final_test', int(epoch) if epoch != 'final_test' else 0),
	)

summary_rows = []
for condition in conditions:
	for epoch in epochs_by_condition[condition]:
		for metric in metrics:
			values = grouped_values.get((condition, epoch, metric), [])
			summary_rows.append({
				'condition': condition,
				'epoch': epoch,
				'metric': metric,
				'n_seeds': len(values),
				'mean': mean(values) if values else '',
				'std': stdev(values) if len(values) > 1 else '',
			})

summary_path = os.path.join(args.output_dir, 'summary.csv')
with open(summary_path, 'w', newline='', encoding='utf-8') as summary_file:
	writer = csv.DictWriter(
		summary_file,
		fieldnames=('condition', 'epoch', 'metric', 'n_seeds', 'mean', 'std'),
	)
	writer.writeheader()
	writer.writerows(summary_rows)

print(f'Wrote per-epoch sample means and standard deviations across seeds 42, 43, and 44 to {summary_path}')