import argparse
import csv
import os
import random
import time
from copy import deepcopy

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from models import create_model


METRIC_FIELDS = [
	'condition',
	'seed',
	'epoch',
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
]

parser = argparse.ArgumentParser(description='CIFAR-10 Bidirectional Knowledge Distillation')
parser.add_argument('--data_root', default='./data', type=str)
parser.add_argument('--output_dir', default='./runs/cifar10_bi_kd', type=str)
parser.add_argument('--condition', required=True, choices=[
	'clean_standard', 'clean_filtered', 'noisy_standard', 'noisy_filtered'
])
parser.add_argument('--seed', default=42, type=int)
parser.add_argument('--split_seed', default=42, type=int)
parser.add_argument('--noise_rate', default=0.2, type=float)
parser.add_argument('--val_fraction', default=0.1, type=float)
parser.add_argument('--no_epochs', default=20, type=int)
parser.add_argument('--batch_size', default=8, type=int)
parser.add_argument('--num_workers', default=2, type=int)
parser.add_argument('--t_lr', default=1e-5, type=float)
parser.add_argument('--s_lr', default=1e-4, type=float)
parser.add_argument('--weight_decay', default=1e-5, type=float)
parser.add_argument('--teacher_name', default='vit_tiny', type=str)
parser.add_argument('--student_name', default='resnet18', type=str)
parser.add_argument('--no_pretrained', action='store_true')
parser.add_argument('--resume', action='store_true', help='resume from saved best checkpoints and append metrics')
parser.add_argument('--resume_from_epoch', default=0, type=int, help='number of completed epochs when resuming')
args = parser.parse_args()


class CIFAR10Binary:
	def __init__(self, data_root, train):
		binary_root = os.path.join(data_root, 'cifar-10-batches-bin')
		filenames = (
			[f'data_batch_{index}.bin' for index in range(1, 6)]
			if train else ['test_batch.bin']
		)
		batches = []
		for filename in filenames:
			path = os.path.join(binary_root, filename)
			if not os.path.isfile(path):
				raise FileNotFoundError(f'Missing TFDS CIFAR-10 binary file: {path}')
			records = np.fromfile(path, dtype=np.uint8)
			if records.size % 3073 != 0:
				raise ValueError(f'Invalid CIFAR-10 binary record length in {path}')
			batches.append(records.reshape(-1, 3073))
		records = np.concatenate(batches, axis=0)
		expected_count = 50000 if train else 10000
		if records.shape[0] != expected_count:
			raise ValueError(
				f'Expected {expected_count} CIFAR-10 examples, found {records.shape[0]}'
			)
		self.targets = records[:, 0].astype(np.int64)
		if np.any(self.targets >= 10):
			raise ValueError('CIFAR-10 binary data contains labels outside 0-9')
		self.data = records[:, 1:].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)

	def __len__(self):
		return len(self.targets)


class CIFAR10View(Dataset):
	def __init__(self, base_dataset, indices, observed_labels=None, noisy_mask=None, training=False):
		self.base_dataset = base_dataset
		self.indices = np.asarray(indices, dtype=np.int64)
		self.observed_labels = observed_labels
		self.noisy_mask = noisy_mask
		self.transform = transforms.Compose([
			transforms.RandomCrop(32, padding=4),
			transforms.RandomHorizontalFlip(),
			transforms.Resize((224, 224)),
			transforms.ToTensor(),
		]) if training else transforms.Compose([
			transforms.Resize((224, 224)),
			transforms.ToTensor(),
		])

	def __len__(self):
		return len(self.indices)

	def __getitem__(self, index):
		base_index = int(self.indices[index])
		image = Image.fromarray(self.base_dataset.data[base_index])
		image = self.transform(image)
		clean_label = int(self.base_dataset.targets[base_index])
		observed_label = clean_label if self.observed_labels is None else int(self.observed_labels[base_index])
		is_noisy = False if self.noisy_mask is None else bool(self.noisy_mask[base_index])
		return image, observed_label, clean_label, is_noisy


def seed_everything(seed):
	random.seed(seed)
	np.random.seed(seed)
	torch.manual_seed(seed)
	if torch.cuda.is_available():
		torch.cuda.manual_seed_all(seed)


def make_noisy_labels(clean_labels, train_indices, seed, noise_rate):
	observed_labels = np.asarray(clean_labels, dtype=np.int64).copy()
	noisy_mask = np.zeros(len(clean_labels), dtype=np.bool_)
	noise_count = int(round(len(train_indices) * noise_rate))
	rng = np.random.default_rng(seed)
	selected = rng.choice(train_indices, size=noise_count, replace=False)
	clean = observed_labels[selected]
	class_offsets = rng.integers(1, 10, size=noise_count)
	observed_labels[selected] = (clean + class_offsets) % 10
	noisy_mask[selected] = True
	return observed_labels, noisy_mask


def normalized_images(images, model_name, device):
	images = images.to(device, non_blocking=True)
	if model_name == 'vit_tiny':
		mean = images.new_tensor((0.5, 0.5, 0.5)).view(1, 3, 1, 1)
		std = images.new_tensor((0.5, 0.5, 0.5)).view(1, 3, 1, 1)
	else:
		mean = images.new_tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1)
		std = images.new_tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1)
	return (images - mean) / std


def evaluate(model, loader, model_name, device):
	model.eval()
	correct = 0
	total = 0
	with torch.no_grad():
		for images, labels, _, _ in loader:
			images = normalized_images(images, model_name, device)
			labels = labels.to(device, non_blocking=True)
			correct += (model(images).argmax(dim=1) == labels).sum().item()
			total += labels.numel()
	return 100.0 * correct / total


def compute_split_teacher_metrics(vit_logits, resnet_logits, observed_labels, clean_labels, noisy_mask, resnet_wins):
	"""Compute the gate and selected-teacher metrics on the current batch.

	The gate is evaluated against the observed training label.  Clean/noisy
	counts come from the hidden noise mask, and selected-teacher predictions
	are compared once against clean labels and once against observed labels.
	"""
	with torch.no_grad():
		gate = (vit_logits.argmax(dim=1) == observed_labels).float()
		clean_mask = ~noisy_mask
		selected_prediction = torch.where(
			resnet_wins,
			resnet_logits.argmax(dim=1),
			vit_logits.argmax(dim=1),
		)
		return {
			'gate': gate,
			'clean_gate': gate[clean_mask].sum().item(),
			'clean_count': clean_mask.sum().item(),
			'noisy_gate': gate[noisy_mask].sum().item(),
			'noisy_count': noisy_mask.sum().item(),
			'noisy_clean_correct': (
				selected_prediction[noisy_mask] == clean_labels[noisy_mask]
			).sum().item() if noisy_mask.any() else 0,
			'noisy_observed_correct': (
				selected_prediction[noisy_mask] == observed_labels[noisy_mask]
			).sum().item() if noisy_mask.any() else 0,
		}


def train_epoch(teacher, student, teacher_optimizer, student_optimizer, loader, device, filtered):
	teacher.train()
	student.train()
	meters = {
		'loss': 0.0,
		'ce_vit': 0.0,
		'ce_resnet': 0.0,
		'distill_loss': 0.0,
		'resnet_wins': 0,
		'total': 0,
		'clean_gate': 0,
		'clean_count': 0,
		'noisy_gate': 0,
		'noisy_count': 0,
		'noisy_clean_correct': 0,
		'noisy_observed_correct': 0,
	}
	for images, observed_labels, clean_labels, noisy_mask in loader:
		images_t = normalized_images(images, 'vit_tiny', device)
		images_s = normalized_images(images, 'resnet18', device)
		observed_labels = observed_labels.to(device, non_blocking=True)
		clean_labels = clean_labels.to(device, non_blocking=True)
		noisy_mask = noisy_mask.to(device, non_blocking=True).bool()

		teacher_optimizer.zero_grad(set_to_none=True)
		student_optimizer.zero_grad(set_to_none=True)
		vit_logits = teacher(images_t)
		resnet_logits = student(images_s)
		vit_prob = vit_logits.softmax(dim=1)
		resnet_prob = resnet_logits.softmax(dim=1)
		vit_label_prob = vit_prob.gather(1, observed_labels[:, None]).squeeze(1)
		resnet_label_prob = resnet_prob.gather(1, observed_labels[:, None]).squeeze(1)
		resnet_wins = vit_label_prob <= resnet_label_prob

		# The filtered condition gates only the per-sample distillation loss.
		gate = (vit_logits.argmax(dim=1) == observed_labels).float()
		split_metrics = compute_split_teacher_metrics(
			vit_logits,
			resnet_logits,
			observed_labels,
			clean_labels,
			noisy_mask,
			resnet_wins,
		)
		gate = split_metrics['gate']
		kl_vit = F.kl_div(
			F.log_softmax(vit_logits, dim=1), resnet_prob.detach(), reduction='none'
		).sum(dim=1)
		kl_resnet = F.kl_div(
			F.log_softmax(resnet_logits, dim=1), vit_prob.detach(), reduction='none'
		).sum(dim=1)
		distill_per_sample = torch.where(resnet_wins, kl_vit, kl_resnet)
		applied_gate = gate if filtered else torch.ones_like(gate)
		distill_loss = (applied_gate * distill_per_sample).mean()
		ce_vit = F.cross_entropy(vit_logits, observed_labels)
		ce_resnet = F.cross_entropy(resnet_logits, observed_labels)
		loss = ce_vit + ce_resnet + distill_loss
		loss.backward()
		teacher_optimizer.step()
		student_optimizer.step()

		batch_size = observed_labels.numel()
		meters['loss'] += loss.item() * batch_size
		meters['ce_vit'] += ce_vit.item() * batch_size
		meters['ce_resnet'] += ce_resnet.item() * batch_size
		meters['distill_loss'] += distill_loss.item() * batch_size
		meters['resnet_wins'] += resnet_wins.sum().item()
		meters['total'] += batch_size
		meters['clean_gate'] += split_metrics['clean_gate']
		meters['clean_count'] += split_metrics['clean_count']
		meters['noisy_gate'] += split_metrics['noisy_gate']
		meters['noisy_count'] += split_metrics['noisy_count']
		meters['noisy_clean_correct'] += split_metrics['noisy_clean_correct']
		meters['noisy_observed_correct'] += split_metrics['noisy_observed_correct']

	total = meters['total']
	noisy_count = meters['noisy_count']
	return {
		'train_loss': meters['loss'] / total,
		'train_ce_vit': meters['ce_vit'] / total,
		'train_ce_resnet': meters['ce_resnet'] / total,
		'train_distill_loss': meters['distill_loss'] / total,
		'teacher_share_resnet': 100.0 * meters['resnet_wins'] / total,
		'filter_retention_clean': 100.0 * meters['clean_gate'] / meters['clean_count'],
		'filter_retention_noisy': (
			100.0 * meters['noisy_gate'] / noisy_count if noisy_count else float('nan')
		),
		'teacher_acc_vs_clean_on_noisy': (
			100.0 * meters['noisy_clean_correct'] / noisy_count if noisy_count else float('nan')
		),
		'teacher_acc_vs_observed_on_noisy': (
			100.0 * meters['noisy_observed_correct'] / noisy_count if noisy_count else float('nan')
		),
	}


def main():
	if not 0.0 <= args.noise_rate < 1.0:
		raise ValueError('--noise_rate must be in [0, 1)')
	if not 0.0 < args.val_fraction < 1.0:
		raise ValueError('--val_fraction must be between 0 and 1')
	seed_everything(args.seed)
	device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
	print(f'Using device: {device}; seed: {args.seed}; condition: {args.condition}')
	if device.type == 'cuda':
		print(f'GPU: {torch.cuda.get_device_name(device)}')

	base_train = CIFAR10Binary(args.data_root, train=True)
	base_test = CIFAR10Binary(args.data_root, train=False)
	clean_labels = np.asarray(base_train.targets, dtype=np.int64)
	split_rng = np.random.default_rng(args.split_seed)
	permutation = split_rng.permutation(len(base_train))
	val_count = int(round(len(base_train) * args.val_fraction))
	val_indices = permutation[:val_count]
	train_indices = permutation[val_count:]

	if args.condition.startswith('noisy_'):
		observed_labels, noisy_mask = make_noisy_labels(
			clean_labels, train_indices, args.seed, args.noise_rate
		)
	else:
		observed_labels = clean_labels.copy()
		noisy_mask = np.zeros(len(clean_labels), dtype=np.bool_)

	train_dataset = CIFAR10View(
		base_train, train_indices, observed_labels, noisy_mask, training=True
	)
	val_dataset = CIFAR10View(base_train, val_indices)
	test_dataset = CIFAR10View(base_test, np.arange(len(base_test)))
	loader_generator = torch.Generator().manual_seed(args.seed)
	loader_options = {
		'batch_size': args.batch_size,
		'num_workers': args.num_workers,
		'pin_memory': device.type == 'cuda',
	}
	train_loader = DataLoader(
		train_dataset, shuffle=True, generator=loader_generator, **loader_options
	)
	val_loader = DataLoader(val_dataset, shuffle=False, **loader_options)
	test_loader = DataLoader(test_dataset, shuffle=False, **loader_options)

	teacher = create_model(args.teacher_name, pretrained=not args.no_pretrained, num_classes=10).to(device)
	student = create_model(args.student_name, pretrained=not args.no_pretrained, num_classes=10).to(device)
	teacher_optimizer = torch.optim.AdamW(
		teacher.parameters(), lr=args.t_lr, weight_decay=args.weight_decay
	)
	student_optimizer = torch.optim.AdamW(
		student.parameters(), lr=args.s_lr, weight_decay=args.weight_decay
	)
	filtered = args.condition.endswith('_filtered')
	run_dir = os.path.join(args.output_dir, f'{args.condition}_seed{args.seed}')
	os.makedirs(run_dir, exist_ok=True)
	metrics_path = os.path.join(run_dir, 'metrics.csv')
	best_vit_acc = -1.0
	best_resnet_acc = -1.0
	best_vit_state = None
	best_resnet_state = None

	if args.resume:
		if args.resume_from_epoch <= 0:
			raise ValueError('--resume_from_epoch must be greater than 0 when resuming')
		if not os.path.isfile(metrics_path):
			raise FileNotFoundError(f'Resume metrics file not found: {metrics_path}')
		vit_checkpoint = os.path.join(run_dir, 'best_vit.pt')
		resnet_checkpoint = os.path.join(run_dir, 'best_resnet.pt')
		if not os.path.isfile(vit_checkpoint) or not os.path.isfile(resnet_checkpoint):
			raise FileNotFoundError('Resume requires both best_vit.pt and best_resnet.pt')
		best_vit_state = torch.load(vit_checkpoint, map_location=device)
		best_resnet_state = torch.load(resnet_checkpoint, map_location=device)
		teacher.load_state_dict(best_vit_state)
		student.load_state_dict(best_resnet_state)
		with open(metrics_path, 'r', newline='', encoding='utf-8') as existing_metrics:
			rows = list(csv.DictReader(existing_metrics))
		for row in rows:
			if row.get('epoch') == 'final_test':
				continue
			try:
				if row.get('val_acc_vit'):
					best_vit_acc = max(best_vit_acc, float(row['val_acc_vit']))
				if row.get('val_acc_resnet'):
					best_resnet_acc = max(best_resnet_acc, float(row['val_acc_resnet']))
			except (TypeError, ValueError):
				continue
		metrics_mode = 'a'
		write_header = False
		start_epoch = args.resume_from_epoch
	else:
		metrics_mode = 'w'
		write_header = True
		start_epoch = 0

	with open(metrics_path, metrics_mode, newline='', encoding='utf-8') as metrics_file:
		writer = csv.DictWriter(metrics_file, fieldnames=METRIC_FIELDS)
		if write_header:
			writer.writeheader()
		for epoch in range(start_epoch, args.no_epochs):
			epoch_start = time.time()
			train_metrics = train_epoch(
				teacher, student, teacher_optimizer, student_optimizer,
				train_loader, device, filtered
			)
			vit_val_acc = evaluate(teacher, val_loader, args.teacher_name, device)
			resnet_val_acc = evaluate(student, val_loader, args.student_name, device)
			if vit_val_acc >= best_vit_acc:
				best_vit_acc = vit_val_acc
				best_vit_state = deepcopy(teacher.state_dict())
				torch.save(best_vit_state, os.path.join(run_dir, 'best_vit.pt'))
			if resnet_val_acc >= best_resnet_acc:
				best_resnet_acc = resnet_val_acc
				best_resnet_state = deepcopy(student.state_dict())
				torch.save(best_resnet_state, os.path.join(run_dir, 'best_resnet.pt'))
			row = {
				'condition': args.condition,
				'seed': args.seed,
				'epoch': epoch + 1,
				'val_acc_resnet': resnet_val_acc,
				'val_acc_vit': vit_val_acc,
				**train_metrics,
			}
			writer.writerow(row)
			metrics_file.flush()
			print(
				f"Epoch {epoch + 1}/{args.no_epochs} | loss {train_metrics['train_loss']:.4f} "
				f"| val ResNet {resnet_val_acc:.2f}% | val ViT {vit_val_acc:.2f}% "
				f"| ResNet teacher share {train_metrics['teacher_share_resnet']:.2f}% "
				f"| {time.time() - epoch_start:.1f}s"
			)

		teacher.load_state_dict(best_vit_state)
		student.load_state_dict(best_resnet_state)
		test_acc_vit = evaluate(teacher, test_loader, args.teacher_name, device)
		test_acc_resnet = evaluate(student, test_loader, args.student_name, device)
		writer.writerow({
			'condition': args.condition,
			'seed': args.seed,
			'epoch': 'final_test',
			'test_acc_resnet': test_acc_resnet,
			'test_acc_vit': test_acc_vit,
		})
		metrics_file.flush()
	print(f'CSV: {metrics_path}')
	print(f'Final test accuracy on untouched CIFAR-10 test set: ResNet18 {test_acc_resnet:.2f}%, ViT {test_acc_vit:.2f}%')


if __name__ == '__main__':
	main()
