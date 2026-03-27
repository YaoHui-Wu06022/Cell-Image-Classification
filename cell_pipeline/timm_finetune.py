from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from .common import ensure_dir, preprocess_to_numpy, sample_mean_std, save_json, set_seed
from .data_utils import build_split_bundle
from .evaluation import export_classification_results


def require_torch_modules():
    try:
        import timm
        import torch
        from torch import nn
        from torch.optim import AdamW
        from torch.optim.lr_scheduler import CosineAnnealingLR
        from torch.utils.data import DataLoader, Dataset
    except ImportError as exc:
        raise ImportError("深度学习微调模块依赖 torch、torchvision、timm。请先在 Colab 中安装这些依赖。") from exc
    return timm, torch, nn, AdamW, CosineAnnealingLR, DataLoader, Dataset


def progress_iter(iterable, desc: str, total: int | None = None):
    try:
        from tqdm.auto import tqdm
    except ImportError:
        return iterable
    return tqdm(iterable, desc=desc, total=total, leave=False)


def build_torch_dataset(records, image_size: int, channels: int, mean: float, std: float, augment: bool):
    _, torch, _, _, _, _, Dataset = require_torch_modules()

    class TorchImageDataset(Dataset):
        def __init__(self, dataset_records):
            self.records = dataset_records

        def __len__(self):
            return len(self.records)

        def __getitem__(self, index):
            record = self.records[index]
            image = preprocess_to_numpy(record.path, image_size=image_size, channels=channels)
            image = image.astype(np.float32) / 255.0

            if channels == 1:
                image = image[None, :, :]
            else:
                image = np.transpose(image, (2, 0, 1))

            if augment:
                if np.random.rand() < 0.5:
                    image = np.flip(image, axis=2).copy()
                if np.random.rand() < 0.5:
                    image = np.flip(image, axis=1).copy()
                k = np.random.randint(0, 4)
                image = np.rot90(image, k=k, axes=(1, 2)).copy()

            image = (image - mean) / max(std, 1e-6)
            return torch.tensor(image, dtype=torch.float32), torch.tensor(record.label, dtype=torch.long), str(record.path)

    return TorchImageDataset(records)


def evaluate_model(model, data_loader, device, desc: str = "evaluate") -> dict:
    _, torch, _, _, _, _, _ = require_torch_modules()
    model.eval()
    all_true: list[int] = []
    all_pred: list[int] = []
    all_paths: list[str] = []

    with torch.no_grad():
        for images, labels, paths in progress_iter(data_loader, desc=desc, total=len(data_loader)):
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images)
            preds = torch.argmax(logits, dim=1)
            all_true.extend(labels.cpu().numpy().tolist())
            all_pred.extend(preds.cpu().numpy().tolist())
            all_paths.extend(list(paths))

    accuracy = float(np.mean(np.asarray(all_true) == np.asarray(all_pred)))
    macro_f1 = float(f1_score(all_true, all_pred, average="macro"))
    return {
        "y_true": all_true,
        "y_pred": all_pred,
        "paths": all_paths,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
    }


def build_class_weights(records, num_classes: int):
    _, torch, _, _, _, _, _ = require_torch_modules()
    labels = np.asarray([record.label for record in records], dtype=np.int64)
    counts = np.bincount(labels, minlength=num_classes).astype(np.float32)
    weights = counts.sum() / np.maximum(counts, 1.0)
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


def _load_checkpoint(checkpoint_path: Path):
    _, torch, _, _, _, _, _ = require_torch_modules()
    try:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
    return checkpoint


def _build_inference_model(checkpoint_path: Path):
    timm, torch, _, _, _, _, _ = require_torch_modules()
    checkpoint = _load_checkpoint(checkpoint_path)
    checkpoint_config = dict(checkpoint.get("config", {}))
    class_names = list(checkpoint["class_names"])
    model = timm.create_model(
        checkpoint_config["model_name"],
        pretrained=False,
        num_classes=len(class_names),
        in_chans=int(checkpoint_config.get("in_chans", 3)),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    return model, class_names, float(checkpoint["mean"]), float(checkpoint["std"]), checkpoint_config


def run_timm_finetune(config, task_name: str) -> dict:
    timm, torch, nn, AdamW, CosineAnnealingLR, DataLoader, _ = require_torch_modules()
    set_seed(config.seed)
    ensure_dir(config.output_dir)

    bundle = build_split_bundle(
        train_root=config.paths.train_root,
        manifest_csv=config.paths.manifest_csv,
        test_root=config.paths.test_root,
        test_manifest_csv=config.paths.test_manifest_csv,
    )

    if not bundle.train_records:
        raise ValueError(f"{task_name} 训练至少需要 train_records。")
    if not bundle.val_records:
        raise ValueError(f"{task_name} 训练需要验证集来选择最优模型。你当前很可能拿到的是未切分清单，请先生成 8:2 的 train/val manifest。")

    mean, std = sample_mean_std(bundle.train_records, image_size=config.image_size, sample_size=512)

    train_dataset = build_torch_dataset(
        bundle.train_records,
        image_size=config.image_size,
        channels=config.in_chans,
        mean=mean,
        std=std,
        augment=True,
    )
    val_dataset = build_torch_dataset(
        bundle.val_records,
        image_size=config.image_size,
        channels=config.in_chans,
        mean=mean,
        std=std,
        augment=False,
    )
    target_records = bundle.test_records if bundle.test_records else bundle.val_records
    test_dataset = build_torch_dataset(
        target_records,
        image_size=config.image_size,
        channels=config.in_chans,
        mean=mean,
        std=std,
        augment=False,
    )

    train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True, num_workers=config.num_workers)
    val_loader = DataLoader(val_dataset, batch_size=config.batch_size, shuffle=False, num_workers=config.num_workers)
    test_loader = DataLoader(test_dataset, batch_size=config.batch_size, shuffle=False, num_workers=config.num_workers)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = timm.create_model(
        config.model_name,
        pretrained=config.pretrained,
        num_classes=len(bundle.class_names),
        in_chans=config.in_chans,
    ).to(device)

    class_weights = None
    if config.use_weighted_ce:
        class_weights = build_class_weights(bundle.train_records, num_classes=len(bundle.class_names)).to(device)

    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=config.label_smoothing)
    optimizer = AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=max(config.epochs, 1))
    scaler = torch.cuda.amp.GradScaler(enabled=torch.cuda.is_available())

    best_state = None
    best_val_macro_f1 = -1.0
    best_epoch = -1
    patience_counter = 0
    history_rows: list[dict] = []

    for epoch in range(config.epochs):
        model.train()
        running_loss = 0.0
        train_true: list[int] = []
        train_pred: list[int] = []

        progress = progress_iter(
            train_loader,
            desc=f"{task_name} train {epoch + 1}/{config.epochs}",
            total=len(train_loader),
        )
        for images, labels, _ in progress:
            images = images.to(device)
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(device_type=device.type, enabled=torch.cuda.is_available()):
                logits = model(images)
                loss = criterion(logits, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += float(loss.item()) * images.size(0)
            preds = torch.argmax(logits.detach(), dim=1)
            train_true.extend(labels.cpu().numpy().tolist())
            train_pred.extend(preds.cpu().numpy().tolist())

            if hasattr(progress, "set_postfix"):
                progress.set_postfix(
                    loss=f"{float(loss.item()):.4f}",
                    lr=f"{optimizer.param_groups[0]['lr']:.2e}",
                )

        scheduler.step()
        train_loss = running_loss / max(len(bundle.train_records), 1)
        train_acc = float(np.mean(np.asarray(train_true) == np.asarray(train_pred)))
        train_macro_f1 = float(f1_score(train_true, train_pred, average="macro"))

        val_metrics = evaluate_model(model, val_loader, device=device, desc=f"{task_name} val {epoch + 1}/{config.epochs}")
        history_rows.append(
            {
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "train_accuracy": train_acc,
                "train_macro_f1": train_macro_f1,
                "val_accuracy": val_metrics["accuracy"],
                "val_macro_f1": val_metrics["macro_f1"],
            }
        )

        if val_metrics["macro_f1"] > best_val_macro_f1:
            best_val_macro_f1 = val_metrics["macro_f1"]
            best_epoch = epoch + 1
            best_state = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1

        print(
            f"{task_name} epoch {epoch + 1}: "
            f"train_loss={train_loss:.4f}, train_macro_f1={train_macro_f1:.4f}, "
            f"val_macro_f1={val_metrics['macro_f1']:.4f}"
        )

        if patience_counter >= config.early_stop_patience:
            print(f"{task_name} 提前停止，best_epoch={best_epoch}, best_val_macro_f1={best_val_macro_f1:.4f}")
            break

    if best_state is None:
        raise RuntimeError(f"{task_name} 训练未能保存有效的最优模型。")

    model.load_state_dict(best_state)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "class_names": bundle.class_names,
            "mean": mean,
            "std": std,
            "config": dict(config.__dict__),
        },
        config.output_dir / "best_model.pt",
    )

    history_df = pd.DataFrame(history_rows)
    history_df.to_csv(config.output_dir / "training_history.csv", index=False, encoding="utf-8-sig")

    target_metrics = evaluate_model(model, test_loader, device=device, desc=f"{task_name} final_test")
    summary = export_classification_results(
        y_true=target_metrics["y_true"],
        y_pred=target_metrics["y_pred"],
        sample_paths=target_metrics["paths"],
        class_names=bundle.class_names,
        output_dir=config.output_dir / "test_result",
        extra_summary={
            "stage": "test" if config.paths.test_root else "validation_as_test",
            "best_epoch": best_epoch,
            "best_val_macro_f1": best_val_macro_f1,
            "selection_metric": "macro_f1",
            "loss_name": "weighted_cross_entropy" if config.use_weighted_ce else "cross_entropy",
        },
    )

    save_json(
        config.output_dir / "run_summary.json",
        {
            "task_name": task_name,
            "config": {
                "train_root": str(config.paths.train_root),
                "manifest_csv": str(config.paths.manifest_csv) if config.paths.manifest_csv else "",
                "test_root": str(config.paths.test_root) if config.paths.test_root else "",
                "test_manifest_csv": str(config.paths.test_manifest_csv) if config.paths.test_manifest_csv else "",
                "output_dir": str(config.output_dir),
                "model_name": config.model_name,
                "image_size": config.image_size,
                "in_chans": config.in_chans,
                "pretrained": config.pretrained,
                "batch_size": config.batch_size,
                "epochs": config.epochs,
                "learning_rate": config.learning_rate,
                "weight_decay": config.weight_decay,
                "label_smoothing": config.label_smoothing,
                "seed": config.seed,
                "use_weighted_ce": config.use_weighted_ce,
                "selection_metric": "macro_f1",
            },
            "train_count": len(bundle.train_records),
            "val_count": len(bundle.val_records),
            "test_count": len(bundle.test_records),
            "class_names": bundle.class_names,
            "normalization": {"mean": mean, "std": std},
            "best_epoch": best_epoch,
            "best_val_macro_f1": best_val_macro_f1,
            "test_summary": summary,
        },
    )

    return {
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_val_macro_f1,
        "summary": summary,
        "history": history_df,
    }


def evaluate_saved_timm_model(
    paths,
    checkpoint_path: Path,
    output_dir: Path,
    batch_size: int = 32,
    num_workers: int = 2,
    seed: int = 42,
    task_name: str = "model",
) -> dict:
    _, torch, _, _, _, DataLoader, _ = require_torch_modules()
    set_seed(seed)
    ensure_dir(output_dir)

    bundle = build_split_bundle(
        train_root=paths.train_root,
        manifest_csv=paths.manifest_csv,
        test_root=paths.test_root,
        test_manifest_csv=paths.test_manifest_csv,
    )
    if not bundle.test_records:
        raise ValueError(f"{task_name} 独立测试评估需要 test_root。")

    model, saved_class_names, mean, std, checkpoint_config = _build_inference_model(checkpoint_path)
    if list(bundle.class_names) != list(saved_class_names):
        raise ValueError(
            f"{task_name} 的 checkpoint 类别顺序与当前训练集不一致："
            f"checkpoint={saved_class_names}, current={bundle.class_names}"
        )

    test_dataset = build_torch_dataset(
        bundle.test_records,
        image_size=int(checkpoint_config.get("image_size", 224)),
        channels=int(checkpoint_config.get("in_chans", 3)),
        mean=mean,
        std=std,
        augment=False,
    )
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    metrics = evaluate_model(model, test_loader, device=device, desc=f"{task_name} independent_test")

    summary = export_classification_results(
        y_true=metrics["y_true"],
        y_pred=metrics["y_pred"],
        sample_paths=metrics["paths"],
        class_names=bundle.class_names,
        output_dir=output_dir,
        extra_summary={
            "stage": "independent_test",
            "selection_metric": "macro_f1",
            "checkpoint_path": str(checkpoint_path.resolve()),
            "task_name": task_name,
        },
    )
    save_json(
        output_dir / "independent_test_summary.json",
        {
            "task_name": task_name,
            "checkpoint_path": str(checkpoint_path.resolve()),
            "class_names": bundle.class_names,
            "test_count": len(bundle.test_records),
            "summary": summary,
        },
    )
    return summary
