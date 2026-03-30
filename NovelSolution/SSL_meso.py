from __future__ import annotations

import argparse
import math
import random
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter

import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import BatchSampler, DataLoader
from torchvision import transforms

try:
    from torch.amp import GradScaler, autocast as torch_autocast

    def autocast_context(device_type: str, enabled: bool):
        return torch_autocast(device_type=device_type, enabled=enabled)

    def make_grad_scaler(enabled: bool):
        return GradScaler("cuda", enabled=enabled)

except ImportError:
    from torch.cuda.amp import GradScaler, autocast as cuda_autocast

    def autocast_context(device_type: str, enabled: bool):
        if device_type == "cuda":
            return cuda_autocast(enabled=enabled)
        return nullcontext()

    def make_grad_scaler(enabled: bool):
        return GradScaler(enabled=enabled)

if __package__ is None or __package__ == "":
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from NovelSolution.SSL_Dataset import MesoCoordWSISSLDataset, SimCLRTransform
from NovelSolution.models import SimCLR
from NovelSolution.pipeline_utils import build_train_h5_list, get_device, seed_everything, split_h5_files


def parse_args():
    parser = argparse.ArgumentParser(description="Fine-tune a ResNet50 with SimCLR on pathology patches")
    parser.add_argument("--data_h5_dir", type=str, required=True, help="Directory containing patch .h5 files or its parent")
    parser.add_argument("--wsi_dir", type=str, required=True, help="Directory containing original WSI slides")
    parser.add_argument("--split_csv", type=str, default=None, help="Optional pre-filter on slides before train/val split")
    parser.add_argument("--wsi_ext", type=str, default=".ndpi")
    parser.add_argument("--save_dir", type=str, default="NovelSolution/checkpoints")
    parser.add_argument("--run_name", type=str, default="simclr_resnet50_finetuned")
    parser.add_argument("--resume", type=str, default=None, help="Resume from a previously saved checkpoint")
    parser.add_argument("--backbone", type=str, default="resnet50", choices=["resnet18", "resnet50"])
    parser.add_argument("--backbone_init", type=str, default="imagenet", choices=["random", "imagenet"])
    parser.add_argument("--image_size", type=int, default=224)
    parser.add_argument("--projection_dim", type=int, default=128)
    parser.add_argument("--projection_hidden_dim", type=int, default=512)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--save_every", type=int, default=5)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--prefetch_factor", type=int, default=4)
    parser.add_argument("--val_fraction", type=float, default=0.1, help="Fraction of slides held out for validation")
    parser.add_argument("--log_interval", type=int, default=25, help="Print progress every N batches")
    parser.add_argument(
        "--max_train_patches_per_slide",
        type=int,
        default=2048,
        help="Cap sampled train patches per slide per epoch; 0 uses all patches",
    )
    parser.add_argument(
        "--max_val_patches_per_slide",
        type=int,
        default=1024,
        help="Cap sampled validation patches per slide; 0 uses all patches",
    )
    return parser.parse_args()


def nt_xent_loss(z_i: torch.Tensor, z_j: torch.Tensor, temperature: float) -> torch.Tensor:
    if z_i.shape != z_j.shape:
        raise ValueError(f"Mismatched shapes for contrastive pairs: {z_i.shape} vs {z_j.shape}")
    if z_i.shape[0] < 2:
        raise ValueError("Contrastive learning requires batch_size >= 2 after drop_last")

    batch_size = z_i.shape[0]
    z = torch.cat([z_i, z_j], dim=0)
    logits = torch.matmul(z, z.T) / temperature
    logits.fill_diagonal_(-torch.inf)

    positive_indices = torch.arange(2 * batch_size, device=z.device)
    positive_indices = (positive_indices + batch_size) % (2 * batch_size)
    return F.cross_entropy(logits, positive_indices)


def build_transforms(image_size: int):
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    blur_kernel = max(3, image_size // 10)
    if blur_kernel % 2 == 0:
        blur_kernel += 1
    return SimCLRTransform(
        transforms.Compose(
            [
                transforms.RandomResizedCrop(image_size, scale=(0.6, 1.0)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomVerticalFlip(),
                transforms.RandomApply([transforms.ColorJitter(0.4, 0.4, 0.2, 0.1)], p=0.8),
                transforms.RandomGrayscale(p=0.2),
                transforms.GaussianBlur(kernel_size=blur_kernel, sigma=(0.1, 2.0)),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ]
        )
    )


class SlideBatchSampler(BatchSampler):
    def __init__(
        self,
        dataset: MesoCoordWSISSLDataset,
        batch_size: int,
        shuffle: bool,
        drop_last: bool,
        seed: int,
        max_patches_per_slide: int = 0,
    ):
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.seed = seed
        self.max_patches_per_slide = max_patches_per_slide
        self.epoch = 0

    def set_epoch(self, epoch: int):
        self.epoch = epoch

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        slide_ranges = list(self.dataset.slide_ranges())
        slide_order = list(range(len(slide_ranges)))
        if self.shuffle:
            rng.shuffle(slide_order)

        for slide_idx in slide_order:
            start_idx, end_idx = slide_ranges[slide_idx]
            indices = list(range(start_idx, end_idx))
            if self.max_patches_per_slide > 0 and len(indices) > self.max_patches_per_slide:
                indices = rng.sample(indices, self.max_patches_per_slide)
            if self.shuffle:
                rng.shuffle(indices)

            for batch_start in range(0, len(indices), self.batch_size):
                batch = indices[batch_start:batch_start + self.batch_size]
                if len(batch) < self.batch_size and self.drop_last:
                    continue
                yield batch

    def __len__(self):
        total_batches = 0
        for start_idx, end_idx in self.dataset.slide_ranges():
            count = end_idx - start_idx
            if self.max_patches_per_slide > 0:
                count = min(count, self.max_patches_per_slide)
            if self.drop_last:
                total_batches += count // self.batch_size
            else:
                total_batches += math.ceil(count / self.batch_size)
        return total_batches

    def sampled_patches_per_epoch(self) -> int:
        total_patches = 0
        for start_idx, end_idx in self.dataset.slide_ranges():
            count = end_idx - start_idx
            if self.max_patches_per_slide > 0:
                count = min(count, self.max_patches_per_slide)
            if self.drop_last:
                count = (count // self.batch_size) * self.batch_size
            total_patches += count
        return total_patches


def build_loader(
    args,
    h5_files,
    shuffle: bool,
    drop_last: bool,
    max_patches_per_slide: int,
) -> tuple[MesoCoordWSISSLDataset, DataLoader]:
    dataset = MesoCoordWSISSLDataset(
        h5_paths=h5_files,
        wsi_root=args.wsi_dir,
        wsi_ext=args.wsi_ext,
        transform=build_transforms(args.image_size),
    )
    batch_sampler = SlideBatchSampler(
        dataset=dataset,
        batch_size=args.batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        seed=args.seed,
        max_patches_per_slide=max_patches_per_slide,
    )
    loader_kwargs = {
        "dataset": dataset,
        "batch_sampler": batch_sampler,
        "num_workers": args.num_workers,
        "persistent_workers": args.num_workers > 0,
    }
    if args.num_workers > 0:
        loader_kwargs["prefetch_factor"] = args.prefetch_factor
    if torch.cuda.is_available():
        loader_kwargs["pin_memory"] = True

    loader = DataLoader(**loader_kwargs)
    return dataset, loader


def save_checkpoint(save_dir: Path, run_name: str, state: dict, epoch: int, save_every: int):
    save_dir.mkdir(parents=True, exist_ok=True)
    latest_path = save_dir / f"{run_name}_latest.pt"
    torch.save(state, latest_path)
    encoder_artifact = {
        "encoder_state_dict": state["encoder_state_dict"],
        "backbone_name": state["backbone_name"],
        "backbone_init": state["backbone_init"],
        "feature_dim": state["feature_dim"],
        "epoch": state["epoch"],
        "train_loss": state["train_loss"],
        "val_loss": state["val_loss"],
    }
    torch.save(encoder_artifact, save_dir / f"{run_name}_latest_encoder.pt")
    if (epoch + 1) % save_every == 0:
        torch.save(state, save_dir / f"{run_name}_epoch_{epoch + 1:03d}.pt")


def format_seconds(seconds: float) -> str:
    total_seconds = max(0, int(seconds))
    hours, remainder = divmod(total_seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def run_epoch(
    loader,
    model,
    optimizer,
    scaler,
    device: torch.device,
    temperature: float,
    train: bool,
    epoch: int,
    total_epochs: int,
    log_interval: int,
) -> float:
    if loader is None:
        return math.nan

    if train:
        model.train()
    else:
        model.eval()

    running_loss = 0.0
    num_batches = 0
    total_batches = len(loader)
    epoch_wall_start = perf_counter()
    seen_images = 0

    for step, (img_i, img_j) in enumerate(loader, start=1):
        if img_i.shape[0] < 2:
            continue

        img_i = img_i.to(device, non_blocking=device.type == "cuda")
        img_j = img_j.to(device, non_blocking=device.type == "cuda")
        if device.type == "cuda":
            img_i = img_i.contiguous(memory_format=torch.channels_last)
            img_j = img_j.contiguous(memory_format=torch.channels_last)

        if train:
            optimizer.zero_grad(set_to_none=True)

        context = torch.enable_grad if train else torch.no_grad
        with context():
            with autocast_context(device_type=device.type, enabled=device.type == "cuda"):
                _, z_i = model(img_i)
                _, z_j = model(img_j)
                loss = nt_xent_loss(z_i, z_j, temperature=temperature)

        if train:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

        running_loss += loss.item()
        num_batches += 1
        seen_images += img_i.shape[0]

        if log_interval > 0 and (step % log_interval == 0 or step == total_batches):
            elapsed = perf_counter() - epoch_wall_start
            avg_loss = running_loss / max(1, num_batches)
            img_per_sec = seen_images / max(elapsed, 1e-6)
            remaining_batches = total_batches - step
            avg_batch_time = elapsed / max(1, step)
            eta_seconds = remaining_batches * avg_batch_time
            phase = "train" if train else "val"
            print(
                f"[{phase}] epoch {epoch + 1:03d}/{total_epochs:03d} "
                f"step {step:05d}/{total_batches:05d} "
                f"loss={loss.item():.4f} avg={avg_loss:.4f} "
                f"img/s={img_per_sec:.1f} eta={format_seconds(eta_seconds)}"
            )

    if num_batches == 0:
        return math.nan
    return running_loss / num_batches


def main():
    args = parse_args()
    seed_everything(args.seed)
    device = get_device()

    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    h5_files = build_train_h5_list(args.data_h5_dir, args.split_csv)
    train_h5_files, val_h5_files = split_h5_files(h5_files, val_fraction=args.val_fraction, seed=args.seed)
    train_dataset, train_loader = build_loader(
        args,
        train_h5_files,
        shuffle=True,
        drop_last=True,
        max_patches_per_slide=args.max_train_patches_per_slide,
    )
    val_dataset = None
    val_loader = None
    if val_h5_files:
        val_dataset, val_loader = build_loader(
            args,
            val_h5_files,
            shuffle=False,
            drop_last=False,
            max_patches_per_slide=args.max_val_patches_per_slide,
        )

    model = SimCLR(
        backbone_name=args.backbone,
        projection_dim=args.projection_dim,
        hidden_dim=args.projection_hidden_dim,
        weights=args.backbone_init,
    ).to(device)
    if device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = make_grad_scaler(enabled=device.type == "cuda")

    start_epoch = 0
    loss_history = []
    best_loss = math.inf

    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device)
        if "model_state_dict" not in checkpoint:
            raise ValueError(f"{args.resume} is not a full training checkpoint")
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if "scheduler_state_dict" in checkpoint:
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        if "scaler_state_dict" in checkpoint and device.type == "cuda":
            scaler.load_state_dict(checkpoint["scaler_state_dict"])
        start_epoch = checkpoint.get("epoch", -1) + 1
        loss_history = checkpoint.get("loss_history", [])
        best_loss = checkpoint.get("best_loss", best_loss)

    print(
        f"Training on {device} with {len(train_h5_files)} train slides / "
        f"{len(val_h5_files)} val slides"
    )
    print(f"Train patches available: {len(train_dataset):,}")
    print(f"Train patches sampled/epoch: {train_loader.batch_sampler.sampled_patches_per_epoch():,}")
    if val_dataset is not None:
        print(f"Val patches available: {len(val_dataset):,}")
        print(f"Val patches sampled/epoch: {val_loader.batch_sampler.sampled_patches_per_epoch():,}")
    print(f"Train batches/epoch: {len(train_loader):,}")
    if val_loader is not None:
        print(f"Val batches/epoch: {len(val_loader):,}")
    print(f"Checkpoint directory: {Path(args.save_dir).resolve()}")

    for epoch in range(start_epoch, args.epochs):
        epoch_start = perf_counter()
        if hasattr(train_loader.batch_sampler, "set_epoch"):
            train_loader.batch_sampler.set_epoch(epoch)
        if val_loader is not None and hasattr(val_loader.batch_sampler, "set_epoch"):
            val_loader.batch_sampler.set_epoch(epoch)

        train_loss = run_epoch(
            loader=train_loader,
            model=model,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            temperature=args.temperature,
            train=True,
            epoch=epoch,
            total_epochs=args.epochs,
            log_interval=args.log_interval,
        )
        val_loss = run_epoch(
            loader=val_loader,
            model=model,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            temperature=args.temperature,
            train=False,
            epoch=epoch,
            total_epochs=args.epochs,
            log_interval=max(1, args.log_interval * 2),
        )
        scheduler.step()
        epoch_record = {"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss}
        loss_history.append(epoch_record)
        elapsed = perf_counter() - epoch_start

        monitored_loss = val_loss if not math.isnan(val_loss) else train_loss
        previous_best = best_loss
        best_loss = min(best_loss, monitored_loss)

        checkpoint = {
            "epoch": epoch,
            "args": vars(args),
            "model_state_dict": model.state_dict(),
            "encoder_state_dict": model.encoder.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict() if device.type == "cuda" else None,
            "loss_history": loss_history,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "best_loss": best_loss,
            "backbone_name": args.backbone,
            "backbone_init": args.backbone_init,
            "feature_dim": model.encoder.feature_dim,
        }
        save_checkpoint(Path(args.save_dir), args.run_name, checkpoint, epoch, args.save_every)
        if monitored_loss <= previous_best:
            best_path = Path(args.save_dir) / f"{args.run_name}_best.pt"
            torch.save(checkpoint, best_path)
            torch.save(
                {
                    "encoder_state_dict": model.encoder.state_dict(),
                    "backbone_name": args.backbone,
                    "backbone_init": args.backbone_init,
                    "feature_dim": model.encoder.feature_dim,
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                },
                Path(args.save_dir) / f"{args.run_name}_best_encoder.pt",
            )

        print(
            f"Epoch {epoch + 1:03d}/{args.epochs:03d} "
            f"train={train_loss:.4f} val={val_loss:.4f} "
            f"lr={scheduler.get_last_lr()[0]:.2e} time={elapsed:.1f}s"
        )


if __name__ == "__main__":
    main()
