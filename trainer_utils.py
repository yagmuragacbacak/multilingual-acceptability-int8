# XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX
# ! This is the file for the trainer object that would be used for
# !     training the given model using the given optimizer and loss
# !     function.
# !
# !     You need to implement the train_loop and eval_loop functions.
# !     You can also use additional packages in this file.
# !     If necessary, you can also add another functions as required.
# !
# ! Make sure that the final implementation is compatible with the
# !     other classes.
# XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX

import copy
from typing import Dict, Optional

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader
from transformers import get_cosine_schedule_with_warmup
import wandb


class Trainer:
    def __init__(self, model, optimizer, loss_fn, project_name, device, **kwargs):
        self.model = model
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.project_name = project_name
        self.device = device

        # Optional fine-tuning controls
        self.scheduler = None
        self.warmup_ratio: float = 0.1
        self.grad_clip: float = 1.0
        self.patience: int = 3
        self.use_amp: bool = str(device).startswith("cuda") and torch.cuda.is_available()
        self.run_name: Optional[str] = None
        self.config: Optional[Dict] = None
        self.wandb_mode: Optional[str] = None
        self.verbose: bool = True
        self.max_train_batches: Optional[int] = None
        self.max_eval_batches: Optional[int] = None
        self.calibrate_threshold: bool = True

        self.__dict__.update(kwargs)
        # Ensure AMP is only active when CUDA is actually available AND requested
        self.use_amp = bool(self.use_amp) and str(self.device).startswith("cuda") and torch.cuda.is_available()
        self.model = self.model.to(self.device)
        self._step_per_batch: bool = False

        if self.use_amp:
            try:
                self.scaler = torch.amp.GradScaler("cuda", enabled=True)
            except (AttributeError, TypeError):
                self.scaler = torch.cuda.amp.GradScaler(enabled=True)
        else:
            self.scaler = None

    def _current_lr(self) -> float:
        return float(self.optimizer.param_groups[0]["lr"])

    def calibrate_classifier_bias(self, validation_data: DataLoader) -> Dict:
        """Calibrate classifier.bias[1] by a small scalar shift to maximize Macro F1.

        Baked directly into `self.model.classifier.bias` so untouched `run_test.py`
        automatically benefits with zero inference-side changes.
        """
        self.model.eval()
        batch_logits = []
        batch_targets = []

        with torch.no_grad():
            for batch_idx, (X, y) in enumerate(validation_data):
                if self.max_eval_batches is not None and batch_idx >= self.max_eval_batches:
                    break
                X = X.to(self.device)
                logits = self.model(X).float().cpu().numpy()
                targets = y.argmax(dim=1).long().cpu().numpy()
                batch_logits.append(logits)
                batch_targets.append(targets)

        if not batch_logits:
            return {"applied_delta": 0.0}

        all_logits = np.concatenate(batch_logits, axis=0)
        all_targets = np.concatenate(batch_targets, axis=0)

        def score_delta(delta: float):
            b_sum = 0.0
            for lg, tg in zip(batch_logits, batch_targets):
                adj = lg.copy()
                adj[:, 1] += delta
                b_sum += f1_score(tg, np.argmax(adj, axis=1), average="macro")
            b_f1 = b_sum / len(batch_logits)

            adj_all = all_logits.copy()
            adj_all[:, 1] += delta
            preds_all = np.argmax(adj_all, axis=1)
            g_f1 = float(f1_score(all_targets, preds_all, average="macro"))
            acc = float(accuracy_score(all_targets, preds_all))
            return b_f1, g_f1, acc

        base_bf1, base_gf1, base_acc = score_delta(0.0)
        best_delta = 0.0
        best_bf1, best_gf1, best_acc = base_bf1, base_gf1, base_acc

        for delta in np.linspace(-0.50, 0.50, 101):
            bf1, gf1, acc = score_delta(float(delta))
            # Require meaningful improvement on global Macro F1 AND batch Macro F1
            if (gf1 > best_gf1 + 1e-4 and bf1 >= best_bf1 - 5e-4) or (
                bf1 > best_bf1 + 0.002 and gf1 >= base_gf1
            ):
                best_delta = float(delta)
                best_bf1, best_gf1, best_acc = bf1, gf1, acc

        if abs(best_delta) > 1e-6 and (best_bf1 > base_bf1 + 0.001 or best_gf1 > base_gf1 + 0.001):
            with torch.no_grad():
                self.model.classifier.bias.data[1] += best_delta
            if self.verbose:
                print(
                    f"[Bias Calibration] delta={best_delta:+.3f} | "
                    f"val_f1: {base_gf1:.4f} -> {best_gf1:.4f} | "
                    f"val_batch_f1: {base_bf1:.4f} -> {best_bf1:.4f}",
                    flush=True,
                )
            return {
                "applied_delta": best_delta,
                "cal_val_f1_macro": best_gf1,
                "cal_val_f1_batch_macro": best_bf1,
                "cal_val_accuracy": best_acc,
            }

        return {
            "applied_delta": 0.0,
            "cal_val_f1_macro": base_gf1,
            "cal_val_f1_batch_macro": base_bf1,
            "cal_val_accuracy": base_acc,
        }

    def train(
        self,
        training_data: DataLoader,
        validation_data: DataLoader,
        epochs: int,
    ) -> Dict:
        if self.scheduler is None:
            steps_per_epoch = (
                min(len(training_data), self.max_train_batches)
                if self.max_train_batches
                else len(training_data)
            )
            total_steps = max(steps_per_epoch * epochs, 1)
            warmup_steps = int(self.warmup_ratio * total_steps)
            self.scheduler = get_cosine_schedule_with_warmup(
                self.optimizer,
                num_warmup_steps=warmup_steps,
                num_training_steps=total_steps,
            )
            self._step_per_batch = True
        else:
            self._step_per_batch = not isinstance(
                self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau
            )

        wandb_kwargs = {
            "project": self.project_name,
            "name": self.run_name,
            "config": self.config,
            "reinit": "finish_previous",
        }
        if self.wandb_mode is not None:
            wandb_kwargs["mode"] = self.wandb_mode

        best_key = (-1.0, -1.0)  # (val_f1_batch_macro, val_f1_macro)
        best_state_dict = None
        best_eval_result = None
        best_epoch = -1
        epochs_without_improvement = 0

        with wandb.init(**wandb_kwargs) as run:
            for epoch in range(epochs):
                train_result = self.train_loop(training_data)
                eval_result = self.eval_loop(validation_data)

                self.log_wandb(run, epoch, train_result, eval_result)

                if (
                    self.scheduler is not None
                    and isinstance(
                        self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau
                    )
                ):
                    self.scheduler.step(eval_result["val_f1_batch_macro"])

                current_key = (
                    eval_result["val_f1_batch_macro"],
                    eval_result["val_f1_macro"],
                )
                if current_key > best_key:
                    best_key = current_key
                    best_epoch = epoch + 1
                    best_eval_result = dict(eval_result)
                    best_state_dict = copy.deepcopy(self.model.state_dict())
                    epochs_without_improvement = 0
                    marker = " *"
                else:
                    epochs_without_improvement += 1
                    marker = ""

                if self.verbose:
                    print(
                        f"Epoch {epoch + 1:02d}/{epochs:02d} | "
                        f"tr_loss={train_result['loss']:.4f} tr_f1={train_result['f1_macro']:.4f} | "
                        f"val_loss={eval_result['val_loss']:.4f} "
                        f"val_f1={eval_result['val_f1_macro']:.4f} "
                        f"val_batch_f1={eval_result['val_f1_batch_macro']:.4f} "
                        f"val_acc={eval_result['val_accuracy']:.4f} "
                        f"lr={self._current_lr():.2e}{marker}",
                        flush=True,
                    )

                if self.patience and epochs_without_improvement >= self.patience:
                    if self.verbose:
                        print(
                            f"Early stopping triggered at epoch {epoch + 1} "
                            f"(best epoch {best_epoch}, best val_batch_f1={best_key[0]:.4f}).",
                            flush=True,
                        )
                    break

            if best_state_dict is not None:
                self.model.load_state_dict(best_state_dict)

            cal_info = {"applied_delta": 0.0}
            if self.calibrate_threshold and best_eval_result is not None:
                cal_info = self.calibrate_classifier_bias(validation_data)
                if abs(cal_info.get("applied_delta", 0.0)) > 1e-6:
                    best_eval_result["val_f1_macro"] = cal_info["cal_val_f1_macro"]
                    best_eval_result["val_f1_batch_macro"] = cal_info["cal_val_f1_batch_macro"]
                    best_eval_result["val_accuracy"] = cal_info["cal_val_accuracy"]

            if run is not None and best_eval_result is not None:
                run.summary["best_epoch"] = best_epoch
                run.summary["best_val_f1_macro"] = best_eval_result["val_f1_macro"]
                run.summary["best_val_f1_batch_macro"] = best_eval_result["val_f1_batch_macro"]
                run.summary["best_val_accuracy"] = best_eval_result["val_accuracy"]
                run.summary["best_val_loss"] = best_eval_result["val_loss"]
                run.summary["bias_delta"] = cal_info.get("applied_delta", 0.0)

        return {
            "best_epoch": best_epoch,
            "best_val_f1_macro": best_eval_result["val_f1_macro"] if best_eval_result else 0.0,
            "best_val_f1_batch_macro": best_eval_result["val_f1_batch_macro"] if best_eval_result else 0.0,
            "best_val_accuracy": best_eval_result["val_accuracy"] if best_eval_result else 0.0,
            "best_val_loss": best_eval_result["val_loss"] if best_eval_result else float("inf"),
            "best_val_f1_class_0": best_eval_result["val_f1_class_0"] if best_eval_result else 0.0,
            "best_val_f1_class_1": best_eval_result["val_f1_class_1"] if best_eval_result else 0.0,
            "bias_delta": cal_info.get("applied_delta", 0.0),
        }

    ######################################################################################
    # ! Update Trainer functions (train_loop, eval_loop and log_wandb)
    ######################################################################################
    def train_loop(self, data: DataLoader) -> Dict:
        self.model.train()
        total_loss = 0.0
        total_samples = 0
        all_preds = []
        all_targets = []

        for batch_idx, (X, y) in enumerate(data):
            if self.max_train_batches is not None and batch_idx >= self.max_train_batches:
                break

            X = X.to(self.device)
            y_true = y.argmax(dim=1).long().to(self.device)

            self.optimizer.zero_grad(set_to_none=True)

            if self.use_amp and self.scaler is not None:
                with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                    logits = self.model(X)
                    loss = self.loss_fn(logits, y_true)
                self.scaler.scale(loss).backward()
                if self.grad_clip and self.grad_clip > 0:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), max_norm=self.grad_clip
                    )
                scale_before = self.scaler.get_scale()
                self.scaler.step(self.optimizer)
                self.scaler.update()
                if (
                    self._step_per_batch
                    and self.scheduler is not None
                    and self.scaler.get_scale() >= scale_before
                ):
                    self.scheduler.step()
            else:
                logits = self.model(X)
                loss = self.loss_fn(logits, y_true)
                loss.backward()
                if self.grad_clip and self.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), max_norm=self.grad_clip
                    )
                self.optimizer.step()
                if self._step_per_batch and self.scheduler is not None:
                    self.scheduler.step()

            batch_size = X.size(0)
            total_loss += loss.item() * batch_size
            total_samples += batch_size

            all_preds.append(logits.argmax(dim=1).detach().cpu().numpy())
            all_targets.append(y_true.detach().cpu().numpy())

        y_pred = np.concatenate(all_preds)
        y_gold = np.concatenate(all_targets)

        return {
            "loss": total_loss / max(total_samples, 1),
            "f1_macro": float(f1_score(y_gold, y_pred, average="macro")),
            "accuracy": float(accuracy_score(y_gold, y_pred)),
        }

    def eval_loop(self, data: DataLoader) -> Dict:
        self.model.eval()
        total_loss = 0.0
        total_samples = 0
        batch_f1_sum = 0.0
        num_batches = 0
        all_preds = []
        all_targets = []

        with torch.no_grad():
            for batch_idx, (X, y) in enumerate(data):
                if self.max_eval_batches is not None and batch_idx >= self.max_eval_batches:
                    break

                X = X.to(self.device)
                y_true = y.argmax(dim=1).long().to(self.device)

                if self.use_amp:
                    with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                        logits = self.model(X)
                        loss = self.loss_fn(logits, y_true)
                else:
                    logits = self.model(X)
                    loss = self.loss_fn(logits, y_true)

                batch_size = X.size(0)
                total_loss += loss.item() * batch_size
                total_samples += batch_size

                preds_np = logits.argmax(dim=1).cpu().numpy()
                targets_np = y_true.cpu().numpy()

                # Exact batch-averaged Macro F1 formula used in run_test.py
                batch_f1_sum += f1_score(targets_np, preds_np, average="macro")
                num_batches += 1

                all_preds.append(preds_np)
                all_targets.append(targets_np)

        y_pred = np.concatenate(all_preds)
        y_gold = np.concatenate(all_targets)
        per_class_f1 = f1_score(y_gold, y_pred, average=None, labels=[0, 1], zero_division=0)

        return {
            "val_loss": total_loss / max(total_samples, 1),
            "val_f1_macro": float(f1_score(y_gold, y_pred, average="macro")),
            "val_f1_batch_macro": float(batch_f1_sum / max(num_batches, 1)),
            "val_accuracy": float(accuracy_score(y_gold, y_pred)),
            "val_f1_class_0": float(per_class_f1[0]),
            "val_f1_class_1": float(per_class_f1[1]),
        }

    def log_wandb(self, run, epoch: int, training_result: Dict, eval_result: Dict):
        if run is None:
            return
        run.log(
            {
                "epoch": epoch + 1,
                "train/loss": training_result["loss"],
                "train/f1_macro": training_result["f1_macro"],
                "train/accuracy": training_result["accuracy"],
                "val/loss": eval_result["val_loss"],
                "val/f1_macro": eval_result["val_f1_macro"],
                "val/f1_batch_macro": eval_result["val_f1_batch_macro"],
                "val/accuracy": eval_result["val_accuracy"],
                "val/f1_class_0": eval_result["val_f1_class_0"],
                "val/f1_class_1": eval_result["val_f1_class_1"],
                "lr": self._current_lr(),
            },
            step=epoch + 1,
        )
