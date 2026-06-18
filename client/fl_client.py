import logging
import time
import hashlib
from typing import Optional

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from model.cnn import LeNet
from crypto import dilithium_utils
from utils.weights import apply_weight_arrays, weights_to_bytes


def build_model(
    model_name: str,
    device: str,
    input_channels: int,
    num_classes: int,
    input_height: int,
    input_width: int,
    conv1_channels: int,
    conv2_channels: int,
) -> nn.Module:
    model_name = model_name.lower()

    if model_name == "lenet":
        return LeNet(
            input_channels=input_channels,
            num_classes=num_classes,
            input_height=input_height,
            input_width=input_width,
            conv1_channels=conv1_channels,
            conv2_channels=conv2_channels,
        ).to(device)

    raise ValueError(f"Unsupported model: {model_name}")


def hash_bytes(data: bytes, algorithm: str = "sha256") -> bytes:
    algorithm = algorithm.lower()

    if algorithm == "sha256":
        return hashlib.sha256(data).digest()

    if algorithm == "sha512":
        return hashlib.sha512(data).digest()

    raise ValueError(f"Unsupported hash algorithm: {algorithm}")


class FederatedClient:
    """
    Federated client for Method 2:

        FedAvg + DP + Dilithium

    Flow:
        local training
        -> client-level DP clipping + Gaussian noise
        -> model weights to bytes
        -> SHA-256 hash
        -> Dilithium signature
        -> signed payload
    """

    def __init__(
        self,
        client_id: str,
        dataloader: DataLoader,
        device: str,
        weight_dtype: str,
        learning_rate: float,
        model_name: str,
        input_channels: int,
        num_classes: int,
        input_height: int,
        input_width: int,
        conv1_channels: int,
        conv2_channels: int,
        dp_config: Optional[dict] = None,
        crypto_config: Optional[dict] = None,
    ):
        self.client_id = client_id
        self.dataloader = dataloader
        self.device = device
        self.weight_dtype = weight_dtype
        self.learning_rate = learning_rate
        self.model_name = model_name

        if dp_config is None:
            dp_config = {}

        if crypto_config is None:
            crypto_config = {}

        # ---------------- DP CONFIG ----------------
        self.dp_enabled = bool(dp_config.get("enabled", True))
        self.dp_clip_norm = float(dp_config.get("clip_norm", 0.5))

        self.epsilon = float(dp_config.get("epsilon", 0.9))
        self.delta = float(dp_config.get("delta", 1e-5))

        self.auto_noise = bool(dp_config.get("auto_noise", True))
        self.base_noise = float(dp_config.get("base_noise", 0.03))

        if self.auto_noise:
            self.dp_noise_std = self.base_noise / max(self.epsilon, 1e-8)
        else:
            self.dp_noise_std = float(dp_config.get("noise_std", 0.01))

        self.optimizer_name = str(dp_config.get("optimizer", "adam")).lower()

        # ---------------- DILITHIUM CONFIG ----------------
        self.crypto_scheme = str(crypto_config.get("scheme", "dilithium2")).lower()
        self.use_hash = bool(crypto_config.get("use_hash", True))
        self.hash_algorithm = str(
            crypto_config.get("hash_algorithm", "sha256")
        ).lower()

        # ---------------- MODEL ----------------
        self.model = build_model(
            model_name=self.model_name,
            device=self.device,
            input_channels=input_channels,
            num_classes=num_classes,
            input_height=input_height,
            input_width=input_width,
            conv1_channels=conv1_channels,
            conv2_channels=conv2_channels,
        )

        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = self._build_optimizer()

        # ---------------- DILITHIUM KEYS ----------------
        self.pk, self.sk, keygen_ms = dilithium_utils.keygen(self.crypto_scheme)

        logging.info(
            f"[{self.client_id}] initialized | "
            f"approach=FedAvg+DP+Dilithium | "
            f"model={self.model_name} | optimizer={self.optimizer_name} | "
            f"learning_rate={self.learning_rate} | weight_dtype={self.weight_dtype}"
        )

        logging.info(
            f"[{self.client_id}] DP settings | "
            f"enabled={self.dp_enabled} | "
            f"clip_norm={self.dp_clip_norm} | "
            f"epsilon={self.epsilon} | "
            f"delta={self.delta} | "
            f"auto_noise={self.auto_noise} | "
            f"base_noise={self.base_noise} | "
            f"calculated_noise_std={self.dp_noise_std:.4f}"
        )

        logging.info(
            f"[{self.client_id}] Dilithium keygen completed | "
            f"scheme={self.crypto_scheme} | "
            f"time={keygen_ms:.2f} ms | "
            f"pk_size={len(self.pk)} bytes | "
            f"sk_size={len(self.sk)} bytes | "
            f"use_hash={self.use_hash} | "
            f"hash_algorithm={self.hash_algorithm}"
        )

    def _build_optimizer(self):
        if self.optimizer_name == "adam":
            return optim.Adam(
                self.model.parameters(),
                lr=self.learning_rate,
            )

        if self.optimizer_name == "sgd":
            return optim.SGD(
                self.model.parameters(),
                lr=self.learning_rate,
                momentum=0.9,
                weight_decay=1e-4,
            )

        raise ValueError(f"Unsupported optimizer: {self.optimizer_name}")

    def _reset_optimizer(self):
        self.optimizer = self._build_optimizer()

    def _save_initial_trainable_state(self):
        return {
            name: param.detach().clone()
            for name, param in self.model.named_parameters()
            if param.requires_grad
        }

    def _apply_client_level_dp(self, initial_state: dict):
        total_norm_sq = 0.0

        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue

            delta = param.data - initial_state[name]
            total_norm_sq += torch.sum(delta ** 2).item()

        total_norm = total_norm_sq ** 0.5

        clip_factor = min(
            1.0,
            self.dp_clip_norm / (total_norm + 1e-12),
        )

        with torch.no_grad():
            for name, param in self.model.named_parameters():
                if not param.requires_grad:
                    continue

                delta = param.data - initial_state[name]
                clipped_delta = delta * clip_factor

                if self.dp_enabled and self.dp_noise_std > 0:
                    noise = torch.normal(
                        mean=0.0,
                        std=self.dp_noise_std,
                        size=clipped_delta.shape,
                        device=clipped_delta.device,
                        dtype=clipped_delta.dtype,
                    )
                else:
                    noise = torch.zeros_like(clipped_delta)

                param.data.copy_(initial_state[name] + clipped_delta + noise)

        return total_norm, clip_factor

    def _local_accuracy(self):
        self.model.eval()

        correct = 0
        total = 0

        with torch.no_grad():
            for x, y in self.dataloader:
                x = x.to(self.device)
                y = y.to(self.device)

                outputs = self.model(x)
                predictions = outputs.argmax(dim=1)

                correct += (predictions == y).sum().item()
                total += y.size(0)

        return correct / total if total > 0 else 0.0

    def local_train(self, global_weight_arrays=None, epochs: int = 1):
        start_time = time.time()

        if global_weight_arrays is not None:
            apply_weight_arrays(self.model, global_weight_arrays)

        if epochs == 0:
            logging.info(f"[{self.client_id}] skipped local training because epochs=0")
            return

        initial_state = self._save_initial_trainable_state()
        self._reset_optimizer()

        self.model.train()

        total_loss = 0.0
        total_batches = 0

        for epoch in range(epochs):
            for batch_idx, (x, y) in enumerate(self.dataloader):
                x = x.to(self.device)
                y = y.to(self.device)

                self.optimizer.zero_grad()

                logits = self.model(x)
                loss = self.criterion(logits, y)

                loss.backward()

                # Stability clipping, separate from DP update clipping.
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    max_norm=1.0,
                )

                self.optimizer.step()

                total_loss += loss.item()
                total_batches += 1

                if epoch == 0 and batch_idx == 0:
                    pred = torch.argmax(logits, dim=1)
                    logging.info(
                        f"[{self.client_id}] sample prediction check | "
                        f"pred={pred[0].item()} | actual={y[0].item()}"
                    )

        if self.dp_enabled:
            update_norm, clip_factor = self._apply_client_level_dp(initial_state)
        else:
            update_norm = 0.0
            clip_factor = 1.0

        local_acc = self._local_accuracy()

        exec_ms = (time.time() - start_time) * 1000
        avg_loss = total_loss / total_batches if total_batches > 0 else 0.0

        logging.info(
            f"[{self.client_id}] local train completed | "
            f"loss={avg_loss:.4f} | "
            f"local_acc={local_acc * 100:.2f}% | "
            f"dp_enabled={self.dp_enabled} | "
            f"update_norm={update_norm:.4f} | "
            f"clip_factor={clip_factor:.4f} | "
            f"epsilon={self.epsilon} | "
            f"noise_std={self.dp_noise_std:.4f} | "
            f"time={exec_ms:.2f}ms"
        )

    def _sign_message(self, message: bytes):
        result = dilithium_utils.sign(
            self.sk,
            message,
            self.crypto_scheme,
            use_hash=False,
            hash_algorithm=self.hash_algorithm,
        )

        if isinstance(result, tuple) and len(result) == 2:
            signature, sign_ms = result
            return signature, sign_ms

        if isinstance(result, tuple) and len(result) == 3:
            signature, sign_ms, _ = result
            return signature, sign_ms

        raise RuntimeError(
            "Unexpected return format from dilithium_utils.sign(). "
            "Expected 2 or 3 values."
        )

    def prepare_update(self) -> dict:
        start_time = time.time()

        update_bytes = weights_to_bytes(
            self.model,
            self.weight_dtype,
        )

        update_hash = hash_bytes(
            update_bytes,
            algorithm=self.hash_algorithm,
        )

        if self.use_hash:
            message_to_sign = update_hash
        else:
            message_to_sign = update_bytes

        signature, sign_ms = self._sign_message(message_to_sign)

        total_prep_ms = (time.time() - start_time) * 1000

        payload_size_kb = (
            len(self.client_id.encode("utf-8"))
            + len(update_bytes)
            + len(signature)
            + len(self.pk)
            + len(self.crypto_scheme.encode("utf-8"))
        ) / 1024.0

        payload = {
            "client_id": self.client_id,
            "update_bytes": update_bytes,

            # Dilithium authentication
            "signature": signature,
            "public_key": self.pk,
            "crypto_scheme": self.crypto_scheme,
            "use_hash": self.use_hash,
            "hash_algorithm": self.hash_algorithm,
            "update_hash": update_hash,

            # Timing
            "sign_ms": float(sign_ms),
            "total_prep_ms": float(total_prep_ms),
            "payload_size_kb": float(payload_size_kb),

            # DP metadata
            "dp_enabled": self.dp_enabled,
            "dp_clip_norm": self.dp_clip_norm,
            "dp_noise_std": self.dp_noise_std,
            "epsilon": self.epsilon,
            "delta": self.delta,
            "auto_noise": self.auto_noise,
            "base_noise": self.base_noise,
        }

        logging.info(
            f"[{self.client_id}] Dilithium signed update prepared | "
            f"scheme={self.crypto_scheme} | "
            f"use_hash={self.use_hash} | "
            f"hash_algorithm={self.hash_algorithm} | "
            f"epsilon={self.epsilon} | "
            f"noise_std={self.dp_noise_std:.4f} | "
            f"update_size={len(update_bytes) / 1024:.2f} KB | "
            f"signed_message_size={len(message_to_sign)} bytes | "
            f"signature_size={len(signature)} bytes | "
            f"pk_size={len(self.pk)} bytes | "
            f"sign_time={sign_ms:.3f} ms | "
            f"total_prep_time={total_prep_ms:.2f} ms | "
            f"payload_size={payload_size_kb:.2f} KB"
        )

        return payload