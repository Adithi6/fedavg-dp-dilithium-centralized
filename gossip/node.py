import logging
import time
from torch.utils.data import DataLoader
import numpy as np

from crypto import dilithium_utils
from client.fl_client import FederatedClient
from utils.weights import bytes_to_weight_arrays, apply_weight_arrays


class GossipNode:
    """
    GossipNode = FederatedClient + gossip inbox.

    Method 2:
        FedAvg + DP + Dilithium

    Features:
        - Client-level DP is applied inside FederatedClient.
        - Model update is signed using Dilithium.
        - Received updates are verified before aggregation.
        - Weighted FedAvg is used for aggregation.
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
        dp_config: dict = None,
        crypto_config: dict = None,
    ):
        self.client = FederatedClient(
            client_id=client_id,
            dataloader=dataloader,
            device=device,
            weight_dtype=weight_dtype,
            learning_rate=learning_rate,
            model_name=model_name,
            input_channels=input_channels,
            num_classes=num_classes,
            input_height=input_height,
            input_width=input_width,
            conv1_channels=conv1_channels,
            conv2_channels=conv2_channels,
            dp_config=dp_config,
            crypto_config=crypto_config,
        )

        self.client_id = client_id
        self.num_samples = len(dataloader.dataset)

        self.own_submission: dict | None = None
        self.inbox: dict[str, dict] = {}

        logging.info(
            f"[{self.client_id}] gossip node initialized | "
            f"approach=FedAvg+DP+Dilithium | "
            f"samples={self.num_samples} | "
            f"weight_dtype={weight_dtype} | "
            f"learning_rate={learning_rate} | "
            f"model={model_name}"
        )

    def local_train(self, global_weight_arrays: list | None, epochs: int = 1):
        """
        Train local model using latest global weights.
        """
        self.client.local_train(global_weight_arrays, epochs)

    def prepare_update(self) -> dict:
        """
        Prepare signed model update.

        FederatedClient.prepare_update() already performs:
            model weights -> bytes -> SHA-256 hash -> Dilithium signature
        """
        self.own_submission = self.client.prepare_update()

        # Add local sample count for weighted FedAvg
        self.own_submission["num_samples"] = self.num_samples

        # Reset inbox for current round
        self.inbox.clear()

        logging.info(
            f"[{self.client_id}] Dilithium signed update prepared and inbox reset | "
            f"num_samples={self.num_samples}"
        )

        return self.own_submission

    def receive_gossip(self, message: dict):
        """
        Receive signed gossip update from another client.
        Duplicate and invalid messages are ignored.
        """
        if "client_id" not in message:
            logging.warning(
                f"[{self.client_id}] invalid gossip ignored: missing client_id"
            )
            return

        if "update_bytes" not in message:
            logging.warning(
                f"[{self.client_id}] invalid gossip ignored: missing update_bytes"
            )
            return

        origin_id = message["client_id"]

        if origin_id == self.client_id:
            logging.warning(
                f"[{self.client_id}] ignored returned own gossip from {origin_id}"
            )
            return

        if origin_id in self.inbox:
            logging.warning(
                f"[{self.client_id}] duplicate gossip ignored from {origin_id}"
            )
            return

        self.inbox[origin_id] = message

        logging.info(
            f"[{self.client_id}] received signed gossip from {origin_id} | "
            f"inbox_size={len(self.inbox)}"
        )

    def get_all_submissions(self) -> list[dict]:
        """
        Return own submission plus all received submissions.
        """
        all_submissions = []

        if self.own_submission is not None:
            all_submissions.append(self.own_submission)

        all_submissions.extend(self.inbox.values())

        return all_submissions

    def clear_submissions(self):
        """
        Clear round-specific submissions.
        """
        self.own_submission = None
        self.inbox.clear()

        logging.info(f"[{self.client_id}] cleared round submissions")

    def _verify_submission(self, sub: dict) -> tuple[bool, float]:
        """
        Verify Dilithium signature for one submitted update.

        Signing flow used by client:
            update_bytes -> SHA-256 hash -> Dilithium signature

        Verification flow:
            received update_bytes -> recompute SHA-256 hash -> verify signature
        """
        required_fields = [
            "client_id",
            "update_bytes",
            "signature",
            "public_key",
            "crypto_scheme",
        ]

        for field in required_fields:
            if field not in sub:
                logging.warning(
                    f"[{self.client_id}] invalid submission ignored: missing {field}"
                )
                return False, 0.0

        origin_id = sub.get("client_id", "unknown")
        hash_algorithm = str(sub.get("hash_algorithm", "sha256"))

        try:
            # Recompute hash from received update bytes.
            # This must match the hash that was signed by the client.
            recomputed_hash = dilithium_utils.hash_message(
                sub["update_bytes"],
                hash_algorithm=hash_algorithm,
            )

            is_valid, verify_ms = dilithium_utils.verify(
                pk=sub["public_key"],
                message=recomputed_hash,
                signature=sub["signature"],
                scheme_name=sub["crypto_scheme"],
                use_hash=False,
                hash_algorithm=hash_algorithm,
            )

        except Exception as e:
            logging.error(
                f"[{self.client_id}] Dilithium verification error | "
                f"origin={origin_id} | error={e}"
            )
            return False, 0.0

        return bool(is_valid), float(verify_ms)

    def aggregate_local_updates(self, submissions: list[dict], template_model):
        """
        Verify signed updates and aggregate only valid ones using weighted FedAvg.

        Weighted FedAvg:
            w_global = sum_k (n_k / n_total) * w_k

        where:
            n_k = number of samples at client k
            w_k = model weights from client k
        """
        if not submissions:
            logging.warning(
                f"[{self.client_id}] no submissions available for aggregation"
            )
            return None

        logging.info(
            f"[{self.client_id}] verifying and aggregating "
            f"{len(submissions)} submission(s)"
        )

        start_time = time.time()

        total_verify_ms = 0.0
        valid_count = 0
        invalid_count = 0

        dtype_name = self.client.weight_dtype

        weight_sets = []
        sample_counts = []

        for sub in submissions:
            origin_id = sub.get("client_id", "unknown")

            is_valid, verify_ms = self._verify_submission(sub)
            total_verify_ms += verify_ms

            if not is_valid:
                invalid_count += 1
                logging.error(
                    f"[{self.client_id}] rejected invalid Dilithium signature | "
                    f"origin={origin_id}"
                )
                continue

            try:
                arrays = bytes_to_weight_arrays(
                    sub["update_bytes"],
                    template_model,
                    dtype_name=dtype_name,
                )
            except Exception as e:
                invalid_count += 1
                logging.error(
                    f"[{self.client_id}] failed to decode update | "
                    f"origin={origin_id} | error={e}"
                )
                continue

            valid_count += 1
            weight_sets.append(arrays)
            sample_counts.append(int(sub.get("num_samples", 1)))

            logging.info(
                f"[{self.client_id}] accepted signed update | "
                f"origin={origin_id} | "
                f"verify_time={verify_ms:.3f} ms | "
                f"num_samples={sub.get('num_samples', 1)}"
            )

        if not weight_sets:
            logging.warning(
                f"[{self.client_id}] no valid signed submissions to aggregate"
            )
            return None

        total_samples = sum(sample_counts)

        if total_samples <= 0:
            logging.warning(
                f"[{self.client_id}] invalid total sample count; using equal average"
            )
            sample_counts = [1 for _ in weight_sets]
            total_samples = len(weight_sets)

        averaged = []

        for layer_idx in range(len(weight_sets[0])):
            weighted_layer = np.zeros_like(weight_sets[0][layer_idx])

            for client_idx, weights in enumerate(weight_sets):
                weight_factor = sample_counts[client_idx] / total_samples
                weighted_layer += weight_factor * weights[layer_idx]

            averaged.append(weighted_layer)

        apply_weight_arrays(self.client.model, averaged)

        total_agg_ms = (time.time() - start_time) * 1000

        logging.info(
            f"[{self.client_id}] Dilithium verified weighted aggregation completed | "
            f"valid_updates={valid_count} | "
            f"invalid_updates={invalid_count} | "
            f"total_samples={total_samples} | "
            f"sample_counts={sample_counts} | "
            f"verify_time={total_verify_ms:.2f} ms | "
            f"total_agg_time={total_agg_ms:.2f} ms"
        )

        return averaged