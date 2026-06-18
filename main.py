import logging
import yaml
import time
import random
import numpy as np

import torch

from data.loader import make_client_loaders
from client.fl_client import FederatedClient
from crypto import dilithium_utils
from utils.weights import model_to_weight_arrays, apply_weight_arrays, bytes_to_weight_arrays


# -------------------------------------------------------------------
# Config and Logging
# -------------------------------------------------------------------

def load_config(path: str = "config.yaml") -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def setup_logging(config: dict):
    log_file = config["logging"].get("log_file", "experiment.log")
    log_level = config["logging"].get("log_level", "INFO").upper()

    for handler in logging.root.handlers[:]:
        logging.root.removeHandler(handler)

    logging.basicConfig(
        level=getattr(logging, log_level, logging.INFO),
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.FileHandler(log_file, mode="w", encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )

def set_reproducibility(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    logging.info(f"Random seed set to {seed}")

def get_effective_noise_std(config: dict) -> float:
    dp = config.get("dp", {})
    epsilon = float(dp.get("epsilon", 0.9))
    auto_noise = str(dp.get("auto_noise", True)).lower() in ["true", "1", "yes"]
    base_noise = float(dp.get("base_noise", 0.03))
    manual_noise = float(dp.get("noise_std", 0.01))

    if auto_noise:
        return base_noise / max(epsilon, 1e-8)
    return manual_noise

def log_experiment_summary(config: dict):
    experiment = config["experiment"]
    model = config["model"]
    data = config["data"]
    dp = config.get("dp", {})
    training = config["training"]
    crypto = config.get("crypto", {})
    security = config.get("security", {})

    effective_noise = get_effective_noise_std(config)

    logging.info("-" * 90)
    logging.info("Experiment Configuration Summary")
    logging.info("-" * 90)
    logging.info("Approach: Centralized FedAvg + DP + Dilithium")

    logging.info(
        f"FL: clients={experiment['n_clients']} | "
        f"rounds={experiment['n_rounds']} | "
        f"local_epochs={experiment['local_epochs']}"
    )

    logging.info(
        f"Model: {model['name']} | "
        f"conv1={model['conv1_channels']} | "
        f"conv2={model['conv2_channels']} | "
        f"classes={model['num_classes']}"
    )

    logging.info(
        f"Training: optimizer={training.get('optimizer', 'adam')} | "
        f"learning_rate={training['learning_rate']}"
    )

    logging.info(
        f"Data: dataset={data['dataset_name']} | "
        f"batch_size={data['batch_size']} | "
        f"test_batch_size={data['test_batch_size']} | "
        f"alpha={data['alpha']} | "
        f"seed={data['seed']}"
    )

    logging.info(
        f"DP: enabled={dp.get('enabled', True)} | "
        f"clip_norm={dp.get('clip_norm', 0.5)} | "
        f"epsilon={dp.get('epsilon', 0.9)} | "
        f"delta={dp.get('delta', 1e-5)} | "
        f"auto_noise={dp.get('auto_noise', True)} | "
        f"base_noise={dp.get('base_noise', 0.03)} | "
        f"effective_noise_std={effective_noise:.4f}"
    )

    logging.info(
        f"Dilithium: scheme={crypto.get('scheme', 'dilithium2')} | "
        f"use_hash={security.get('use_hash', True)} | "
        f"hash_algorithm={security.get('hash_algorithm', 'sha256')}"
    )
    logging.info("-" * 90)


# -------------------------------------------------------------------
# Server Helpers
# -------------------------------------------------------------------

def evaluate_model(model, test_loader, device: str) -> float:
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for x, y in test_loader:
            x = x.to(device)
            y = y.to(device)
            logits = model(x)
            pred = torch.argmax(logits, dim=1)
            correct += (pred == y).sum().item()
            total += y.size(0)
    return correct / total if total > 0 else 0.0

def broadcast_global_weights(clients, global_weights):
    for client in clients:
        client.local_train(global_weights, epochs=0)
    logging.info("[SERVER] Global weights broadcasted to all clients")

def verify_submission(sub: dict) -> tuple[bool, float]:
    required_fields = [
        "client_id", "update_bytes", "signature", "public_key", "crypto_scheme"
    ]
    for field in required_fields:
        if field not in sub:
            logging.warning(f"[SERVER] Invalid submission ignored: missing {field}")
            return False, 0.0

    origin_id = sub.get("client_id", "unknown")
    hash_algorithm = str(sub.get("hash_algorithm", "sha256"))

    try:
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
        logging.error(f"[SERVER] Dilithium verification error | origin={origin_id} | error={e}")
        return False, 0.0

    return bool(is_valid), float(verify_ms)

def server_aggregate(submissions, template_model, weight_dtype):
    if not submissions:
        logging.warning("[SERVER] No submissions available for aggregation")
        return None

    logging.info(f"[SERVER] Verifying and aggregating {len(submissions)} submission(s)")

    start_time = time.time()
    total_verify_ms = 0.0
    valid_count = 0
    invalid_count = 0

    weight_sets = []
    sample_counts = []

    for sub in submissions:
        origin_id = sub.get("client_id", "unknown")

        is_valid, verify_ms = verify_submission(sub)
        total_verify_ms += verify_ms

        if not is_valid:
            invalid_count += 1
            logging.error(f"[SERVER] {origin_id} signature: REJECTED | verify_time={verify_ms:.3f} ms")
            continue

        try:
            arrays = bytes_to_weight_arrays(
                sub["update_bytes"],
                template_model,
                dtype_name=weight_dtype,
            )
        except Exception as e:
            invalid_count += 1
            logging.error(f"[SERVER] Failed to decode update from {origin_id} | error={e}")
            continue

        valid_count += 1
        weight_sets.append(arrays)
        sample_counts.append(sub.get("num_samples", 1))

        logging.info(f"[SERVER] {origin_id} signature: VALID | verify_time={verify_ms:.3f} ms")

    if not weight_sets:
        logging.warning("[SERVER] No valid signed submissions to aggregate")
        return None

    total_samples = sum(sample_counts)
    if total_samples <= 0:
        sample_counts = [1 for _ in weight_sets]
        total_samples = len(weight_sets)

    averaged = []
    for layer_idx in range(len(weight_sets[0])):
        weighted_layer = np.zeros_like(weight_sets[0][layer_idx])
        for client_idx, weights in enumerate(weight_sets):
            weight_factor = sample_counts[client_idx] / total_samples
            weighted_layer += weight_factor * weights[layer_idx]
        averaged.append(weighted_layer)

    total_agg_ms = (time.time() - start_time) * 1000

    logging.info(f"[SERVER] Verified updates: {valid_count}/{len(submissions)} | Rejected: {invalid_count}")
    logging.info(f"[SERVER] Performing weighted FedAvg aggregation over {valid_count} verified updates")
    logging.info(
        f"[SERVER] FedAvg aggregation completed | "
        f"total_samples={total_samples} | "
        f"verify_time={total_verify_ms:.2f} ms | "
        f"total_agg_time={total_agg_ms:.2f} ms"
    )

    return averaged


# -------------------------------------------------------------------
# Main
# -------------------------------------------------------------------

def main():
    config = load_config("config.yaml")
    setup_logging(config)

    data_config = config["data"]
    seed = int(data_config.get("seed", 42))

    set_reproducibility(seed)
    log_experiment_summary(config)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    logging.info(f"Using device: {device}")

    experiment_config = config["experiment"]
    training_config = config["training"]
    model_config = config["model"]
    weights_config = config["weights"]
    dp_config = dict(config.get("dp", {}))
    crypto_section = config.get("crypto", {})
    security_section = config.get("security", {})

    n_clients = int(experiment_config["n_clients"])
    n_rounds = int(experiment_config["n_rounds"])
    local_epochs = int(experiment_config["local_epochs"])
    learning_rate = float(training_config["learning_rate"])
    effective_noise = get_effective_noise_std(config)

    dp_config["optimizer"] = training_config.get("optimizer", "adam")

    crypto_config = {
        "scheme": crypto_section.get("scheme", "dilithium2"),
        "use_hash": security_section.get("use_hash", True),
        "hash_algorithm": security_section.get("hash_algorithm", "sha256"),
    }

    client_loaders, test_loader = make_client_loaders(
        n_clients=n_clients,
        batch_size=int(data_config["batch_size"]),
        alpha=float(data_config["alpha"]),
        dataset_name=data_config["dataset_name"],
        partition_by=data_config["partition_by"],
        min_partition_size=int(data_config["min_partition_size"]),
        self_balancing=bool(data_config["self_balancing"]),
        seed=seed,
        test_batch_size=int(data_config["test_batch_size"]),
        normalize_mean=data_config["normalize_mean"],
        normalize_std=data_config["normalize_std"],
    )

    clients = []
    for i in range(n_clients):
        client = FederatedClient(
            client_id=f"client_{i}",
            dataloader=client_loaders[i],
            device=device,
            weight_dtype=weights_config["dtype"],
            learning_rate=learning_rate,
            model_name=model_config["name"],
            input_channels=int(model_config["input_channels"]),
            num_classes=int(model_config["num_classes"]),
            input_height=int(model_config["input_height"]),
            input_width=int(model_config["input_width"]),
            conv1_channels=int(model_config["conv1_channels"]),
            conv2_channels=int(model_config["conv2_channels"]),
            dp_config=dp_config,
            crypto_config=crypto_config,
        )
        clients.append(client)

    logging.info(f"Created {len(clients)} Dilithium-enabled centralized FL clients")

    # Initial global model
    global_model_template = clients[0].model
    init_weights = model_to_weight_arrays(global_model_template)
    broadcast_global_weights(clients, init_weights)
    
    initial_accuracy = evaluate_model(global_model_template, test_loader, device)
    logging.info(f"Initial global test accuracy before training: {initial_accuracy * 100:.2f}%")

    experiment_start_time = time.time()
    round_accuracies = []
    round_times = []

    for round_id in range(1, n_rounds + 1):
        round_start_time = time.time()
        logging.info("=" * 90)
        logging.info(f"[SERVER] Centralized FedAvg + DP + Dilithium | Round {round_id}/{n_rounds}")
        logging.info("=" * 90)
        
        # 1. Local Training
        logging.info(f"[SERVER] Instructing clients to train locally for {local_epochs} epochs")
        for client in clients:
            client.local_train(None, epochs=local_epochs)

        # 2. Client prepares signed update
        logging.info(f"[SERVER] Collecting Dilithium signed updates from {n_clients} clients")
        submissions = []
        for client in clients:
            sub = client.prepare_update()
            sub["num_samples"] = len(client.dataloader.dataset)
            submissions.append(sub)

        # 3. Server verifies and aggregates
        logging.info(f"[SERVER] Verifying Dilithium signatures: {len(submissions)} received")
        averaged_weights = server_aggregate(
            submissions,
            global_model_template,
            weights_config["dtype"]
        )

        if averaged_weights is None:
            round_time = time.time() - round_start_time
            round_times.append(round_time)
            logging.warning(f"Round {round_id} skipped because aggregation returned None")
            continue

        # 4. Update global model and broadcast
        apply_weight_arrays(global_model_template, averaged_weights)
        broadcast_global_weights(clients, averaged_weights)

        # 5. Evaluate
        accuracy = evaluate_model(global_model_template, test_loader, device)
        round_accuracies.append(accuracy)
        
        logging.info(f"[SERVER] Round {round_id} global test accuracy: {accuracy * 100:.2f}%")

        round_time = time.time() - round_start_time
        round_times.append(round_time)
        logging.info(f"[SERVER] Round {round_id} summary | accuracy={accuracy * 100:.2f}% | round_time={round_time:.2f}s")

    total_time = time.time() - experiment_start_time

    logging.info("=" * 90)
    logging.info("Experiment Completed: Centralized FedAvg + DP + Dilithium")
    logging.info("=" * 90)
    logging.info(f"Total training time: {total_time:.2f}s")

    if round_accuracies:
        logging.info(f"Final global accuracy: {round_accuracies[-1] * 100:.2f}%")
        logging.info(f"Best global accuracy: {max(round_accuracies) * 100:.2f}%")
        
        for idx, acc in enumerate(round_accuracies, start=1):
            t_val = round_times[idx - 1] if idx - 1 < len(round_times) else 0.0
            logging.info(f"Round {idx}: accuracy={acc * 100:.2f}% | round_time={t_val:.2f}s")

if __name__ == "__main__":
    main()