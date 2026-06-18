import logging
import random
from typing import Optional

from crypto import dilithium_utils


class GossipProtocol:
    """
    Gossip protocol for FedAvg + DP + Dilithium.

    Each signed model update is spread through randomized peer forwarding.
    Every forwarded update is verified using Dilithium before being accepted.

    Signing flow used by client:
        update_bytes -> SHA-256 hash -> Dilithium signature

    Gossip verification flow:
        received update_bytes -> recompute SHA-256 hash -> verify Dilithium signature
    """

    def __init__(self, fanout: int, max_hops: int, seed: Optional[int] = None):
        if fanout <= 0:
            raise ValueError("fanout must be greater than 0")

        if max_hops <= 0:
            raise ValueError("max_hops must be greater than 0")

        self.fanout = fanout
        self.max_hops = max_hops
        self.seed = seed

        if seed is not None:
            random.seed(seed)

        # Tracks whether a node already forwarded a message from an origin
        self._seen_forward: set[tuple[str, str]] = set()

        # Tracks which nodes have already received each origin update
        self._received_by_origin: dict[str, set[str]] = {}

        # Stores gossip communication and verification logs
        self.gossip_timings: list[dict] = []

    def reset_round(self):
        """
        Reset gossip state at the beginning of each FL round.
        """
        self._seen_forward.clear()
        self._received_by_origin.clear()
        self.gossip_timings.clear()

        logging.info("Gossip round state reset")

    def _verify_message(self, message: dict) -> tuple[bool, float]:
        """
        Verify Dilithium signature for a gossip message.

        Required fields:
            - client_id
            - update_bytes
            - signature
            - public_key
            - crypto_scheme

        Correct verification:
            received update_bytes -> recompute hash -> verify signature on hash
        """
        required_fields = [
            "client_id",
            "update_bytes",
            "signature",
            "public_key",
            "crypto_scheme",
        ]

        for field in required_fields:
            if field not in message:
                logging.warning(
                    f"Message from {message.get('client_id', 'unknown')} "
                    f"missing field: {field}"
                )
                return False, 0.0

        origin_id = message.get("client_id", "unknown")
        hash_algorithm = str(message.get("hash_algorithm", "sha256"))

        try:
            # Client signed the hash of update_bytes.
            # So we recompute the same hash here.
            recomputed_hash = dilithium_utils.hash_message(
                message["update_bytes"],
                hash_algorithm=hash_algorithm,
            )

            # Do NOT hash again here.
            # We are already passing the recomputed hash.
            is_valid, verify_ms = dilithium_utils.verify(
                pk=message["public_key"],
                message=recomputed_hash,
                signature=message["signature"],
                scheme_name=message["crypto_scheme"],
                use_hash=False,
                hash_algorithm=hash_algorithm,
            )

        except Exception as e:
            logging.warning(
                f"[gossip] verification failed | "
                f"origin={origin_id} | error={e}"
            )
            return False, 0.0

        return bool(is_valid), float(verify_ms)

    def spread(
        self,
        origin_node,
        all_nodes,
        message: dict,
        hop: int = 0,
    ):
        """
        Spread one signed update through the gossip network.
        """
        if "client_id" not in message:
            logging.warning("Invalid gossip message: missing client_id")
            return

        origin_client_id = message["client_id"]
        forwarder_id = origin_node.client_id

        state_id = (origin_client_id, forwarder_id)

        if state_id in self._seen_forward:
            logging.info(
                f"[gossip] update from {origin_client_id} already forwarded by "
                f"{forwarder_id}; skipping"
            )
            return

        if hop >= self.max_hops:
            logging.info(
                f"[gossip] max hops reached | "
                f"origin={origin_client_id} | "
                f"forwarder={forwarder_id} | "
                f"hop={hop}"
            )
            return

        self._seen_forward.add(state_id)

        if origin_client_id not in self._received_by_origin:
            self._received_by_origin[origin_client_id] = set()

        # Choose peers except:
        # 1. current forwarder
        # 2. original client
        # 3. nodes that already received this origin update
        peers = [
            node for node in all_nodes
            if node.client_id != forwarder_id
            and node.client_id != origin_client_id
            and node.client_id not in self._received_by_origin[origin_client_id]
        ]

        if not peers:
            logging.info(
                f"[gossip] no new peers available | "
                f"origin={origin_client_id} | "
                f"forwarder={forwarder_id}"
            )
            return

        targets = random.sample(
            peers,
            min(self.fanout, len(peers)),
        )

        for target in targets:
            is_valid, verify_ms = self._verify_message(message)

            self.gossip_timings.append({
                "origin": origin_client_id,
                "from": forwarder_id,
                "to": target.client_id,
                "hop": hop + 1,
                "verify_ms": round(verify_ms, 3),
                "accepted": is_valid,
            })

            logging.info(
                f"[gossip] {forwarder_id} -> {target.client_id} | "
                f"origin={origin_client_id} | "
                f"hop={hop + 1} | "
                f"verify={verify_ms:.3f} ms | "
                f"[{'OK' if is_valid else 'REJECTED'}]"
            )

            if not is_valid:
                logging.warning(
                    f"[gossip] rejected signed update | "
                    f"origin={origin_client_id} | "
                    f"receiver={target.client_id}"
                )
                continue

            self._received_by_origin[origin_client_id].add(target.client_id)

            target.receive_gossip(message)

            self.spread(
                origin_node=target,
                all_nodes=all_nodes,
                message=message,
                hop=hop + 1,
            )

    def run_round(self, nodes):
        """
        Run one full gossip communication round.

        Every node must call prepare_update() before this.
        """
        self.reset_round()

        for node in nodes:
            if node.own_submission is None:
                raise RuntimeError(
                    f"{node.client_id} has no submission. "
                    f"Call prepare_update() first."
                )

        for node in nodes:
            logging.info(
                f"[gossip] spreading Dilithium signed update from {node.client_id}"
            )

            self.spread(
                origin_node=node,
                all_nodes=nodes,
                message=node.own_submission,
                hop=0,
            )

    def print_gossip_summary(self):
        """
        Print gossip communication and Dilithium verification summary.
        """
        if not self.gossip_timings:
            logging.info("No gossip records available for this round")
            return

        logging.info("-" * 90)
        logging.info(
            f"Gossip log | fanout={self.fanout} | max_hops={self.max_hops}"
        )
        logging.info("-" * 90)
        logging.info(
            f"{'Origin':<12} {'From':<12} {'To':<12} "
            f"{'Hop':<5} {'Verify(ms)':<12} {'Accepted':<10}"
        )
        logging.info("-" * 90)

        for record in self.gossip_timings:
            logging.info(
                f"{record['origin']:<12} "
                f"{record['from']:<12} "
                f"{record['to']:<12} "
                f"{record['hop']:<5} "
                f"{record['verify_ms']:<12} "
                f"{str(record['accepted']):<10}"
            )

        logging.info("-" * 90)

        accepted = [
            t for t in self.gossip_timings
            if t["accepted"]
        ]

        rejected = [
            t for t in self.gossip_timings
            if not t["accepted"]
        ]

        logging.info(f"Total gossip transmissions: {len(self.gossip_timings)}")
        logging.info(f"Accepted transmissions: {len(accepted)}")
        logging.info(f"Rejected transmissions: {len(rejected)}")

        if accepted:
            avg_verify = sum(t["verify_ms"] for t in accepted) / len(accepted)
            total_verify = sum(t["verify_ms"] for t in accepted)

            logging.info(f"Average Dilithium verify time: {avg_verify:.3f} ms")
            logging.info(f"Total Dilithium verify time: {total_verify:.3f} ms")

        coverage = {}

        for record in accepted:
            origin = record["origin"]
            receiver = record["to"]

            if origin not in coverage:
                coverage[origin] = set()

            coverage[origin].add(receiver)

        for origin, receivers in coverage.items():
            logging.info(
                f"Coverage for {origin}: "
                f"{len(receivers)} receiver(s) -> {sorted(receivers)}"
            )