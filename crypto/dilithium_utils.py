import logging
import time
import hashlib
from typing import Tuple


# -------------------------------------------------------------------
# Scheme Loader
# -------------------------------------------------------------------

def _get_scheme(scheme_name: str):
    """
    Dynamically load PQC signature scheme.
    Currently supports Dilithium variants from dilithium_py.
    """
    if not isinstance(scheme_name, str):
        raise TypeError("scheme_name must be a string")

    scheme_name = scheme_name.lower().strip()

    if scheme_name == "dilithium2":
        from dilithium_py.dilithium import Dilithium2
        return Dilithium2

    if scheme_name == "dilithium3":
        from dilithium_py.dilithium import Dilithium3
        return Dilithium3

    if scheme_name == "dilithium5":
        from dilithium_py.dilithium import Dilithium5
        return Dilithium5

    raise ValueError(f"Unsupported crypto scheme: {scheme_name}")


# -------------------------------------------------------------------
# Hashing
# -------------------------------------------------------------------

def hash_message(message: bytes, hash_algorithm: str = "sha256") -> bytes:
    """
    Hash a byte message.

    For model updates:
        model weights -> bytes -> SHA-256 hash -> Dilithium signature
    """
    if not isinstance(message, (bytes, bytearray)):
        raise TypeError("message must be bytes or bytearray")

    hash_algorithm = hash_algorithm.lower().strip()

    if hash_algorithm == "sha256":
        return hashlib.sha256(message).digest()

    if hash_algorithm == "sha512":
        return hashlib.sha512(message).digest()

    raise ValueError(f"Unsupported hash algorithm: {hash_algorithm}")


# -------------------------------------------------------------------
# Key Generation
# -------------------------------------------------------------------

def keygen(scheme_name: str) -> Tuple[bytes, bytes, float]:
    """
    Generate Dilithium public and secret keys.

    Returns:
        pk: public key
        sk: secret key
        elapsed_ms: key generation time in milliseconds
    """
    scheme_name = scheme_name.lower().strip()
    Scheme = _get_scheme(scheme_name)

    t0 = time.perf_counter()
    pk, sk = Scheme.keygen()
    elapsed_ms = (time.perf_counter() - t0) * 1000

    logging.info(
        f"{scheme_name} keygen completed | "
        f"time={elapsed_ms:.3f} ms | "
        f"pk_size={len(pk)} bytes | "
        f"sk_size={len(sk)} bytes"
    )

    return pk, sk, elapsed_ms


# -------------------------------------------------------------------
# Signing
# -------------------------------------------------------------------

def sign(
    sk: bytes,
    message: bytes,
    scheme_name: str,
    use_hash: bool = False,
    hash_algorithm: str = "sha256",
) -> Tuple[bytes, float]:
    """
    Sign a message using Dilithium.

    Args:
        sk:
            Dilithium secret key.

        message:
            Either raw model-update bytes or an already-computed hash.

        scheme_name:
            dilithium2 / dilithium3 / dilithium5

        use_hash:
            If True:
                message is raw update bytes and this function hashes it before signing.

            If False:
                message is signed directly. Use this when message is already a hash.

        hash_algorithm:
            sha256 or sha512.

    Returns:
        signature
        elapsed_ms
    """
    if not isinstance(sk, (bytes, bytearray)):
        raise TypeError("sk must be bytes or bytearray")

    if not isinstance(message, (bytes, bytearray)):
        raise TypeError("message must be bytes or bytearray")

    scheme_name = scheme_name.lower().strip()
    Scheme = _get_scheme(scheme_name)

    if use_hash:
        message_to_sign = hash_message(message, hash_algorithm)
    else:
        message_to_sign = bytes(message)

    t0 = time.perf_counter()
    signature = Scheme.sign(sk, message_to_sign)
    elapsed_ms = (time.perf_counter() - t0) * 1000

    logging.info(
        f"{scheme_name} signing completed | "
        f"time={elapsed_ms:.3f} ms | "
        f"raw_input_size={len(message)} bytes | "
        f"signed_input_size={len(message_to_sign)} bytes | "
        f"signature_size={len(signature)} bytes | "
        f"use_hash={use_hash} | "
        f"hash_algorithm={hash_algorithm}"
    )

    return signature, elapsed_ms


# -------------------------------------------------------------------
# Verification
# -------------------------------------------------------------------

def verify(
    pk: bytes,
    message: bytes,
    signature: bytes,
    scheme_name: str,
    use_hash: bool = False,
    hash_algorithm: str = "sha256",
) -> Tuple[bool, float]:
    """
    Verify a Dilithium signature.

    Args:
        pk:
            Dilithium public key.

        message:
            Either raw model-update bytes or an already-computed hash.

        signature:
            Dilithium signature.

        scheme_name:
            dilithium2 / dilithium3 / dilithium5

        use_hash:
            Must match the verification input.

            If True:
                message is raw update bytes. This function hashes it before verification.

            If False:
                message is verified directly. Use this when message is already a hash.

        hash_algorithm:
            sha256 or sha512.

    Returns:
        is_valid
        elapsed_ms
    """
    if not isinstance(pk, (bytes, bytearray)):
        raise TypeError("pk must be bytes or bytearray")

    if not isinstance(message, (bytes, bytearray)):
        raise TypeError("message must be bytes or bytearray")

    if not isinstance(signature, (bytes, bytearray)):
        raise TypeError("signature must be bytes or bytearray")

    scheme_name = scheme_name.lower().strip()
    Scheme = _get_scheme(scheme_name)

    if use_hash:
        message_to_verify = hash_message(message, hash_algorithm)
    else:
        message_to_verify = bytes(message)

    t0 = time.perf_counter()

    try:
        is_valid = bool(Scheme.verify(pk, message_to_verify, signature))
    except Exception as e:
        logging.warning(
            f"{scheme_name} verification failed with exception: {e}"
        )
        is_valid = False

    elapsed_ms = (time.perf_counter() - t0) * 1000

    logging.info(
        f"{scheme_name} verification completed | "
        f"time={elapsed_ms:.3f} ms | "
        f"valid={is_valid} | "
        f"raw_input_size={len(message)} bytes | "
        f"verified_input_size={len(message_to_verify)} bytes | "
        f"signature_size={len(signature)} bytes | "
        f"use_hash={use_hash} | "
        f"hash_algorithm={hash_algorithm}"
    )

    return is_valid, elapsed_ms