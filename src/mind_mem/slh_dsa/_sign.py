# Copyright 2026 STARGA, Inc.
"""SLH-DSA-SHAKE-256s from FIPS 205: FORS, the hypertree, and the internal key, sign and verify functions."""

from __future__ import annotations

from ._core import (
    FORS_PRF,
    FORS_ROOTS,
    FORS_TREE,
    H_FULL,
    HP,
    LEN,
    SIG_BYTES,
    A,
    Address,
    D,
    K,
    N,
    base_2b,
    f,
    h,
    h_msg,
    prf,
    prf_msg,
    t_l,
    to_int,
    xmss_node,
    xmss_pk_from_sig,
    xmss_sign,
)

XMSS_SIG_BYTES = (LEN + HP) * N
FORS_SIG_BYTES = K * (1 + A) * N
# Algorithm 19, lines 7 to 10: how the message digest splits.
MD_BYTES = (K * A + 7) // 8  # 39
TREE_BYTES = (H_FULL - HP + 7) // 8  # 7
LEAF_BYTES = (HP + 7) // 8  # 1


def ht_sign(msg: bytes, sk_seed: bytes, pk_seed: bytes, idx_tree: int, idx_leaf: int) -> bytes:  # Algorithm 12
    adrs = Address()
    adrs.set_tree_address(idx_tree)
    sig_tmp = xmss_sign(msg, sk_seed, idx_leaf, pk_seed, adrs)
    parts = [sig_tmp]
    root = xmss_pk_from_sig(idx_leaf, sig_tmp, msg, pk_seed, adrs)
    for j in range(1, D):
        idx_leaf = idx_tree % (1 << HP)
        idx_tree >>= HP
        adrs.set_layer_address(j)
        adrs.set_tree_address(idx_tree)
        sig_tmp = xmss_sign(root, sk_seed, idx_leaf, pk_seed, adrs)
        parts.append(sig_tmp)
        if j < D - 1:
            root = xmss_pk_from_sig(idx_leaf, sig_tmp, root, pk_seed, adrs)
    return b"".join(parts)


def ht_verify(msg: bytes, sig_ht: bytes, pk_seed: bytes, idx_tree: int, idx_leaf: int, pk_root: bytes) -> bool:  # Algorithm 13
    adrs = Address()
    adrs.set_tree_address(idx_tree)
    node = xmss_pk_from_sig(idx_leaf, sig_ht[:XMSS_SIG_BYTES], msg, pk_seed, adrs)
    for j in range(1, D):
        idx_leaf = idx_tree % (1 << HP)
        idx_tree >>= HP
        adrs.set_layer_address(j)
        adrs.set_tree_address(idx_tree)
        node = xmss_pk_from_sig(idx_leaf, sig_ht[j * XMSS_SIG_BYTES : (j + 1) * XMSS_SIG_BYTES], node, pk_seed, adrs)
    return node == pk_root


def fors_sk_gen(sk_seed: bytes, pk_seed: bytes, adrs: Address, idx: int) -> bytes:  # Algorithm 14
    sk_adrs = adrs.copy()
    sk_adrs.set_type_and_clear(FORS_PRF)
    sk_adrs.set_key_pair_address(adrs.get_key_pair_address())
    sk_adrs.set_tree_index(idx)
    return prf(pk_seed, sk_seed, sk_adrs)


def fors_node(sk_seed: bytes, i: int, z: int, pk_seed: bytes, adrs: Address) -> bytes:  # Algorithm 15
    if z == 0:
        sk = fors_sk_gen(sk_seed, pk_seed, adrs, i)
        adrs.set_tree_height(0)
        adrs.set_tree_index(i)
        return f(pk_seed, adrs, sk)
    left = fors_node(sk_seed, 2 * i, z - 1, pk_seed, adrs)
    right = fors_node(sk_seed, 2 * i + 1, z - 1, pk_seed, adrs)
    adrs.set_tree_height(z)
    adrs.set_tree_index(i)
    return h(pk_seed, adrs, left + right)


def fors_sign(md: bytes, sk_seed: bytes, pk_seed: bytes, adrs: Address) -> bytes:  # Algorithm 16
    indices = base_2b(md, A, K)
    parts = []
    for i in range(K):
        parts.append(fors_sk_gen(sk_seed, pk_seed, adrs, (i << A) + indices[i]))
        for j in range(A):
            s = (indices[i] >> j) ^ 1
            parts.append(fors_node(sk_seed, (i << (A - j)) + s, j, pk_seed, adrs))
    return b"".join(parts)


def fors_pk_from_sig(sig_fors: bytes, md: bytes, pk_seed: bytes, adrs: Address) -> bytes:  # Algorithm 17
    indices = base_2b(md, A, K)
    roots = []
    for i in range(K):
        base = i * (1 + A) * N
        sk, auth = sig_fors[base : base + N], sig_fors[base + N : base + (1 + A) * N]
        adrs.set_tree_height(0)
        adrs.set_tree_index((i << A) + indices[i])
        node = f(pk_seed, adrs, sk)
        for j in range(A):
            adrs.set_tree_height(j + 1)
            sibling = auth[j * N : (j + 1) * N]
            if (indices[i] >> j) % 2 == 0:
                adrs.set_tree_index(adrs.get_tree_index() // 2)
                node = h(pk_seed, adrs, node + sibling)
            else:
                adrs.set_tree_index((adrs.get_tree_index() - 1) // 2)
                node = h(pk_seed, adrs, sibling + node)
        roots.append(node)
    pk_adrs = adrs.copy()
    pk_adrs.set_type_and_clear(FORS_ROOTS)
    pk_adrs.set_key_pair_address(adrs.get_key_pair_address())
    return t_l(pk_seed, pk_adrs, b"".join(roots))


def keygen_internal(sk_seed: bytes, sk_prf: bytes, pk_seed: bytes) -> tuple[bytes, bytes]:  # Algorithm 18
    """(secret key, public key) from the three seeds."""
    adrs = Address()
    adrs.set_layer_address(D - 1)
    pk_root = xmss_node(sk_seed, 0, HP, pk_seed, adrs)
    return sk_seed + sk_prf + pk_seed + pk_root, pk_seed + pk_root


def _split_digest(digest: bytes) -> tuple[bytes, int, int]:
    """Algorithm 19, lines 7 to 12, and Algorithm 20, lines 8 to 13."""
    md = digest[:MD_BYTES]
    idx_tree = to_int(digest[MD_BYTES : MD_BYTES + TREE_BYTES]) % (1 << (H_FULL - HP))
    idx_leaf = to_int(digest[MD_BYTES + TREE_BYTES : MD_BYTES + TREE_BYTES + LEAF_BYTES]) % (1 << HP)
    return md, idx_tree, idx_leaf


def _fors_address(idx_tree: int, idx_leaf: int) -> Address:
    adrs = Address()
    adrs.set_tree_address(idx_tree)
    adrs.set_type_and_clear(FORS_TREE)
    adrs.set_key_pair_address(idx_leaf)
    return adrs


def sign_internal(msg: bytes, sk: bytes, addrnd: bytes) -> bytes:  # Algorithm 19
    """*addrnd* is fresh randomness for the hedged variant, or PK.seed for the deterministic one."""
    sk_seed, sk_prf, pk_seed, pk_root = sk[:N], sk[N : 2 * N], sk[2 * N : 3 * N], sk[3 * N : 4 * N]
    r = prf_msg(sk_prf, addrnd, msg)
    md, idx_tree, idx_leaf = _split_digest(h_msg(r, pk_seed, pk_root, msg))
    adrs = _fors_address(idx_tree, idx_leaf)
    sig_fors = fors_sign(md, sk_seed, pk_seed, adrs)
    pk_fors = fors_pk_from_sig(sig_fors, md, pk_seed, adrs)
    return r + sig_fors + ht_sign(pk_fors, sk_seed, pk_seed, idx_tree, idx_leaf)


def verify_internal(msg: bytes, sig: bytes, pk: bytes) -> bool:  # Algorithm 20
    if len(sig) != SIG_BYTES or len(pk) != 2 * N:
        return False
    pk_seed, pk_root = pk[:N], pk[N:]
    r, sig_fors, sig_ht = sig[:N], sig[N : N + FORS_SIG_BYTES], sig[N + FORS_SIG_BYTES :]
    md, idx_tree, idx_leaf = _split_digest(h_msg(r, pk_seed, pk_root, msg))
    adrs = _fors_address(idx_tree, idx_leaf)
    pk_fors = fors_pk_from_sig(sig_fors, md, pk_seed, adrs)
    return ht_verify(pk_fors, sig_ht, pk_seed, idx_tree, idx_leaf, pk_root)
