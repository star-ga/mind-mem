# Copyright 2026 STARGA, Inc.
"""SLH-DSA-SHAKE-256s from FIPS 205: parameters, addresses, hash functions, WOTS+ and XMSS.

Written from the text of FIPS 205 (August 2024) with ``hashlib`` only. Each
function names the algorithm of the standard that it follows. This is plain
Python: it is not constant-time, and it is slow (a signature takes seconds).
"""

from __future__ import annotations

import hashlib

# Table 2, SLH-DSA-SHAKE-256s.
N = 32  # n: bytes of a hash value
H_FULL = 64  # h: height of the hypertree
D = 8  # d: layers of the hypertree
HP = 8  # h': height of one XMSS tree
A = 14  # a: height of one FORS tree
K = 22  # k: number of FORS trees
LG_W = 4  # lg_w: bits of one Winternitz digit
M = 47  # m: bytes of the message digest
W = 1 << LG_W  # w = 16

# Section 5: the length of a WOTS+ signature, in hash values.
LEN1 = (8 * N + LG_W - 1) // LG_W  # 64
LEN2 = ((LEN1 * (W - 1)).bit_length() - 1) // LG_W + 1  # floor(log2(len1 (w - 1)) / lg_w) + 1 = 3
LEN = LEN1 + LEN2  # 67

PK_BYTES = 2 * N
SK_BYTES = 4 * N
SIG_BYTES = (1 + K * (1 + A) + H_FULL + D * LEN) * N  # 29792

# Section 4.2, Table 1: address types.
WOTS_HASH, WOTS_PK, TREE, FORS_TREE, FORS_ROOTS, WOTS_PRF, FORS_PRF = 0, 1, 2, 3, 4, 5, 6


class Address:
    """The 32-byte address ADRS of Section 4.2: layer, tree, type and three words."""

    __slots__ = ("b",)

    def __init__(self, raw: bytes | bytearray | None = None) -> None:
        self.b = bytearray(raw) if raw is not None else bytearray(32)

    def copy(self) -> Address:
        return Address(self.b)

    def set_layer_address(self, layer: int) -> None:
        self.b[0:4] = layer.to_bytes(4, "big")

    def set_tree_address(self, tree: int) -> None:
        self.b[4:16] = tree.to_bytes(12, "big")

    def set_type_and_clear(self, kind: int) -> None:
        self.b[16:20] = kind.to_bytes(4, "big")
        self.b[20:32] = bytes(12)

    def set_key_pair_address(self, pair: int) -> None:
        self.b[20:24] = pair.to_bytes(4, "big")

    def get_key_pair_address(self) -> int:
        return int.from_bytes(self.b[20:24], "big")

    def set_chain_address(self, chain: int) -> None:  # also setTreeHeight: the same word
        self.b[24:28] = chain.to_bytes(4, "big")

    set_tree_height = set_chain_address

    def set_hash_address(self, index: int) -> None:  # also setTreeIndex: the same word
        self.b[28:32] = index.to_bytes(4, "big")

    set_tree_index = set_hash_address

    def get_tree_index(self) -> int:
        return int.from_bytes(self.b[28:32], "big")


# Section 11.1: the hash functions of the SHAKE parameter sets.
def _shake(data: bytes, length: int) -> bytes:
    return hashlib.shake_256(data).digest(length)


def h_msg(r: bytes, pk_seed: bytes, pk_root: bytes, msg: bytes) -> bytes:
    return _shake(r + pk_seed + pk_root + msg, M)


def prf(pk_seed: bytes, sk_seed: bytes, adrs: Address) -> bytes:
    return _shake(pk_seed + bytes(adrs.b) + sk_seed, N)


def prf_msg(sk_prf: bytes, opt_rand: bytes, msg: bytes) -> bytes:
    return _shake(sk_prf + opt_rand + msg, N)


def f(pk_seed: bytes, adrs: Address, m1: bytes) -> bytes:
    """F, H and T_l of the SHAKE sets are the same function on inputs of their lengths."""
    return _shake(pk_seed + bytes(adrs.b) + m1, N)


h = f
t_l = f


def to_int(x: bytes) -> int:  # Algorithm 1
    return int.from_bytes(x, "big")


def to_byte(x: int, length: int) -> bytes:  # Algorithm 2
    return (x % (1 << (8 * length))).to_bytes(length, "big")


def base_2b(x: bytes, b: int, out_len: int) -> list[int]:  # Algorithm 4
    out, total, bits, pos = [], 0, 0, 0
    for _ in range(out_len):
        while bits < b:
            total = (total << 8) + x[pos]
            pos += 1
            bits += 8
        bits -= b
        out.append((total >> bits) & ((1 << b) - 1))
    return out


def chain(x: bytes, i: int, s: int, pk_seed: bytes, adrs: Address) -> bytes:  # Algorithm 5
    tmp = x
    for j in range(i, i + s):
        adrs.set_hash_address(j)
        tmp = f(pk_seed, adrs, tmp)
    return tmp


def _wots_secret(adrs: Address) -> Address:
    sk_adrs = adrs.copy()
    sk_adrs.set_type_and_clear(WOTS_PRF)
    sk_adrs.set_key_pair_address(adrs.get_key_pair_address())
    return sk_adrs


def _wots_public(pk_seed: bytes, adrs: Address, tops: list[bytes]) -> bytes:
    pk_adrs = adrs.copy()
    pk_adrs.set_type_and_clear(WOTS_PK)
    pk_adrs.set_key_pair_address(adrs.get_key_pair_address())
    return t_l(pk_seed, pk_adrs, b"".join(tops))


def wots_pkgen(sk_seed: bytes, pk_seed: bytes, adrs: Address) -> bytes:  # Algorithm 6
    sk_adrs = _wots_secret(adrs)
    tops = []
    for i in range(LEN):
        sk_adrs.set_chain_address(i)
        sk = prf(pk_seed, sk_seed, sk_adrs)
        adrs.set_chain_address(i)
        tops.append(chain(sk, 0, W - 1, pk_seed, adrs))
    return _wots_public(pk_seed, adrs, tops)


def _wots_digits(msg: bytes) -> list[int]:
    """The message digits and the checksum digits of Algorithms 7 and 8."""
    digits = base_2b(msg, LG_W, LEN1)
    csum = sum(W - 1 - d for d in digits)
    csum <<= (8 - ((LEN2 * LG_W) % 8)) % 8
    return digits + base_2b(to_byte(csum, (LEN2 * LG_W + 7) // 8), LG_W, LEN2)


def wots_sign(msg: bytes, sk_seed: bytes, pk_seed: bytes, adrs: Address) -> bytes:  # Algorithm 7
    digits = _wots_digits(msg)
    sk_adrs = _wots_secret(adrs)
    sig = []
    for i in range(LEN):
        sk_adrs.set_chain_address(i)
        sk = prf(pk_seed, sk_seed, sk_adrs)
        adrs.set_chain_address(i)
        sig.append(chain(sk, 0, digits[i], pk_seed, adrs))
    return b"".join(sig)


def wots_pk_from_sig(sig: bytes, msg: bytes, pk_seed: bytes, adrs: Address) -> bytes:  # Algorithm 8
    digits = _wots_digits(msg)
    tops = []
    for i in range(LEN):
        adrs.set_chain_address(i)
        tops.append(chain(sig[i * N : (i + 1) * N], digits[i], W - 1 - digits[i], pk_seed, adrs))
    return _wots_public(pk_seed, adrs, tops)


def xmss_node(sk_seed: bytes, i: int, z: int, pk_seed: bytes, adrs: Address) -> bytes:  # Algorithm 9
    if z == 0:
        adrs.set_type_and_clear(WOTS_HASH)
        adrs.set_key_pair_address(i)
        return wots_pkgen(sk_seed, pk_seed, adrs)
    left = xmss_node(sk_seed, 2 * i, z - 1, pk_seed, adrs)
    right = xmss_node(sk_seed, 2 * i + 1, z - 1, pk_seed, adrs)
    adrs.set_type_and_clear(TREE)
    adrs.set_tree_height(z)
    adrs.set_tree_index(i)
    return h(pk_seed, adrs, left + right)


def xmss_sign(msg: bytes, sk_seed: bytes, idx: int, pk_seed: bytes, adrs: Address) -> bytes:  # Algorithm 10
    auth = [xmss_node(sk_seed, (idx >> j) ^ 1, j, pk_seed, adrs) for j in range(HP)]
    adrs.set_type_and_clear(WOTS_HASH)
    adrs.set_key_pair_address(idx)
    return wots_sign(msg, sk_seed, pk_seed, adrs) + b"".join(auth)


def xmss_pk_from_sig(idx: int, sig_xmss: bytes, msg: bytes, pk_seed: bytes, adrs: Address) -> bytes:  # Algorithm 11
    adrs.set_type_and_clear(WOTS_HASH)
    adrs.set_key_pair_address(idx)
    sig, auth = sig_xmss[: LEN * N], sig_xmss[LEN * N :]
    node = wots_pk_from_sig(sig, msg, pk_seed, adrs)
    adrs.set_type_and_clear(TREE)
    adrs.set_tree_index(idx)
    for k in range(HP):
        adrs.set_tree_height(k + 1)
        sibling = auth[k * N : (k + 1) * N]
        if (idx >> k) % 2 == 0:
            adrs.set_tree_index(adrs.get_tree_index() // 2)
            node = h(pk_seed, adrs, node + sibling)
        else:
            adrs.set_tree_index((adrs.get_tree_index() - 1) // 2)
            node = h(pk_seed, adrs, sibling + node)
    return node
