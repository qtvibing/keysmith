inline uint rotl32(uint x, uint n) {
    return (x << n) | (x >> (32U - n));
}

inline void sha1_block(const __global uint *base, uint offset, uint timestamp,
                       __private uint *h0, __private uint *h1, __private uint *h2,
                       __private uint *h3, __private uint *h4) {
    uint w[80];

    for (uint i = 0; i < 16; i++) {
        w[i] = base[offset + i];
    }

    if (offset == 0) {
        w[1] = timestamp;
    }

    for (uint i = 16; i < 80; i++) {
        w[i] = rotl32(w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16], 1);
    }

    uint a = *h0;
    uint b = *h1;
    uint c = *h2;
    uint d = *h3;
    uint e = *h4;

    for (uint i = 0; i < 20; i++) {
        uint temp = rotl32(a, 5) + ((b & c) | ((~b) & d)) + e + 0x5A827999U + w[i];
        e = d;
        d = c;
        c = rotl32(b, 30);
        b = a;
        a = temp;
    }

    for (uint i = 20; i < 40; i++) {
        uint temp = rotl32(a, 5) + (b ^ c ^ d) + e + 0x6ED9EBA1U + w[i];
        e = d;
        d = c;
        c = rotl32(b, 30);
        b = a;
        a = temp;
    }

    for (uint i = 40; i < 60; i++) {
        uint temp = rotl32(a, 5) + ((b & c) | (b & d) | (c & d)) + e + 0x8F1BBCDCU + w[i];
        e = d;
        d = c;
        c = rotl32(b, 30);
        b = a;
        a = temp;
    }

    for (uint i = 60; i < 80; i++) {
        uint temp = rotl32(a, 5) + (b ^ c ^ d) + e + 0xCA62C1D6U + w[i];
        e = d;
        d = c;
        c = rotl32(b, 30);
        b = a;
        a = temp;
    }

    *h0 += a;
    *h1 += b;
    *h2 += c;
    *h3 += d;
    *h4 += e;
}

__kernel void search(__global const uint *base,
                     __global uint *result,
                     uint start_timestamp,
                     uint count,
                     uint block_count,
                     ulong pattern,
                     uint bits,
                     ulong mask,
                     uint prefix) {
    uint gid = get_global_id(0);

    if (gid >= count || result[0] != 0) {
        return;
    }

    uint timestamp = start_timestamp - gid;
    uint h0 = 0x67452301U;
    uint h1 = 0xEFCDAB89U;
    uint h2 = 0x98BADCFEU;
    uint h3 = 0x10325476U;
    uint h4 = 0xC3D2E1F0U;

    sha1_block(base, 0, timestamp, &h0, &h1, &h2, &h3, &h4);
    if (block_count == 2U) {
        sha1_block(base, 16, timestamp, &h0, &h1, &h2, &h3, &h4);
    }

    ulong key_id = ((ulong) h3 << 32) | (ulong) h4;
    int matched;

    if (prefix) {
        matched = (bits == 64) ? (key_id == pattern) : ((key_id >> (64 - bits)) == pattern);
    } else {
        matched = ((key_id & mask) == pattern);
    }

    if (matched && atomic_cmpxchg((volatile __global unsigned int *) &result[0], 0U, 1U) == 0U) {
        result[1] = timestamp;
        result[2] = h0;
        result[3] = h1;
        result[4] = h2;
        result[5] = h3;
        result[6] = h4;
    }
}
