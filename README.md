# keysmith

`keysmith` finds small vanity OpenPGP key ids on an OpenCL GPU.

It generates an Ed25519 primary key on the CPU, then walks the key creation timestamp on the GPU until the long key id matches your hex pattern. The long key id is the last 16 hex chars of an OpenPGP v4 fingerprint.

## install

You need an OpenCL runtime for your GPU.

```sh
cargo install --path .
```

For a local build:

```sh
cargo build --release
```

## usage

```sh
keysmith C0FFEE --uid "Alice <alice@example.com>"
```

Useful options:

```sh
keysmith 0xBEEF --uid "Alice <alice@example.com>" -o keys
keysmith dead --mode prefix --uid "Alice <alice@example.com>" --dry-run
keysmith cafe --mode suffix --uid "Alice <alice@example.com>" --dry-run
keysmith 000000000 --uid "Alice <alice@example.com>" --window-years 56
keysmith 000000000 --uid "Alice <alice@example.com>" --device 1
```

Output:

```text
fingerprint: 0123456789ABCDEF0123456789ABCDEF00C0FFEE
key id:      0x89ABCDEF00C0FFEE
public:      ./0123456789ABCDEF0123456789ABCDEF00C0FFEE.public.asc
secret:      ./0123456789ABCDEF0123456789ABCDEF00C0FFEE.secret.asc
```

Import the secret key with:

```sh
gpg --import ./0123456789ABCDEF0123456789ABCDEF00C0FFEE.secret.asc
```

## patterns

Patterns are hex. Suffix mode is the default.

These are equivalent:

```text
c0ffee
0xC0FFEE
C0:FF:EE
```

Expected work is `16^n` attempts for `n` hex chars. Keep it short unless you like waiting.

Prefix mode gives ids like `0xC0FFEE..........`. Suffix mode gives ids like `0x..........C0FFEE`.

## notes

- search walks the key creation timestamp backward from now; `--window-years` controls how far before generating a fresh key
- only the public fingerprint search runs on the GPU; key generation and export stay on the CPU
- keys are Ed25519 with a Curve25519 encryption subkey
- keys are not passphrase protected; add one after importing if you need it
- this is for vanity ids, not stronger identity or security
