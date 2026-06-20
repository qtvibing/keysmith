use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::ptr;
use std::time::{Duration, Instant, UNIX_EPOCH};

use anyhow::{Context as AnyhowContext, Result, anyhow, bail};
use clap::{Parser, ValueEnum};
use opencl3::command_queue::CommandQueue;
use opencl3::context::Context;
use opencl3::device::{CL_DEVICE_TYPE_GPU, Device, get_all_devices};
use opencl3::kernel::{ExecuteKernel, Kernel};
use opencl3::memory::{Buffer, CL_MEM_READ_ONLY, CL_MEM_READ_WRITE};
use opencl3::program::Program;
use opencl3::types::CL_BLOCKING;
use sequoia_openpgp as openpgp;

use openpgp::armor::{Kind, Writer};
use openpgp::cert::Cert;
use openpgp::packet::key::{Key4, PrimaryRole, SecretParts};
use openpgp::packet::signature::SignatureBuilder;
use openpgp::packet::{Key, Packet, UserID};
use openpgp::serialize::{MarshalInto, SerializeInto};
use openpgp::types::{Curve, Features, HashAlgorithm, KeyFlags, SignatureType, SymmetricAlgorithm};

const DEFAULT_WINDOW_YEARS: u32 = 20;
const SECONDS_PER_YEAR: u32 = 365 * 24 * 60 * 60;
const CHUNK_SIZE: u32 = u32::MAX;
const DEFAULT_WORK_GROUP_SIZE: usize = 128;
const KERNEL_SOURCE: &str = include_str!("search.cl");
const KERNEL_PREFIX: &str = "search_prefix";
const KERNEL_SUFFIX_SHORT: &str = "search_suffix_short";
const KERNEL_SUFFIX_LONG: &str = "search_suffix_long";

#[derive(Parser, Debug)]
#[command(
    version,
    about = "find an OpenPGP key whose key id matches a hex pattern"
)]
struct Args {
    /// Hex pattern to find. "0xdead", "dead", and "DE:AD" all work.
    pattern: String,

    /// Match the start or end of the long key id.
    #[arg(short, long, value_enum, default_value_t = Mode::Prefix)]
    mode: Mode,

    /// User ID for the generated key, e.g. "Alice <alice@example.com>"
    #[arg(short, long)]
    uid: String,

    /// Years to walk backward from now for each generated key.
    #[arg(long, default_value_t = DEFAULT_WINDOW_YEARS)]
    window_years: u32,

    /// OpenCL GPU device index.
    #[arg(long, default_value_t = 0)]
    device: usize,

    /// Output directory for .asc files.
    #[arg(short, long, default_value = ".")]
    out: PathBuf,

    /// Print the match without writing keys.
    #[arg(long)]
    dry_run: bool,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum Mode {
    Prefix,
    Suffix,
}

#[derive(Clone)]
struct Pattern {
    text: String,
    len: usize,
    bits: u32,
    prefix_hi: u32,
    prefix_lo: u32,
    suffix_hi: u32,
    suffix_lo: u32,
    suffix_mask_hi: u32,
    suffix_mask_lo: u32,
}

struct VanityKey {
    primary_key: Key4<SecretParts, PrimaryRole>,
    timestamp: u32,
    words: [u32; 16],
}

struct ArmoredKey {
    public: String,
    secret: String,
}

struct GpuSearch {
    queue: CommandQueue,
    prefix_kernel: Kernel,
    suffix_short_kernel: Kernel,
    suffix_long_kernel: Kernel,
    words: Buffer<u32>,
    result: Buffer<u32>,
    work_group_size: usize,
    name: String,
}

struct GpuHit {
    timestamp: u32,
    state: [u32; 5],
}

fn main() -> Result<()> {
    let args = Args::parse();
    let pattern = Pattern::parse(&args.pattern)?;

    if args.window_years == 0 {
        bail!("--window-years must be at least 1");
    }

    let window_seconds = args
        .window_years
        .checked_mul(SECONDS_PER_YEAR)
        .context("--window-years is too large")?;

    if !args.dry_run {
        fs::create_dir_all(&args.out)
            .with_context(|| format!("failed to create {}", args.out.display()))?;
    }

    let mut gpu = GpuSearch::new(args.device)?;

    eprintln!("pattern: 0x{}", pattern.text);
    eprintln!("mode: key id {}", args.mode.as_str());
    eprintln!("device: {}", gpu.name);
    eprintln!("window: {} years backward", args.window_years);
    eprintln!("expected attempts: ~{:.0}", 16_f64.powi(pattern.len as i32));

    let started = Instant::now();
    let mut last_status = Instant::now();
    let mut attempts = 0_u64;
    let mut key = VanityKey::new()?;

    loop {
        gpu.set_words(&key.words)?;

        let mut start_timestamp = key.timestamp;
        let mut remaining = u64::from(window_seconds.min(key.timestamp)) + 1;

        while remaining > 0 {
            let count = if remaining > u64::from(CHUNK_SIZE) {
                CHUNK_SIZE
            } else {
                remaining as u32
            };

            if let Some(hit) = gpu.search(start_timestamp, count, args.mode, &pattern)? {
                key.timestamp = hit.timestamp;

                let logical_attempts = attempts + u64::from(start_timestamp - hit.timestamp) + 1;
                let fingerprint = sha1_state_to_hex(hit.state);
                let keys = if args.dry_run {
                    None
                } else {
                    Some(key.armored(&args.uid)?)
                };

                print_status(started, logical_attempts);
                eprintln!();
                println!("fingerprint: {fingerprint}");
                println!("key id:      0x{}", &fingerprint[24..]);

                if let Some(keys) = keys {
                    let public_path = args.out.join(format!("{fingerprint}.public.asc"));
                    let secret_path = args.out.join(format!("{fingerprint}.secret.asc"));

                    write_new(&public_path, &keys.public)?;
                    write_new(&secret_path, &keys.secret)?;

                    println!("public:      {}", public_path.display());
                    println!("secret:      {}", secret_path.display());
                }

                return Ok(());
            }

            attempts += u64::from(count);
            remaining -= u64::from(count);
            start_timestamp = start_timestamp.saturating_sub(count);

            if last_status.elapsed() >= Duration::from_secs(1) {
                print_status(started, attempts);
                last_status = Instant::now();
            }
        }

        key = VanityKey::new()?;
    }
}

impl GpuSearch {
    fn new(device_index: usize) -> Result<Self> {
        let devices = get_all_devices(CL_DEVICE_TYPE_GPU).context("failed to query OpenCL GPUs")?;
        let device_id = *devices
            .get(device_index)
            .with_context(|| format!("no OpenCL GPU device at index {device_index}"))?;
        let device = Device::new(device_id);
        let name = format!("{} {}", device.vendor()?, device.name()?);
        let work_group_size = DEFAULT_WORK_GROUP_SIZE.min(device.max_work_group_size()?);

        let context = Context::from_device(&device).context("failed to create OpenCL context")?;
        let queue = CommandQueue::create_default(&context, 0)
            .context("failed to create OpenCL command queue")?;
        let program =
            Program::create_and_build_from_source(&context, KERNEL_SOURCE, "-cl-std=CL1.2")
                .map_err(|err| anyhow!("failed to build OpenCL kernel: {err}"))?;
        let prefix_kernel =
            Kernel::create(&program, KERNEL_PREFIX).context("failed to create prefix kernel")?;
        let suffix_short_kernel = Kernel::create(&program, KERNEL_SUFFIX_SHORT)
            .context("failed to create short suffix kernel")?;
        let suffix_long_kernel = Kernel::create(&program, KERNEL_SUFFIX_LONG)
            .context("failed to create long suffix kernel")?;

        let words = unsafe {
            Buffer::<u32>::create(&context, CL_MEM_READ_ONLY, 16, ptr::null_mut())
                .context("failed to create OpenCL words buffer")?
        };
        let result = unsafe {
            Buffer::<u32>::create(&context, CL_MEM_READ_WRITE, 7, ptr::null_mut())
                .context("failed to create OpenCL result buffer")?
        };

        Ok(Self {
            queue,
            prefix_kernel,
            suffix_short_kernel,
            suffix_long_kernel,
            words,
            result,
            work_group_size,
            name,
        })
    }

    fn set_words(&mut self, words: &[u32; 16]) -> Result<()> {
        unsafe {
            self.queue
                .enqueue_write_buffer(&mut self.words, CL_BLOCKING, 0, words, &[])
                .context("failed to write OpenCL words buffer")?;
        }

        Ok(())
    }

    fn search(
        &mut self,
        start_timestamp: u32,
        count: u32,
        mode: Mode,
        pattern: &Pattern,
    ) -> Result<Option<GpuHit>> {
        let mut empty = [0_u32; 7];
        unsafe {
            self.queue
                .enqueue_write_buffer(&mut self.result, CL_BLOCKING, 0, &empty, &[])
                .context("failed to clear OpenCL result buffer")?;
        }

        let bits = pattern.bits;
        let global_work_size = round_up(count as usize, self.work_group_size);

        unsafe {
            match mode {
                Mode::Prefix => {
                    let prefix_hi = pattern.prefix_hi;
                    let prefix_lo = pattern.prefix_lo;
                    ExecuteKernel::new(&self.prefix_kernel)
                        .set_arg(&self.words)
                        .set_arg(&self.result)
                        .set_arg(&start_timestamp)
                        .set_arg(&count)
                        .set_arg(&bits)
                        .set_arg(&prefix_hi)
                        .set_arg(&prefix_lo)
                        .set_global_work_size(global_work_size)
                        .set_local_work_size(self.work_group_size)
                        .enqueue_nd_range(&self.queue)
                        .context("failed to enqueue OpenCL prefix kernel")?;
                }
                Mode::Suffix if bits <= 32 => {
                    let suffix_lo = pattern.suffix_lo;
                    let suffix_mask_lo = pattern.suffix_mask_lo;
                    ExecuteKernel::new(&self.suffix_short_kernel)
                        .set_arg(&self.words)
                        .set_arg(&self.result)
                        .set_arg(&start_timestamp)
                        .set_arg(&count)
                        .set_arg(&suffix_lo)
                        .set_arg(&suffix_mask_lo)
                        .set_global_work_size(global_work_size)
                        .set_local_work_size(self.work_group_size)
                        .enqueue_nd_range(&self.queue)
                        .context("failed to enqueue OpenCL short suffix kernel")?;
                }
                Mode::Suffix => {
                    let suffix_hi = pattern.suffix_hi;
                    let suffix_lo = pattern.suffix_lo;
                    let suffix_mask_hi = pattern.suffix_mask_hi;
                    ExecuteKernel::new(&self.suffix_long_kernel)
                        .set_arg(&self.words)
                        .set_arg(&self.result)
                        .set_arg(&start_timestamp)
                        .set_arg(&count)
                        .set_arg(&suffix_hi)
                        .set_arg(&suffix_lo)
                        .set_arg(&suffix_mask_hi)
                        .set_global_work_size(global_work_size)
                        .set_local_work_size(self.work_group_size)
                        .enqueue_nd_range(&self.queue)
                        .context("failed to enqueue OpenCL long suffix kernel")?;
                }
            }

            self.queue
                .enqueue_read_buffer(&self.result, CL_BLOCKING, 0, &mut empty, &[])
                .context("failed to read OpenCL result buffer")?;
        }

        if empty[0] == 0 {
            Ok(None)
        } else {
            Ok(Some(GpuHit {
                timestamp: empty[1],
                state: [empty[2], empty[3], empty[4], empty[5], empty[6]],
            }))
        }
    }
}

impl Mode {
    fn as_str(self) -> &'static str {
        match self {
            Self::Prefix => "prefix",
            Self::Suffix => "suffix",
        }
    }
}

impl VanityKey {
    fn new() -> Result<Self> {
        let primary_key =
            Key4::generate_ecc(true, Curve::Ed25519).context("failed to generate primary key")?;

        let mut packet = vec![0x99, 0, 0, 4, 0, 0, 0, 0];
        let packet_length = 6 + primary_key.mpis().serialized_len() as u16;
        packet[1..3].copy_from_slice(&packet_length.to_be_bytes());

        let timestamp = primary_key
            .creation_time()
            .duration_since(UNIX_EPOCH)
            .context("key creation time is before unix epoch")?
            .as_secs() as u32;
        packet[4..8].copy_from_slice(&timestamp.to_be_bytes());
        packet.push(primary_key.pk_algo().into());
        packet.extend(MarshalInto::to_vec(primary_key.mpis())?);

        let words = sha1_words(&packet)?;

        Ok(Self {
            primary_key,
            timestamp,
            words,
        })
    }

    fn armored(mut self, uid: &str) -> Result<ArmoredKey> {
        let creation_time = UNIX_EPOCH + Duration::from_secs(self.timestamp as u64);
        self.primary_key.set_creation_time(creation_time)?;

        let mut signer = self.primary_key.clone().into_keypair()?;
        let primary_packet = Key::V4(self.primary_key);

        let direct_sig = SignatureBuilder::new(SignatureType::DirectKey)
            .set_hash_algo(HashAlgorithm::SHA512)
            .set_features(Features::sequoia())?
            .set_key_flags(KeyFlags::empty().set_certification().set_signing())?
            .set_signature_creation_time(creation_time)?
            .set_key_validity_period(None)?
            .set_preferred_hash_algorithms(vec![HashAlgorithm::SHA512, HashAlgorithm::SHA256])?
            .set_preferred_symmetric_algorithms(vec![
                SymmetricAlgorithm::AES256,
                SymmetricAlgorithm::AES128,
            ])?
            .sign_direct_key(&mut signer, Some(primary_packet.parts_as_public()))?;

        let mut cert = Cert::from_packets(
            vec![Packet::SecretKey(primary_packet), direct_sig.clone().into()].into_iter(),
        )?;

        let uid_packet = UserID::from(uid);
        let uid_sig = uid_packet.bind(
            &mut signer,
            &cert,
            SignatureBuilder::from(direct_sig)
                .set_signature_creation_time(creation_time)?
                .set_revocation_key(vec![])?
                .set_type(SignatureType::PositiveCertification)
                .set_hash_algo(HashAlgorithm::SHA512),
        )?;
        cert = cert.insert_packets(vec![Packet::from(uid_packet), uid_sig.into()])?;

        let mut subkey = Key4::<SecretParts, PrimaryRole>::generate_ecc(false, Curve::Cv25519)?
            .parts_into_secret()?
            .role_into_subordinate();
        subkey.set_creation_time(creation_time)?;
        let subkey_packet = Key::V4(subkey);
        let subkey_sig = subkey_packet.bind(
            &mut signer,
            &cert,
            SignatureBuilder::new(SignatureType::SubkeyBinding)
                .set_signature_creation_time(creation_time)?
                .set_hash_algo(HashAlgorithm::SHA512)
                .set_features(Features::sequoia())?
                .set_key_flags(KeyFlags::empty().set_storage_encryption())?
                .set_key_validity_period(None)?,
        )?;
        cert = cert.insert_packets(vec![Packet::SecretSubkey(subkey_packet), subkey_sig.into()])?;

        let public = String::from_utf8(SerializeInto::to_vec(&cert.armored())?)?;
        let secret_bytes = SerializeInto::to_vec(&cert.as_tsk())?;
        let mut writer = Writer::new(Vec::new(), Kind::SecretKey)?;
        writer.write_all(&secret_bytes)?;
        let secret = String::from_utf8(writer.finalize()?)?;

        Ok(ArmoredKey { public, secret })
    }
}

impl Pattern {
    fn parse(pattern: &str) -> Result<Self> {
        let pattern = pattern.trim();
        let pattern = pattern
            .strip_prefix("0x")
            .or_else(|| pattern.strip_prefix("0X"))
            .unwrap_or(pattern);
        let text = pattern
            .chars()
            .filter(|c| !c.is_ascii_whitespace() && *c != ':' && *c != '_')
            .collect::<String>()
            .to_ascii_uppercase();

        if text.is_empty() {
            bail!("pattern cannot be empty");
        }

        if text.len() > 16 {
            bail!("pattern cannot be longer than a long key id (16 hex chars)");
        }

        if !text.chars().all(|c| c.is_ascii_hexdigit()) {
            bail!("pattern must be hex, e.g. 0xC0FFEE");
        }

        let mut value = 0_u64;
        for byte in text.bytes() {
            value = (value << 4)
                | match byte {
                    b'0'..=b'9' => u64::from(byte - b'0'),
                    b'A'..=b'F' => u64::from(byte - b'A' + 10),
                    _ => unreachable!(),
                };
        }

        let len = text.len();
        let bits = (len * 4) as u32;
        let value_lo = value as u32;
        let value_hi = (value >> 32) as u32;

        let (prefix_hi, prefix_lo) = if bits <= 32 {
            (0, value_lo)
        } else {
            let low_bits = bits - 32;
            let low_mask = if low_bits == 32 {
                u64::MAX
            } else {
                (1_u64 << low_bits) - 1
            };
            ((value >> low_bits) as u32, (value & low_mask) as u32)
        };

        let (suffix_mask_hi, suffix_mask_lo) = if bits <= 32 {
            let mask = if bits == 32 {
                u32::MAX
            } else {
                ((1_u64 << bits) - 1) as u32
            };
            (0, mask)
        } else {
            let high_bits = bits - 32;
            let mask = if high_bits == 32 {
                u32::MAX
            } else {
                ((1_u64 << high_bits) - 1) as u32
            };
            (mask, u32::MAX)
        };

        Ok(Self {
            text,
            len,
            bits,
            prefix_hi,
            prefix_lo,
            suffix_hi: value_hi,
            suffix_lo: value_lo,
            suffix_mask_hi,
            suffix_mask_lo,
        })
    }
}

fn sha1_words(input: &[u8]) -> Result<[u32; 16]> {
    if input.len() >= 56 {
        bail!("fingerprint packet is too large for the gpu sha1 path");
    }

    let mut blocks = [0_u8; 64];
    blocks[..input.len()].copy_from_slice(input);
    blocks[input.len()] = 0x80;

    let bit_len = (input.len() as u64) * 8;
    blocks[56..64].copy_from_slice(&bit_len.to_be_bytes());

    let mut words = [0_u32; 16];
    for (word, bytes) in words.iter_mut().zip(blocks.chunks_exact(4)) {
        *word = u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    }

    Ok(words)
}

fn sha1_state_to_hex(state: [u32; 5]) -> String {
    let mut bytes = [0_u8; 20];

    for (chunk, word) in bytes.chunks_exact_mut(4).zip(state) {
        chunk.copy_from_slice(&word.to_be_bytes());
    }

    hex_upper(&bytes)
}

fn hex_upper(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    let mut out = String::with_capacity(bytes.len() * 2);

    for byte in bytes {
        out.push(HEX[(byte >> 4) as usize] as char);
        out.push(HEX[(byte & 0x0f) as usize] as char);
    }

    out
}

fn round_up(value: usize, multiple: usize) -> usize {
    value.div_ceil(multiple) * multiple
}

fn print_status(started: Instant, attempts: u64) {
    let seconds = started.elapsed().as_secs_f64().max(0.001);
    eprint!(
        "\rattempts: {attempts}  rate: {:.0}/s  elapsed: {:.0}s",
        attempts as f64 / seconds,
        seconds,
    );
    let _ = io::stderr().flush();
}

fn write_new(path: &Path, contents: &str) -> Result<()> {
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .with_context(|| format!("failed to create {}", path.display()))?;
    file.write_all(contents.as_bytes())?;
    Ok(())
}
