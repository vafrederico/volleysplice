// WebCodecs needs progressive, one-picture-per-packet AVC for the PTS check
// below. Mediabunny has separate interlaced decoder workarounds. Recognize only
// a single, ordinary 8-bit 4:2:0 SPS and leave everything else to that sink.
function isProgressiveSps(sps: Uint8Array): boolean {
  if ((sps[0] & 0x9f) !== 7 || !(sps[0] & 0x60) || ![66, 77, 100].includes(sps[1])) return false;
  const data = new Uint8Array(sps.length);
  let length = 0;
  for (let i = 0; i < sps.length; i++) {
    if (sps[i] === 3 && i >= 2 && sps[i - 1] === 0 && sps[i - 2] === 0) continue;
    data[length++] = sps[i];
  }
  let cursor = 32; // NAL header, profile, constraints, level
  const bit = () => {
    if (cursor >= length * 8) throw new Error("Truncated AVC configuration");
    const offset = cursor++;
    return (data[offset >> 3] >> (7 - (offset & 7))) & 1;
  };
  const unsignedExpGolomb = () => {
    let zeros = 0;
    while (!bit()) {
      if (++zeros > 31) throw new Error("Invalid AVC configuration");
    }
    let value = 1;
    for (let i = 0; i < zeros; i++) value = value * 2 + bit();
    return value - 1;
  };
  unsignedExpGolomb(); // seq_parameter_set_id
  if (sps[1] === 100) {
    if (unsignedExpGolomb() !== 1 || unsignedExpGolomb() || unsignedExpGolomb()) return false;
    bit(); // qpprime_y_zero_transform_bypass_flag
    if (bit()) return false; // custom scaling matrices
  }
  unsignedExpGolomb(); // log2_max_frame_num_minus4
  const pictureOrder = unsignedExpGolomb();
  if (pictureOrder === 0) unsignedExpGolomb();
  else if (pictureOrder !== 2) return false;
  unsignedExpGolomb(); // max_num_ref_frames
  bit(); // gaps_in_frame_num_value_allowed_flag
  unsignedExpGolomb(); // picture width
  unsignedExpGolomb(); // picture height
  return bit() === 1; // frame_mbs_only_flag
}

/** NAL length field width from an eligible AVCDecoderConfigurationRecord. */
export function progressiveAvcLengthSize(config: VideoDecoderConfig): number | null {
  const description = config.description;
  if (!config.codec.startsWith("avc1.") || !description) return null;
  const data = ArrayBuffer.isView(description)
    ? new Uint8Array(description.buffer, description.byteOffset, description.byteLength)
    : new Uint8Array(description);
  if (data.length < 9 || data[0] !== 1 || (data[4] & 0xfc) !== 0xfc || data[5] !== 0xe1) return null;
  const width = (data[4] & 3) + 1;
  const end = 8 + data[6] * 256 + data[7];
  if (width === 3 || end >= data.length || !data[end]) return null;
  let offset = end + 1;
  for (let i = 0; i < data[end]; i++) {
    if (offset + 2 > data.length) return null;
    const length = data[offset] * 256 + data[offset + 1];
    offset += 2;
    if (length < 2 || offset + length > data.length || (data[offset] & 0x9f) !== 8) return null;
    offset += length;
  }
  try {
    return isProgressiveSps(data.subarray(8, end)) ? width : null;
  } catch {
    return null;
  }
}

/** Check every NAL unit, including multi-slice frames. Never skip a parameter
 * set, SEI packet, extension or malformed length prefix as disposable. */
export function classifyAvcPacket(data: Uint8Array, width: number, kind: "disposable" | "idr"): boolean {
  if (width !== 1 && width !== 2 && width !== 4) return false;
  let slice = false;
  for (let i = 0; i < data.length;) {
    if (i + width > data.length) return false;
    let length = 0;
    for (let j = 0; j < width; j++) length = length * 256 + data[i++];
    if (length < 2 || i + length > data.length) return false;
    const header = data[i];
    // Full-byte match also checks forbidden_zero_bit and nal_ref_idc.
    if (header !== 9 && header !== 12) { // ignore AUD and filler
      if (kind === "disposable" && header === 1) slice = true;
      else if (kind === "idr" && (header & 0x9f) === 5 && (header & 0x60)) slice = true;
      else if (kind !== "idr" || header !== 6) return false; // allow SEI only at IDR
    }
    i += length;
  }
  return slice;
}

/** Keep both neighbors of every target in *presentation* order, even if a
 * B-picture arrived after its references. The global neighbors are included
 * in the union of the per-batch neighbors regardless of how we split packets. */
export function bracketTimestamps(
  pts: number[],
  targets: readonly number[],
  end: number,
): Set<number> {
  const times = pts.filter(t => t < end).sort((a, b) => a - b);
  const retained = new Set<number>();
  if (!times.length || !targets.length) return retained;
  let lo = 0;
  let hi = targets.length;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (targets[mid] < times[0]) lo = mid + 1;
    else hi = mid;
  }
  if (lo > 0) retained.add(times[0]);
  let right = 0;
  for (let i = lo; i < targets.length; i++) {
    const t = targets[i];
    while (right < times.length && times[right] < t) right++;
    if (right === times.length) {
      retained.add(times[right - 1]);
      break;
    }
    if (right > 0 && times[right] !== t) retained.add(times[right - 1]);
    retained.add(times[right]);
  }
  return retained;
}
