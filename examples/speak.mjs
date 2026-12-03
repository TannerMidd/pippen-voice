// Minimal CPU runner for Pippen Voice (Pocket-TTS 18.2M FP16 ONNX, zero Python, zero mimi_encoder).
// Usage: node examples/speak.mjs <model-dir> "<text>" <out.wav> [threads=2] [seed=42]
import { readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import ort from "onnxruntime-node";

const [modelDir, textArg, outWav, threadsArg, seedArg] = process.argv.slice(2);
if (!modelDir || !textArg || !outWav) {
    console.error('Usage: node examples/speak.mjs <model-dir> "<text>" <out.wav> [threads=2] [seed=42]');
    process.exit(1);
}
const THREADS = Number.parseInt(threadsArg ?? "2", 10);
const SEED = Number.parseInt(seedArg ?? "42", 10);

// Pure-JS SentencePiece Unigram Viterbi tokenizer (zero native dependencies).
class SpUnigramTokenizer {
    constructor(vocabPath, scoresPath) {
        this.vocab = JSON.parse(readFileSync(vocabPath, "utf8"));
        this.scores = JSON.parse(readFileSync(scoresPath, "utf8"));
        this.unkId = this.vocab["<unk>"] ?? 0;
        this.maxLen = Math.max(...Object.keys(this.vocab).map((k) => k.length));
    }
    encode(text) {
        let s = text.trim().replace(/\s+/g, " ").replace(/[–—]/g, ",").replace(/[’‘]/g, "'");
        if (!s) return [];
        if (!/[.!?]$/.test(s)) s += ".";
        s = "\u2581" + s.replace(/ /g, "\u2581");
        const n = s.length;
        const best = new Float64Array(n + 1).fill(-Infinity);
        const prev = new Int32Array(n + 1).fill(-1);
        const tokId = new Int32Array(n + 1).fill(this.unkId);
        best[0] = 0;
        for (let i = 0; i < n; i++) {
            if (!Number.isFinite(best[i])) continue;
            const maxJ = Math.min(n, i + this.maxLen);
            let matched = false;
            for (let j = i + 1; j <= maxJ; j++) {
                const piece = s.slice(i, j);
                const id = this.vocab[piece];
                if (id !== undefined) {
                    matched = true;
                    const sc = best[i] + (this.scores[piece] ?? -10.0);
                    if (sc > best[j]) {
                        best[j] = sc;
                        prev[j] = i;
                        tokId[j] = id;
                    }
                }
            }
            if (!matched && best[i] - 20.0 > best[i + 1]) {
                best[i + 1] = best[i] - 20.0;
                prev[i + 1] = i;
                tokId[i + 1] = this.unkId;
            }
        }
        const ids = [];
        for (let cur = n; cur > 0; cur = prev[cur]) ids.push(tokId[cur]);
        return ids.reverse();
    }
}

function makeRng(seed) {
    let s = seed >>> 0;
    const next = () => {
        s = (s * 1664525 + 1013904223) >>> 0;
        return (s + 0.5) / 4294967296;
    };
    return () => Math.sqrt(-2 * Math.log(Math.max(1e-12, next()))) * Math.cos(2 * Math.PI * next());
}

function initStates(meta) {
    const st = {};
    for (const item of meta) {
        const sz = item.shape.reduce((a, b) => a * b, 1);
        if (item.dtype === "bool") {
            const arr = new Uint8Array(sz);
            if (item.fill === "ones") arr.fill(1);
            st[`state_${item.index}`] = new ort.Tensor("bool", arr, item.shape);
        } else if (item.dtype === "int64") {
            st[`state_${item.index}`] = new ort.Tensor("int64", new BigInt64Array(sz), item.shape);
        } else {
            const arr = new Float32Array(sz);
            if (item.fill === "nan") arr.fill(NaN);
            st[`state_${item.index}`] = new ort.Tensor("float32", arr, item.shape);
        }
    }
    return st;
}

function cloneStates(st) {
    const out = {};
    for (const [k, t] of Object.entries(st)) {
        out[k] = new ort.Tensor(t.type, new t.data.constructor(t.data), [...t.dims]);
    }
    return out;
}

function readF32(filePath) {
    const buf = readFileSync(filePath);
    return new Float32Array(buf.buffer, buf.byteOffset, buf.byteLength / 4);
}

function writeWavPcm16(filePath, samples, sampleRate) {
    const n = samples.length;
    const buf = Buffer.alloc(44 + n * 2);
    buf.write("RIFF", 0);
    buf.writeUInt32LE(36 + n * 2, 4);
    buf.write("WAVE", 8);
    buf.write("fmt ", 12);
    buf.writeUInt32LE(16, 16);
    buf.writeUInt16LE(1, 20);
    buf.writeUInt16LE(1, 22);
    buf.writeUInt32LE(sampleRate, 24);
    buf.writeUInt32LE(sampleRate * 2, 28);
    buf.writeUInt16LE(2, 32);
    buf.writeUInt16LE(16, 34);
    buf.write("data", 36);
    buf.writeUInt32LE(n * 2, 40);
    for (let i = 0; i < n; i++) {
        buf.writeInt16LE(Math.round(Math.max(-1, Math.min(1, samples[i])) * 32767), 44 + i * 2);
    }
    writeFileSync(filePath, buf);
}

const tLoad0 = performance.now();
const bundle = JSON.parse(readFileSync(join(modelDir, "bundle.json"), "utf8"));
const sessOpts = {
    executionProviders: ["cpu"],
    intraOpNumThreads: THREADS,
    interOpNumThreads: 1,
    graphOptimizationLevel: "all",
};

const [textCond, lmMain, lmFlow, decoder] = await Promise.all([
    ort.InferenceSession.create(join(modelDir, "text_conditioner_fp16.onnx"), sessOpts),
    ort.InferenceSession.create(join(modelDir, "lm_main_fp16.onnx"), sessOpts),
    ort.InferenceSession.create(join(modelDir, "lm_flow_fp16.onnx"), sessOpts),
    ort.InferenceSession.create(join(modelDir, "mimi_decoder_fp16.onnx"), sessOpts),
]);

const tok = new SpUnigramTokenizer(join(modelDir, bundle.tokenizer.vocab), join(modelDir, bundle.tokenizer.scores));
const { d_model: dModel, ldim, sample_rate: sampleRate } = bundle;
const emptySeq = new ort.Tensor("float32", new Float32Array(0), [1, 0, ldim]);
const emptyEmb = new ort.Tensor("float32", new Float32Array(0), [1, 0, dModel]);

// Prefill reusable Pippen speaker KV-cache once at startup.
const bosArr = readF32(join(modelDir, bundle.bos_before_voice_file));
const promptArr = readF32(join(modelDir, bundle.voice_prompt_file));
const prefix = new Float32Array(bosArr.length + promptArr.length);
prefix.set(bosArr, 0);
prefix.set(promptArr, bosArr.length);

let baseKv = initStates(bundle.lm_states);
const prefillOut = await lmMain.run({
    sequence: emptySeq,
    text_embeddings: new ort.Tensor("float32", prefix, [1, prefix.length / dModel, dModel]),
    ...baseKv,
});
for (let i = 0; i < bundle.lm_states.length; i++) baseKv[`state_${i}`] = prefillOut[`out_state_${i}`];
const loadMs = +(performance.now() - tLoad0).toFixed(1);

async function synthChunk(chunkText, seed) {
    const t0 = performance.now();
    const randn = makeRng(seed);
    const ids = tok.encode(chunkText);
    const textEmb = (
        await textCond.run({
            token_ids: new ort.Tensor("int64", BigInt64Array.from(ids.map(BigInt)), [1, ids.length]),
        })
    ).embeddings;

    const lmStates = cloneStates(baseKv);
    const tOut = await lmMain.run({ sequence: emptySeq, text_embeddings: textEmb, ...lmStates });
    for (let i = 0; i < bundle.lm_states.length; i++) lmStates[`state_${i}`] = tOut[`out_state_${i}`];

    const decStates = initStates(bundle.dec_states);
    let prevLat = new Float32Array(ldim).fill(NaN);
    const pending = [];
    const pcmChunks = [];
    let ttfaMs = null;
    let eosSeen = -1;
    const maxFrames = Math.max(30, Math.min(350, ids.length * 6 + 25));
    const noiseStd = Math.sqrt(bundle.default_temperature);

    async function flushDec() {
        const k = pending.length;
        if (!k) return;
        const flat = new Float32Array(k * ldim);
        for (let i = 0; i < k; i++) flat.set(pending[i], i * ldim);
        pending.length = 0;
        const dOut = await decoder.run({ latent: new ort.Tensor("float32", flat, [1, k, ldim]), ...decStates });
        for (let i = 0; i < bundle.dec_states.length; i++) decStates[`state_${i}`] = dOut[`out_state_${i}`];
        const pcm = new Float32Array(dOut.audio.data);
        if (pcmChunks.length === 0) {
            const nFade = Math.min(120, pcm.length);
            for (let i = 0; i < nFade; i++) pcm[i] *= i / nFade;
            ttfaMs = +(performance.now() - t0).toFixed(1);
        }
        pcmChunks.push(pcm);
    }

    for (let step = 0; step < maxFrames; step++) {
        const sOut = await lmMain.run({
            sequence: new ort.Tensor("float32", prevLat, [1, 1, ldim]),
            text_embeddings: emptyEmb,
            ...lmStates,
        });
        for (let i = 0; i < bundle.lm_states.length; i++) lmStates[`state_${i}`] = sOut[`out_state_${i}`];
        const x = new Float32Array(ldim);
        for (let i = 0; i < ldim; i++) x[i] = randn() * noiseStd;
        const fOut = await lmFlow.run({ c: sOut.conditioning, x: new ort.Tensor("float32", x, [1, ldim]) });
        prevLat = new Float32Array(fOut.latent.data);
        pending.push(prevLat);
        if (pending.length >= (pcmChunks.length === 0 ? 1 : 6)) await flushDec();
        if (eosSeen < 0 && sOut.eos_logit.data[0] > bundle.default_eos_threshold) eosSeen = step;
        if (eosSeen >= 0 && step >= eosSeen + 2) break;
    }
    await flushDec();

    const full = new Float32Array(pcmChunks.reduce((a, b) => a + b.length, 0));
    let off = 0;
    for (const c of pcmChunks) {
        full.set(c, off);
        off += c.length;
    }
    return { samples: full, ttfaMs };
}

// Group sentences up to ~38 words per chunk to preserve natural multi-sentence pacing.
const rawSents = textArg.trim().match(/[^.!?]+[.!?]+|[^.!?]+$/g)?.map((s) => s.trim()).filter(Boolean) ?? [textArg.trim()];
const textChunks = [];
let cur = "";
for (const s of rawSents) {
    if (cur && cur.split(/\s+/).length + s.split(/\s+/).length > 38) {
        textChunks.push(cur);
        cur = s;
    } else {
        cur = cur ? `${cur} ${s}` : s;
    }
}
if (cur) textChunks.push(cur);

const tGen0 = performance.now();
const parts = [];
let firstTtfa = null;
for (let i = 0; i < textChunks.length; i++) {
    const r = await synthChunk(textChunks[i], SEED + i);
    if (firstTtfa === null) firstTtfa = r.ttfaMs;
    parts.push(r.samples);
    if (i + 1 < textChunks.length) parts.push(new Float32Array(Math.round(0.22 * sampleRate)));
}
const genMs = +(performance.now() - tGen0).toFixed(1);
const full = new Float32Array(parts.reduce((a, b) => a + b.length, 0));
let off = 0;
for (const p of parts) {
    full.set(p, off);
    off += p.length;
}
writeWavPcm16(outWav, full, sampleRate);

const durSec = +(full.length / sampleRate).toFixed(3);
const rtf = +(genMs / 1000 / durSec).toFixed(4);
const wpm = +(textArg.trim().split(/\s+/).length / (durSec / 60)).toFixed(1);
console.log(
    JSON.stringify({
        outWav,
        sampleRate,
        threads: THREADS,
        loadMs,
        ttfaMs: firstTtfa,
        genMs,
        durSec,
        rtf,
        xRT: +(1 / rtf).toFixed(2),
        wpm,
        peakRssMB: +(process.memoryUsage().rss / (1024 * 1024)).toFixed(1),
    }),
);
