// Writes dist/manifest.json: the size and SHA-256 of each model file in dist/, which Pi Pocket checks before
// it uses one. Usage: node scripts/manifest.mjs <version>
import { createHash } from "node:crypto";
import { readFileSync, statSync, writeFileSync } from "node:fs";
import { join } from "node:path";

const FILES = [
    "text_conditioner_fp16.onnx",
    "lm_main_fp16.onnx",
    "lm_flow_fp16.onnx",
    "mimi_decoder_fp16.onnx",
    "bos_before_voice.f32",
    "pippen_prompt_5s.f32",
    "vocab.json",
    "token_scores.json",
    "bundle.json",
];
const version = process.argv[2];

if (!/^\d+\.\d+\.\d+$/.test(version ?? "")) {
    throw new Error("Usage: node scripts/manifest.mjs <version>, such as 0.1.0");
}

const dist = join(import.meta.dirname, "..", "dist");
const files = Object.fromEntries(
    FILES.map((name) => {
        const path = join(dist, name);

        return [
            name,
            {
                bytes: statSync(path).size,
                sha256: createHash("sha256").update(readFileSync(path)).digest("hex"),
            },
        ];
    }),
);
const manifest = {
    schemaVersion: 1,
    name: "pippen-voice",
    version,
    model: "pocket-tts-18m-drifting-fp16",
    sampleRate: 24000,
    files,
};
const text = `${JSON.stringify(manifest, null, 2)}\n`;

writeFileSync(join(dist, "manifest.json"), text);
console.log(
    `manifest.json: ${Buffer.byteLength(text)} bytes, sha256 ${createHash("sha256").update(text).digest("hex")}`,
);
