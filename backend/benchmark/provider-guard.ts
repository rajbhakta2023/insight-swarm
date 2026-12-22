/** Closed-evidence experiment transport. No provider calls without a durable reservation. */
import { createHash, randomUUID } from 'node:crypto';
import { closeSync, existsSync, fsyncSync, mkdirSync, openSync, readFileSync, renameSync, unlinkSync, writeFileSync } from 'node:fs';
import { dirname, isAbsolute } from 'node:path';

export interface GuardConfig {
	version: 1;
	campaignId: string;
	capUsd: number;
	ledgerPath: string;
	pricingReference: string;
	pricingCheckedAt: string;
	vertex?: { project: string; location: string; embeddingLocation: string; accessTokenEnv: string };
	generation: { model: string; inputUsdPerMillion: number; outputUsdPerMillion: number; maxInputTokens: number; maxOutputTokens: number; maxRequestBytes: number };
	embedding: { model: string; inputUsdPerMillion: number; maxInputTokens: number; maxRequestBytes: number };
}
type Receipt = { id: string; kind: string; model: string; requestSha256: string; reservedMicros: number; chargedMicros: number; status: 'reserved' | 'complete' | 'ambiguous'; usage?: Record<string, number>; httpStatus?: number };
type Ledger = { version: 1; manifestSha256: string; capMicros: number; frozen: boolean; receipts: Receipt[] };
export const sha256 = (text: string) => createHash('sha256').update(text).digest('hex');
const fail = (message: string): never => { throw new Error(`benchmark_guard_${message}`); };

export function validateGuardConfig(config: GuardConfig): void {
	if (config.version !== 1 || !/^[a-zA-Z0-9_-]{1,100}$/.test(config.campaignId) || !isAbsolute(config.ledgerPath)
		|| !Number.isFinite(config.capUsd) || config.capUsd <= 0 || config.capUsd > 20
		|| !config.pricingReference || !/^\d{4}-\d{2}-\d{2}/.test(config.pricingCheckedAt)) fail('invalid_manifest');
	for (const [kind, value] of Object.entries({ generation: config.generation, embedding: config.embedding })) {
		if (!/^[a-z0-9._-]+$/.test(value.model) || !Number.isFinite(value.inputUsdPerMillion) || value.inputUsdPerMillion <= 0
			|| !Number.isSafeInteger(value.maxInputTokens) || value.maxInputTokens < 8192
			|| !Number.isSafeInteger(value.maxRequestBytes) || value.maxRequestBytes <= 0
			|| value.maxRequestBytes + 8192 > value.maxInputTokens) fail(`invalid_${kind}_bounds`);
	}
	if (!Number.isFinite(config.generation.outputUsdPerMillion) || config.generation.outputUsdPerMillion <= 0
		|| !Number.isSafeInteger(config.generation.maxOutputTokens) || config.generation.maxOutputTokens < 1
		|| config.generation.maxOutputTokens > 32768) fail('invalid_output_bounds');
	if (config.vertex && (!/^\d{6,20}$/.test(config.vertex.project) || !/^[a-z0-9-]+$/.test(config.vertex.location)
		|| !/^[a-z0-9-]+$/.test(config.vertex.embeddingLocation) || !/^SWARM_[A-Z_]+$/.test(config.vertex.accessTokenEnv))) fail('invalid_vertex_binding');
}

export class ProviderGuard {
	readonly config: GuardConfig;
	readonly manifestSha256: string;
	private readonly nativeFetch: typeof fetch;
	constructor(config: GuardConfig, nativeFetch: typeof fetch = globalThis.fetch.bind(globalThis)) {
		validateGuardConfig(config);
		this.config = structuredClone(config);
		this.manifestSha256 = sha256(JSON.stringify(this.config));
		this.nativeFetch = nativeFetch;
		this.update(() => {});
	}
	private update<T>(fn: (ledger: Ledger) => T): T {
		const path = this.config.ledgerPath;
		mkdirSync(dirname(path), { recursive: true, mode: 0o700 });
		let lock: number;
		try { lock = openSync(`${path}.lock`, 'wx', 0o600); } catch { return fail('ledger_locked'); }
		try {
			const ledger: Ledger = existsSync(path) ? JSON.parse(readFileSync(path, 'utf8')) : {
				version: 1, manifestSha256: this.manifestSha256, capMicros: Math.floor(this.config.capUsd * 1e6), frozen: false, receipts: [],
			};
			if (ledger.version !== 1 || ledger.manifestSha256 !== this.manifestSha256
				|| ledger.capMicros !== Math.floor(this.config.capUsd * 1e6) || !Array.isArray(ledger.receipts)) fail('ledger_binding_changed');
			for (const row of ledger.receipts) {
				if (!Number.isSafeInteger(row.chargedMicros) || row.chargedMicros < 0 || row.chargedMicros > row.reservedMicros) fail('ledger_receipt_changed');
			}
			const result = fn(ledger);
			const temporary = `${path}.${randomUUID()}.tmp`;
			const temporaryFd = openSync(temporary, 'wx', 0o600);
			try { writeFileSync(temporaryFd, `${JSON.stringify(ledger, null, 2)}\n`); fsyncSync(temporaryFd); }
			finally { closeSync(temporaryFd); }
			renameSync(temporary, path);
			const directoryFd = openSync(dirname(path), 'r');
			try { fsyncSync(directoryFd); } finally { closeSync(directoryFd); }
			return result;
		} finally { closeSync(lock); unlinkSync(`${path}.lock`); }
	}
	read(): Ledger { return this.update((ledger) => structuredClone(ledger)); }
	private reserve(kind: string, model: string, body: string): Receipt {
		const price = kind === 'embedding' ? this.config.embedding : this.config.generation;
		// Reserve the entire bound input window, not a token estimate. The wire
		// byte ceiling plus 8192 tokens of overhead must fit that bound.
		const reservedMicros = Math.ceil(price.maxInputTokens * price.inputUsdPerMillion
			+ (kind === 'generation' ? this.config.generation.maxOutputTokens * this.config.generation.outputUsdPerMillion : 0));
		return this.update((ledger) => {
			if (ledger.frozen || ledger.receipts.reduce((n, row) => n + row.chargedMicros, 0) + reservedMicros > ledger.capMicros) fail('budget_exhausted');
			const row: Receipt = { id: randomUUID(), kind, model, requestSha256: sha256(body), reservedMicros, chargedMicros: reservedMicros, status: 'reserved' };
			ledger.receipts.push(row);
			return structuredClone(row);
		});
	}
	private settle(receipt: Receipt, response: Response, body: string): void {
		let usage: Record<string, number> | undefined;
		try {
			const objects = body.startsWith('data:') ? body.split('\n').filter((line) => line.startsWith('data:')).map((line) => JSON.parse(line.slice(5))) : [JSON.parse(body)];
			for (const object of objects) if (object.usageMetadata) usage = object.usageMetadata;
		} catch { /* Incomplete or unrecognized usage keeps the full reservation. */ }
		this.update((ledger) => {
			const row = ledger.receipts.find((candidate) => candidate.id === receipt.id)!;
			row.httpStatus = response.status;
			row.status = 'ambiguous';
			if (!response.ok || !usage) return;
			const input = usage.promptTokenCount;
			const output = (usage.candidatesTokenCount ?? 0) + (usage.thoughtsTokenCount ?? 0);
			const price = receipt.kind === 'embedding' ? this.config.embedding : this.config.generation;
			if (!Number.isSafeInteger(input) || input < 0 || !Number.isSafeInteger(output) || output < 0
				|| input > price.maxInputTokens || (receipt.kind === 'generation' && output > this.config.generation.maxOutputTokens)) {
				ledger.frozen = true; return;
			}
			const actual = Math.ceil(input * price.inputUsdPerMillion
				+ (receipt.kind === 'generation' ? output * this.config.generation.outputUsdPerMillion : 0));
			if (actual > receipt.reservedMicros) { ledger.frozen = true; return; }
			if (receipt.kind === 'generation' && !Number.isSafeInteger(usage.candidatesTokenCount)) return;
			row.status = 'complete'; row.usage = usage; row.chargedMicros = actual;
		});
	}
	fetch: typeof fetch = async (input, init) => {
		const request = new Request(input, init);
		const url = new URL(request.url);
		const endpoint = /^\/(v1beta|v1)\/models\/([a-z0-9._-]+):(generateContent|streamGenerateContent|embedContent|batchEmbedContents)$/.exec(url.pathname);
		if (!endpoint) return fail('network_not_allowlisted');
		if (url.protocol !== 'https:' || url.hostname !== 'generativelanguage.googleapis.com' || url.port || request.method !== 'POST') fail('network_not_allowlisted');
		const kind = ['embedContent', 'batchEmbedContents'].includes(endpoint[3]) ? 'embedding' : 'generation';
		const price = kind === 'embedding' ? this.config.embedding : this.config.generation;
		if (endpoint[2] !== price.model) fail('model_not_allowlisted');
		const body = await request.clone().text();
		if (Buffer.byteLength(body) > price.maxRequestBytes) fail('request_too_large');
		let parsed: Record<string, any>;
		try { parsed = JSON.parse(body); } catch { return fail('request_not_json'); }
		if (endpoint[3] === 'batchEmbedContents') {
			if (!Array.isArray(parsed.requests) || parsed.requests.length !== 1 || parsed.requests[0].model !== `models/${price.model}`) fail('embedding_batch_not_single');
			parsed = parsed.requests[0];
		}
		if (/"(?:googleSearch|google_search|googleSearchRetrieval|retrieval|urlContext|codeExecution|computerUse|inlineData|fileData|inline_data|file_data|cachedContent)"\s*:/.test(body)) fail('external_tool_or_media_forbidden');
		if (parsed.tools && (!Array.isArray(parsed.tools) || parsed.tools.some((tool: any) => !tool || Object.keys(tool).some((key) => key !== 'functionDeclarations') || !Array.isArray(tool.functionDeclarations)))) fail('external_tool_or_media_forbidden');
		if (kind === 'generation') {
			const output = parsed.generationConfig?.maxOutputTokens;
			if (parsed.generationConfig?.candidateCount !== undefined && parsed.generationConfig.candidateCount !== 1) fail('multiple_candidates_forbidden');
			if (!Number.isSafeInteger(output) || output < 1 || output > this.config.generation.maxOutputTokens) fail('output_limit_required');
			// Output includes reasoning tokens. Disable dynamic thinking in this
			// bounded comparison; unsupported models fail rather than retry freely.
			if (parsed.generationConfig?.thinkingConfig?.thinkingBudget !== 0) fail('explicit_zero_thinking_required');
		}
		const receipt = this.reserve(kind, endpoint[2], body);
		const artifactDirectory = `${dirname(this.config.ledgerPath)}/provider-responses`;
		mkdirSync(artifactDirectory, { recursive: true, mode: 0o700 });
		writeFileSync(`${artifactDirectory}/${receipt.id}.request.json`, body, { flag: 'wx', mode: 0o600 });
		try {
			let providerRequest = request;
			const vertex = this.config.vertex;
			if (vertex) {
				const token = process.env[vertex.accessTokenEnv];
				if (!token || /\s/.test(token)) fail('vertex_token_missing');
				const location = kind === 'embedding' ? vertex.embeddingLocation : vertex.location;
				const hostname = location === 'global' ? 'aiplatform.googleapis.com' : `${location}-aiplatform.googleapis.com`;
				const operation = kind === 'embedding' ? 'predict' : endpoint[3];
				const target = `https://${hostname}/v1/projects/${vertex.project}/locations/${location}/publishers/google/models/${endpoint[2]}:${operation}${url.searchParams.get('alt') === 'sse' ? '?alt=sse' : ''}`;
				let payload = parsed;
				if (kind === 'embedding') {
					const content = parsed.content?.parts?.map((part: any) => part.text).join('');
					if (typeof content !== 'string' || !content || parsed.content.parts.some((part: any) => typeof part.text !== 'string')) fail('embedding_content_shape');
					payload = { instances: [{ content }], parameters: { outputDimensionality: parsed.outputDimensionality ?? 768, autoTruncate: false } };
				}
				providerRequest = new Request(target, { method: 'POST', headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${token}` }, body: JSON.stringify(payload) });
			}
			const response = await this.nativeFetch(new Request(providerRequest, { redirect: 'error' }));
			const bytes = await response.arrayBuffer();
			if (bytes.byteLength > 4 * 1024 * 1024) fail('response_too_large');
			let text = Buffer.from(bytes).toString('utf8');
			writeFileSync(`${artifactDirectory}/${receipt.id}.response.txt`, text, { flag: 'wx', mode: 0o600 });
			if (vertex && kind === 'embedding' && response.ok) {
				const embedded = JSON.parse(text).predictions?.[0]?.embeddings;
				if (!Array.isArray(embedded?.values) || embedded.statistics?.truncated) fail('vertex_embedding_shape');
				text = JSON.stringify({ embeddings: [{ values: embedded.values }],
					...(Number.isSafeInteger(embedded.statistics?.token_count) ? { usageMetadata: { promptTokenCount: embedded.statistics.token_count } } : {}) });
			}
			this.settle(receipt, response, text);
			const headers = new Headers(response.headers); headers.delete('content-length'); headers.delete('content-encoding');
			return new Response(text, { status: response.status, statusText: response.statusText, headers });
		} catch (error) {
			this.update((ledger) => { ledger.receipts.find((row) => row.id === receipt.id)!.status = 'ambiguous'; });
			throw error;
		}
	};
	install(): () => void {
		const prior = globalThis.fetch;
		globalThis.fetch = this.fetch;
		return () => { globalThis.fetch = prior; };
	}
}
