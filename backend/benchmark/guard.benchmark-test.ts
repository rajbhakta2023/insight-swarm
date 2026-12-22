import assert from 'node:assert/strict';
import { mkdtempSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { ProviderGuard, sha256, type GuardConfig } from './provider-guard.js';
import { RetainedEvidence, clearRetainedEvidence } from './retained-evidence.js';
import { boolFromEnv } from '../infrastructure/env.js';

function config(capUsd = 1): GuardConfig {
	const root = mkdtempSync(join(tmpdir(), 'swarm-guard-test-'));
	return { version: 1, campaignId: 'synthetic-test', capUsd, ledgerPath: join(root, 'ledger.json'),
		pricingReference: 'synthetic fixture, no live pricing claim', pricingCheckedAt: '2026-12-22',
		generation: { model: 'gemini-2.5-flash', inputUsdPerMillion: 0.3, outputUsdPerMillion: 2.5, maxInputTokens: 65536, maxOutputTokens: 4096, maxRequestBytes: 32768 },
		embedding: { model: 'gemini-embedding-001', inputUsdPerMillion: 0.15, maxInputTokens: 32768, maxRequestBytes: 16384 } };
}
const url = 'https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent';
const payload = { contents: [{ role: 'user', parts: [{ text: 'Synthetic test.' }] }], generationConfig: { maxOutputTokens: 4096, thinkingConfig: { thinkingBudget: 0 } } };
const request = (body: object = payload) => new Request(url, { method: 'POST', body: JSON.stringify(body), headers: { 'content-type': 'application/json' } });
const answer = () => new Response(JSON.stringify({ candidates: [{ content: { role: 'model', parts: [{ text: 'Synthetic answer.' }] }, finishReason: 'STOP' }], usageMetadata: { promptTokenCount: 10, candidatesTokenCount: 4, totalTokenCount: 14 } }), { headers: { 'content-type': 'application/json' } });
function evidence(): RetainedEvidence {
	const dir = mkdtempSync(join(tmpdir(), 'swarm-evidence-test-'));
	const text = 'Synthetic retained evidence: a prototype trial was reported, but no paid order was established.';
	writeFileSync(join(dir, 'source.txt'), text);
	writeFileSync(join(dir, 'manifest.json'), JSON.stringify({ version: 1, companyId: 'synthetic', asOf: '2026-12-22', sources: [{ id: 'S1', title: 'Synthetic source', url: 'https://example.test/source', path: 'source.txt', sha256: sha256(text) }] }));
	return new RetainedEvidence(join(dir, 'manifest.json'));
}

test('false string really disables search', () => {
	assert.equal(boolFromEnv(true).parse('false'), false);
	assert.equal(boolFromEnv(true).parse('0'), false);
	assert.throws(() => boolFromEnv(true).parse('maybe'));
});
test('research decision stays bound to the exact source company and date', () => {
	const retained = evidence();
	retained.setReviewContext({ version: 'synthetic' }, { company_id: retained.manifest.companyId, as_of: retained.manifest.asOf });
	assert.throws(() => retained.setReviewContext({}, { company_id: 'another-company', as_of: retained.manifest.asOf }), /company_or_date/);
	assert.throws(() => retained.setReviewContext({}, { company_id: retained.manifest.companyId, as_of: '2030-01-01' }), /company_or_date/);
});
test('concurrent requests and restarts preserve uncertain reservations', async () => {
	const settings = config(0.1); let dispatched = 0;
	const fake: typeof fetch = async () => { dispatched++; throw new Error('synthetic timeout after dispatch'); };
	const guard = new ProviderGuard(settings, fake);
	const results = await Promise.allSettled(Array.from({ length: 4 }, () => guard.fetch(request())));
	assert.equal(dispatched, 3);
	assert.ok(results.some((result) => result.status === 'rejected' && String(result.reason).includes('budget_exhausted')));
	assert.equal(guard.read().receipts.length, 3);
	assert.ok(guard.read().receipts.every((row) => row.status === 'ambiguous' && row.chargedMicros === row.reservedMicros));
	await assert.rejects(new ProviderGuard(settings, fake).fetch(request()), /budget_exhausted/);
	assert.equal(dispatched, 3);
});
test('grounding, unknown network, model and output bounds fail before calls', async () => {
	let calls = 0; const guard = new ProviderGuard(config(), async () => { calls++; return answer(); });
	await assert.rejects(guard.fetch(request({ ...payload, tools: [{ googleSearch: {} }] })), /forbidden/);
	await assert.rejects(guard.fetch('https://example.test'), /not_allowlisted/);
	await assert.rejects(guard.fetch(request({ ...payload, generationConfig: { maxOutputTokens: 5000, thinkingConfig: { thinkingBudget: 0 } } })), /output_limit/);
	await assert.rejects(guard.fetch(request({ ...payload, generationConfig: { maxOutputTokens: 4096 } })), /zero_thinking/);
	await assert.rejects(guard.fetch(request({ ...payload, generationConfig: { ...payload.generationConfig, candidateCount: 2 } })), /multiple_candidates/);
	await assert.rejects(guard.fetch(request({ ...payload, tools: [{ googleMaps: {} }] })), /forbidden/);
	assert.equal(calls, 0); assert.equal(guard.read().receipts.length, 0);
});
test('complete usage reconciles, incomplete usage keeps full hold, bad usage freezes', async () => {
	const guard = new ProviderGuard(config(), async () => answer());
	await guard.fetch(request());
	assert.equal(guard.read().receipts[0].chargedMicros, 13);
	const missing = new ProviderGuard(config(), async () => new Response('{}'));
	await missing.fetch(request());
	assert.equal(missing.read().receipts[0].status, 'ambiguous');
	const invalid = new ProviderGuard(config(), async () => new Response(JSON.stringify({ usageMetadata: { promptTokenCount: 70000, candidatesTokenCount: 1 } })));
	await invalid.fetch(request());
	assert.equal(invalid.read().frozen, true);
	await assert.rejects(invalid.fetch(request()), /budget_exhausted/);
});
test('actual Google SDK generation and embedding hit the installed guard', async () => {
	let generation = 0, embedding = 0;
	const guard = new ProviderGuard(config(), async (input) => {
		const req = input as Request;
		if (req.url.includes(':batchEmbedContents')) { embedding++; return new Response(JSON.stringify({ embeddings: [{ values: [0.1, 0.2] }] })); }
		generation++; return answer();
	});
	const restore = guard.install();
	try {
		const { GoogleGenAI } = await import('@google/genai');
		const client = new GoogleGenAI({ apiKey: 'synthetic-no-live-key' });
		await client.models.generateContent({ model: 'gemini-2.5-flash', contents: 'Synthetic.', config: { maxOutputTokens: 4096, thinkingConfig: { thinkingBudget: 0 } } });
		await client.models.embedContent({ model: 'gemini-embedding-001', contents: 'Synthetic.', config: { outputDimensionality: 768 } });
		assert.equal(generation, 1); assert.equal(embedding, 1); assert.equal(guard.read().receipts.length, 2);
	} finally { restore(); }
});
test('actual upstream ADK one-shot hits guard and retained source references are exact', async () => {
	const retained = evidence(); retained.register();
	const guard = new ProviderGuard(config(), async () => answer());
	const restore = guard.install(); const prior = process.env.GEMINI_API_KEY;
	process.env.GEMINI_API_KEY = 'synthetic-no-live-key';
	try {
		const { adkGenerate } = await import('../application/agents/adk-generate.js');
		const value = await adkGenerate({ model: 'gemini-2.5-flash', systemInstruction: 'Synthetic test only.', userMessage: 'Synthetic.', maxOutputTokens: 4096 });
		assert.equal(value, 'Synthetic answer.'); assert.equal(guard.read().receipts.length, 1);
		retained.validateReferences([{ url: retained.sources[0].url, snippet: retained.sources[0].text }]);
		assert.throws(() => retained.validateReferences([{ url: retained.sources[0].url, snippet: 'An invented paid purchase order.' }]));
		assert.throws(() => retained.read('../private'));
	} finally { restore(); clearRetainedEvidence(); if (prior === undefined) delete process.env.GEMINI_API_KEY; else process.env.GEMINI_API_KEY = prior; }
});
test('Vertex adapter strips API key, uses fixed bearer project and converts embeddings', async () => {
	const settings = config(); settings.vertex = { project: '123456789012', location: 'global', embeddingLocation: 'us-central1', accessTokenEnv: 'SWARM_TEST_TOKEN' };
	process.env.SWARM_TEST_TOKEN = 'synthetic-bearer';
	const guard = new ProviderGuard(settings, async (input) => {
		const req = input as Request;
		assert.equal(req.headers.get('authorization'), 'Bearer synthetic-bearer');
		assert.equal(req.headers.get('x-goog-api-key'), null); assert.ok(req.url.includes('/projects/123456789012/'));
		assert.equal(new URL(req.url).searchParams.get('key'), null);
		if (req.url.endsWith(':predict')) {
			assert.deepEqual((await req.json()).instances, [{ content: 'Synthetic.' }]);
			return new Response(JSON.stringify({ predictions: [{ embeddings: { values: [0.1, 0.2], statistics: { token_count: 3, truncated: false } } }] }));
		}
		return answer();
	});
	const restore = guard.install();
	try {
		const { GoogleGenAI } = await import('@google/genai'); const client = new GoogleGenAI({ apiKey: 'synthetic-no-live-key' });
		const result = await client.models.embedContent({ model: settings.embedding.model, contents: 'Synthetic.', config: { outputDimensionality: 768 } });
		assert.deepEqual(result.embeddings?.[0].values, [0.1, 0.2]);
		await client.models.generateContent({ model: settings.generation.model, contents: 'Synthetic.', config: { maxOutputTokens: 4096, thinkingConfig: { thinkingBudget: 0 } } });
		assert.equal(guard.read().receipts.length, 2);
	} finally { restore(); delete process.env.SWARM_TEST_TOKEN; }
});

test('actual upstream Swarm AdkRunner retries are independently reserved', async () => {
	const retained = evidence(); retained.register();
	let calls = 0;
	const guard = new ProviderGuard(config(), async () => {
		calls++;
		return calls === 1 ? new Response(JSON.stringify({ error: { code: 503, status: 'UNAVAILABLE', message: 'Synthetic retry fixture.' } }), { status: 503 }) : answer();
	});
	const restore = guard.install(); const prior = process.env.GEMINI_API_KEY; process.env.GEMINI_API_KEY = 'synthetic-no-live-key';
	try {
		const { AdkRunner } = await import('../application/agents/adk-runner.js');
		const settings = { agentId: 'operational', model: 'gemini-2.5-flash', systemPrompt: 'Synthetic retry fixture.', maxTurnsPerRound: 3,
			db: { heartbeat: async () => {}, updateAgentStatus: async () => {} }, eventBus: { emit: () => {} },
			rateLimiter: { acquire: async () => {} }, logger: { info: () => {}, warn: () => {}, error: () => {} } };
		const runner = new AdkRunner(settings as unknown as ConstructorParameters<typeof AdkRunner>[0]);
		await runner.run('Synthetic retry fixture.', 1, [], { isRoundReady: () => false, isRunning: () => true });
		assert.equal(calls, 2); assert.equal(guard.read().receipts.length, 2);
		assert.equal(guard.read().receipts[0].status, 'ambiguous'); assert.equal(guard.read().receipts[1].status, 'complete');
	} finally { restore(); clearRetainedEvidence(); if (prior === undefined) delete process.env.GEMINI_API_KEY; else process.env.GEMINI_API_KEY = prior; }
});

test('chunk wrapper uses actual upstream embedding SDK and reserves every bounded chunk', async () => {
	const { ChunkedEmbeddingService } = await import('./chunked-embeddings.js');
	const settings = config(); settings.vertex = { project: '123456789012', location: 'global', embeddingLocation: 'us-central1', accessTokenEnv: 'SWARM_TEST_TOKEN' };
	const previous = { token: process.env.SWARM_TEST_TOKEN, key: process.env.GEMINI_API_KEY,
		database: process.env.DATABASE_URL, rabbit: process.env.RABBITMQ_URL };
	process.env.SWARM_TEST_TOKEN = 'synthetic-bearer'; process.env.GEMINI_API_KEY = 'synthetic-no-live-key';
	process.env.DATABASE_URL = 'postgres://synthetic.test/unused'; process.env.RABBITMQ_URL = 'amqp://synthetic.test';
	const received: string[] = [];
	const guard = new ProviderGuard(settings, async (input) => {
		const req = input as Request;
		assert.ok(req.url.endsWith(':predict'));
		const text = (await req.json()).instances[0].content as string;
		assert.ok(Buffer.byteLength(text) <= 1800); received.push(text);
		const vector = Array.from({ length: 768 }, (_, index) => index === 0 ? 1 : 0);
		return new Response(JSON.stringify({ predictions: [{ embeddings: { values: vector, statistics: { token_count: 10, truncated: false } } }] }));
	});
	const restore = guard.install();
	try {
		const { validateEnv } = await import('../infrastructure/env.js'); validateEnv();
		const { EmbeddingService } = await import('../infrastructure/ai/embeddings.js');
		const service = new ChunkedEmbeddingService(new EmbeddingService());
		const text = 'x'.repeat(3601) + '🦅🧪';
		const vector = await service.generateEmbedding(text);
		assert.equal(received.join(''), text); assert.equal(received.length, 3);
		assert.equal(vector.length, 768); assert.equal(Math.hypot(...vector), 1);
		assert.equal(guard.read().receipts.length, 3);
		assert.ok(guard.read().receipts.every((row) => row.kind === 'embedding' && row.status === 'complete'));
	} finally {
		restore();
		for (const [key, value] of Object.entries({ SWARM_TEST_TOKEN: previous.token, GEMINI_API_KEY: previous.key, DATABASE_URL: previous.database, RABBITMQ_URL: previous.rabbit })) {
			if (value === undefined) delete process.env[key]; else process.env[key] = value;
		}
	}
});
