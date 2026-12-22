import assert from 'node:assert/strict';
import test from 'node:test';
import { ChunkedEmbeddingService, EMBEDDING_CHUNK_BYTES, utf8Chunks, weightedMeanNormalize } from './chunked-embeddings.js';

test('UTF-8 chunks preserve exact source text, emoji and byte bounds', () => {
	for (const text of ['a'.repeat(3601), 'x'.repeat(1799) + '🦅' + '界'.repeat(1000), 'á🧪👩‍🔬\r\n'.repeat(500), 'short']) {
		const chunks = utf8Chunks(text);
		assert.equal(chunks.join(''), text);
		for (const chunk of chunks) {
			assert.ok(chunk.length > 0);
			assert.ok(Buffer.byteLength(chunk, 'utf8') <= EMBEDDING_CHUNK_BYTES);
			assert.equal(Buffer.from(chunk, 'utf8').toString('utf8'), chunk);
		}
	}
	assert.deepEqual(utf8Chunks('🦅a🧪', 4), ['🦅', 'a', '🧪']);
	assert.throws(() => utf8Chunks(''), /empty/);
	assert.throws(() => utf8Chunks('text', 3), /limit/);
	assert.throws(() => utf8Chunks('text', 1801), /limit/);
});

test('weighted mean uses actual byte weights and unit normalization', () => {
	const result = weightedMeanNormalize([[1, 0], [0, 1]], [3, 4]);
	assert.ok(Math.abs(result[0] - 0.6) < 1e-12);
	assert.ok(Math.abs(result[1] - 0.8) < 1e-12);
	assert.ok(Math.abs(Math.hypot(...result) - 1) < 1e-12);
	assert.deepEqual(weightedMeanNormalize([[3, 4]], [1800]), [0.6, 0.8]);
	for (const [vectors, weights] of [
		[[[1, 0], [0]], [1, 1]], [[[1, Number.NaN]], [1]], [[[1, 0]], [0]],
		[[[1, 0], [-1, 0]], [1, 1]], [[[]], [1]],
	] as [number[][], number[]][]) assert.throws(() => weightedMeanNormalize(vectors, weights));
});

test('all chunks reach the original embedding adapter serially without truncation', async () => {
	const calls: string[] = []; let concurrent = 0, maximumConcurrent = 0;
	const original = { generateEmbedding: async (text: string) => {
		concurrent++; maximumConcurrent = Math.max(maximumConcurrent, concurrent);
		calls.push(text); await Promise.resolve(); concurrent--;
		return calls.length === 1 ? [1, 0] : [0, 1];
	} };
	const service = new ChunkedEmbeddingService(original, 2);
	const text = 'a'.repeat(1800) + '🦅'.repeat(150);
	const result = await service.generateEmbedding(text);
	assert.equal(calls.join(''), text); assert.equal(calls.length, 2); assert.equal(maximumConcurrent, 1);
	assert.deepEqual(calls.map((chunk) => Buffer.byteLength(chunk)), [1800, 600]);
	const expected = weightedMeanNormalize([[1, 0], [0, 1]], [1800, 600]);
	assert.deepEqual(result, expected);
});

test('empty, partial or invalid provider vectors do not silently disable retrieval', async () => {
	for (const bad of [[], [1], [Number.NaN, 0]]) {
		let calls = 0;
		const service = new ChunkedEmbeddingService({ generateEmbedding: async () => { calls++; return calls === 1 ? [1, 0] : bad; } }, 2);
		await assert.rejects(service.generateEmbedding('a'.repeat(4000)), /chunk_failed/);
		assert.equal(calls, 2);
	}
});
