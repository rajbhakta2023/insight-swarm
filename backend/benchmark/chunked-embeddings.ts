/** Retrieval-only adaptation for models with small embedding input windows.
 * Original sources, agent prompts and report inputs are never shortened.
 */
import type { EmbeddingPort } from '../domain/ports/embedding.js';

export const EMBEDDING_CHUNK_BYTES = 1800;

export function utf8Chunks(text: string, maxBytes = EMBEDDING_CHUNK_BYTES): string[] {
	if (typeof text !== 'string' || !text.length) throw new Error('benchmark_empty_embedding_text');
	if (!Number.isSafeInteger(maxBytes) || maxBytes < 4 || maxBytes > EMBEDDING_CHUNK_BYTES) throw new Error('benchmark_embedding_chunk_limit');
	const chunks: string[] = [];
	let current = '', bytes = 0;
	// Iteration by code point preserves emoji/surrogate pairs across boundaries.
	for (const character of text) {
		const size = Buffer.byteLength(character, 'utf8');
		if (bytes + size > maxBytes) { chunks.push(current); current = ''; bytes = 0; }
		current += character; bytes += size;
	}
	if (current) chunks.push(current);
	return chunks;
}

export function weightedMeanNormalize(vectors: number[][], weights: number[]): number[] {
	if (!vectors.length || vectors.length !== weights.length || !vectors[0]?.length
		|| vectors.some((vector) => vector.length !== vectors[0].length || vector.some((value) => !Number.isFinite(value)))
		|| weights.some((weight) => !Number.isFinite(weight) || weight <= 0)) throw new Error('benchmark_embedding_vector_invalid');
	const totalWeight = weights.reduce((total, weight) => total + weight, 0);
	if (!Number.isFinite(totalWeight)) throw new Error('benchmark_embedding_vector_invalid');
	const mean = vectors[0].map((_, column) => vectors.reduce((sum, vector, row) => sum + vector[column] * (weights[row] / totalWeight), 0));
	const norm = Math.hypot(...mean);
	if (!Number.isFinite(norm) || norm === 0) throw new Error('benchmark_embedding_zero_or_invalid_norm');
	return mean.map((value) => value / norm);
}

export class ChunkedEmbeddingService implements EmbeddingPort {
	constructor(private readonly original: EmbeddingPort, private readonly dimensions = 768) {
		if (!Number.isSafeInteger(dimensions) || dimensions < 1) throw new Error('benchmark_embedding_dimensions');
	}
	async generateEmbedding(text: string): Promise<number[]> {
		const chunks = utf8Chunks(text);
		const vectors: number[][] = [];
		for (const chunk of chunks) {
			// Each chunk traverses the original SDK adapter and shared budget guard.
			// Serial calls prevent this adaptation from multiplying concurrency.
			const vector = await this.original.generateEmbedding(chunk);
			if (vector.length !== this.dimensions || vector.some((value) => !Number.isFinite(value))) {
				throw new Error('benchmark_embedding_chunk_failed');
			}
			vectors.push(vector);
		}
		return weightedMeanNormalize(vectors, chunks.map((chunk) => Buffer.byteLength(chunk, 'utf8')));
	}
}
