/** Optional retained-source adapter; never loads company data from this repository. */
import { readFileSync, realpathSync } from 'node:fs';
import { dirname, isAbsolute, resolve, sep } from 'node:path';
import { FunctionTool } from '@google/adk';
import { z } from 'zod';
import { sha256 } from './provider-guard.js';

export interface RetainedSource { id: string; url: string; title: string; path: string; sha256: string; text: string }
export interface EvidenceManifest { version: 1; companyId: string; asOf: string; sources: Omit<RetainedSource, 'text'>[] }
let active: RetainedEvidence | undefined;

export class RetainedEvidence {
	readonly manifest: EvidenceManifest;
	readonly sources: RetainedSource[];
	private reviewContext: { policy: unknown; decision: unknown } | undefined;
	constructor(path: string) {
		if (!isAbsolute(path)) throw new Error('benchmark_evidence_absolute_manifest_required');
		const base = realpathSync(dirname(path));
		this.manifest = JSON.parse(readFileSync(path, 'utf8'));
		if (this.manifest.version !== 1 || !this.manifest.companyId || !this.manifest.asOf
			|| !Array.isArray(this.manifest.sources) || !this.manifest.sources.length) throw new Error('benchmark_evidence_invalid_manifest');
		const ids = new Set<string>();
		this.sources = this.manifest.sources.map((source) => {
			const file = realpathSync(resolve(base, source.path));
			const text = readFileSync(file, 'utf8');
			if (isAbsolute(source.path) || !file.startsWith(`${base}${sep}`) || !/^[A-Za-z0-9:_-]+$/.test(source.id)
				|| ids.has(source.id) || sha256(text) !== source.sha256 || !source.title
				|| !/^https?:\/\//.test(source.url)) throw new Error('benchmark_evidence_binding_changed');
			ids.add(source.id);
			return { ...source, text };
		});
	}
	register(): void { active = this; }
	setReviewContext(policy: unknown, decision: unknown): void {
		if (!decision || typeof decision !== 'object' || !('company_id' in decision) || !('as_of' in decision)
			|| decision.company_id !== this.manifest.companyId || decision.as_of !== this.manifest.asOf) throw new Error('benchmark_review_company_or_date_changed');
		this.reviewContext = structuredClone({ policy, decision });
	}
	index(): string {
		return JSON.stringify({ company_id: this.manifest.companyId, as_of: this.manifest.asOf,
			sources: this.sources.map(({ id, url, title, sha256: hash, text }) => ({ id, url, title, sha256: hash, characters: text.length })) });
	}
	read(id: string, start = 0, length = 6000): string {
		const source = this.sources.find((row) => row.id === id);
		if (!source || !Number.isInteger(start) || start < 0 || start > source.text.length
			|| !Number.isInteger(length) || length < 1 || length > 12000) throw new Error('benchmark_evidence_invalid_range');
		return JSON.stringify({ source_id: id, url: source.url, title: source.title, sha256: source.sha256,
			start, end: Math.min(source.text.length, start + length), text: source.text.slice(start, start + length),
			meaning: 'Retained source assertion, not independent factual verification.' });
	}
	search(query: string): string {
		const terms = query.toLowerCase().split(/\W+/).filter((term) => term.length > 2);
		if (!terms.length) return this.index();
		return JSON.stringify(this.sources.map((source) => {
			const hits = terms.map((term) => source.text.toLowerCase().indexOf(term)).filter((offset) => offset >= 0);
			const start = Math.max(0, Math.min(...hits) - 100);
			return { source_id: source.id, url: source.url, title: source.title, hits: hits.length,
				start, excerpt: hits.length ? source.text.slice(start, start + 1800) : '' };
		}).filter((source) => source.hits).sort((a, b) => b.hits - a.hits).slice(0, 6));
	}
	validateReferences(refs: unknown): void {
		if (!Array.isArray(refs) || !refs.length) throw new Error('Retained evidence requires a source URL and an exact source quotation.');
		for (const ref of refs) {
			if (!ref || typeof ref.snippet !== 'string' || ref.snippet.trim().length < 12
				|| !this.sources.some((source) => ref.url === source.url && source.text.includes(ref.snippet))) {
				throw new Error('Reference URL and exact snippet must match an original retained source; peer text is not source evidence.');
			}
		}
	}
	tools(): FunctionTool[] {
		return [
			new FunctionTool({ name: 'read_review_context', description: 'Read the exact operator-supplied investment criteria and selected research decision. Apply each evidenced criterion without inventing weights, funding facts or approvals.', parameters: z.object({}), execute: async () => JSON.stringify(this.reviewContext ?? { status: 'not_supplied' }) }),
			new FunctionTool({ name: 'source_index', description: 'List all immutable retained sources, dates, URLs, source IDs and lengths.', parameters: z.object({}), execute: async () => this.index() }),
			new FunctionTool({ name: 'read_source', description: 'Read exact source text. Cite source URL and exact snippet when writing findings; retrieval does not prove assertions.', parameters: z.object({ source_id: z.string(), start: z.number().int().min(0).default(0), length: z.number().int().min(1).max(12000).default(6000) }), execute: async (input) => this.read(input.source_id, input.start, input.length) }),
			new FunctionTool({ name: 'search_sources', description: 'Search the retained source bundle. No web search or new evidence acquisition occurs.', parameters: z.object({ query: z.string().min(1).max(500) }), execute: async (input) => this.search(input.query) }),
		];
	}
}

export const retainedEvidence = () => active;
export const clearRetainedEvidence = () => { active = undefined; };
export const benchmarkGenerationConfig = () => active ? { thinkingConfig: { thinkingBudget: 0 } } : {};
