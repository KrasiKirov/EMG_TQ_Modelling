// The starting weights each seed gives (EXPERIMENTS/analysis/seed_weights.py): per network size and seed, the SHA-256
// of the starting weights and a few of their values.
import raw from '../data/seed_weights.json';

export interface SeedStart { sha256: string; input_first: number[]; output_first: number[] }
interface Network { units: number; layers: number; n_params: number; shapes: number[][]; seeds: Record<string, SeedStart> }
const SW = raw as unknown as { versions: Record<string, string>; networks: Record<string, Network> };

/** the recorded starting weights of a units × layers network, or null (ridge, or a size not recorded) */
export const startingWeights = (units: number | null, layers: number | null): Network | null =>
  Object.values(SW.networks).find((n) => n.units === units && n.layers === layers) ?? null;
