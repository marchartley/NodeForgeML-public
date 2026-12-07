import type { Graph, Run } from "./types";
export function configurationKey(
  graph: Graph | undefined,
  omitSplitSeed = false,
): string {
  return JSON.stringify({
    nodes: graph?.nodes
      .map((node) => ({
        id: node.id,
        kind: node.kind,
        params: Object.fromEntries(
          Object.entries(node.params)
            .filter(
              ([key]) =>
                !omitSplitSeed || node.kind !== "split" || key !== "seed",
            )
            .sort(([a], [b]) => a.localeCompare(b)),
        ),
      }))
      .sort((a, b) => a.id.localeCompare(b.id)),
    edges: graph?.edges
      .map((edge) =>
        JSON.stringify([
          edge.source,
          edge.sourceHandle || "",
          edge.target,
          edge.targetHandle || "",
        ]),
      )
      .sort(),
  });
}
export function repeatedSeedSummaries(
  runs: Run[],
): Record<string, string | number | null>[] {
  const groups = new Map<string, Run[]>();
  for (const run of runs) {
    if (!run.snapshot || !run.result) continue;
    const configuration = configurationKey(run.snapshot, true);
    const key = JSON.stringify([
      run.dataset.sha256,
      run.result.task,
      run.result.target,
      run.result.evaluation_scope,
      run.result.evaluation_units,
      Object.entries(run.versions).sort(),
      configuration,
    ]);
    groups.set(key, [...(groups.get(key) || []), run]);
  }
  return [...groups.values()].flatMap((group) => {
    const seeds = [
      ...new Set(
        group.map((run) =>
          run
            .snapshot!.nodes.filter((node) => node.kind === "split")
            .map((node) => node.params.seed ?? 42)
            .join(","),
        ),
      ),
    ];
    if (seeds.length < 2) return [];
    return [
      ...new Set(group.flatMap((run) => Object.keys(run.metrics))),
    ].flatMap((metric) => {
      const values = group
        .map((run) => run.metrics[metric])
        .filter(
          (value): value is number =>
            typeof value === "number" && Number.isFinite(value),
        );
      if (values.length !== group.length) return [];
      const mean =
        values.reduce((sum, value) => sum + value, 0) / values.length;
      return [
        {
          metric,
          mean,
          stddev: Math.sqrt(
            values.reduce((sum, value) => sum + (value - mean) ** 2, 0) /
              (values.length - 1),
          ),
          minimum: Math.min(...values),
          maximum: Math.max(...values),
          runs: values.length,
          split_seeds: seeds.join("; "),
          dataset_revision: group[0]!.dataset.sha256,
          task: group[0]!.result!.task,
          units: group[0]!.result!.evaluation_units || "unknown",
        },
      ];
    });
  });
}
