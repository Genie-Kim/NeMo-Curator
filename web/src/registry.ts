// Loaded once before mounting the editor. The server owns operation and port contracts.
export type ModelRole = 'teacher' | 'judge'
type NodeContract = {
  op: string
  title: string
  kind: string
  tasks: string[]
  role: ModelRole | null
  repeated: boolean
  outputs_text: boolean
  instruction: string
}
type RuleContract = {
  title: string
  outputs: string[]
  calls_model: boolean
}
export type Registry = {
  nodes: Record<string, NodeContract>
  rubrics: Record<string, RuleContract>
  filters: Record<string, string>
  max_nodes: number
  max_ranges: number
}

export let registry: Registry
export const contract = (id: string) =>
  registry.nodes[id] ?? registry.nodes[id.replace(/-\d+$/, '')]

export function installRegistry(value: Registry) {
  registry = value
}
