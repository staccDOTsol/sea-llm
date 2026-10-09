import { getBase58Encoder } from "@solana/kit";

/** Our transactions are v1, which Solana Explorer cannot request yet; this
 * reads one from the chain RPC and labels what the inference program did. */
const OPS: Record<number, string> = {
  0: "Create chat state", 1: "Create lane", 2: "Start token", 3: "Advance step", 4: "Matrix tile", 5: "Merge lanes",
  6: "Close chat state", 7: "Create slice", 8: "Matrix slice", 9: "Merge slices", 10: "Close slices",
  11: "Create work block", 12: "Matrix block tile", 13: "Merge blocks", 14: "Close work block",
  20: "Create prompt position", 21: "Create batch block", 22: "Start prompt batch", 23: "Batch step (norm, rope, attention…)",
  24: "Batch matrix tile", 25: "Finish prompt batch", 26: "Close batch accounts",
  90: "Create weight account", 91: "Write weights", 92: "Seal weights",
};
const KNOWN: Record<string, string> = {
  "11111111111111111111111111111111": "System Program",
  "ComputeBudget111111111111111111111111111111": "Compute Budget",
};
type RpcTransaction = {
  slot: number; blockTime: number | null; version: number | "legacy";
  meta: { err: unknown; fee: number; computeUnitsConsumed?: number; logMessages: string[] | null } | null;
  transaction: { signatures: string[]; message: {
    accountKeys: string[];
    header: { numRequiredSignatures: number; numReadonlySignedAccounts: number; numReadonlyUnsignedAccounts: number };
    instructions: { programIdIndex: number; accounts: number[]; data: string }[];
  } };
};

export async function readReceipt(rpc: string, signature: string, program?: string) {
  const response = await fetch(rpc, {
    method: "POST", headers: { "content-type": "application/json" }, signal: AbortSignal.timeout(15_000),
    body: JSON.stringify({ jsonrpc: "2.0", id: 1, method: "getTransaction",
      params: [signature, { encoding: "json", maxSupportedTransactionVersion: 1, commitment: "confirmed" }] }),
  });
  const { result, error } = await response.json() as { result: RpcTransaction | null; error?: { message: string } };
  if (error) throw new Error(error.message);
  if (!result) return null;
  const { message } = result.transaction, { header, accountKeys } = message;
  const signers = header.numRequiredSignatures;
  const writable = (i: number) => i < signers ? i < signers - header.numReadonlySignedAccounts : i < accountKeys.length - header.numReadonlyUnsignedAccounts;
  const base58 = getBase58Encoder();
  return {
    signature, slot: result.slot, blockTime: result.blockTime, version: result.version,
    ok: !result.meta?.err, error: result.meta?.err ?? null, fee: result.meta?.fee ?? 0,
    computeUnits: result.meta?.computeUnitsConsumed ?? null, logs: result.meta?.logMessages ?? null,
    accounts: accountKeys.map((key, i) => ({ address: key, signer: i < signers, writable: writable(i) })),
    instructions: message.instructions.map(ix => {
      const programId = accountKeys[ix.programIdIndex], data = base58.encode(ix.data);
      const ours = programId === program;
      return {
        program: programId, programName: ours ? "Qwen3-8B inference program" : KNOWN[programId] ?? null,
        action: ours ? OPS[data[0]] ?? `Instruction ${data[0]}` : null,
        accounts: ix.accounts.length, dataBytes: data.length,
        data: Array.from(data.subarray(0, 48), b => b.toString(16).padStart(2, "0")).join(""),
      };
    }),
  };
}
