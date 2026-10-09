import { useWallet } from "@solana/wallet-adapter-react";
import {
  NATIVE_MINT,
  TOKEN_2022_PROGRAM_ID,
  getAssociatedTokenAddressSync,
  unpackAccount,
  unpackMint,
} from "@solana/spl-token";
import {
  type BondingCurve,
  type FeeConfig,
  type Global,
  OnlinePumpSdk,
  PUMP_PROGRAM_ID,
  PUMP_SDK,
  bondingCurvePda,
  getBuyTokenAmountFromSolAmount,
  getSellSolAmountFromTokenAmount,
} from "@pump-fun/pump-sdk";
import {
  OnlinePumpAmmSdk,
  PUMP_AMM_PROGRAM_ID,
  PUMP_AMM_SDK,
  buyQuoteInput,
  canonicalPumpPoolPda,
  sellBaseInput,
  type SwapSolanaState,
} from "@pump-fun/pump-swap-sdk";
import BN from "bn.js";
import {
  type AccountInfo,
  ComputeBudgetProgram,
  Connection,
  PublicKey,
  SystemProgram,
  TransactionMessage,
  VersionedTransaction,
} from "@solana/web3.js";
import { useCallback, useEffect, useMemo, useState } from "react";
import { MODEL_MINT_ADDRESS } from "./config";
import { curveSellMinimum } from "./quote";
import { friendlyError } from "./ModelMarket";

const MAINNET_GENESIS = "5eykt4UsFv8P8NJdTREpY1vzqKqZKvdpKuc147dw2N9d";

type MarketBase = {
  mint: PublicKey;
  tokenProgram: PublicKey;
  decimals: number;
};
type CurveMarket = MarketBase & {
  venue: "curve";
  curveAccountInfo: AccountInfo<Buffer>;
  curve: BondingCurve;
  global: Global;
  feeConfig: FeeConfig;
};
type PoolMarket = MarketBase & {
  venue: "pool";
  swap: SwapSolanaState;
};
type Market = CurveMarket | PoolMarket;

function poolPricing(swap: SwapSolanaState) {
  return {
    baseReserve: swap.poolBaseAmount,
    quoteReserve: swap.poolQuoteAmount,
    virtualQuoteReserves: swap.pool.virtualQuoteReserves,
    globalConfig: swap.globalConfig,
    feeConfig: swap.feeConfig,
    baseMint: swap.baseMint,
    baseMintAccount: swap.baseMintAccount,
    coinCreator: swap.pool.coinCreator,
    creator: swap.pool.creator,
    quoteMint: swap.pool.quoteMint,
    isMayhemMode: swap.pool.isMayhemMode,
    creatorFeeBps: swap.pool.creatorFeeBps,
  };
}

function parseUnits(value: string, decimals: number): bigint {
  if (!/^\d+(?:\.\d*)?$/.test(value)) throw new Error("Enter a positive decimal amount.");
  const [whole, fraction = ""] = value.split(".");
  if (fraction.length > decimals) throw new Error(`Use at most ${decimals} decimal places.`);
  const raw = BigInt(whole) * 10n ** BigInt(decimals) + BigInt((fraction || "0").padEnd(decimals, "0"));
  if (raw <= 0n) throw new Error("The amount must be greater than zero.");
  if (raw > (1n << 64n) - 1n) throw new Error("The amount is too large.");
  return raw;
}

function formatUnits(raw: bigint, decimals: number, visibleDecimals = decimals): string {
  const scale = 10n ** BigInt(decimals);
  const whole = (raw / scale).toLocaleString();
  const fractional = (raw % scale).toString().padStart(decimals, "0")
    .slice(0, visibleDecimals).replace(/0+$/, "");
  return fractional ? `${whole}.${fractional}` : whole;
}

/** A decimal string the amount field accepts (no grouping separators). */
function plainUnits(raw: bigint, decimals: number): string {
  const scale = 10n ** BigInt(decimals);
  const fraction = (raw % scale).toString().padStart(decimals, "0").replace(/0+$/, "");
  return fraction ? `${raw / scale}.${fraction}` : `${raw / scale}`;
}

function asError(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

async function readMarket(connection: Connection, user?: PublicKey): Promise<Market> {
  const mint = new PublicKey(MODEL_MINT_ADDRESS);
  const genesis = await connection.getGenesisHash();
  if (genesis !== MAINNET_GENESIS) throw new Error("The configured trade RPC is not Solana mainnet.");

  const curveAddress = bondingCurvePda(mint);
  const [mintInfo, curveAccountInfo] = await Promise.all([
    connection.getAccountInfo(mint, "confirmed"),
    connection.getAccountInfo(curveAddress, "confirmed"),
  ]);
  if (!mintInfo) throw new Error("The model token has not launched on mainnet yet.");
  if (!mintInfo.owner.equals(TOKEN_2022_PROGRAM_ID)) {
    throw new Error("The model address is not the expected Token-2022 mint on Solana mainnet.");
  }
  const mintState = unpackMint(mint, mintInfo, TOKEN_2022_PROGRAM_ID);
  if (!curveAccountInfo || !curveAccountInfo.owner.equals(PUMP_PROGRAM_ID)) {
    throw new Error("This mint does not have a live Pump bonding curve on mainnet.");
  }
  const curve = PUMP_SDK.decodeBondingCurve(curveAccountInfo);
  if (!curve.quoteMint.equals(SystemProgram.programId) && !curve.quoteMint.equals(NATIVE_MINT)) {
    throw new Error("This Pump curve is not quoted in SOL.");
  }
  if (curve.complete) {
    const poolKey = canonicalPumpPoolPda(mint, curve.quoteMint);
    const poolInfo = await connection.getAccountInfo(poolKey, "confirmed");
    if (!poolInfo || !poolInfo.owner.equals(PUMP_AMM_PROGRAM_ID)) {
      throw new Error("The token graduated, but its canonical PumpSwap pool is not available yet.");
    }
    const swap = await new OnlinePumpAmmSdk(connection).swapSolanaState(poolKey, user ?? PublicKey.default);
    if (!swap.pool.baseMint.equals(mint) || !swap.pool.quoteMint.equals(NATIVE_MINT) ||
        !swap.baseTokenProgram.equals(mintInfo.owner)) {
      throw new Error("The canonical PumpSwap pool does not match this SOL model token.");
    }
    return { venue: "pool", mint, tokenProgram: mintInfo.owner, decimals: mintState.decimals, swap };
  }
  const sdk = new OnlinePumpSdk(connection);
  const [global, feeConfig] = await Promise.all([sdk.fetchGlobal(), sdk.fetchFeeConfig()]);
  return { venue: "curve", mint, tokenProgram: mintInfo.owner, decimals: mintState.decimals, curveAccountInfo, curve, global, feeConfig };
}

async function readBalances(connection: Connection, market: Market, owner: PublicKey): Promise<{ sol: bigint; tokens: bigint }> {
  const ata = getAssociatedTokenAddressSync(market.mint, owner, true, market.tokenProgram);
  const [lamports, tokenInfo] = await Promise.all([
    connection.getBalance(owner, "confirmed"),
    connection.getAccountInfo(ata, "confirmed"),
  ]);
  const tokens = tokenInfo ? unpackAccount(ata, tokenInfo, market.tokenProgram).amount : 0n;
  return { sol: BigInt(lamports), tokens };
}

async function awaitMainnetConfirmation(connection: Connection, signature: string, lastValidBlockHeight: number): Promise<void> {
  for (let attempt = 0; attempt < 30; attempt++) {
    const [statuses, blockHeight] = await Promise.all([
      connection.getSignatureStatuses([signature]),
      connection.getBlockHeight("confirmed"),
    ]);
    const status = statuses.value[0];
    if (status?.err) throw new Error(`Mainnet transaction failed: ${JSON.stringify(status.err)}`);
    if (status?.confirmationStatus === "confirmed" || status?.confirmationStatus === "finalized") return;
    if (blockHeight > lastValidBlockHeight) throw new Error("Mainnet blockhash expired before confirmation could be verified.");
    await new Promise((resolve) => setTimeout(resolve, 2_000));
  }
  throw new Error("Mainnet confirmation was not seen within one minute.");
}

export function ModelTrade() {
  const { publicKey, signTransaction, wallets, select, disconnect, connecting, wallet } = useWallet();
  const [connection, setConnection] = useState<Connection | null>(null);
  const [market, setMarket] = useState<Market | null>(null);
  const [status, setStatus] = useState("Checking Solana mainnet…");
  const [side, setSide] = useState<"buy" | "sell">("buy");
  const [amount, setAmount] = useState("");
  const [slippageInput, setSlippageInput] = useState("2");
  const [balances, setBalances] = useState<{ sol: bigint; tokens: bigint }>({ sol: 0n, tokens: 0n });
  const [pending, setPending] = useState(false);
  const [signature, setSignature] = useState<string | null>(null);
  const [message, setMessage] = useState("");

  useEffect(() => {
    setConnection(new Connection(`${window.location.origin}/api/model-mainnet-rpc`, "confirmed"));
  }, []);

  const refresh = useCallback(async () => {
    if (!connection) return;
    setStatus("Checking Solana mainnet…");
    setMarket(null);
    try {
      const next = await readMarket(connection, publicKey ?? undefined);
      setMarket(next);
      setStatus(next.venue === "curve" ? "Pump bonding curve live on Solana mainnet" : "PumpSwap pool live on Solana mainnet");
      setBalances(publicKey ? await readBalances(connection, next, publicKey) : { sol: 0n, tokens: 0n });
    } catch (error) {
      setStatus(asError(error));
    }
  }, [connection, publicKey]);

  useEffect(() => { void refresh(); }, [refresh]);

  const slippage = Number(slippageInput);
  const slippageValid = Number.isFinite(slippage) && slippage >= 0 && slippage <= 50;
  const quote = useMemo(() => {
    if (!market || !amount.trim()) return null;
    try {
      const input = new BN(parseUnits(amount.trim(), side === "buy" ? 9 : market.decimals).toString());
      if (market.venue === "pool") {
        if (side === "buy") {
          const priced = buyQuoteInput({ ...poolPricing(market.swap), quote: input, slippage });
          return { input, output: priced.base, maxInput: priced.maxQuote, minOutput: null, error: "" };
        }
        const priced = sellBaseInput({ ...poolPricing(market.swap), base: input, slippage });
        return { input, output: priced.uiQuote, maxInput: input, minOutput: priced.minQuote, error: "" };
      }
      const output = side === "buy"
        ? getBuyTokenAmountFromSolAmount({
            global: market.global, feeConfig: market.feeConfig, mintSupply: market.curve.tokenTotalSupply,
            bondingCurve: market.curve, amount: input, quoteMint: NATIVE_MINT,
          })
        : getSellSolAmountFromTokenAmount({
            global: market.global, feeConfig: market.feeConfig, mintSupply: market.curve.tokenTotalSupply,
            bondingCurve: market.curve, amount: input,
          });
      const maxInput = side === "buy"
        ? input.muln(10_000 + Math.ceil(slippage * 100)).divn(10_000)
        : input;
      const minOutput = side === "sell" ? curveSellMinimum(output, slippage) : null;
      return { input, output, maxInput, minOutput, error: "" };
    } catch (error) {
      return { input: null, output: null, maxInput: null, minOutput: null, error: asError(error) };
    }
  }, [amount, market, side, slippage]);

  const inputAmount = quote?.input ? BigInt(quote.input.toString()) : 0n;
  const maxInputAmount = quote?.maxInput ? BigInt(quote.maxInput.toString()) : 0n;
  const canSubmit = !!connection && !!market && !!publicKey && !!signTransaction && !!quote?.input && !!quote.output &&
    quote.output.gtn(0) && slippageValid && !pending &&
    (side === "buy" ? maxInputAmount < balances.sol : inputAmount <= balances.tokens);

  const submit = async () => {
    if (!connection || !publicKey || !signTransaction || !canSubmit) return;
    setPending(true);
    setMessage("");
    setSignature(null);
    let submittedSignature: string | null = null;
    try {
      // Read the curve and genesis again immediately before signing; a displayed quote can age.
      const fresh = await readMarket(connection, publicKey);
      const input = new BN(parseUnits(amount.trim(), side === "buy" ? 9 : fresh.decimals).toString());
      let instructions;
      if (fresh.venue === "pool") {
        if (side === "buy") {
          const priced = buyQuoteInput({ ...poolPricing(fresh.swap), quote: input, slippage });
          if (priced.base.lten(0)) throw new Error("This amount is too small to buy a token unit.");
          if (BigInt(priced.maxQuote.toString()) >= BigInt(await connection.getBalance(publicKey, "confirmed"))) {
            throw new Error("Insufficient SOL for the trade and network fee.");
          }
          instructions = await PUMP_AMM_SDK.buyQuoteInput(fresh.swap, input, slippage);
        } else {
          const current = await readBalances(connection, fresh, publicKey);
          if (BigInt(input.toString()) > current.tokens) throw new Error("Insufficient token balance.");
          const priced = sellBaseInput({ ...poolPricing(fresh.swap), base: input, slippage });
          if (priced.uiQuote.lten(0)) throw new Error("This amount is too small to sell.");
          instructions = await PUMP_AMM_SDK.sellBaseInput(fresh.swap, input, slippage);
        }
      } else if (side === "buy") {
        const tokens = getBuyTokenAmountFromSolAmount({
          global: fresh.global, feeConfig: fresh.feeConfig, mintSupply: fresh.curve.tokenTotalSupply,
          bondingCurve: fresh.curve, amount: input, quoteMint: NATIVE_MINT,
        });
        if (tokens.lten(0)) throw new Error("This amount is too small to buy a token unit.");
        const ata = getAssociatedTokenAddressSync(fresh.mint, publicKey, true, fresh.tokenProgram);
        const associatedUserAccountInfo = await connection.getAccountInfo(ata, "confirmed");
        instructions = await PUMP_SDK.buyInstructions({
          global: fresh.global, bondingCurveAccountInfo: fresh.curveAccountInfo,
          bondingCurve: fresh.curve, associatedUserAccountInfo, mint: fresh.mint,
          user: publicKey, amount: tokens, solAmount: input, slippage,
          tokenProgram: fresh.tokenProgram,
        });
      } else {
        const current = await readBalances(connection, fresh, publicKey);
        if (BigInt(input.toString()) > current.tokens) throw new Error("Insufficient token balance.");
        const solAmount = getSellSolAmountFromTokenAmount({
          global: fresh.global, feeConfig: fresh.feeConfig, mintSupply: fresh.curve.tokenTotalSupply,
          bondingCurve: fresh.curve, amount: input,
        });
        if (solAmount.lten(0)) throw new Error("This amount is too small to sell.");
        instructions = await PUMP_SDK.sellInstructions({
          global: fresh.global, bondingCurveAccountInfo: fresh.curveAccountInfo,
          bondingCurve: fresh.curve, mint: fresh.mint, user: publicKey,
          amount: input, solAmount, slippage, tokenProgram: fresh.tokenProgram,
          mayhemMode: fresh.curve.isMayhemMode ?? false,
          cashback: fresh.curve.isCashbackCoin ?? false,
        });
      }
      const latest = await connection.getLatestBlockhash("confirmed");
      const transaction = new VersionedTransaction(new TransactionMessage({
        payerKey: publicKey,
        recentBlockhash: latest.blockhash,
        instructions: [ComputeBudgetProgram.setComputeUnitLimit({ units: 400_000 }), ...instructions],
      }).compileToV0Message());
      const signed = await signTransaction(transaction);
      submittedSignature = await connection.sendRawTransaction(signed.serialize(), {
        skipPreflight: false,
        maxRetries: 3,
      });
      setSignature(submittedSignature);
      setMessage("Transaction submitted to Solana mainnet. Waiting for confirmation…");
      await awaitMainnetConfirmation(connection, submittedSignature, latest.lastValidBlockHeight);
      setMessage("Trade confirmed on Solana mainnet.");
      setAmount("");
      await refresh();
    } catch (error) {
      setMessage(submittedSignature
        ? `Transaction was submitted, but confirmation could not be verified: ${asError(error)}`
        : asError(error));
    } finally {
      setPending(false);
    }
  };

  const decimals = market?.decimals ?? 6;
  const unit = side === "buy" ? "SOL" : "CHAT";
  const insufficient = !!publicKey && !!quote?.input &&
    (side === "buy" ? maxInputAmount >= balances.sol : inputAmount > balances.tokens);
  const blocker = !market ? "Waiting for the mainnet market." : !publicKey ? "Connect a wallet to trade." :
    !amount.trim() ? "Enter an amount." : !slippageValid ? "Set slippage between 0% and 50%." :
    insufficient ? (side === "buy" ? "Not enough SOL for this trade plus fees." : "Not enough CHAT.") : "";
  const presets = side === "buy"
    ? ["0.05", "0.1", "0.5", "1"].map((value) => ({ label: `${value} SOL`, value }))
    : [25, 50, 100].map((pct) => ({ label: pct === 100 ? "MAX" : `${pct}%`,
        value: balances.tokens ? plainUnits(balances.tokens * BigInt(pct) / 100n, decimals) : "" }));

  return (
    <section className="mk-panel mk-trade" aria-labelledby="mk-trade-title">
      <header className="mk-head">
        <h3 id="mk-trade-title" className="mk-label">TRADE CHAT</h3>
        <span className="mk-pill" data-state={market ? "live" : "pending"}><i aria-hidden="true" />
          {market ? (market.venue === "curve" ? "PUMP CURVE" : "PUMPSWAP") : "CHECKING"}</span>
      </header>
      {!market && <p className="mk-status" role="status">{friendlyError(status)}</p>}

      {publicKey ? (
        <div className="mk-wallet">
          <div className="mk-wallet-row">
            <span className="mk-label">WALLET</span>
            <code title={publicKey.toBase58()}>{publicKey.toBase58().slice(0, 4)}…{publicKey.toBase58().slice(-4)}</code>
            <button type="button" className="mk-link" onClick={() => void disconnect()}>DISCONNECT</button>
          </div>
          <dl className="mk-balances">
            <div><dt>SOL</dt><dd>{formatUnits(balances.sol, 9, 4)}</dd></div>
            <div><dt>CHAT</dt><dd>{formatUnits(balances.tokens, decimals, 2)}</dd></div>
          </dl>
        </div>
      ) : (
        <div className="mk-wallet">
          <span className="mk-label">CONNECT A SOLANA WALLET</span>
          <div className="mk-wallet-list">
            {wallets.map(({ adapter, readyState }) => {
              const ready = readyState === "Installed" || readyState === "Loadable";
              const busy = connecting && wallet?.adapter.name === adapter.name;
              return ready ? (
                <button key={adapter.name} type="button" className="mk-wallet-btn" disabled={connecting} aria-busy={busy}
                  onClick={() => select(adapter.name)}>
                  <img src={adapter.icon} alt="" width={20} height={20} />{adapter.name}<span>{busy ? "CONNECTING…" : "DETECTED"}</span>
                </button>
              ) : (
                <a key={adapter.name} className="mk-wallet-btn is-missing" href={adapter.url} target="_blank" rel="noreferrer">
                  <img src={adapter.icon} alt="" width={20} height={20} />{adapter.name}<span>INSTALL ↗</span>
                </a>
              );
            })}
          </div>
        </div>
      )}

      <div className="mk-side" role="group" aria-label="Trade side">
        {(["buy", "sell"] as const).map((choice) => (
          <button key={choice} type="button" aria-pressed={side === choice} data-side={choice}
            onClick={() => { setSide(choice); setAmount(""); setMessage(""); }}>
            {choice === "buy" ? "BUY" : "SELL"}
          </button>
        ))}
      </div>

      <label className="mk-label mk-field-label" htmlFor="model-trade-amount">{side === "buy" ? "YOU PAY" : "YOU SELL"}</label>
      <div className="mk-amount" data-invalid={!!quote?.error || insufficient}>
        <input id="model-trade-amount" inputMode="decimal" autoComplete="off" value={amount}
          onChange={(event) => setAmount(event.target.value.replace(",", "."))}
          placeholder="0.00" aria-describedby="mk-trade-hint" />
        <span className="mk-unit">{unit}</span>
      </div>
      <div className="mk-chips">
        {presets.map((preset) => (
          <button key={preset.label} type="button" disabled={!preset.value} aria-pressed={amount === preset.value}
            onClick={() => setAmount(preset.value)}>{preset.label}</button>
        ))}
      </div>

      <div className="mk-slip">
        <span className="mk-label">MAX SLIPPAGE</span>
        <div className="mk-chips">
          {["1", "2", "5"].map((value) => (
            <button key={value} type="button" aria-pressed={slippageInput === value} onClick={() => setSlippageInput(value)}>{value}%</button>
          ))}
          <label className="mk-slip-custom">
            <input id="model-slippage" type="number" min="0" max="50" step="0.1" value={slippageInput}
              onChange={(event) => setSlippageInput(event.target.value)} aria-label="Custom maximum slippage percent" aria-invalid={!slippageValid} />%
          </label>
        </div>
      </div>

      <div className="mk-quote" data-ready={!!(quote?.output && quote.output.gtn(0) && market)}>
        {quote?.error ? <p className="mk-warn">{quote.error}</p> : quote?.output && quote.output.gtn(0) && market ? (
          <dl>
            <div className="mk-quote-main"><dt>YOU RECEIVE ≈</dt>
              <dd>{formatUnits(BigInt(quote.output.toString()), side === "buy" ? market.decimals : 9, side === "buy" ? 2 : 6)} {side === "buy" ? "CHAT" : "SOL"}</dd></div>
            {side === "buy" && quote.maxInput && (
              <div><dt>MAX DEBIT</dt><dd>{formatUnits(BigInt(quote.maxInput.toString()), 9, 6)} SOL + fees</dd></div>
            )}
            {side === "sell" && quote.minOutput && (
              <div><dt>MIN RECEIVED</dt><dd>{formatUnits(BigInt(quote.minOutput.toString()), 9, 6)} SOL</dd></div>
            )}
          </dl>
        ) : <p className="mk-quote-idle">Enter an amount to see a live quote.</p>}
      </div>

      <button type="button" className="mk-submit" disabled={!canSubmit} aria-busy={pending} onClick={() => void submit()}>
        <span>{pending ? "SIGN IN WALLET…" : side === "buy" ? "BUY CHAT" : "SELL CHAT"}</span><b aria-hidden="true">↗</b>
      </button>
      <p id="mk-trade-hint" className="mk-hint">{pending ? "Waiting for your wallet and mainnet confirmation." : blocker || "The quote can move before you sign."}</p>
      {message && <p role="status" className="mk-message">{message}</p>}
      {signature && <a className="mk-link mk-tx" href={`https://explorer.solana.com/tx/${signature}?cluster=mainnet-beta`} target="_blank" rel="noopener noreferrer">VIEW TRANSACTION ↗</a>}
      <footer className="mk-foot">
        <span>Signs on Solana mainnet. Nothing here touches crekk.</span>
        <button type="button" className="mk-link" onClick={() => void refresh()}>REFRESH ↻</button>
      </footer>
    </section>
  );
}
