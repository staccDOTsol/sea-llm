import { useEffect, useState } from "react";
import { NATIVE_MINT, TOKEN_2022_PROGRAM_ID, unpackMint } from "@solana/spl-token";
import { PUMP_PROGRAM_ID, PUMP_SDK, bondingCurvePda } from "@pump-fun/pump-sdk";
import { OnlinePumpAmmSdk, PUMP_AMM_PROGRAM_ID, canonicalPumpPoolPda } from "@pump-fun/pump-swap-sdk";
import { Connection, PublicKey, SystemProgram, type ConfirmedSignatureInfo } from "@solana/web3.js";
import { MODEL_MINT_ADDRESS } from "./config";

const MAINNET_GENESIS = "5eykt4UsFv8P8NJdTREpY1vzqKqZKvdpKuc147dw2N9d";
const MINT = new PublicKey(MODEL_MINT_ADDRESS);

type MarketView = {
  phase: "checking" | "prelaunch" | "pending" | "live" | "error";
  message: string;
  venue?: "Bonding curve" | "PumpSwap";
  spotPerMillion?: number;
  solReserve?: number;
  marketAddress?: PublicKey;
  observedAt?: number;
};
type Tick = { at: number; price: number };

function displaySol(value: number, precision = 6): string {
  return value.toLocaleString(undefined, { maximumFractionDigits: precision });
}

function shortAddress(address: string): string {
  return `${address.slice(0, 5)}…${address.slice(-5)}`;
}

async function readMarket(connection: Connection): Promise<MarketView> {
  if (await connection.getGenesisHash() !== MAINNET_GENESIS) {
    throw new Error("The market feed is not connected to Solana mainnet.");
  }
  const mintInfo = await connection.getAccountInfo(MINT, "confirmed");
  if (!mintInfo) return { phase: "prelaunch", message: "The model mint has not launched on Solana mainnet." };
  if (!mintInfo.owner.equals(TOKEN_2022_PROGRAM_ID)) {
    throw new Error("The model address is not a Token-2022 mint on mainnet.");
  }
  const decimals = unpackMint(MINT, mintInfo, TOKEN_2022_PROGRAM_ID).decimals;
  const curveAddress = bondingCurvePda(MINT);
  const curveInfo = await connection.getAccountInfo(curveAddress, "confirmed");
  if (!curveInfo || !curveInfo.owner.equals(PUMP_PROGRAM_ID)) {
    return { phase: "pending", message: "The mint exists, but its Pump market is not available yet." };
  }

  const curve = PUMP_SDK.decodeBondingCurve(curveInfo);
  if (!curve.quoteMint.equals(SystemProgram.programId) && !curve.quoteMint.equals(NATIVE_MINT)) {
    return { phase: "pending", message: "This Pump market is not quoted in SOL." };
  }

  let baseReserve = curve.virtualTokenReserves;
  let quoteReserve = curve.virtualQuoteReserves;
  let solReserve = curve.realQuoteReserves;
  let marketAddress = curveAddress;
  let venue: MarketView["venue"] = "Bonding curve";

  if (curve.complete) {
    const poolAddress = canonicalPumpPoolPda(MINT, curve.quoteMint);
    const poolInfo = await connection.getAccountInfo(poolAddress, "confirmed");
    if (!poolInfo || !poolInfo.owner.equals(PUMP_AMM_PROGRAM_ID)) {
      return { phase: "pending", message: "The token graduated; its canonical PumpSwap pool is not available yet." };
    }
    const swap = await new OnlinePumpAmmSdk(connection).swapSolanaState(poolAddress, PublicKey.default);
    if (!swap.pool.baseMint.equals(MINT) || !swap.pool.quoteMint.equals(NATIVE_MINT) ||
        !swap.baseTokenProgram.equals(TOKEN_2022_PROGRAM_ID)) {
      throw new Error("The PumpSwap market does not match this model token.");
    }
    baseReserve = swap.poolBaseAmount;
    quoteReserve = swap.poolQuoteAmount.add(swap.pool.virtualQuoteReserves);
    solReserve = swap.poolQuoteAmount;
    marketAddress = poolAddress;
    venue = "PumpSwap";
  }

  const baseTokens = Number(baseReserve.toString()) / 10 ** decimals;
  const quoteSol = Number(quoteReserve.toString()) / 1e9;
  const spotPerMillion = (quoteSol / baseTokens) * 1_000_000;
  if (!Number.isFinite(spotPerMillion) || spotPerMillion <= 0) {
    throw new Error("The market reserves are not ready for a price estimate.");
  }
  return {
    phase: "live",
    message: "Observed directly from Solana mainnet accounts.",
    venue,
    spotPerMillion,
    solReserve: Number(solReserve.toString()) / 1e9,
    marketAddress,
    observedAt: Date.now(),
  };
}

function PriceChart({ ticks }: { ticks: Tick[] }) {
  const prices = ticks.map((tick) => tick.price);
  const minimum = Math.min(...prices);
  const maximum = Math.max(...prices);
  const range = maximum - minimum;
  const start = ticks[0].at;
  const duration = Math.max(1, ticks[ticks.length - 1].at - start);
  const coords = ticks.map((tick) => [
    ticks.length === 1 ? 350 : ((tick.at - start) / duration) * 700,
    range === 0 ? 130 : 236 - ((tick.price - minimum) / range) * 212,
  ]);
  const line = coords.map(([x, y]) => `${x},${y}`).join(" ");
  const area = `0,260 ${line} 700,260`;

  return (
    <figure className="mk-chart">
      <svg viewBox="0 0 700 260" preserveAspectRatio="none" role="img" aria-label="Observed SOL price per million CHAT over the last 24 hours">
        {[52, 104, 156, 208].map((y) => <line key={y} className="mk-chart-grid" x1="0" x2="700" y1={y} y2={y} />)}
        {ticks.length > 1 && <polygon className="mk-chart-area" points={area} />}
        {ticks.length > 1 && <polyline className="mk-chart-line" points={line} pathLength={1} />}
        {ticks.length === 1 && <circle className="mk-chart-dot" cx="350" cy="130" r="5" />}
      </svg>
      <figcaption>
        <span>{new Date(ticks[0].at).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}</span>
        <span>{ticks.length === 1 ? "COLLECTING OBSERVATIONS" : `${ticks.length} MAINNET OBSERVATIONS`}</span>
        <span>{new Date(ticks[ticks.length - 1].at).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}</span>
      </figcaption>
    </figure>
  );
}

/** Turns transport failures into something a reader can act on. */
export function friendlyError(message: string): string {
  return /\b(5\d\d)\b|internal server error|failed to fetch|networkerror|load failed|unavailable/i.test(message)
    ? "Can’t reach the Solana mainnet RPC right now. Retrying automatically."
    : message;
}

function ago(seconds?: number | null): string {
  if (!seconds) return "";
  const delta = Math.max(0, Date.now() / 1000 - seconds);
  if (delta < 60) return `${Math.round(delta)}s ago`;
  if (delta < 3600) return `${Math.round(delta / 60)}m ago`;
  if (delta < 86_400) return `${Math.round(delta / 3600)}h ago`;
  return new Date(seconds * 1000).toLocaleDateString();
}

export function ModelMarket() {
  const [view, setView] = useState<MarketView>({ phase: "checking", message: "Checking the model market on Solana mainnet…" });
  const [ticks, setTicks] = useState<Tick[]>([]);
  const [activity, setActivity] = useState<ConfirmedSignatureInfo[]>([]);
  const [activityError, setActivityError] = useState(false);

  useEffect(() => {
    let active = true;
    const connection = new Connection(`${window.location.origin}/api/model-mainnet-rpc`, "confirmed");
    const refresh = async () => {
      try {
        const next = await readMarket(connection);
        if (!active) return;
        setView(next);
        if (next.phase !== "live" || !next.marketAddress || next.spotPerMillion === undefined) {
          setTicks([]);
          setActivity([]);
          return;
        }
        const point = { at: next.observedAt ?? Date.now(), price: next.spotPerMillion };
        try {
          const response = await fetch("/api/model-market-history", { cache: "no-store" });
          if (!response.ok) throw new Error("Market history unavailable");
          const saved = await response.json() as { genesis?: string; mint?: string; points?: Tick[] };
          if (saved.genesis !== MAINNET_GENESIS || saved.mint !== MODEL_MINT_ADDRESS || !Array.isArray(saved.points)) {
            throw new Error("Market history does not match the model mint");
          }
          const earliest = Date.now() - 24 * 60 * 60_000;
          const observed = saved.points.filter((value) => Number.isFinite(value.at) &&
            Number.isFinite(value.price) && value.price > 0 && value.at >= earliest)
            .slice(-1440);
          setTicks([...observed, point]);
        } catch {
          setTicks((previous) => [...previous, point].slice(-1440));
        }
        try {
          const signatures = await connection.getSignaturesForAddress(next.marketAddress, { limit: 6 }, "confirmed");
          if (active) { setActivity(signatures); setActivityError(false); }
        } catch {
          if (active) { setActivity([]); setActivityError(true); }
        }
      } catch (failure) {
        if (active) {
          setView({ phase: "error", message: failure instanceof Error ? failure.message : "Mainnet market data is unavailable." });
          setTicks([]);
          setActivity([]);
        }
      }
    };
    void refresh();
    const timer = window.setInterval(() => void refresh(), 20_000);
    return () => { active = false; window.clearInterval(timer); };
  }, []);

  const live = view.phase === "live" && view.spotPerMillion !== undefined;
  const pill = live ? (view.venue === "PumpSwap" ? "PUMPSWAP" : "BONDING CURVE") :
    view.phase === "checking" ? "CHECKING" : view.phase === "prelaunch" ? "PRELAUNCH" : view.phase === "error" ? "OFFLINE" : "PENDING";
  return (
    <section className="mk-panel mk-watch" aria-labelledby="mk-watch-title" aria-busy={view.phase === "checking"}>
      <header className="mk-head">
        <h3 id="mk-watch-title" className="mk-label">CHAT / SOL · SOLANA MAINNET</h3>
        <span className="mk-pill" data-state={live ? "live" : view.phase}><i aria-hidden="true" />{pill}</span>
      </header>
      {live ? (
        <>
          <div className="mk-price">
            <span className="mk-price-value">{displaySol(view.spotPerMillion!, 6)}</span>
            <span className="mk-price-unit">SOL PER 1M CHAT</span>
          </div>
          <dl className="mk-stats">
            <div><dt>MARKET CAP</dt><dd>≈ {displaySol(view.spotPerMillion! * 1000, 2)} SOL</dd></div>
            <div><dt>SOL IN {view.venue === "PumpSwap" ? "POOL" : "CURVE"}</dt><dd>{displaySol(view.solReserve ?? 0, 3)} SOL</dd></div>
            <div><dt>READ</dt><dd>{view.observedAt ? new Date(view.observedAt).toLocaleTimeString() : "—"}</dd></div>
          </dl>
          <PriceChart ticks={ticks.length ? ticks : [{ at: Date.now(), price: view.spotPerMillion! }]} />
          <p className="mk-note">Spot price from on-chain reserves, before fees and price impact. One observation is saved per minute; nothing is backfilled.</p>
          <h4 className="mk-label mk-subhead">RECENT MARKET TRANSACTIONS</h4>
          {activity.length ? (
            <ol className="mk-activity">
              {activity.map((item) => (
                <li key={item.signature}>
                  <a href={`https://explorer.solana.com/tx/${item.signature}?cluster=mainnet-beta`} target="_blank" rel="noopener noreferrer">
                    <code>{shortAddress(item.signature)}</code>
                    <span>{item.err ? "FAILED · " : ""}{item.blockTime ? ago(item.blockTime) : `slot ${item.slot}`}</span>
                    <b aria-hidden="true">↗</b>
                  </a>
                </li>
              ))}
            </ol>
          ) : (
            <p className="mk-empty-row">{activityError ? "Recent transactions are temporarily unavailable." : "No recent confirmed transactions."}</p>
          )}
        </>
      ) : (
        <div className="mk-empty" data-state={view.phase}>
          <p className="mk-empty-title">{view.phase === "checking" ? "Reading mainnet…" : view.phase === "prelaunch" ? "No market yet" : view.phase === "error" ? "Market feed offline" : "Market pending"}</p>
          <p className="mk-empty-body">{friendlyError(view.message)}</p>
        </div>
      )}
    </section>
  );
}
