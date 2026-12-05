// Runs sim/admiral/server.ts with the logistics audit attached, so games driven
// from Python (AdmiralNet + BeliefTracker) are logged the same way as the CLI.
// Point AdmiralEnv(command=...) at:
//   node node_modules/tsx/dist/cli.mjs sim/admiral/eval/auditServer.ts
// with AUDIT_DIR set; each game is written to $AUDIT_DIR/g<seed>-<pid>.jsonl.
import "../../env";
import * as fs from "fs";
import * as path from "path";
import { AdmiralEnv } from "../admiralEnv";
import { attachAudit } from "./logisticsAudit";

const dir = process.env.AUDIT_DIR ?? "/tmp/audit";
fs.mkdirSync(dir, { recursive: true });
const proto: any = AdmiralEnv.prototype;
const origReset = proto.reset;
const origStep = proto.step;
proto.reset = async function (opts: any) {
    if (this.__audit && this.__auditOpen) {
        fs.writeFileSync(path.join(dir, `g${this.__auditSeed}-${process.pid}.jsonl`), this.__audit.flush().join("\n") + "\n");
    }
    const res = await origReset.call(this, opts);
    if (!this.__audit) this.__audit = attachAudit(this);
    this.__audit.onReset({ settings: opts.settings, seed: opts.seed, maxTicks: opts.maxTicks, admiralSeats: opts.admiralSeats ?? [] });
    this.__auditSeed = opts.seed;
    this.__auditOpen = true;
    return res;
};
proto.step = async function () {
    if (this.__audit && this.__auditOpen) this.__audit.onTick();
    const res = await origStep.call(this);
    if (res.done && this.__auditOpen) {
        fs.writeFileSync(path.join(dir, `g${this.__auditSeed}-${process.pid}.jsonl`), this.__audit.flush().join("\n") + "\n");
        this.__auditOpen = false;
    }
    return res;
};
require("../server");
